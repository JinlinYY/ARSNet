"""Energy-only baselines on the audited composition-family folds."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from cv_training.common import ROOT, sha, write
from cv_training.dataset import FoldDataset
from reaction_state_learning import RELATIONS, STATES


def describe(atoms, state):
    tags, z = atoms.get_tags(), atoms.numbers
    slab = tags != 2
    features = [np.eye(len(STATES))[STATES.index(state)],
                np.bincount(z[slab], minlength=119) / slab.sum()]
    centers = []
    for element in (6, 7):
        index = np.flatnonzero(~slab & (z == element))
        centers.append(index)
        if index.size:
            distances = atoms.get_distances(index.item(), np.flatnonzero(slab), mic=True)
            weights = np.exp(-np.logaddexp(0, (distances - 3.0) / 0.2))
            features.extend(([1, distances.min(), weights.sum()],
                             np.bincount(z[slab], weights=weights, minlength=119)))
        else:
            features.extend((np.zeros(3), np.zeros(119)))
    distance = atoms.get_distance(centers[0].item(), centers[1].item(), mic=True) if all(
        index.size for index in centers
    ) else 0.
    return np.concatenate([*features, [distance]])


def fit_ridge(dataset, directory):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def basis(ids):
        return np.stack([describe(dataset.atoms(f), dataset.by_id[f]["state"]) for f in ids])

    def labels(ids):
        return np.array([dataset.refs["records"][f]["referenced_energy_eV"] for f in ids])

    x, y = basis(dataset.train_ids), labels(dataset.train_ids)
    vx, vy = basis(dataset.val_ids), labels(dataset.val_ids)
    best = (float("inf"), None, None)
    for alpha in (0.1, 1., 10., 100.):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x, y)
        score = np.abs(model.predict(vx) - vy).mean()
        if score < best[0]:
            best = score, alpha, model
    score, alpha, model = best
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    np.savez(directory / "ridge_weights.npz", mean=scaler.mean_, scale=scaler.scale_,
             coefficient=ridge.coef_, intercept=ridge.intercept_)
    write(directory / "selection.json", dict(alpha=alpha, validation_frame_MAE_eV=float(score)))
    return lambda ids: model.predict(basis(ids))


def legacy_graph(device):
    from fairchem.core.common.data_parallel import data_list_collater
    from fairchem.core.preprocessing import AtomsToGraphs

    converter = AtomsToGraphs(r_energy=False, r_forces=False, r_edges=False, r_pbc=True)
    return lambda atoms: data_list_collater(
        [converter.convert(a) for a in atoms], otf_graph=True,
    ).to(device)


def load_gemnet(checkpoint, device):
    from fairchem.core import OCPCalculator

    calc = OCPCalculator(checkpoint_path=str(checkpoint), cpu=device == "cpu", seed=101)
    model = calc.trainer.model
    for module in model.modules():
        if hasattr(module, "regress_forces"):
            module.regress_forces = False
    model.eval()
    normalizer = calc.trainer.normalizers["energy"]
    return model, normalizer, legacy_graph(device)


def gemnet(checkpoint, device):
    model, normalizer, graph = load_gemnet(checkpoint, device)

    @torch.no_grad()
    def predict(atoms):
        return normalizer.denorm(model(graph(atoms))["energy"]).reshape(-1)

    return predict


def fit_gemnet_readout(dataset, args, directory):
    model, normalizer, graph = load_gemnet(args.checkpoint, args.device)
    model.requires_grad_(False)
    readout = next(module for module in model.modules() if hasattr(module, "out_energy"))
    head = readout.out_energy
    head.requires_grad_(True)
    cached = {}

    @torch.no_grad()
    def prepare(ids):
        missing = list(dict.fromkeys(f for f in ids if f not in cached))
        for start in range(0, len(missing), args.batch_size):
            frames = missing[start:start + args.batch_size]
            atoms = [dataset.atoms(f) for f in frames]
            features = []
            handle = head.register_forward_pre_hook(lambda module, inputs: features.append(inputs[0]))
            try:
                original = normalizer.denorm(model(graph(atoms))["energy"]).reshape(-1)
            finally:
                handle.remove()
            # The final head is a bias-free linear map and commutes with pooling.
            sizes = [len(a) for a in atoms]
            features = torch.stack([
                x.sum(0) if readout.extensive else x.mean(0)
                for x in features[0].split(sizes)
            ])
            torch.testing.assert_close(
                normalizer.denorm(head(features)).reshape(-1), original, rtol=1e-4, atol=3e-4,
            )
            cached.update(zip(frames, features.cpu()))
            if start and start % (100 * args.batch_size) == 0:
                print(f"Cached {start}/{len(missing)} GemNet-OC frames", flush=True)

    def features(ids):
        return torch.stack([cached[f] for f in ids]).to(args.device)

    def energies(x):
        return normalizer.denorm(head(x)).reshape(-1)

    def targets(ids):
        return [dataset.refs["records"][f]["referenced_energy_eV"] for f in ids]

    train, val = dataset.train_ids.copy(), dataset.val_ids
    if args.smoke:
        train = train[:2 * args.batch_size]
        val = val[:args.batch_size]
    prepare([*train, *val])
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-5)
    best = float("inf")
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        random.shuffle(train)
        for start in range(0, len(train), 256):
            ids = train[start:start + 256]
            values = energies(features(ids))
            loss = (values - values.new_tensor(targets(ids))).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            values = energies(features(val))
            score = float((values - values.new_tensor(targets(val))).abs().mean())
        print(f"epoch={epoch} validation_energy_mae={score:.6f}", flush=True)
        if score < best:
            best = score
            torch.save(dict(head=head.state_dict(), epoch=epoch), directory / "best.pt")
    selected = torch.load(directory / "best.pt", weights_only=True)
    head.load_state_dict(selected["head"])
    write(directory / "selection.json", dict(
        epoch=selected["epoch"], validation_frame_MAE_eV=best,
        trainable_parameters=sum(p.numel() for p in head.parameters()),
    ))

    @torch.no_grad()
    def predict(ids):
        prepare(ids)
        return energies(features(ids)).cpu().numpy()

    return predict


def uma(checkpoint, device):
    from hydra.utils import instantiate
    from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
    from reaction_state_learning.uma_model import load_official_uma, disable_derivative_outputs

    model, saved, _, _ = load_official_uma(str(checkpoint))
    disable_derivative_outputs(model)
    model.to(device).eval()
    task = next(t for t in map(instantiate, saved.tasks_config) if t.property == "energy" and "oc20" in t.datasets)

    @torch.no_grad()
    def predict(atoms):
        data = [AtomicData.from_ase(a, task_name="oc20", r_energy=False, r_forces=False, r_stress=False)
                for a in atoms]
        batch = atomicdata_list_to_batch(data).to(device)
        values = model(batch)[task.name]
        energy = task.normalizer.denorm(values["energy"] if isinstance(values, dict) else values)
        if task.element_references is not None:
            energy = task.element_references.undo_refs(batch, energy)
        return energy.reshape(-1)

    return predict


def batched_predict(dataset, ids, batch_size, predict):
    batches = []
    for start in range(0, len(ids), batch_size):
        values = predict([dataset.atoms(f) for f in ids[start:start + batch_size]])
        batches.append(values.detach().cpu().numpy())
    return np.concatenate(batches)


def fit_painn(dataset, args, directory):
    from fairchem.core.models.painn.painn import PaiNN

    model = PaiNN(hidden_channels=128, num_layers=3, num_rbf=64, cutoff=6.,
                  max_neighbors=32, regress_forces=False, use_pbc=True).to(args.device)
    # The head sums over atoms. Zero initialization starts near the referenced
    # target scale instead of amplifying a random per-atom output bias.
    torch.nn.init.zeros_(model.out_energy[-1].weight)
    if model.out_energy[-1].bias is not None:
        torch.nn.init.zeros_(model.out_energy[-1].bias)
    graph = legacy_graph(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    train = dataset.train_ids.copy()
    val = dataset.val_ids
    if args.smoke:
        train = sorted(train, key=lambda f: -dataset.by_id[f]["natoms"])[:2 * args.batch_size]
        val = val[:args.batch_size]

    def predict(atoms):
        return model(graph(atoms))["energy"].reshape(-1)

    def target(ids):
        return [dataset.refs["records"][f]["referenced_energy_eV"] for f in ids]

    best = float("inf")
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        model.train()
        random.shuffle(train)
        for start in range(0, len(train), args.batch_size):
            ids = train[start:start + args.batch_size]
            prediction = predict([dataset.atoms(f) for f in ids])
            loss = (prediction - prediction.new_tensor(target(ids))).abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(np.abs(batched_predict(dataset, val, args.batch_size, predict) - target(val)).mean())
        print(f"epoch={epoch} validation_energy_mae={score:.6f}", flush=True)
        if score < best:
            best = score
            torch.save(dict(model=model.state_dict(), epoch=epoch), directory / "best.pt")
    selected = torch.load(directory / "best.pt", weights_only=True)
    model.load_state_dict(selected["model"])
    write(directory / "selection.json", dict(epoch=selected["epoch"], validation_frame_MAE_eV=best))

    @torch.no_grad()
    def run(ids):
        return batched_predict(dataset, ids, args.batch_size, predict)

    return run


def evaluate(dataset, ids, predict, convention, directory, label):
    # Model-predicted adsorbate+slab and clean energies use the same convention.
    ids_set = set(ids)
    surfaces = {dataset.by_id[f]["surface"] for f in ids}
    clean_ids = {s: dataset.endpoint_rows[s, "clean"]["frame_id"] for s in surfaces}
    all_ids = list(dict.fromkeys([*ids, *sorted(clean_ids.values())]))
    predictions = dict(zip(all_ids, map(float, predict(all_ids))))
    if len(predictions) != len(all_ids) or not np.isfinite(list(predictions.values())).all():
        raise ValueError("Incomplete or nonfinite energy predictions")
    refs = dataset.refs["records"]
    endpoints = {r["frame_id"] for r in dataset.endpoint_rows.values()}
    displayed, paired, rows = {}, {}, []
    for frame in all_ids:
        row = dataset.by_id[frame]
        clean = clean_ids[row["surface"]]
        clean_dft = dataset.by_id[clean]["energy_eV"]
        reference = refs[frame]["reference_constant_eV"]
        energy = predictions[frame]
        displayed[frame] = energy if convention == "total" else energy + reference
        reservoir = reference - clean_dft if convention == "total" else 0.
        paired[frame] = energy - predictions[clean] - reservoir
        if frame in ids_set:
            rows.append(dict(frame_id=frame, state=row["state"], surface=row["surface"],
                             predicted_energy_eV=energy, predicted_adsorption_eV=paired[frame],
                             target_adsorption_eV=refs[frame]["referenced_energy_eV"]))
    valid = [f for f in ids if f in endpoints and dataset.by_id[f]["state"] != "clean"
             and not dataset.by_id[f]["endpoint_geometry_flags"]
             and not dataset.by_id[clean_ids[dataset.by_id[f]["surface"]]]["endpoint_geometry_flags"]]
    groups = {}
    for relation in dataset.refs["relations"]:
        states = relation["endpoint_ids"]
        if relation["valid"] and all(f in ids_set for f in states.values()):
            name, coefficients = RELATIONS[relation["relation_index"]]
            delta = sum(c * predictions[states[s]] for s, c in coefficients.items())
            groups.setdefault(name, []).append(delta - relation["delta_eV"])
    def mae(values):
        return float(np.abs(values).mean()) if len(values) else None
    result = dict(frames=len(ids), endpoints=len(valid), energy_convention=convention,
                  total_or_restored_energy_MAE_eV=mae([displayed[f] - dataset.by_id[f]["energy_eV"] for f in ids]),
                  endpoint_DFT_clean_MAE_eV=mae([displayed[f] - dataset.by_id[f]["energy_eV"] for f in valid]),
                  endpoint_predicted_clean_MAE_eV=mae([paired[f] - refs[f]["referenced_energy_eV"] for f in valid]),
                  reactions={name: dict(n=len(errors), mae_eV=mae(errors)) for name, errors in groups.items()})
    with (directory / f"{label}_predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write(directory / f"{label}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=("ridge", "painn", "gemnet_oc", "gemnet_oc_last_layer", "uma_s"))
    parser.add_argument("--fold", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.model in ("gemnet_oc", "gemnet_oc_last_layer", "uma_s") and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("Supply the authorized local pretrained checkpoint via --checkpoint")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    random.seed(101)
    torch.manual_seed(101)
    torch.set_num_threads(4)
    if args.device == "cuda" and args.model != "ridge":
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 17800 * 2**20 / capacity), 0)
    dataset = FoldDataset(args.fold)
    out = ROOT / ("smoke" if args.smoke else f"fold_{args.fold:02d}") / f"energy_baseline_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "config.json", dict(model=args.model, fold=args.fold, epochs=args.epochs,
                                    batch_size=args.batch_size, seed=101,
                                    checkpoint_sha256=sha(args.checkpoint) if args.checkpoint else None,
                                    dataset_hash=dataset.summary["dataset_hash"],
                                    split_hash=dataset.summary["split_hash"]))
    if args.model == "ridge":
        runner = fit_ridge(dataset, out)
    elif args.model == "painn":
        runner = fit_painn(dataset, args, out)
    elif args.model == "gemnet_oc_last_layer":
        runner = fit_gemnet_readout(dataset, args, out)
    else:
        runner_model = (gemnet if args.model == "gemnet_oc" else uma)(args.checkpoint, args.device)
        runner = lambda ids: batched_predict(dataset, ids, args.batch_size, runner_model)
    convention = "total" if args.model == "uma_s" else "referenced"
    if args.smoke:
        evaluate(dataset, dataset.val_ids[:args.batch_size], runner, convention, out, "smoke")
    else:
        evaluate(dataset, dataset.val_ids, runner, convention, out, "validation")
        evaluate(dataset, dataset.test_ids, runner, convention, out, "best_test")


if __name__ == "__main__":
    main()
