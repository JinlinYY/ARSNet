"""Evaluate forces on the existing energy baseline checkpoints and fixed folds."""
import argparse
import statistics

import numpy as np
import torch

from experiments.scripts.run_energy_baselines import FoldDataset, ROOT, legacy_graph, write
from reaction_state_learning import STATES


MODELS = ("ridge", "painn", "gemnet_oc", "gemnet_oc_last_layer")


def ridge_forces(atoms, coefficients):
    """Differentiate the existing radial descriptors at fixed cell and atom roles."""
    from scipy.special import expit

    forces = np.zeros_like(atoms.positions)
    tags, z = atoms.get_tags(), atoms.numbers
    slab = np.flatnonzero(tags != 2)
    centers = []
    for branch, element in enumerate((6, 7)):
        indices = np.flatnonzero((tags == 2) & (z == element))
        if not len(indices):
            continue
        center = indices.item()
        centers.append(center)
        offset = len(STATES) + 119 + 122 * branch
        vectors = atoms.get_distances(center, slab, mic=True, vector=True)
        lengths = np.linalg.norm(vectors, axis=1)
        weights = expit((3.0 - lengths) / 0.2)
        slope = -(coefficients[offset + 2] + coefficients[offset + 3 + z[slab]]) * weights * (1 - weights) / 0.2
        slope[lengths.argmin()] += coefficients[offset + 1]
        gradient = vectors * (slope / lengths)[:, None]
        forces[center] += gradient.sum(axis=0)
        forces[slab] -= gradient
    if len(centers) == 2:
        c, n = centers
        vector = atoms.get_distance(c, n, mic=True, vector=True)
        gradient = coefficients[-1] * vector / np.linalg.norm(vector)
        forces[c] += gradient
        forces[n] -= gradient
    return forces


def predictor(model_name, directory):
    if model_name == "ridge":
        with np.load(directory / "ridge_weights.npz") as weights:
            coefficients = weights["coefficient"] / weights["scale"]
        return lambda atoms: [ridge_forces(a, coefficients) for a in atoms]

    graph = legacy_graph("cuda")
    if model_name == "painn":
        from fairchem.core.models.painn.painn import PaiNN

        model = PaiNN(hidden_channels=128, num_layers=3, num_rbf=64, cutoff=6,
                      max_neighbors=32, regress_forces=False, use_pbc=True).cuda()
        model.load_state_dict(torch.load(directory / "best.pt", weights_only=True)["model"])

    else:
        from fairchem.core import OCPCalculator

        checkpoint = ROOT.parents[1] / "models/pretrained/gemnet_oc/gemnet_oc_base_s2ef_all.pt"
        calc = OCPCalculator(checkpoint_path=str(checkpoint), cpu=False, seed=101)
        model = calc.trainer.model
        if model_name == "gemnet_oc_last_layer":
            readout = next(module for module in model.modules() if hasattr(module, "out_energy"))
            readout.out_energy.load_state_dict(torch.load(directory / "best.pt", weights_only=True)["head"])
        model.eval()

        @torch.no_grad()
        def direct_forces(atoms):
            force = model(graph(atoms))["forces"]
            force = calc.trainer.normalizers["forces"].denorm(force)
            return np.split(force.cpu().numpy(), np.cumsum([len(a) for a in atoms])[:-1])

        return direct_forces

    model.eval().requires_grad_(False)

    def differentiate(atoms):
        batch = graph(atoms)
        batch.pos.requires_grad_(True)
        energy = model(batch)["energy"]
        force = -torch.autograd.grad(energy.sum(), batch.pos)[0]
        return np.split(force.cpu().numpy(), np.cumsum([len(a) for a in atoms])[:-1])

    return differentiate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(min(1, 17800 * 2**20 / torch.cuda.get_device_properties(0).total_memory))
    summary = {model: [] for model in MODELS}
    for fold in (range(1, 2) if args.smoke else range(1, 7)):
        dataset = FoldDataset(fold)
        ids = dataset.test_ids[:args.batch_size] if args.smoke else dataset.test_ids
        for model in MODELS:
            directory = ROOT / f"fold_{fold:02d}" / f"energy_baseline_{model}"
            result_path = directory / "force_test.json"
            if result_path.exists() and not args.smoke:
                import json
                summary[model].append(json.loads(result_path.read_text(encoding="utf-8-sig")))
                continue
            predict = predictor(model, directory)
            total, count = 0., 0
            for start in range(0, len(ids), args.batch_size):
                frames = ids[start:start + args.batch_size]
                for frame, predicted in zip(frames, predict([dataset.atoms(f) for f in frames])):
                    arrays = dataset.arrays(frame)
                    mask = arrays["force_loss_mask"]
                    error = np.abs(predicted - arrays["forces"])[mask]
                    if not np.isfinite(error).all():
                        raise ValueError(f"Non-finite force: {model}/{frame}")
                    total += error.sum(dtype=np.float64)
                    count += error.size
            record = dict(fold=fold, n=count, mae=float(total / count))
            print(model, record, flush=True)
            summary[model].append(record)
            if not args.smoke:
                write(result_path, record)
    if not args.smoke:
        write(ROOT / "energy_baselines_forces_sixfold.json", {
            model: dict(folds=records, pooled_n=sum(r["n"] for r in records),
                        mean=statistics.mean(r["mae"] for r in records),
                        sample_sd=statistics.stdev(r["mae"] for r in records))
            for model, records in summary.items()
        })


if __name__ == "__main__":
    main()


