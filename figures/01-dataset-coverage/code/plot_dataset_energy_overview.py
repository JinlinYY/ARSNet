"""Data-driven multi-panel overview; source datasets and old figures stay read-only."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data/training/opt_energy_force_successful_segments_20261001"
ENERGY = Path(__file__).resolve().parent.parent / "plot-data"
COVERAGE = Path(__file__).resolve().parent.parent / "coverage.json"
FOLDS = ROOT / "results/cross_validation/FOLD_PLAN.json"
SPLITS = ["train", "val", "test"]
SPLIT_LABELS = ["Training", "Validation", "Test"]
COLORS = {"train": "#4779AB", "val": "#26883A", "test": "#ED6580"}
STATES = ["clean", "CO", "CHO", "NH2", "CO_NH2", "CHO_NH2", "CONH2", "HCONH2"]
LABELS = ["Clean", "CO", "CHO", r"NH$_2$", r"CO + NH$_2$", r"CHO + NH$_2$", r"CONH$_2$", r"HCONH$_2$"]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C6D31", "#56B4E9", "#6A51A3", "#4D4D4D"]
INK = "#182A38"
GRAY = "#5E6B74"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name(surface):
    surface = surface.replace("_fcc", "").replace("_hex", " hex")
    formula, facet = surface.rsplit("_", 1)
    return re.sub(r"(\d+)", r"$_{\1}$", formula) + " (" + facet + ")"


def panel(ax, letter, title, pad=12):
    ax.set_title(title, loc="left", pad=pad, fontweight="semibold", fontsize=10)
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-16, pad),
                textcoords="offset points", fontsize=13, fontweight="bold",
                ha="right", va="baseline", color=INK, annotation_clip=False)


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.65,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    })


def save(fig, out, stem, dpi):
    # Identical figure coordinates in PNG/PDF/SVG; no screenshot compositing.
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / (stem + "." + ext), dpi=dpi, facecolor="white")
    plt.close(fig)


def load_data(*, folds_path=FOLDS):
    rows = read_json(DATASET / "frames.json")
    summary = read_json(DATASET / "summary.json")
    assignments = read_json(DATASET / "splits.json")["assignments"]
    coverage = read_json(COVERAGE)
    curves = read_json(ENERGY / "formula_pathway_values.json")
    energy_summary = read_json(ENERGY / "summary.json")
    folds = read_json(folds_path)
    checksums = {k.replace("\\", "/"): v for k, v in read_json(DATASET / "CHECKSUMS.json").items()}
    endpoints = read_json(DATASET / "authoritative_endpoints.json")["endpoints"]
    order = coverage["surface_order"]
    counts = Counter((r["surface"], r["state"]) for r in rows)
    matrix = np.array([[counts[s, t] for t in STATES] for s in order])
    assert len(rows) == summary["frames"] == 22379
    assert matrix.tolist() == coverage["matrix"]
    assert set(order) == set(assignments)
    assert len(endpoints) == 152
    assert energy_summary["valid_adsorption_labels"] == 119
    assert energy_summary["geometry_flagged_adsorption_states"] == 14
    assert {r: sum(c["route"] == r and c["complete"] for c in curves)
            for r in ("CO", "CHO")} == {"CO": 14, "CHO": 12}

    by_file = defaultdict(list)
    for i, row in enumerate(rows):
        by_file[row["array_file"]].append((i, row))
    max_force = np.zeros(len(rows))
    rms_force = np.zeros(len(rows))
    for filename, members in by_file.items():
        path = DATASET / filename.replace(chr(92), "/")
        assert digest(path) == checksums[filename], filename
        with np.load(path, allow_pickle=False) as shard:
            assert np.array_equal(shard["force_loss_mask"], ~shard["fixed"])
            mask = shard["force_loss_mask"]
            free = mask.any(axis=1)
            assert free.any()
            for i, row in members:
                force = shard["forces"][row["array_index"]]
                assert np.isfinite(force).all()
                max_force[i] = np.linalg.norm(force * mask, axis=1)[free].max()
                rms_force[i] = np.sqrt(np.mean(force[mask] ** 2))
    assert np.all(max_force > 0)
    endpoint_ids = {r["frame_id"] for r in endpoints}
    below_ids = {r["frame_id"] for r, force in zip(rows, max_force) if force <= 0.03}
    assert below_ids == endpoint_ids
    for surface in order:
        roles = [f["assignments"][surface] for f in folds["folds"]]
        assert roles.count("test") == 1 and roles.count("val") == 1
    return dict(rows=rows, summary=summary, assignments=assignments, matrix=matrix,
                order=order, curves=curves, energy_summary=energy_summary, folds=folds,
                max_force=max_force, rms_force=rms_force, endpoints=endpoints)


def draw_main(d, out, dpi):
    rows, summary = d["rows"], d["summary"]
    order, matrix, assignments = d["order"], d["matrix"], d["assignments"]
    fig = plt.figure(figsize=(10.2, 12.0), facecolor="white")
    fig.text(0.095, 0.977, "Dataset coverage and audited endpoint energetics",
             fontsize=15, fontweight="bold")
    fig.text(0.095, 0.955, "19 surfaces  |  8 states  |  224 normal OPT segments  |  22,379 frames",
             fontsize=9.5, color=GRAY)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.03, 2.08, 1.55],
                            left=0.125, right=0.975, top=0.907, bottom=0.165, hspace=0.49)
    top = outer[0].subgridspec(1, 3, width_ratios=[0.95, 1.65, 1.18], wspace=0.43)
    a = fig.add_subplot(top[0])
    panel(a, "a", "Original grouped split")
    n = [sum(r["split"] == s for r in rows) for s in SPLITS]
    a.bar(range(3), n, color=[COLORS[s] for s in SPLITS], width=0.64, zorder=3)
    a.set_xticks(range(3), ["Train", "Val.", "Test"])
    a.set_xlim(-0.7, 2.7)
    a.set_ylabel("OPT frames")
    a.set_ylim(0, 20500)
    a.yaxis.set_major_locator(MultipleLocator(5000))
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for i, (s, v) in enumerate(zip(SPLITS, n)):
        a.text(i, v + 300, f"{len(summary['split_counts'][s]['surfaces'])} surfaces\n{v:,}\n({v / len(rows):.1%})",
               ha="center", va="bottom", fontsize=7.6, linespacing=1.08)
    a.tick_params(axis="x", length=0)

    b = fig.add_subplot(top[1])
    panel(b, "b", "Coverage by state")
    bottoms = np.zeros(8)
    for split, label in zip(SPLITS, SPLIT_LABELS):
        vals = np.array([sum(r["state"] == t and r["split"] == split for r in rows) for t in STATES])
        b.bar(range(8), vals, bottom=bottoms, color=COLORS[split], label=label, width=0.72, zorder=3)
        bottoms += vals
    b.set_xticks(range(8), LABELS, rotation=40, ha="right", fontsize=7.7)
    b.set_ylabel("OPT frames", labelpad=4)
    b.set_ylim(0, 6200)
    b.yaxis.set_major_locator(MultipleLocator(2000))
    b.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for i, v in enumerate(bottoms):
        b.text(i, v + 120, f"{int(v):,}", ha="center", fontsize=7.5)
    b.legend(frameon=False, ncol=3, loc="upper left", fontsize=6.9,
             handlelength=0.9, handletextpad=0.4, columnspacing=0.8, borderaxespad=0)
    b.tick_params(axis="x", length=0)

    c = fig.add_subplot(top[2])
    panel(c, "c", "Force coverage")
    split_array = np.array([r["split"] for r in rows])
    for split in SPLITS:
        x = np.sort(d["max_force"][split_array == split])
        c.plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=COLORS[split], lw=1.3)
    c.set_xscale("log")
    c.set_xlim(0.003, 600)
    c.set_ylim(0, 103)
    c.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    c.set_yticks([0, 50, 100])
    c.set_ylabel("Cumulative frames (%)", labelpad=3)
    c.set_xlabel(r"Max. free-atom force (eV $\AA^{-1}$)", fontsize=8)
    c.axvline(0.03, color="#89959C", ls=(0, (3, 2)), lw=0.8, zorder=0)
    c.text(0.96, 0.17, r"$F_{\max}\leq0.03$ eV $\AA^{-1}$" + "\n152 frames (0.68%)",
           transform=c.transAxes, fontsize=7.3, color=GRAY, ha="right")
    c.grid(axis="y", color="#E8ECEF", lw=0.5)

    # Dedicated colorbar row keeps scales, labels and the next panel separate.
    mid = outer[1].subgridspec(2, 2, height_ratios=[0.12, 1], width_ratios=[4.6, 1.2],
                              hspace=0.12, wspace=0.11)
    header = fig.add_subplot(mid[0, :])
    header.set_axis_off()
    header.annotate("d", xy=(0, 1.05), xycoords="axes fraction", xytext=(-16, 0),
                    textcoords="offset points", fontsize=13, fontweight="bold",
                    ha="right", annotation_clip=False)
    header.text(0, 1.05, "Surface–state coverage", transform=header.transAxes,
                fontsize=10, fontweight="semibold")
    heat = fig.add_subplot(mid[1, 0])
    total = fig.add_subplot(mid[1, 1], sharey=heat)
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F4F8FB", "#B7D0E3", "#5E96BD", "#0C3D5B"])
    norm = Normalize(0, int(matrix.max()))
    im = heat.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
    heat.set_xticks(range(8), LABELS, rotation=32, ha="right", fontsize=8)
    heat.set_yticks(range(len(order)), [name(s) for s in order], fontsize=8)
    heat.tick_params(axis="both", length=0)
    for spine in heat.spines.values():
        spine.set_visible(False)
    heat.set_xticks(np.arange(-0.5, 8, 1), minor=True)
    heat.set_yticks(np.arange(-0.5, 19, 1), minor=True)
    heat.grid(which="minor", color="white", lw=0.65)
    heat.tick_params(which="minor", length=0)
    for i in range(len(order)):
        for j in range(8):
            heat.text(j, i, f"{matrix[i, j]}", ha="center", va="center", fontsize=7.7,
                      color="white" if norm(matrix[i, j]) > 0.53 else INK)
    for edge in (12.5, 15.5):
        heat.axhline(edge, color="white", lw=2.4)
    cax = header.inset_axes([0.49, 0.47, 0.30, 0.27])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 200, 400, 600])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.3, length=2, pad=1)
    header.text(0.49, 1.07, "Frames per surface–state", fontsize=8, transform=header.transAxes)
    totals = matrix.sum(axis=1)
    total.barh(range(len(order)), totals, height=0.75, color=[COLORS[assignments[s]] for s in order])
    total.set_xlim(0, 2250)
    total.set_xticks([0, 1000, 2000])
    total.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    total.set_xlabel("Total frames", fontsize=8)
    total.tick_params(axis="y", left=False, labelleft=False)
    total.spines["left"].set_visible(False)
    for i, value in enumerate(totals):
        total.text(value + 30, i, f"{value:,}", va="center", fontsize=7.8)

    bottom = outer[2].subgridspec(1, 2, wspace=0.23)
    curves = d["curves"]
    names = sorted({r["surface"] for r in curves if r["complete"]})
    styles = {s: (PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    limits = [v for r in curves if r["complete"] for v in r["E_ads_eV"]]
    for j, (letter, route) in enumerate([("e", "CO"), ("f", "CHO")]):
        ax = fig.add_subplot(bottom[j])
        panel(ax, letter, route + r" + NH$_2$ route", pad=22)
        selected = [r for r in curves if r["route"] == route and r["complete"]]
        ax.text(1, 1.035, f"{len(selected)} audited surfaces",
                transform=ax.transAxes, ha="right", fontsize=8, color=GRAY)
        for row in selected:
            color, alternate = styles[row["surface"]]
            vals = row["E_ads_eV"]
            for k, v in enumerate(vals):
                ax.plot([k - 0.23, k + 0.23], [v, v], color=color, lw=1.4,
                        ls=(0, (3, 1.3)) if alternate else "-", zorder=3)
                ax.plot(k, v, color=color, marker="s" if alternate else "o", ms=3.4,
                        markerfacecolor="white" if alternate else color, markeredgewidth=0.8, zorder=4)
                if k + 1 < len(vals):
                    ax.plot([k + 0.23, k + 0.77], [v, vals[k + 1]], color=color, lw=0.85,
                            ls=(0, (4, 2)) if alternate else (0, (1.2, 2.1)), alpha=0.88, zorder=2)
        xlabels = [route + r"* + NH$_2$*" + "\n(independent)",
                   "(" + route + r" + NH$_2$)*" + "\n(coadsorbed)"]
        if route == "CO":
            xlabels.append(r"CONH$_2$*")
        xlabels.append(r"HCONH$_2$*")
        ax.set_xticks(range(len(xlabels)), xlabels, fontsize=8.5)
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_xlim(-0.4, len(xlabels) - 0.6)
        ax.set_ylim(min(limits) - 0.22, max(limits) + 0.23)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_minor_locator(MultipleLocator(0.5))
        ax.grid(axis="y", color="#E8ECEF", lw=0.6)
        if j == 0:
            ax.set_ylabel("Referenced endpoint energy (eV)", fontsize=9)
        else:
            ax.tick_params(axis="y", labelleft=False)
    handles = [
        Line2D([0], [0], color=styles[s][0], lw=1.5,
               ls=(0, (3, 1.3)) if styles[s][1] else "-",
               marker="s" if styles[s][1] else "o", ms=3.7,
               markerfacecolor="white" if styles[s][1] else styles[s][0],
               markeredgewidth=0.8, label=name(s)) for s in names
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.111),
               ncol=5, frameon=False, fontsize=8.3, handlelength=1.7,
               handletextpad=0.55, columnspacing=1.1, labelspacing=0.85)
    fig.text(0.125, 0.030, "a–d: OPT trajectory dataset (original split).  e–f: paired STATIC endpoints; CHON reservoir reference.",
             fontsize=8, color=GRAY)
    fig.text(0.125, 0.014, "Energy connectors guide the eye; they are not barriers.  CO-route H addition is balanced by the H reference.",
             fontsize=8, color=GRAY)
    save(fig, out, "dataset_and_endpoint_energies", dpi)
    return {s: {"color": v[0], "alternate": v[1]} for s, v in styles.items()}


def draw_supplement(d, out, dpi):
    fig = plt.figure(figsize=(10.2, 6.3), facecolor="white")
    fig.text(0.085, 0.956, "Dataset quality control and cross-validation coverage",
             fontsize=14, fontweight="bold")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.30, 1], left=0.09, right=0.97,
                           top=0.83, bottom=0.15, wspace=0.6)
    a = fig.add_subplot(grid[0])
    panel(a, "a", "Auditable inclusion decisions")
    rows = d["rows"]
    nflag = sum(bool(r["geometry_flags"]) for r in rows)
    qc = [
        ("OPT segments", 224, 24, "Retained 224", "Excluded 24"),
        ("Frame candidates", 22379, 68, "Retained 22,379", "Duplicates 68"),
        ("Frame geometry", len(rows) - nflag, nflag, "Unflagged 20,389", "Flagged 1,990 (kept)"),
        ("Adsorbate endpoints", 119, 14, "Passed audit 119", "Flagged 14 (withheld)"),
    ]
    for i, (label, left, right, ltext, rtext) in enumerate(qc):
        y = 3 - i
        pct = 100 * left / (left + right)
        a.barh(y, pct, color="#4779AB", height=0.27)
        a.barh(y, 100 - pct, left=pct, color="#DC996B", height=0.27)
        a.text(0, y + 0.24, label + f"  (n = {left + right:,})", fontsize=9.4, fontweight="semibold")
        a.text(0, y - 0.30, ltext, fontsize=8.7, color="#345E82")
        a.text(100, y - 0.30, rtext, fontsize=8.2, color="#9D562A", ha="right")
    a.set_ylim(-0.55, 3.6)
    a.set_xlim(0, 100)
    a.set_yticks([])
    a.set_xticks([0, 25, 50, 75, 100])
    a.set_xlabel("Fraction within each audited group (%)", fontsize=9)
    a.spines["left"].set_visible(False)
    b = fig.add_subplot(grid[1])
    panel(b, "b", "Six-fold surface coverage")
    # Retain exactly the main figure surface order; no energy-based sorting.
    order = d["order"]
    folds = d["folds"]["folds"]
    roles = np.array([[SPLITS.index(f["assignments"][s]) for f in folds] for s in order])
    b.imshow(roles, cmap=ListedColormap([COLORS[s] for s in SPLITS]), vmin=-0.5, vmax=2.5, aspect="auto")
    b.set_yticks(range(len(order)), [name(s) for s in order], fontsize=8.3)
    b.set_xticks(range(6), [str(i) for i in range(1, 7)])
    b.set_xlabel("Fold")
    b.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    b.set_yticks(np.arange(-0.5, 19, 1), minor=True)
    b.grid(which="minor", color="white", lw=1)
    b.tick_params(which="both", length=0)
    for spine in b.spines.values():
        spine.set_visible(False)
    fig.legend(handles=[Patch(color=COLORS[s], label=l) for s, l in zip(SPLITS, SPLIT_LABELS)],
               loc="lower center", bbox_to_anchor=(0.785, 0.055), ncol=3,
               frameon=False, fontsize=8.3, handlelength=1, columnspacing=0.9)
    fig.text(0.09, 0.066, "Flags are not all rejections: flagged OPT frames remain in E/F training.",
             fontsize=8.6, color=GRAY)
    fig.text(0.09, 0.028, "CV: each surface is tested once; Cu(100) and Cu(111) stay in one family. No original split is overwritten.",
             fontsize=8.6, color=GRAY)
    save(fig, out, "dataset_quality_and_cv", dpi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "results/dataset_overview_20261006")
    p.add_argument("--dpi", type=int, default=400)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    style()
    d = load_data()
    styles = draw_main(d, a.output, a.dpi)
    draw_supplement(d, a.output, a.dpi)
    rows = d["rows"]
    # Numerical sidecar, not a substitute for the original frozen dataset.
    np.savez_compressed(a.output / "force_distribution_values.npz",
                        frame_id=np.array([r["frame_id"] for r in rows]),
                        split=np.array([r["split"] for r in rows]),
                        max_free_atom_force_eV_A=d["max_force"],
                        rms_free_component_force_eV_A=d["rms_force"])
    source_paths = [DATASET / f for f in ("frames.json", "summary.json", "splits.json",
                                         "CHECKSUMS.json", "authoritative_endpoints.json")]
    source_paths += [COVERAGE, ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", FOLDS,
                     ROOT / "scripts/oc20_screening/audit_current_local_opt_static.py", Path(__file__)]
    evidence = dict(
        source_hashes={str(p): digest(p) for p in source_paths},
        original_inputs_modified=False, arrays_verified=224,
        frames=len(rows), surface_order=d["order"], states=STATES,
        coverage_matrix=d["matrix"].tolist(),
        original_split_counts=dict(Counter(r["split"] for r in rows)),
        complete_route_counts={"CO": 14, "CHO": 12}, route_styles=styles,
        endpoint_curve_values_unchanged=True,
        energy_definition="Paired STATIC ASE get_potential_energy() (sigma->0) minus clean STATIC and CHON linear reference; independent point is sum of two references.",
        reference_eV=d["energy_summary"]["reference"],
        source_energy_is_not_OPT_TOTEN=True,
        force_definition="max_i ||F_i * free_coordinate_mask_i||_2; all frames, no clipping",
        force_quantiles=dict(zip(["min", "p50", "p95", "max"],
                                 np.quantile(d["max_force"], [0, 0.5, 0.95, 1]).tolist())),
        force_at_or_below_003=int((d["max_force"] <= 0.03).sum()),
        force_at_or_below_003_equals_authoritative_endpoint_ids=True,
        source_static_energy_file= str(ENERGY / "audited_endpoints.json"),
        notes=["Original split and CV shown separately.", "Geometry flags are conservative automatic checks.",
               "No free-energy, kinetic-barrier or isolated-gas adsorption-energy claim."],
    )
    (a.output / "figure_data_and_provenance.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps({k: evidence[k] for k in ("frames", "arrays_verified", "complete_route_counts",
                                              "force_quantiles", "force_at_or_below_003")}, indent=2))
    print("Output:", a.output)


if __name__ == "__main__":
    main()
