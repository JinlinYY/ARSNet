"""Three-row overview with actual six-fold partition and held-out coverage."""
import argparse
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.ticker import NullLocator

import plot_dataset_three_rows as base
from plot_dataset_workflow_cv_integrated import (
    ROOT, DATASET, ENERGY, COVERAGE, FOLDS, STATES, LABELS,
    load_data, digest, W, H, INK, GRAY, COLORS, ROLES,
    axes_mm, put, heading, draw_workflow,
)

OUT = ROOT / "results/dataset_overview_20261006/three_row_cv_v4"


def cv_counts(data):
    rows, plan = data["rows"], data["folds"]
    assert plan["fold_count"] == len(plan["folds"]) == 6
    assert plan["frames"] == len(rows) == 22379
    by_surface_state = Counter((r["surface"], r["state"]) for r in rows)
    partitions = np.zeros((6, 3), dtype=int)
    coverage = np.zeros((6, 8), dtype=int)
    for i, fold in enumerate(plan["folds"]):
        for j, role in enumerate(ROLES):
            partitions[i, j] = sum(n for (s, _), n in by_surface_state.items()
                                   if fold["assignments"][s] == role)
            assert partitions[i, j] == fold["stats"][role]["frames"]
            assert fold["stats"][role]["family_count"] == [12, 3, 3][j]
        for j, state in enumerate(STATES):
            coverage[i, j] = sum(n for (s, t), n in by_surface_state.items()
                                 if t == state and fold["assignments"][s] == "test")
        for family in plan["families"].values():
            assert len({fold["assignments"][s] for s in family}) == 1
    for surface in data["order"]:
        assert Counter(f["assignments"][surface] for f in plan["folds"]) == Counter(train=4, val=1, test=1)
    assert np.all(partitions.sum(axis=1) == len(rows))
    assert np.array_equal(coverage.sum(axis=1), partitions[:, 2])
    assert np.array_equal(coverage.sum(axis=0), [sum(r["state"] == s for r in rows) for s in STATES])
    assert coverage.sum() == len(rows)
    return partitions, coverage


def draw_cv_statistics(fig, data, partitions, coverage):
    heading(fig, "c", "Six-fold partitions", 125, 35.1)
    fig.legend(handles=[Patch(fc=COLORS[r], label=l) for r, l in zip(ROLES, ["Train", "Val.", "Test"])],
               loc="center left", bbox_to_anchor=(134 / W, 1 - 38.5 / H),
               frameon=False, ncol=3, fontsize=5, handlelength=0.9,
               handletextpad=0.35, columnspacing=0.9, borderaxespad=0)
    ax = axes_mm(fig, 134, 41, 41, 17)
    left = np.zeros(6)
    for j, role in enumerate(ROLES):
        values = partitions[:, j]
        ax.barh(np.arange(6), values, left=left, height=0.8, color=COLORS[role])
        for i, value in enumerate(values):
            ax.text(left[i] + value / 2, i, f"{value:,}", ha="center", va="center",
                    fontsize=5, color=INK if role == "val" else "white")
        left += values
    ax.set(ylim=(5.6, -0.6), xlim=(0, 22379))
    ax.set_yticks(range(6), [str(i) for i in range(1, 7)])
    ax.set_xticks([0, 10000, 20000], ["0", "10k", "20k"])
    ax.set_ylabel("Fold", labelpad=2)
    ax.set_xlabel("Frames per fold", fontsize=5.2, labelpad=1)
    ax.tick_params(axis="y", length=0, labelsize=5.1, pad=2)
    ax.tick_params(axis="x", labelsize=5, pad=1)
    ax.spines["left"].set_visible(False)

    heading(fig, "d", "Held-out state coverage", 125, 67)
    put(fig, 175, 70.5, "Test frames", 5.1, ha="right", color=GRAY)
    ax = axes_mm(fig, 134, 73, 41, 15.5)
    cmap = LinearSegmentedColormap.from_list("held_out_counts", ["#FCF6FA", "#D69BBB", "#862559"])
    norm = Normalize(0, coverage.max())
    ax.pcolormesh(np.arange(9), np.arange(7), coverage,
                  cmap=cmap, norm=norm, edgecolors="white", linewidth=0.35)
    ax.set_ylim(6, 0)
    ax.set_xticks(np.arange(8) + 0.5, LABELS, rotation=47, ha="right", fontsize=5)
    ax.set_yticks(np.arange(6) + 0.5, [str(i) for i in range(1, 7)], fontsize=5.1)
    ax.set_ylabel("Fold", labelpad=2)
    ax.tick_params(which="both", length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(6):
        for j in range(8):
            ax.text(j + 0.5, i + 0.5, str(coverage[i, j]), ha="center", va="center",
                    fontsize=5, color="white" if norm(coverage[i, j]) > 0.60 else INK)

    heading(fig, "e", "Force coverage", 125, 99)
    ax = axes_mm(fig, 138, 104, 37, 11)
    values = np.sort(data["max_force"])
    below_threshold = int(np.count_nonzero(values <= 0.03))
    assert below_threshold == 152
    ax.plot(values, np.arange(1, len(values) + 1) / len(values) * 100,
            color="#527C97", lw=0.8)
    ax.set(xscale="log", xlim=(0.003, 600), ylim=(0, 103))
    ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Cumulative (%)", labelpad=2)
    ax.set_xlabel(r"$F_{\max}$ (eV $\AA^{-1}$)", labelpad=1.4)
    ax.axvline(0.03, color="#7B8993", lw=0.45, ls=(0, (3, 2)), zorder=0)
    ax.text(0.98, 0.14, f"≤0.03: {below_threshold} frames ({below_threshold / len(values):.2%})", transform=ax.transAxes,
            fontsize=5, ha="right", color=GRAY)
    put(fig, 175, 101.9, "All 22,379 frames", 5.0, ha="right", color=GRAY)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 6, "axes.labelsize": 6, "axes.titlesize": 7,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": 0.45, "ytick.major.width": 0.45,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    data = load_data()
    partitions, test_coverage = cv_counts(data)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    draw_workflow(fig, data)
    order, matrix = base.draw_coverage(fig, data, neutral_totals=True)
    put(fig, 3, 39.5, "19 surfaces · 18 families · each family held out once", 5.2, color=GRAY)
    draw_cv_statistics(fig, data, partitions, test_coverage)
    points = base.draw_energies(fig, data)
    fig.canvas.draw()
    fonts = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text()]
    assert 5 <= min(fonts) <= max(fonts) <= 8
    outside = []
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text() and not t.get_clip_on():
            bb = t.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                outside.append(t.get_text())
    assert not outside, outside
    stem = args.output / "dataset_three_rows_cv"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=args.dpi, facecolor="white")
    plt.close(fig)
    svg = ET.parse(stem.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    old = ROOT / "results/dataset_overview_20261006/three_row_v3/figure_provenance.json"
    old_data = json.loads(old.read_text(encoding="utf-8"))
    assert old_data["coverage_sum"] == int(matrix.sum()) == 22379
    assert old_data["energy_points_unchanged"] == points == 92
    assert old_data["matrix"] == matrix.tolist()
    assert old_data["source_hashes"][str(ENERGY / "formula_pathway_values.json")] == digest(ENERGY / "formula_pathway_values.json")
    sources = [DATASET / s for s in ("summary.json", "frames.json", "splits.json", "CHECKSUMS.json",
                                    "authoritative_endpoints.json")]
    sources += [ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", COVERAGE, FOLDS,
                Path(__file__), Path(base.__file__), Path(base.previous.__file__),
                Path(__file__).with_name("plot_dataset_energy_overview.py")]
    report = {
        "figure_size_mm": [W, H], "dpi": args.dpi, "layout_rows": 3,
        "panels": {"a": "Construction", "b": "Surface-state coverage, neutral all-data totals",
                   "c": "Six-fold train/validation/test frame counts",
                   "d": "Six-fold held-out test frames by structural state",
                   "e": "All-data maximum-force CDF", "f": "CO STATIC endpoints", "g": "CHO STATIC endpoints"},
        "primary_inputs_modified": False, "previous_outputs_preserved": True,
        "source_hashes": {str(p): digest(p) for p in sources},
        "ordered_surfaces": order, "matrix": matrix.tolist(), "coverage_sum": int(matrix.sum()),
        "fold_role_order": ROLES, "fold_frame_counts": partitions.tolist(),
        "fold_test_state_order": STATES, "fold_test_state_counts": test_coverage.tolist(),
        "cv_grouping": data["folds"]["grouping"], "families_per_fold": {"train": 12, "val": 3, "test": 3},
        "each_frame_test_memberships": 1, "each_surface_test_memberships": 1,
        "same_family_stays_together_verified": True, "test_used_for_selection": False,
        "cv_caveat": data["folds"]["note"], "energy_points_unchanged": points,
        "complete_route_counts": {"CO": 14, "CHO": 12}, "split_colors": COLORS,
        "fontsize_range_pt": [min(fonts), max(fonts)], "text_bounds_outside_figure": outside,
        "svg_embedded_raster_images": 0, "text_is_editable": True,
        "quality_notes": old_data["quality_notes"],
    }
    (args.output / "figure_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(stem), "fold_frame_counts": partitions.tolist(),
                      "test_state_counts": test_coverage.tolist(), "outside_text": outside}, indent=2))


if __name__ == "__main__":
    main()
