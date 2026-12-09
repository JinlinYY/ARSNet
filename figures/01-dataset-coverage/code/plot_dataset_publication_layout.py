"""Publication-facing workflow, grouped coverage and three stacked distributions."""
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
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator, NullLocator

import plot_dataset_workflow_cv_integrated as primitives
from plot_dataset_workflow_cv_integrated import (
    ROOT, DATASET, ENERGY, COVERAGE, FOLDS, STATES, LABELS, PALETTE,
    load_data, digest, name, grouped_order,
    slab_icon, state_icon, file_icon, audit_icon, dataset_icon, arrow,
)
from plot_dataset_three_rows_cv import cv_counts

W, H = 180.0, 170.0
INK, GRAY = "#172A35", "#5C6870"
OUT = ROOT / "results/dataset_overview_20261006/publication_layout_v5"


def put(fig, x, y, text, size=6, **kw):
    return fig.text(x / W, 1 - y / H, text, fontsize=size,
                    va=kw.pop("va", "center"), color=kw.pop("color", INK), **kw)


def axes_mm(fig, x, top, width, height):
    return fig.add_axes([x / W, 1 - (top + height) / H, width / W, height / H])


def heading(fig, letter, title, x, y):
    put(fig, x, y, letter, 8, fontweight="bold")
    put(fig, x + 5, y, title, 7, fontweight="bold")


def draw_scientific_workflow(fig, data):
    heading(fig, "a", "Dataset construction", 3, 3.8)
    layer = axes_mm(fig, 0, 0, W, H)
    layer.set(xlim=(0, W), ylim=(H, 0))
    layer.set_axis_off()
    layer.set_zorder(-1)
    centers = [18, 54, 90, 126, 162]
    titles = ["Surface selection", "Structure generation", "DFT calculations",
              "Data quality assessment", "Multistate dataset"]
    details = ["Composition + facet diversity", "8 structural states", "Geometry optimization",
               "Electronic convergence", "22,379 trajectory frames"]
    notes = ["OC20 slabs + Cu references", "Clean + adsorbed configurations",
             "Energies and atomic forces", "Energy and force checks", "19 surfaces · 152 systems"]
    for i, x in enumerate(centers):
        put(fig, x, 8.5, titles[i], 6, ha="center", fontweight="bold")
        [slab_icon, state_icon, file_icon, audit_icon, dataset_icon][i](layer, x, 15.8)
        put(fig, x, 23.5, details[i], 6, ha="center", fontweight="bold")
        put(fig, x, 27.2, notes[i], 5.4, ha="center", color=GRAY)
        if i < 4:
            arrow(layer, (x + 10.4, 15.8), (centers[i + 1] - 10.4, 15.8))
    layer.plot([3, 177], [30.9, 30.9], color="#D9E1E6", lw=0.5)
    assert len(data["rows"]) == 22379
    return {"titles": titles, "details": details, "notes": notes}


def draw_grouped_coverage(fig, data):
    groups, order = grouped_order(data)
    counts = Counter((r["surface"], r["state"]) for r in data["rows"])
    matrix = np.array([[counts[s, t] for t in STATES] for s in order])
    heading(fig, "b", "Surface–state coverage", 3, 35.1)
    put(fig, 8, 39.5, "Six-fold CV · 18 composition families · 19 surfaces", 5.4, color=GRAY)
    top, height = 49, 102
    ax = axes_mm(fig, 31, top, 60, height)
    cmap = LinearSegmentedColormap.from_list("coverage_v5", ["#F4F8FB", "#B7D0E3", "#5E96BD", "#0C3D5B"])
    norm = Normalize(0, matrix.max())
    im = ax.pcolormesh(np.arange(9), np.arange(20), matrix, cmap=cmap, norm=norm,
                      edgecolors="white", linewidth=0.35)
    ax.set_ylim(19, 0)
    ax.set_xticks(np.arange(8) + 0.5, LABELS, rotation=32, ha="right", fontsize=5.3)
    ax.set_yticks(np.arange(19) + 0.5, [name(s) for s in order], fontsize=5.5)
    ax.tick_params(which="both", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(19):
        for j in range(8):
            ax.text(j + 0.5, i + 0.5, str(matrix[i, j]), ha="center", va="center",
                    fontsize=5.5, color="white" if norm(matrix[i, j]) > 0.55 else INK)
    cb = fig.colorbar(im, cax=axes_mm(fig, 64, 43, 27, 1.3),
                      orientation="horizontal", ticks=[0, 200, 400, 600])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1, width=0.3, labelsize=5, pad=0.5)
    put(fig, 62.5, 43.6, "Frames", 5.2, ha="right")
    total = axes_mm(fig, 94, top, 13.5, height)
    totals = matrix.sum(axis=1)
    total.barh(np.arange(19) + 0.5, totals, height=0.66, color="#7D95A6")
    total.set(ylim=(19, 0), xlim=(0, 2700))
    total.set_xticks([0, 2000], ["0", "2,000"])
    total.set_yticks([])
    total.tick_params(axis="x", labelsize=5, pad=1)
    total.spines["left"].set_visible(False)
    for i, value in enumerate(totals):
        total.text(value + 45, i + 0.5, f"{value:,}", va="center", fontsize=5.1)
    put(fig, 94, 46, "Total frames", 5.2)

    brackets = axes_mm(fig, 0, 0, W, H)
    brackets.set(xlim=(0, W), ylim=(H, 0))
    brackets.set_axis_off()
    put(fig, 3.1, 44.8, "Test\nfold", 5, ha="center", linespacing=1)
    offset = 0
    for i, group in enumerate(groups):
        stop = offset + len(group)
        y1, y2 = top + height * offset / 19, top + height * stop / 19
        brackets.plot([7, 6, 6, 7], [y1 + 0.5, y1 + 0.5, y2 - 0.5, y2 - 0.5],
                      lw=0.7, color="#617C8D")
        put(fig, 3.1, (y1 + y2) / 2, str(i + 1), 6, ha="center", fontweight="bold")
        if stop < 19:
            ax.axhline(stop, color="white", lw=1.5)
        offset = stop
    return groups, order, matrix


def draw_stacked_energies(fig, data):
    names = sorted({r["surface"] for r in data["curves"] if r["complete"]})
    styles = {s: (PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    values = [v for r in data["curves"] if r["complete"] for v in r["E_ads_eV"]]
    count_points = 0
    for letter, route, header, top in [("c", "CO", 35.1, 42.5), ("d", "CHO", 82.0, 89.5)]:
        heading(fig, letter, route + r" + NH$_2$ route", 111, header)
        ax = axes_mm(fig, 122, top, 54, 27.5)
        selected = [r for r in data["curves"] if r["route"] == route and r["complete"]]
        put(fig, 176, header + 3.5, f"{len(selected)} surfaces · single-point DFT", 5.2, ha="right", color=GRAY)
        for row in selected:
            color, alt = styles[row["surface"]]
            vals = row["E_ads_eV"]
            count_points += len(vals)
            for i, value in enumerate(vals):
                ax.plot([i - 0.23, i + 0.23], [value, value], color=color,
                        lw=0.85, ls=(0, (3, 1.3)) if alt else "-", zorder=3)
                ax.plot(i, value, marker="s" if alt else "o", ms=2.1, mew=0.5,
                        mec=color, mfc="white" if alt else color, zorder=4)
                if i + 1 < len(vals):
                    ax.plot([i + 0.23, i + 0.77], [value, vals[i + 1]], lw=0.55,
                            color=color, ls=(0, (4, 2)) if alt else (0, (1.2, 2.1)), alpha=0.85)
        labels = [route + r"* + NH$_2$*" + "\nindependent",
                  "(" + route + r" + NH$_2$)*" + "\ncoadsorbed"]
        if route == "CO":
            labels.append(r"CONH$_2$*")
        labels.append(r"HCONH$_2$*")
        ax.set_xticks(range(len(labels)), labels, fontsize=5.1)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.4, len(labels) - 0.6)
        ax.set_ylim(min(values) - 0.22, max(values) + 0.23)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_ylabel("Referenced endpoint energy (eV)", fontsize=5.5, labelpad=2)
    handles = [Line2D([0], [0], color=styles[s][0], lw=0.85,
                      ls=(0, (3, 1.3)) if styles[s][1] else "-",
                      marker="s" if styles[s][1] else "o", ms=2.1,
                      mfc="white" if styles[s][1] else styles[s][0],
                      mew=0.5, label=name(s)) for s in names]
    fig.legend(handles=handles, ncol=5, frameon=False, fontsize=5.6,
               loc="upper center", bbox_to_anchor=(0.51, 1 - 161.0 / H),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.1,
               labelspacing=0.3, borderaxespad=0)
    assert count_points == 92
    return count_points


def draw_force(fig, data):
    heading(fig, "e", "Force distribution", 111, 129)
    put(fig, 176, 132.5, "All 22,379 frames", 5.2, ha="right", color=GRAY)
    ax = axes_mm(fig, 122, 136, 54, 15)
    values = np.sort(data["max_force"])
    threshold_count = int(np.count_nonzero(values <= 0.03))
    assert threshold_count == 152
    ax.plot(values, np.arange(1, len(values) + 1) / len(values) * 100,
            color="#527C97", lw=0.85)
    ax.set(xscale="log", xlim=(0.003, 600), ylim=(0, 103))
    ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Cumulative (%)", fontsize=5.5, labelpad=2)
    ax.set_xlabel(r"$F_{\max}$ (eV $\AA^{-1}$)", labelpad=1.4)
    ax.axvline(0.03, color="#7B8993", lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.text(0.98, 0.14, f"≤0.03: {threshold_count} frames ({threshold_count / len(values):.2%})",
            transform=ax.transAxes, fontsize=5.2, ha="right", color=GRAY)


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
    partitions, state_counts = cv_counts(data)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    workflow = draw_scientific_workflow(fig, data)
    groups, order, matrix = draw_grouped_coverage(fig, data)
    points = draw_stacked_energies(fig, data)
    draw_force(fig, data)
    fig.canvas.draw()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    fonts = [t.get_fontsize() for t in texts]
    assert 5 <= min(fonts) <= max(fonts) <= 8
    joined = "\n".join(t.get_text() for t in texts).lower()
    assert not any(s in joined for s in ["paused", "restart", "segments", "deduplicate", "release", "abnormal"])
    outside = []
    renderer = fig.canvas.get_renderer()
    for t in texts:
        if not t.get_clip_on():
            bb = t.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                outside.append(t.get_text())
    assert not outside, outside
    stem = args.output / "dataset_publication_overview"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=args.dpi, facecolor="white")
    plt.close(fig)
    svg = ET.parse(stem.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    old = ROOT / "results/dataset_overview_20261006/three_row_cv_v4/figure_provenance.json"
    old_data = json.loads(old.read_text(encoding="utf-8"))
    assert old_data["coverage_sum"] == int(matrix.sum()) == 22379
    assert old_data["energy_points_unchanged"] == points == 92
    old_matrix = dict(zip(old_data["ordered_surfaces"], old_data["matrix"]))
    assert all(matrix[i].tolist() == old_matrix[s] for i, s in enumerate(order))
    assert old_data["source_hashes"][str(ENERGY / "formula_pathway_values.json")] == digest(ENERGY / "formula_pathway_values.json")
    sources = [DATASET / s for s in ("summary.json", "frames.json", "splits.json", "CHECKSUMS.json",
                                    "authoritative_endpoints.json")]
    sources += [ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", COVERAGE, FOLDS,
                Path(__file__), Path(primitives.__file__),
                Path(__file__).with_name("plot_dataset_energy_overview.py"),
                Path(__file__).with_name("plot_dataset_three_rows_cv.py")]
    report = {
        "figure_size_mm": [W, H], "dpi": args.dpi, "layout_rows": 2,
        "layout": "Workflow above; grouped heatmap left and CO/CHO/force panels stacked right; shared footer legend",
        "panel_mapping": {"a": "Revised scientific workflow", "b": "Coverage with six held-out fold brackets",
                          "c": "Former f: CO endpoints", "d": "Former g: CHO endpoints", "e": "Force CDF"},
        "removed_panels": ["Former c: six-fold frame-count bars", "Former d: held-out state-count heatmap"],
        "workflow": workflow, "primary_inputs_modified": False, "previous_outputs_preserved": True,
        "source_hashes": {str(p): digest(p) for p in sources},
        "ordered_surfaces": order, "matrix": matrix.tolist(), "coverage_sum": int(matrix.sum()),
        "held_out_fold_groups": groups, "fold_frame_counts": partitions.tolist(),
        "fold_test_state_counts": state_counts.tolist(), "cv_grouping": data["folds"]["grouping"],
        "each_surface_test_memberships": 1, "cv_caveat": data["folds"]["note"],
        "energy_points_unchanged": points, "complete_route_counts": {"CO": 14, "CHO": 12},
        "fontsize_range_pt": [min(fonts), max(fonts)], "text_bounds_outside_figure": outside,
        "svg_embedded_raster_images": 0, "text_is_editable": True,
        "quality_notes": old_data["quality_notes"],
    }
    (args.output / "figure_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(stem), "layout_rows": 2, "coverage_sum": int(matrix.sum()),
                      "energy_points": points, "outside_text": outside}, indent=2))


if __name__ == "__main__":
    main()
