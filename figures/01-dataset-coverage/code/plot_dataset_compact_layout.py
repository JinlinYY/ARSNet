"""Compact, regular-weight publication overview with right-column legend."""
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

import plot_dataset_publication_layout as previous
from plot_dataset_workflow_cv_integrated import (
    ROOT, DATASET, ENERGY, COVERAGE, FOLDS, STATES, LABELS, PALETTE,
    load_data, digest, name, grouped_order,
    slab_icon, state_icon, file_icon, audit_icon, dataset_icon, arrow,
)
from plot_dataset_three_rows_cv import cv_counts

W, H = 180.0, 149.0
INK = "#172A35"
OUT = ROOT / "results/dataset_overview_20261006/compact_layout_v7"


def put(fig, x, y, text, size=7, **kw):
    return fig.text(x / W, 1 - y / H, text, fontsize=size,
                    va=kw.pop("va", "center"), color=INK, fontweight="normal", **kw)


def axes_mm(fig, x, top, width, height):
    return fig.add_axes([x / W, 1 - (top + height) / H, width / W, height / H])


def heading(fig, letter, title, x, y):
    put(fig, x, y, letter, 9.2)
    put(fig, x + 5, y, title, 8.3)


def draw_workflow(fig, data):
    heading(fig, "a", "Dataset construction", 3, 3.5)
    layer = axes_mm(fig, 0, 0, W, H)
    layer.set(xlim=(0, W), ylim=(H, 0))
    layer.set_axis_off()
    layer.set_zorder(-1)
    centers = [18, 54, 90, 126, 162]
    titles = ["Surface selection", "Structure generation", "DFT calculations",
              "Quality assessment", "Multistate dataset"]
    details = ["Composition + facet diversity", "8 structural states", "Geometry optimization",
               "Electronic convergence", "22,379 trajectory frames"]
    for i, x in enumerate(centers):
        put(fig, x, 8.9, titles[i], 7.2, ha="center")
        [slab_icon, state_icon, file_icon, audit_icon, dataset_icon][i](layer, x, 16.0)
        put(fig, x, 23.4, details[i], 6.9, ha="center")
        if i < 4:
            arrow(layer, (x + 10.4, 16), (centers[i + 1] - 10.4, 16))
    assert len(data["rows"]) == 22379
    return {"titles": titles, "details": details, "secondary_notes_removed": True}


def draw_coverage(fig, data, *, black_text=False):
    groups, order = grouped_order(data)
    counts = Counter((r["surface"], r["state"]) for r in data["rows"])
    matrix = np.array([[counts[s, t] for t in STATES] for s in order])
    heading(fig, "b", "Surface–state coverage", 3, 31.0)
    top, height = 40, 96
    ax = axes_mm(fig, 31, top, 52, height)
    colors = ["#F4F8FB", "#CADEEC", "#9ABDD5", "#759CB8"] if black_text else [
        "#F4F8FB", "#B7D0E3", "#5E96BD", "#0C3D5B"
    ]
    cmap = LinearSegmentedColormap.from_list("compact_coverage", colors)
    norm = Normalize(0, matrix.max())
    im = ax.pcolormesh(np.arange(9), np.arange(20), matrix, cmap=cmap, norm=norm,
                      edgecolors="white", linewidth=0.4)
    ax.set_ylim(19, 0)
    ax.set_xticks(np.arange(8) + 0.5, LABELS, rotation=47, ha="right", fontsize=6.5)
    ax.set_yticks([])
    ax.tick_params(which="both", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, surface in enumerate(order):
        put(fig, 24.4, top + height * (i + 0.5) / 19, name(surface), 6.6, ha="right")
        for j in range(8):
            ax.text(j + 0.5, i + 0.5, str(matrix[i, j]), ha="center", va="center",
                    fontsize=6.8, color="white" if not black_text and norm(matrix[i, j]) > 0.55 else INK,
                    fontweight="normal")
    cb = fig.colorbar(im, cax=axes_mm(fig, 58, 35, 25, 1.2),
                      orientation="horizontal", ticks=[0, 200, 400, 600])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1, width=0.3, labelsize=6.5, pad=0.5)
    put(fig, 56.5, 35.6, "Frames", 6.6, ha="right")
    total = axes_mm(fig, 86, top, 13.5, height)
    totals = matrix.sum(axis=1)
    total.barh(np.arange(19) + 0.5, totals, height=0.7, color="#7D95A6")
    total.set(ylim=(19, 0), xlim=(0, 3100))
    total.set_xticks([0, 2000], ["0", "2,000"])
    total.set_yticks([])
    total.tick_params(axis="x", labelsize=6.5, pad=1)
    total.spines["left"].set_visible(False)
    for i, value in enumerate(totals):
        total.text(value + 50, i + 0.5, f"{value:,}", va="center", fontsize=6.5, fontweight="normal")
    put(fig, 86, 35.6, "Total", 6.6)
    put(fig, 26.8, 35.5, "Test\nfold", 6.5, ha="center", linespacing=1)
    layer = axes_mm(fig, 0, 0, W, H)
    layer.set(xlim=(0, W), ylim=(H, 0))
    layer.set_axis_off()
    offset = 0
    for i, group in enumerate(groups):
        stop = offset + len(group)
        y1, y2 = top + height * offset / 19, top + height * stop / 19
        layer.plot([29.7, 29, 29, 29.7], [y1 + 0.5, y1 + 0.5, y2 - 0.5, y2 - 0.5],
                   lw=0.7, color=INK)
        put(fig, 26.7, (y1 + y2) / 2, str(i + 1), 7, ha="center")
        if stop < 19:
            ax.axhline(stop, color="white", lw=1.5)
        offset = stop
    return groups, order, matrix


def draw_force(fig, data):
    heading(fig, "c", "Force distribution", 103, 31)
    ax = axes_mm(fig, 115, 36, 62, 13)
    values = np.sort(data["max_force"])
    assert np.count_nonzero(values <= 0.03) == 152
    ax.plot(values, np.arange(1, len(values) + 1) / len(values) * 100,
            color="#527C97", lw=0.9)
    ax.set(xscale="log", xlim=(0.003, 600), ylim=(0, 103))
    ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Cumulative (%)", fontsize=6.5, labelpad=2)
    ax.set_xlabel(r"$F_{\max}$ (eV $\AA^{-1}$)", fontsize=6.8, labelpad=1)
    ax.axvline(0.03, color="#7B8993", lw=0.5, ls=(0, (3, 2)), zorder=0)


def draw_energies(fig, data):
    names = sorted({r["surface"] for r in data["curves"] if r["complete"]})
    assert len(names) == 15
    styles = {s: (PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    values = [v for r in data["curves"] if r["complete"] for v in r["E_ads_eV"]]
    count_points = 0
    for letter, route, header, top in [("d", "CO", 60, 65), ("e", "CHO", 95, 100)]:
        heading(fig, letter, route + r" + NH$_2$ route", 103, header)
        ax = axes_mm(fig, 115, top, 62, 19)
        selected = [r for r in data["curves"] if r["route"] == route and r["complete"]]
        for row in selected:
            color, alt = styles[row["surface"]]
            vals = row["E_ads_eV"]
            count_points += len(vals)
            for i, value in enumerate(vals):
                ax.plot([i - 0.23, i + 0.23], [value, value], color=color,
                        lw=0.85, ls=(0, (3, 1.3)) if alt else "-", zorder=3)
                ax.plot(i, value, marker="s" if alt else "o", ms=2.2, mew=0.55,
                        mec=color, mfc="white" if alt else color, zorder=4)
                if i + 1 < len(vals):
                    ax.plot([i + 0.23, i + 0.77], [value, vals[i + 1]], lw=0.55,
                            color=color, ls=(0, (4, 2)) if alt else (0, (1.2, 2.1)), alpha=0.85)
        labels = [route + r"* + NH$_2$*" + "\nindependent",
                  "(" + route + r" + NH$_2$)*" + "\ncoadsorbed"]
        if route == "CO":
            labels.append(r"CONH$_2$*")
        labels.append(r"HCONH$_2$*")
        ax.set_xticks(range(len(labels)), labels, fontsize=6.5)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.4, len(labels) - 0.6)
        ax.set_ylim(min(values) - 0.22, max(values) + 0.23)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.set_ylabel("Referenced energy\n(eV)", fontsize=6.5, labelpad=2, linespacing=1)
    handles = [Line2D([0], [0], color=styles[s][0], lw=0.9,
                      ls=(0, (3, 1.3)) if styles[s][1] else "-",
                      marker="s" if styles[s][1] else "o", ms=2.2,
                      mfc="white" if styles[s][1] else styles[s][0],
                      mew=0.5, label=name(s)) for s in names]
    legend = fig.legend(handles=handles, ncol=3, frameon=False, fontsize=6.8,
                        loc="upper left", bbox_to_anchor=(110 / W, 1 - 127 / H),
                        handlelength=1.1, handletextpad=0.30, columnspacing=0.60,
                        labelspacing=0.15, borderaxespad=0)
    assert count_points == 92
    return count_points, legend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.weight": "normal", "axes.labelweight": "normal", "axes.titleweight": "normal",
        "font.size": 7, "axes.labelsize": 6.8, "axes.titlesize": 8.3,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.55, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": 0.45, "ytick.major.width": 0.45,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    data = load_data()
    cv_counts(data)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    workflow = draw_workflow(fig, data)
    groups, order, matrix = draw_coverage(fig, data)
    draw_force(fig, data)
    points, legend = draw_energies(fig, data)
    for t in fig.findobj(Text):
        t.set_fontweight("normal")
        if t.get_fontsize() < 6.5:
            t.set_fontsize(6.5)
    fig.canvas.draw()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    fonts = [t.get_fontsize() for t in texts]
    assert 6.5 <= min(fonts) <= max(fonts) <= 9.2
    assert all(t.get_fontweight() == "normal" for t in texts)
    assert all(t.get_color() != "#5C6870" for t in texts)
    outside = []
    renderer = fig.canvas.get_renderer()
    for t in texts:
        if not t.get_clip_on():
            bb = t.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                outside.append(t.get_text())
    assert not outside, outside
    legend_box = legend.get_window_extent(renderer)
    assert legend_box.x0 / fig.bbox.width * W >= 103
    assert legend_box.x1 <= fig.bbox.width and legend_box.y0 >= 0, [legend_box.bounds, fig.bbox.bounds]
    stem = args.output / "dataset_compact_overview"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=args.dpi, facecolor="white")
    plt.close(fig)
    assert not ET.parse(stem.with_suffix(".svg")).findall(".//{http://www.w3.org/2000/svg}image")
    old = ROOT / "results/dataset_overview_20261006/publication_layout_v5/figure_provenance.json"
    old_data = json.loads(old.read_text(encoding="utf-8"))
    assert old_data["coverage_sum"] == int(matrix.sum()) == 22379
    assert old_data["matrix"] == matrix.tolist() and old_data["ordered_surfaces"] == order
    assert old_data["energy_points_unchanged"] == points == 92
    assert old_data["source_hashes"][str(ENERGY / "formula_pathway_values.json")] == digest(ENERGY / "formula_pathway_values.json")
    sources = [DATASET / s for s in ("summary.json", "frames.json", "splits.json", "CHECKSUMS.json",
                                    "authoritative_endpoints.json")]
    sources += [ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", COVERAGE, FOLDS,
                Path(__file__), Path(previous.primitives.__file__),
                Path(__file__).with_name("plot_dataset_energy_overview.py"),
                Path(__file__).with_name("plot_dataset_three_rows_cv.py")]
    report = {
        "figure_size_mm": [W, H], "dpi": args.dpi, "layout_rows": 2,
        "layout": "Workflow above; grouped heatmap left; force, CO, CHO and shared legend in right column",
        "panel_mapping": {"a": "Construction", "b": "Coverage and six-fold grouping",
                          "c": "Former e: force CDF", "d": "Former c: CO endpoints", "e": "Former d: CHO endpoints"},
        "workflow": workflow, "workflow_separator": False, "secondary_gray_annotations_removed": True,
        "font_weight": "normal for all text", "fontsize_range_pt": [min(fonts), max(fonts)],
        "legend_bbox_mm": [legend_box.x0 / fig.bbox.width * W, (fig.bbox.height - legend_box.y1) / fig.bbox.height * H,
                           legend_box.width / fig.bbox.width * W, legend_box.height / fig.bbox.height * H],
        "primary_inputs_modified": False, "previous_outputs_preserved": True,
        "source_hashes": {str(p): digest(p) for p in sources},
        "ordered_surfaces": order, "matrix": matrix.tolist(), "coverage_sum": int(matrix.sum()),
        "held_out_fold_groups": groups, "each_surface_test_memberships": 1,
        "cv_caveat": data["folds"]["note"], "energy_points_unchanged": points,
        "complete_route_counts": {"CO": 14, "CHO": 12}, "text_bounds_outside_figure": outside,
        "svg_embedded_raster_images": 0, "text_is_editable": True,
        "quality_notes": old_data["quality_notes"],
    }
    (args.output / "figure_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(stem), "size_mm": [W, H], "font_range_pt": [min(fonts), max(fonts)],
                      "legend_bbox_mm": report["legend_bbox_mm"], "outside_text": outside}, indent=2))


if __name__ == "__main__":
    main()
