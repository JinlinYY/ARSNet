"""Three-row dataset figure; removes the previous six-fold CV panel only."""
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
from matplotlib.ticker import MultipleLocator, NullLocator
from matplotlib.text import Text

import plot_dataset_workflow_cv_integrated as previous
from plot_dataset_workflow_cv_integrated import (
    ROOT, DATASET, ENERGY, COVERAGE, STATES, LABELS, PALETTE,
    load_data, name, digest, W, H, INK, GRAY, COLORS, ROLES,
    axes_mm, put, heading, draw_workflow,
)

OUT = ROOT / "results/dataset_overview_20261006/three_row_v3"


def draw_coverage(fig, data, *, neutral_totals=False):
    heading(fig, "b", "Surface–state coverage", 3, 35.1)
    order = data["order"]
    counts = Counter((r["surface"], r["state"]) for r in data["rows"])
    matrix = np.array([[counts[s, t] for t in STATES] for s in order])
    top, height = 43, 70
    ax = axes_mm(fig, 27, top, 74, height)
    cmap = LinearSegmentedColormap.from_list("coverage_v3", ["#F4F8FB", "#B7D0E3", "#5E96BD", "#0C3D5B"])
    norm = Normalize(0, matrix.max())
    im = ax.pcolormesh(np.arange(9), np.arange(20), matrix, cmap=cmap,
                      norm=norm, edgecolors="white", linewidth=0.35)
    ax.set_ylim(19, 0)
    ax.set_xticks(np.arange(8) + 0.5, LABELS, rotation=30, ha="right", fontsize=5.5)
    ax.set_yticks(np.arange(19) + 0.5, [name(s) for s in order], fontsize=5.5)
    ax.tick_params(which="both", length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(19):
        for j in range(8):
            ax.text(j + 0.5, i + 0.5, str(matrix[i, j]), ha="center", va="center",
                    fontsize=5.5, color="white" if norm(matrix[i, j]) > 0.55 else INK)
    cb = fig.colorbar(im, cax=axes_mm(fig, 75, 36.1, 26, 1.3),
                      orientation="horizontal", ticks=[0, 200, 400, 600])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1, width=0.3, labelsize=5, pad=0.5)
    put(fig, 73.5, 36.7, "Frames", 5.2, ha="right")

    total = axes_mm(fig, 104, top, 17.3, height)
    totals = matrix.sum(axis=1)
    total.barh(np.arange(19) + 0.5, totals, height=0.68,
               color="#7D95A6" if neutral_totals else [COLORS[data["assignments"][s]] for s in order])
    total.set(ylim=(19, 0), xlim=(0, 2550))
    total.set_xticks([0, 2000], ["0", "2,000"])
    total.set_yticks([])
    total.tick_params(axis="x", labelsize=5, pad=1)
    total.spines["left"].set_visible(False)
    for i, value in enumerate(totals):
        total.text(value + 45, i + 0.5, f"{value:,}", va="center", fontsize=5.1)
    put(fig, 104, 39.6, "Total frames", 5.2)
    return order, matrix


def draw_statistics(fig, data):
    rows = data["rows"]
    heading(fig, "c", "Original fixed split", 125, 35.1)
    ax = axes_mm(fig, 138, 40.5, 37, 13.5)
    counts = [sum(r["split"] == s for r in rows) for s in ROLES]
    ax.bar(range(3), counts, color=[COLORS[s] for s in ROLES], width=0.60)
    ax.set(ylim=(0, 23500), xlim=(-0.7, 2.7))
    ax.set_yticks([0, 10000, 20000], ["0", "10k", "20k"])
    ax.set_xticks(range(3), ["Train\n13 surfaces", "Val.\n3 surfaces", "Test\n3 surfaces"])
    ax.tick_params(axis="x", length=0, labelsize=5, pad=2)
    ax.set_ylabel("Frames", labelpad=2)
    for i, count in enumerate(counts):
        ax.text(i, count + 650, f"{count:,}\n({count / len(rows):.1%})",
                fontsize=5, ha="center", va="bottom", linespacing=1.0)

    heading(fig, "d", "State coverage", 125, 64.0)
    ax = axes_mm(fig, 138, 70.0, 37, 13.8)
    bottom = np.zeros(8)
    for split, label in zip(ROLES, ["Train", "Val.", "Test"]):
        values = np.array([sum(r["state"] == s and r["split"] == split for r in rows) for s in STATES])
        ax.bar(range(8), values, bottom=bottom, color=COLORS[split], width=0.75, label=label)
        bottom += values
    ax.set_ylim(0, 6300)
    ax.set_yticks([0, 3000, 6000], ["0", "3k", "6k"])
    ax.set_xticks(range(8), LABELS, rotation=47, ha="right", fontsize=5)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Frames", labelpad=2)
    for i, value in enumerate(bottom):
        ax.text(i, value + 130, f"{int(value):,}", fontsize=5, ha="center")
    ax.legend(frameon=False, ncol=3, fontsize=5, handlelength=0.9,
              columnspacing=0.8, handletextpad=0.35, loc="lower left",
              bbox_to_anchor=(0, 1.0), borderaxespad=0)

    heading(fig, "e", "Force coverage", 125, 95.0)
    ax = axes_mm(fig, 138, 100.0, 37, 13.0)
    splits = np.array([r["split"] for r in rows])
    for split, ls in zip(ROLES, ["-", (0, (3, 1.5)), (0, (1, 1.2))]):
        values = np.sort(data["max_force"][splits == split])
        ax.plot(values, np.arange(1, len(values) + 1) / len(values) * 100,
                color=COLORS[split], lw=0.7, ls=ls)
    ax.set(xscale="log", xlim=(0.003, 600), ylim=(0, 103))
    ax.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("Cumulative (%)", labelpad=2)
    ax.set_xlabel(r"$F_{\max}$ (eV $\AA^{-1}$)", labelpad=1.4)
    ax.axvline(0.03, color="#7B8993", lw=0.45, ls=(0, (3, 2)), zorder=0)
    ax.text(0.98, 0.13, "≤0.03: 152 frames (0.68%)", transform=ax.transAxes,
            fontsize=5, ha="right", color=GRAY)


def draw_energies(fig, data):
    names = sorted({r["surface"] for r in data["curves"] if r["complete"]})
    styles = {s: (PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    values = [v for r in data["curves"] if r["complete"] for v in r["E_ads_eV"]]
    count_points = 0
    for x, letter, route in [(14, "f", "CO"), (102, "g", "CHO")]:
        heading(fig, letter, route + r" + NH$_2$ route", x - 11, 124.2)
        ax = axes_mm(fig, x, 129, 72.5, 23.7)
        selected = [r for r in data["curves"] if r["route"] == route and r["complete"]]
        put(fig, x + 72.5, 124.2, f"{len(selected)} surfaces · STATIC", 5.4, ha="right", color=GRAY)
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
        ax.set_xticks(range(len(labels)), labels, fontsize=5.4)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.4, len(labels) - 0.6)
        ax.set_ylim(min(values) - 0.22, max(values) + 0.23)
        ax.yaxis.set_major_locator(MultipleLocator(1))
        if route == "CO":
            ax.set_ylabel("Referenced energy (eV)", labelpad=2)
        else:
            ax.tick_params(axis="y", labelleft=False)
    handles = [Line2D([0], [0], color=styles[s][0], lw=0.85,
                      ls=(0, (3, 1.3)) if styles[s][1] else "-",
                      marker="s" if styles[s][1] else "o", ms=2.1,
                      mfc="white" if styles[s][1] else styles[s][0],
                      mew=0.5, label=name(s)) for s in names]
    fig.legend(handles=handles, ncol=5, frameon=False, fontsize=5.6,
               loc="upper center", bbox_to_anchor=(0.53, 1 - 160.8 / H),
               handlelength=1.6, handletextpad=0.5, columnspacing=1.1,
               labelspacing=0.3, borderaxespad=0)
    assert count_points == 92
    return count_points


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
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    draw_workflow(fig, data)
    order, matrix = draw_coverage(fig, data)
    draw_statistics(fig, data)
    points = draw_energies(fig, data)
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
    stem = args.output / "dataset_three_rows"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=args.dpi, facecolor="white")
    plt.close(fig)
    svg = ET.parse(stem.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    old = ROOT / "results/dataset_overview_20261006/integrated_nature_v2/figure_provenance.json"
    old_data = json.loads(old.read_text(encoding="utf-8"))
    assert old_data["coverage_sum"] == int(matrix.sum()) == 22379
    assert old_data["energy_points_unchanged"] == points
    previous_matrix = dict(zip(old_data["ordered_surfaces"], old_data["matrix"]))
    assert all(previous_matrix[s] == matrix[i].tolist() for i, s in enumerate(order))
    energy_input = ENERGY / "formula_pathway_values.json"
    assert old_data["source_hashes"][str(energy_input)] == digest(energy_input)
    source_paths = [DATASET / s for s in ("summary.json", "frames.json", "splits.json", "CHECKSUMS.json",
                                         "authoritative_endpoints.json")]
    source_paths += [ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", COVERAGE,
                     Path(__file__), Path(previous.__file__),
                     Path(__file__).with_name("plot_dataset_energy_overview.py")]
    report = {
        "figure_size_mm": [W, H], "dpi": args.dpi, "layout_rows": 3,
        "row_layout": ["a: construction", "b: coverage; c/d/e: statistical sidebar", "f/g: endpoint routes"],
        "removed": "Previous panel f: six-fold cross-validation",
        "panels": {"a": "Dataset construction", "b": "Surface-state coverage",
                   "c": "Original fixed split", "d": "State coverage", "e": "Force coverage",
                   "f": "CO STATIC endpoint route", "g": "CHO STATIC endpoint route"},
        "primary_inputs_modified": False, "previous_outputs_preserved": True,
        "source_hashes": {str(p): digest(p) for p in source_paths},
        "ordered_surfaces": order, "matrix": matrix.tolist(), "coverage_sum": int(matrix.sum()),
        "original_partition_counts": Counter(r["split"] for r in data["rows"]),
        "energy_points_unchanged": points, "complete_route_counts": {"CO": 14, "CHO": 12},
        "split_colors": COLORS, "fontsize_range_pt": [min(fonts), max(fonts)],
        "text_bounds_outside_figure": outside, "svg_embedded_raster_images": 0,
        "text_is_editable": True, "quality_notes": old_data["quality_notes"][:4],
    }
    (args.output / "figure_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(stem), "coverage_sum": int(matrix.sum()),
                      "energy_points": points, "outside_text": outside, "layout_rows": 3}, indent=2))


if __name__ == "__main__":
    main()
