"""Eight-panel, native-vector dataset figure at 180 x 170 mm.

The existing overview and all DFT/dataset inputs remain unchanged.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize, ListedColormap
from matplotlib.ticker import MultipleLocator, StrMethodFormatter, NullLocator

from plot_dataset_energy_overview import (
    ROOT, DATASET, ENERGY, FOLDS, COVERAGE, STATES, LABELS, PALETTE,
    load_data, name, digest, read_json,
)

W, H = 180.0, 170.0
INK = "#172A35"
GRAY = "#5C6870"
PALE = "#EEF3F6"
TRAIN, VAL, TEST = "#4477AA", "#DDAA33", "#AA3377"
COLORS = {"train": TRAIN, "val": VAL, "test": TEST}
ROLES = ["train", "val", "test"]
OUT = ROOT / "results/dataset_overview_20261006/integrated_nature_v2"


def put(fig, x, y, text, size=6, **kw):
    return fig.text(x / W, 1 - y / H, text, fontsize=size,
                    va=kw.pop("va", "center"), color=kw.pop("color", INK), **kw)


def axes_mm(fig, x, top, width, height):
    return fig.add_axes([x / W, 1 - (top + height) / H, width / W, height / H])


def heading(fig, letter, title, x, y):
    put(fig, x, y, letter, 8, fontweight="bold")
    put(fig, x + 5.0, y, title, 7, fontweight="bold")


def arrow(ax, a, b, color=INK, lw=0.65):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=5.5,
                                lw=lw, color=color, shrinkA=0, shrinkB=0))


def slab_icon(ax, cx, cy):
    # Schematic mother-slab stacks; no unverified adsorbate bonding is drawn.
    for layer, dy in enumerate([-1.9, 0, 1.9]):
        for j in range(5):
            ax.add_patch(Circle((cx - 4.5 + j * 2.15 + (layer % 2) * 0.65, cy + dy),
                                1.00, facecolor=["#CCD9E2", "#A8BECD", "#E2EAF0"][layer],
                                edgecolor="#536C7D", lw=0.35))


def state_icon(ax, cx, cy):
    for r in range(2):
        for c in range(4):
            x, y = cx - 6.5 + c * 4.35, cy - 3.5 + r * 4.05
            ax.add_patch(Rectangle((x - 1.8, y + 1.4), 3.6, 0.8,
                                   facecolor="#B6C7D2", edgecolor="none"))
            if r != 0 or c != 0:
                ax.add_patch(Circle((x - 0.5, y + 0.5), 0.53, fc="#5D7890", ec="none"))
                if c > 1 or r > 0:
                    ax.add_patch(Circle((x + 0.65, y + 0.35), 0.53, fc="#76B3BA", ec="none"))


def file_icon(ax, cx, cy):
    for shift, color in [(-2.1, "#E3EBF1"), (-1.05, "#D6E3EC"), (0, "white")]:
        ax.add_patch(Rectangle((cx - 4.3 + shift, cy - 3.5 + shift * 0.5),
                               8.6, 7.0, facecolor=color, edgecolor="#597183", lw=0.45))
    ax.text(cx, cy - 1.5, "VASP", fontsize=5.5, ha="center", va="center", color=INK)
    for dy, length in [(0.3, 5.8), (1.5, 4.2), (2.7, 5.2)]:
        ax.plot([cx - 2.8, cx - 2.8 + length], [cy + dy, cy + dy], lw=0.45, color="#7B94A5")


def audit_icon(ax, cx, cy):
    for j in range(7):
        ax.add_patch(Circle((cx - 6 + j * 2, cy - 4.0), 0.52, fc="#7598AD", ec="none"))
    ax.add_patch(Polygon([(cx - 6.5, cy - 2.5), (cx + 6.5, cy - 2.5),
                          (cx + 1.5, cy + 1.0), (cx + 1.5, cy + 3.3),
                          (cx - 1.5, cy + 3.3), (cx - 1.5, cy + 1.0)],
                         closed=True, fc="#EDF3F6", ec="#597183", lw=0.6))
    ax.plot([cx - 1.8, cx - 0.45, cx + 2.2], [cy - 0.7, cy + 0.4, cy - 1.5],
            color="#47798E", lw=0.9, solid_capstyle="round")


def dataset_icon(ax, cx, cy):
    for j in range(3):
        ax.add_patch(Rectangle((cx - 6 + j * 1.1, cy - 3.8 - j * 0.6),
                               11.0, 7.2, fc="#F4F7F9", ec="#698496", lw=0.45))
    for r in range(3):
        for c in range(4):
            ax.add_patch(Rectangle((cx - 3.8 + c * 2.2, cy - 3.2 + r * 1.8), 1.7, 1.2,
                                   fc=["#A7C2D5", "#6D9EBE", "#D8E5ED"][(r + c) % 3], ec="none"))


def draw_workflow(fig, data):
    heading(fig, "a", "Dataset construction", 3, 3.8)
    layer = axes_mm(fig, 0, 0, W, H)
    layer.set(xlim=(0, W), ylim=(H, 0))
    layer.set_axis_off()
    layer.set_zorder(-1)
    centers = [18, 54, 90, 126, 162]
    titles = ["Diversity seed panel", "Matched states", "Local VASP OPT",
              "Segment + SCF audit", "Deduplicate + release"]
    counts = ["20 surfaces", "8 states / surface", "152 retained systems",
              "248 → 224 segments", "22,447 → 22,379 frames"]
    notes = ["18 OC20 + 2 fcc Cu", "160 initial systems", r"FePd$_3$ user-paused → 19 surfaces",
             "24 abnormal / stopped", "68 restart duplicates"]
    for i, x in enumerate(centers):
        put(fig, x, 8.5, titles[i], 6, ha="center", fontweight="bold")
        [slab_icon, state_icon, file_icon, audit_icon, dataset_icon][i](layer, x, 15.8)
        put(fig, x, 23.7, counts[i], 6.4, ha="center", fontweight="bold")
        put(fig, x, 27.2, notes[i], 5.5, ha="center", color=GRAY)
        if i < 4:
            arrow(layer, (x + 10.4, 15.8), (centers[i + 1] - 10.4, 15.8))
    # The layer is conceptual only; all quantitative labels are validated below.
    layer.plot([3, 177], [30.9, 30.9], color="#D9E1E6", lw=0.5)
    assert data["summary"]["frames"] == 22379
    assert data["summary"]["calculations"] == 224
    assert data["summary"]["excluded_segment_count"] == 24


def draw_statistics(fig, data):
    rows = data["rows"]
    heading(fig, "b", "Original fixed split", 3, 35.1)
    a = axes_mm(fig, 14, 40, 34, 21)
    counts = [sum(r["split"] == s for r in rows) for s in ROLES]
    a.bar(range(3), counts, color=[COLORS[s] for s in ROLES], width=0.62)
    a.set_ylim(0, 23500)
    a.set_xlim(-0.70, 2.70)
    a.set_yticks([0, 10000, 20000], ["0", "10,000", "20,000"])
    a.set_xticks(range(3), ["Train\n13 surfaces", "Val.\n3 surfaces", "Test\n3 surfaces"])
    a.tick_params(axis="x", length=0, labelsize=5.2, pad=2)
    a.set_ylabel("OPT frames", labelpad=2)
    for i, count in enumerate(counts):
        a.text(i, count + 750, f"{count:,}\n({count / len(rows):.1%})",
               fontsize=5.4, ha="center", va="bottom", linespacing=1.0)

    heading(fig, "c", "State coverage", 56, 35.1)
    b = axes_mm(fig, 66, 40, 61, 21)
    bottom = np.zeros(8)
    for split, label in zip(ROLES, ["Train", "Val.", "Test"]):
        vals = np.array([sum(r["state"] == t and r["split"] == split for r in rows) for t in STATES])
        b.bar(range(8), vals, bottom=bottom, color=COLORS[split], width=0.72, label=label)
        bottom += vals
    b.set_ylim(0, 6500)
    b.set_yticks([0, 3000, 6000], ["0", "3,000", "6,000"])
    b.set_xticks(range(8), LABELS, rotation=34, ha="right", fontsize=5.2)
    b.tick_params(axis="x", length=0, pad=2)
    b.set_ylabel("OPT frames", labelpad=2)
    for i, count in enumerate(bottom):
        b.text(i, count + 130, f"{int(count):,}", fontsize=5.2, ha="center")
    b.legend(frameon=False, ncol=3, fontsize=5, handlelength=0.9,
             columnspacing=0.8, handletextpad=0.35, loc="upper left", borderaxespad=0)
    put(fig, 126, 35.1, "Original split", 5.2, ha="right", color=GRAY)

    heading(fig, "d", "Force coverage", 135, 35.1)
    c = axes_mm(fig, 144, 40, 31, 21)
    split_array = np.array([r["split"] for r in rows])
    for split, ls in zip(ROLES, ["-", (0, (3, 1.5)), (0, (1, 1.2))]):
        x = np.sort(data["max_force"][split_array == split])
        c.plot(x, np.arange(1, len(x) + 1) / len(x) * 100,
               color=COLORS[split], lw=0.7, ls=ls)
    c.set(xscale="log", xlim=(0.003, 600), ylim=(0, 103))
    c.set_xticks([0.01, 1, 100], ["0.01", "1", "100"])
    c.xaxis.set_minor_locator(NullLocator())
    c.set_yticks([0, 50, 100])
    c.set_ylabel("Cumulative (%)", labelpad=2)
    c.set_xlabel(r"$F_{\max}$ (eV $\AA^{-1}$)", labelpad=1.4)
    c.axvline(0.03, color="#7B8993", lw=0.45, ls=(0, (3, 2)), zorder=0)
    c.text(0.98, 0.13, "≤0.03: 152 frames\n(0.68%)", transform=c.transAxes,
           fontsize=5.1, ha="right", color=GRAY, linespacing=1.0)


def grouped_order(data):
    plan = data["folds"]
    groups = [[s for family in block for s in plan["families"][family]]
              for block in plan["fold_groups"]]
    assert [len(group) for group in groups] == [4, 3, 3, 3, 3, 3]
    assert all(len(block) == 3 for block in plan["fold_groups"])
    order = [s for group in groups for s in group]
    assert len(order) == len(set(order)) == 19
    for i, group in enumerate(groups):
        for surface in group:
            roles = [f["assignments"][surface] for f in plan["folds"]]
            assert roles[i] == "test"
            assert roles[(i - 1) % 6] == "val"
            assert Counter(roles) == Counter(train=4, val=1, test=1)
    for fold in plan["folds"]:
        assert fold["assignments"]["Cu_fcc_100"] == fold["assignments"]["Cu_fcc_111"]
    return groups, order


def draw_coverage_and_cv(fig, data):
    groups, order = grouped_order(data)
    counts = Counter((r["surface"], r["state"]) for r in data["rows"])
    matrix = np.array([[counts[s, t] for t in STATES] for s in order])
    heading(fig, "e", "Surface–state coverage", 3, 70.0)
    heading(fig, "f", "Six-fold cross-validation", 132, 70.0)
    put(fig, 137, 73.0, "19 surfaces · 18 composition families", 5.1)
    put(fig, 137, 75.4, "6 groups · 3 families per group", 5.1)

    top, height = 77.2, 36.9
    heat = axes_mm(fig, 29.5, top, 79.4, height)
    cmap = LinearSegmentedColormap.from_list("coverage", ["#F4F8FB", "#B7D0E3", "#5E96BD", "#0C3D5B"])
    norm = Normalize(0, int(matrix.max()))
    im = heat.pcolormesh(np.arange(9), np.arange(20), matrix,
                         cmap=cmap, norm=norm, edgecolors="white", linewidth=0.3)
    heat.set_ylim(19, 0)
    heat.set_xticks(np.arange(8) + 0.5, LABELS, rotation=30, ha="right", fontsize=5.2)
    heat.set_yticks(np.arange(19) + 0.5, [name(s) for s in order], fontsize=5.2)
    heat.tick_params(which="both", length=0, pad=2)
    for spine in heat.spines.values():
        spine.set_visible(False)
    for i in range(19):
        for j in range(8):
            heat.text(j + 0.5, i + 0.5, str(matrix[i, j]), fontsize=5.1,
                      ha="center", va="center", color="white" if norm(matrix[i, j]) > 0.55 else INK)
    cbax = axes_mm(fig, 83.0, 72.5, 25.6, 1.1)
    cb = fig.colorbar(im, cax=cbax, orientation="horizontal", ticks=[0, 200, 400, 600])
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1, width=0.3, labelsize=5, pad=0.5)
    put(fig, 82, 73.0, "Frames", 5.1, ha="right")

    total = axes_mm(fig, 112.0, top, 15.7, height)
    total.barh(np.arange(19) + 0.5, matrix.sum(axis=1), height=0.7, color="#7D95A6")
    total.set(ylim=(19, 0), xlim=(0, 2400))
    total.set_xticks([0, 2000], ["0", "2,000"])
    total.set_yticks([])
    total.tick_params(axis="x", labelsize=5.1, pad=1)
    total.spines["left"].set_visible(False)
    for i, value in enumerate(matrix.sum(axis=1)):
        total.text(value + 35, i + 0.5, f"{value:,}", fontsize=5.0, va="center")
    put(fig, 112, 74.0, "Total frames", 5.2)

    roles = np.array([[ROLES.index(f["assignments"][s]) for f in data["folds"]["folds"]]
                      for s in order])
    cv = axes_mm(fig, 140, top, 35.0, height)
    cv.pcolormesh(np.arange(7), np.arange(20), roles, cmap=ListedColormap([TRAIN, VAL, TEST]),
                  vmin=-0.5, vmax=2.5, edgecolors="white", linewidth=0.35)
    cv.set(ylim=(19, 0), xlim=(0, 6))
    cv.set_xticks(np.arange(6) + 0.5, ["1", "2", "3", "4", "5", "6"])
    cv.set_yticks([])
    cv.tick_params(length=0, pad=2, labelsize=5.4)
    for spine in cv.spines.values():
        spine.set_visible(False)
    for i in range(19):
        for j in range(6):
            # A small filled point marks held-out test membership redundantly.
            if roles[i, j] == 2:
                cv.plot(j + 0.5, i + 0.5, "o", ms=1.6, mfc="white", mec="white", mew=0)
    fig.legend(handles=[Patch(fc=COLORS[s], label=l) for s, l in zip(ROLES, ["Train", "Val.", "Test"])],
               loc="upper left", bbox_to_anchor=(138.5 / W, 1 - 118.0 / H),
               frameon=False, ncol=3, fontsize=5.2, handlelength=0.9,
               handletextpad=0.4, columnspacing=0.6, borderaxespad=0)
    put(fig, 136, 115.8, "Fold", 5.1, ha="right")

    line_layer = axes_mm(fig, 0, 0, W, H)
    line_layer.set(xlim=(0, W), ylim=(H, 0))
    line_layer.set_axis_off()
    offset = 0
    for k, group in enumerate(groups):
        start, end = offset, offset + len(group)
        y1, y2 = top + height * start / 19, top + height * end / 19
        line_layer.plot([5.8, 5.0, 5.0, 5.8], [y1 + 0.3, y1 + 0.3, y2 - 0.3, y2 - 0.3],
                        color="#657D8B", lw=0.45)
        put(fig, 2.9, (y1 + y2) / 2, f"G{k + 1}", 5.2, ha="center")
        if end < 19:
            heat.axhline(end, color="white", lw=1.15)
            cv.axhline(end, color="white", lw=1.15)
        offset = end
    # Linking just the two Cu rows clarifies the one-family/two-facet exception.
    y1 = top + 0.18 * height / 19
    y2 = top + 1.82 * height / 19
    line_layer.plot([19.7, 19.0, 19.0, 19.7], [y1, y1, y2, y2], lw=0.45, color=INK)
    return groups, order, matrix, roles


def draw_energies(fig, data):
    names = sorted({r["surface"] for r in data["curves"] if r["complete"]})
    styles = {s: (PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    values = [v for r in data["curves"] if r["complete"] for v in r["E_ads_eV"]]
    count_points = 0
    for x, letter, route in [(14, "g", "CO"), (102, "h", "CHO")]:
        heading(fig, letter, route + r" + NH$_2$ route", x - 11, 124.2)
        ax = axes_mm(fig, x, 129.0, 72.5, 23.7)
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
                            color=color, ls=(0, (4, 2)) if alt else (0, (1.2, 2.1)),
                            alpha=0.85, zorder=2)
        labels = [route + r"* + NH$_2$*" + "\nindependent",
                  "(" + route + r" + NH$_2$)*" + "\ncoadsorbed"]
        if route == "CO":
            labels.append(r"CONH$_2$*")
        labels.append(r"HCONH$_2$*")
        ax.set_xticks(range(len(labels)), labels, fontsize=5.4)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(-0.40, len(labels) - 0.60)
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
               labelspacing=0.30, borderaxespad=0)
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
    draw_statistics(fig, data)
    groups, order, matrix, roles = draw_coverage_and_cv(fig, data)
    npoints = draw_energies(fig, data)
    fig.canvas.draw()
    from matplotlib.text import Text
    fonts = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text()]
    assert min(fonts) >= 5, min(fonts)
    assert max(fonts) <= 8, max(fonts)
    # Inspect text bounds; user-facing results require a separate visual review.
    renderer = fig.canvas.get_renderer()
    outside = []
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text() and text.get_clip_on() is False:
            bb = text.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                outside.append(text.get_text())
    for ext in ("png", "pdf", "svg"):
        fig.savefig(args.output / f"dataset_workflow_cv_integrated.{ext}",
                    dpi=args.dpi, facecolor="white")
    plt.close(fig)
    source_paths = [DATASET / s for s in ("summary.json", "frames.json", "splits.json", "CHECKSUMS.json",
                                         "authoritative_endpoints.json")]
    source_paths += [ENERGY / "formula_pathway_values.json", ENERGY / "summary.json", FOLDS, COVERAGE,
                     ROOT / "results/oc20_screening/initial20_candidates_v1/audit.json",
                     Path(__file__), Path(__file__).with_name("plot_dataset_energy_overview.py")]
    provenance = dict(
        figure_size_mm=[W, H], dpi=args.dpi, fontsize_range_pt=[min(fonts), max(fonts)],
        native_vector_schematic_and_heatmap=True, text_is_editable=True,
        primary_inputs_modified=False, source_hashes={str(p): digest(p) for p in source_paths},
        panels={"a": "Construction workflow", "b": "Original fixed split",
                "c": "State coverage, original split", "d": "Force distribution, original split",
                "e": "State coverage reordered by held-out family group",
                "f": "Actual six-fold assignments aligned to e",
                "g": "CO STATIC endpoint route", "h": "CHO STATIC endpoint route"},
        groups=groups, ordered_surfaces=order, matrix=matrix.tolist(), cv_roles=roles.tolist(),
        cv_role_codes=dict(enumerate(ROLES)), split_colors=COLORS,
        original_partition_counts=Counter(r["split"] for r in data["rows"]),
        coverage_sum=int(matrix.sum()), retained_opt_segments=224, excluded_opt_segments=24,
        candidate_frames=22447, duplicate_frames=68, energy_points_unchanged=npoints,
        complete_route_counts={"CO": 14, "CHO": 12},
        quality_notes=["SCF converged does not mean each frame is geometry converged.",
                       "FePd3 was user-paused; candidates were not activity Top-20.",
                       "STATIC endpoints use sigma->0 energies and a CHON reference, not OPT TOTEN.",
                       "CO final H addition uses mu_H; connectors are not barriers.",
                       "Cu(100) and Cu(111) share a composition family.",
                       "All 6 groups contain 3 families; group 1 has 4 surfaces."],
        nature_guidance=[
            "https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/",
            "https://www.nature.com/nature/for-authors/initial-submission",
        ],
        text_bounds_outside_figure=outside,
    )
    (args.output / "figure_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "size_mm": [W, H],
                      "font_range_pt": [min(fonts), max(fonts)], "outside_text": outside,
                      "coverage_sum": int(matrix.sum()), "unchanged_energy_points": npoints}, indent=2))


if __name__ == "__main__":
    main()
