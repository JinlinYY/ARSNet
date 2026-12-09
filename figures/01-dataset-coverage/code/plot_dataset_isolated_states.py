"""Verified single-adsorbate and combined endpoints, without independent sums."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator

import plot_dataset_compact_layout as base
from plot_dataset_energy_overview import read_json

RESULTS = base.ROOT / "results"
BASELINE = Path(__file__).resolve().parent.parent / "plot-data/layout-reference.json"
OUT = Path(__file__).resolve().parent.parent / "rendered"
FONT_SCALE = 1.14


def load_isolated(data):
    csv_path = base.ENERGY / "formula_adsorption_energies.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    endpoint_rows = read_json(base.ENERGY / "audited_endpoints.json")
    table = {(r["surface"], r["state"]): r for r in csv_rows}
    endpoints = {(r["surface"], r["state"]): r for r in endpoint_rows}
    assert len(table) == len(csv_rows) and len(endpoints) == len(endpoint_rows)
    ref = read_json(base.ENERGY / "formula_verification.json")["reference_values"]
    isolated, displayed = {}, []
    for route in data["curves"]:
        if not route["complete"]:
            continue
        surface, carbon = route["surface"], route["route"]
        clean = endpoints[(surface, "clean")]
        assert clean["valid"] is True
        values = []
        for state in (carbon, "NH2"):
            key = (surface, state)
            row, endpoint = table[key], endpoints[key]
            assert row["valid"].lower() == "true" and json.loads(row["reasons"]) == []
            assert endpoint["valid"] is True
            assert not any(endpoint[k] for k in ("calculation_reasons", "geometry_reasons", "pair_reasons"))
            value = float(row["E_ads_eV"])
            reservoir = sum(ref[z] * n for z, n in endpoint["adsorbate_composition"].items())
            recomputed = endpoint["static_energy_eV"] - clean["static_energy_eV"] - reservoir
            assert np.isfinite(value)
            assert abs(value - endpoint["eads_OC20_reference_eV"]) < 1e-10
            assert abs(value - recomputed) < 1e-10
            assert abs(float(row["E_slab_adsorbate_eV"]) - endpoint["static_energy_eV"]) < 1e-10
            assert abs(float(row["E_slab_eV"]) - clean["static_energy_eV"]) < 1e-10
            assert abs(float(row["E_adsorbate_reference_eV"]) - reservoir) < 1e-10
            isolated[key] = value
            values.append(value)
            displayed.append({"route": carbon, "surface": surface, "state": state,
                              "referenced_energy_eV": value, "valid": True})
        assert abs(sum(values) - route["E_ads_eV"][0]) < 1e-10
    assert len(displayed) == 52 and len(isolated) == 41
    return isolated, displayed


def draw_endpoint(ax, x, value, color, alt, half_width=0.22):
    ax.plot([x - half_width, x + half_width], [value, value], color=color,
            lw=0.85, ls=(0, (3, 1.3)) if alt else "-", zorder=3)
    ax.plot(x, value, marker="s" if alt else "o", ms=2.2, mew=0.55,
            mec=color, mfc="white" if alt else color, zorder=4)


def draw_energies(fig, data, isolated):
    names = sorted({r["surface"] for r in data["curves"] if r["complete"]})
    assert len(names) == 15
    styles = {s: (base.PALETTE[i % 8], i >= 8) for i, s in enumerate(names)}
    old_values = [v for r in data["curves"] if r["complete"] for v in r["E_ads_eV"][1:]]
    all_values = old_values + list(isolated.values())
    limits = (min(all_values) - 0.22, max(all_values) + 0.30)
    old_points, new_points = 0, 0
    for letter, route, header, top in [("d", "CO", 60, 65), ("e", "CHO", 95, 100)]:
        base.heading(fig, letter, route + r" + NH$_2$ route", 103, header)
        single = base.axes_mm(fig, 115, top, 14.5, 19)
        combined = base.axes_mm(fig, 133, top, 44, 19)
        selected = [r for r in data["curves"] if r["route"] == route and r["complete"]]
        for row in selected:
            surface = row["surface"]
            color, alt = styles[surface]
            # Single adsorption levels remain disconnected. The independently
            # summed energy is verified upstream but is intentionally not drawn.
            for x, state in enumerate((route, "NH2")):
                draw_endpoint(single, x, isolated[(surface, state)], color, alt)
                new_points += 1
            values = row["E_ads_eV"][1:]
            old_points += len(values)
            for x, value in enumerate(values):
                draw_endpoint(combined, x, value, color, alt)
                if x + 1 < len(values):
                    combined.plot([x + 0.22, x + 0.78], [value, values[x + 1]], lw=0.55,
                                  color=color, ls=(0, (4, 2)) if alt else (0, (1.2, 2.1)), alpha=0.85)
        single.set_xlim(-0.4, 1.4)
        single.set_xticks([0, 1], [route + "*", r"NH$_2$*"], fontsize=6.5)
        coads_label = route + r"+NH$_2$"
        labels = [coads_label + "\ncoads."]
        if route == "CO":
            labels.append(r"CONH$_2$*")
        labels.append(r"HCONH$_2$*")
        combined.set_xlim(-0.5, len(labels) - 0.5)
        combined.set_xticks(range(len(labels)), labels, fontsize=6.5)
        for ax in (single, combined):
            ax.set_ylim(*limits)
            ax.yaxis.set_major_locator(MultipleLocator(1))
            ax.tick_params(axis="x", length=0, pad=2)
        single.set_ylabel("Referenced energy\n(eV)", fontsize=6.5, labelpad=2, linespacing=1)
        combined.spines["left"].set_visible(False)
        combined.tick_params(axis="y", left=False, labelleft=False)
        single.set_title("Single", fontsize=6.5, pad=1, fontweight="normal")
        combined.set_title("Combined", fontsize=6.5, pad=1, fontweight="normal")
    handles = [Line2D([0], [0], color=styles[s][0], lw=0.9,
                      ls=(0, (3, 1.3)) if styles[s][1] else "-",
                      marker="s" if styles[s][1] else "o", ms=2.2,
                      mfc="white" if styles[s][1] else styles[s][0],
                      mew=0.5, label=base.name(s)) for s in names]
    legend = fig.legend(handles=handles, ncol=3, frameon=False, fontsize=6.8,
                        loc="upper left", bbox_to_anchor=(106 / base.W, 1 - 127 / base.H),
                        handlelength=1.1, handletextpad=0.30, columnspacing=0.60,
                        labelspacing=0.15, borderaxespad=0)
    assert old_points == 66 and new_points == 52
    return old_points, new_points, legend, limits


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
        "axes.edgecolor": base.INK, "axes.labelcolor": base.INK, "text.color": base.INK,
        "xtick.color": base.INK, "ytick.color": base.INK,
        "axes.linewidth": 0.55, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "xtick.major.width": 0.45, "ytick.major.width": 0.45,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    folds_path = RESULTS / "cross_validation/FOLD_PLAN.json"
    data = base.load_data(folds_path=folds_path)
    base.cv_counts(data)
    isolated, isolated_rows = load_isolated(data)
    fig = plt.figure(figsize=(base.W / 25.4, base.H / 25.4), facecolor="white")
    workflow = base.draw_workflow(fig, data)
    groups, order, matrix = base.draw_coverage(fig, data, black_text=True)
    base.draw_force(fig, data)
    old_points, new_points, legend, limits = draw_energies(fig, data, isolated)
    for text in fig.findobj(Text):
        text.set_fontweight("normal")
        text.set_color("black")
        text.set_fontsize(max(6.5, text.get_fontsize()) * FONT_SCALE)
    fig.canvas.draw()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    fonts = [t.get_fontsize() for t in texts]
    assert 6.5 * FONT_SCALE <= min(fonts) <= max(fonts) <= 9.2 * FONT_SCALE
    assert all(t.get_fontweight() == "normal" and t.get_color() == "black" for t in texts)
    assert all("Indep." not in t.get_text() and "sum" not in t.get_text().lower() for t in texts)
    renderer, outside = fig.canvas.get_renderer(), []
    for ax in fig.axes:
        tick_texts = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        if any("coads." in t.get_text() for t in tick_texts):
            for left, right in zip(tick_texts, tick_texts[1:]):
                assert left.get_window_extent(renderer).x1 + 0.4 < right.get_window_extent(renderer).x0, (left.get_text(), right.get_text())
    for t in texts:
        if not t.get_clip_on():
            bb = t.get_window_extent(renderer)
            if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > fig.bbox.width + 1 or bb.y1 > fig.bbox.height + 1:
                outside.append(t.get_text())
    assert not outside, outside
    legend_box = legend.get_window_extent(renderer)
    assert legend_box.x1 <= fig.bbox.width and legend_box.y0 >= 0
    stem = args.output / "dataset_compact_overview"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix("." + ext), dpi=args.dpi, facecolor="white")
    plt.close(fig)
    assert not ET.parse(stem.with_suffix(".svg")).findall(".//{http://www.w3.org/2000/svg}image")
    old = read_json(BASELINE)
    assert old["matrix"] == matrix.tolist() and old["ordered_surfaces"] == order
    assert old["energy_points_unchanged"] == old_points == 66
    sources = [base.ENERGY / s for s in ("formula_adsorption_energies.csv", "audited_endpoints.json",
                                        "formula_pathway_values.json", "formula_verification.json", "summary.json")]
    sources += [base.DATASET / s for s in ("frames.json", "summary.json", "CHECKSUMS.json", "authoritative_endpoints.json")]
    sources += [base.COVERAGE, folds_path, Path(__file__), Path(base.__file__), BASELINE]
    report = {
        "figure_size_mm": [base.W, base.H], "dpi": args.dpi, "font_weight": "normal",
        "fontsize_range_pt": [min(fonts), max(fonts)], "layout_rows": 2,
        "panels": {"a": "Construction", "b": "Coverage and sixfold groups", "c": "Force distribution",
                   "d": "Isolated CO/NH2, coadsorbed CO+NH2, CONH2 and HCONH2",
                   "e": "Isolated CHO/NH2, coadsorbed CHO+NH2 and HCONH2"},
        "primary_inputs_modified": False, "previous_outputs_preserved": True,
        "source_hashes": {p.name: base.digest(p) for p in sources},
        "ordered_surfaces": order, "matrix": matrix.tolist(), "coverage_sum": int(matrix.sum()),
        "held_out_fold_groups": groups, "energy_points_unchanged": old_points,
        "removed_display_column": "Independent adsorption energy sum in d and e",
        "removed_sum_display_points": 26, "source_energies_deleted": False,
        "new_isolated_display_points": new_points, "total_display_points": old_points + new_points,
        "unique_added_surface_state_pairs": len(isolated), "added_points": isolated_rows,
        "complete_route_counts": {"CO": 14, "CHO": 12}, "shared_energy_ylim_eV": limits,
        "independent_sum_matches_isolated_energies_verified": True,
        "csv_audited_endpoint_reference_recalculation_verified": True,
        "single_states_connected_as_reaction_steps": False,
        "reference_semantics": "STATIC sigma-to-zero electronic energy minus paired clean and CHON linear reference",
        "text_bounds_outside_figure": outside, "svg_embedded_raster_images": 0,
        "quality_notes": old["quality_notes"],
    }
    (args.output / "figure_provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(stem), "existing_points": old_points, "new_points": new_points,
                      "unique_new_pairs": len(isolated), "energy_ylim_eV": limits,
                      "outside_text": outside}, indent=2))


if __name__ == "__main__":
    main()
