"""Build the formamide screening figure and tidy CSV from an Excel workbook.

Usage: python plot_experimental_screening.py INPUT.xlsx --output-dir OUTPUT
Dependencies: openpyxl for Excel and matplotlib (with NumPy) for plotting.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from openpyxl import load_workbook


CATALYSTS = ("Co", "FeSb", "FeCo", "NiSb", "ZnSb")
ELECTROLYTES = ("H2O", "0.1 M KOH", "0.5 M KOH", "1.0 M KOH")
HEADERS = {
    "catalyst": {"sample", "catalyst", "catalystcomposition", "composition"},
    "electrolyte": {"solution", "electrolyte", "electrolytecondition"},
    "potential": {"voltage", "voltagev", "potential", "potentialv", "appliedpotential", "appliedpotentialv"},
    "fe": {"fe", "fepercent", "fehconh2", "hconh2fe", "formamidefe", "formamidefepercent",
           "faradaicefficiency", "formamidefaradaicefficiency", "formamidefaradaicefficiencypercent"},
}
MISSING = {"", "n/a", "na", "n.a.", "nd", "n.d.", "#n/a", "-", "—",
           "unavailable", "not available", "not detected", "below detection limit"}
GREY = "#E7E7E7"
INK = "#25343B"


def normalize(value):
    return unicodedata.normalize("NFKC", "" if value is None else str(value)).strip()


def compact(value):
    return re.sub(r"[^a-z0-9]", "", normalize(value).lower())


def electrolyte_label(value):
    return value.replace("H2O", r"H$_2$O")


def canonical_electrolyte(value):
    label = normalize(value).lower().replace(" ", "")
    if label == "h2o":
        return "H2O"
    match = re.fullmatch(r"(?:h2o\+)?(\d+(?:\.\d+)?)mkoh", label)
    if match and float(match[1]) in (0.1, 0.5, 1.0):
        return f"{float(match[1]):.1f} M KOH"
    raise ValueError(f"Unrecognized electrolyte: {value!r}")


@dataclass(frozen=True)
class Record:
    catalyst: str
    electrolyte: str
    applied_potential_V: float
    formamide_FE_percent: float | None
    status: str
    source_sheet: str
    source_row: int


def read_screening(path, fe_unit):
    """Find the sheet by headers and matching catalyst/electrolyte records."""
    workbook = load_workbook(path, data_only=True, read_only=True)
    candidates = []
    try:
        for sheet in workbook.worksheets:
            sheet_rows = list(sheet.iter_rows())
            for index, cells in enumerate(sheet_rows[:30]):
                columns = {field: i for i, cell in enumerate(cells)
                           for field, names in HEADERS.items() if compact(cell.value) in names}
                if set(columns) != set(HEADERS):
                    continue
                raw = [tuple(row[columns[key]] for key in HEADERS) for row in sheet_rows[index + 1:]]
                raw = [row for row in raw if any(cell.value is not None for cell in row)]
                score = 0
                for sample, solution, potential, _ in raw:
                    if compact(sample.value) not in {name.lower() for name in CATALYSTS}:
                        continue
                    try:
                        canonical_electrolyte(solution.value)
                        float(potential.value)
                    except (ValueError, TypeError):
                        continue
                    score += 1
                if score:
                    candidates.append((score, sheet.title, raw, cells[columns["fe"]].value))
                break
    finally:
        workbook.close()
    if not candidates:
        raise ValueError("No sheet with screening headers and matching data was found.")
    candidates.sort(key=lambda item: item[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        raise ValueError("Multiple sheets have equally strong screening matches.")
    _, sheet, raw, fe_header = candidates[0]

    # Excel percentage-formatted cells store fractions. Explicit percentage strings
    # already carry percent units. Infer only for otherwise unmarked numeric cells.
    plain = [float(normalize(fe.value)) for _, _, _, fe in raw
             if normalize(fe.value).lower() not in MISSING and fe.value != 0
             and "%" not in normalize(fe.value) and "%" not in fe.number_format]
    if fe_unit == "auto":
        if "%" in normalize(fe_header) or "percent" in normalize(fe_header).lower():
            fe_unit = "percent"
        elif plain and max(map(abs, plain)) <= 1:
            fe_unit = "fraction"
            print("Unformatted FE values were interpreted as fractions. Override with --fe-unit if needed.")
        else:
            fe_unit = "percent"

    records = []
    seen = set()
    for sample, solution, potential, fe in raw:
        catalyst = next((name for name in CATALYSTS if compact(sample.value) == name.lower()), None)
        if catalyst is None:
            raise ValueError(f"Unexpected catalyst in {sheet}!{sample.coordinate}: {sample.value!r}")
        electrolyte = canonical_electrolyte(solution.value)
        voltage = float(potential.value)
        if not math.isfinite(voltage):
            raise ValueError(f"Invalid potential in {sheet}!{potential.coordinate}")
        key = (catalyst, electrolyte, voltage)
        if key in seen:
            raise ValueError(f"Duplicate screening condition: {key}")
        seen.add(key)

        raw_fe = normalize(fe.value)
        if fe.value is None or raw_fe.lower() in MISSING:
            percent = None
        else:
            if raw_fe.endswith("%"):
                percent = float(raw_fe[:-1])
            else:
                factor = 100 if "%" in fe.number_format or fe_unit == "fraction" else 1
                percent = float(raw_fe) * factor
            if not math.isfinite(percent) or not 0 <= percent <= 100:
                raise ValueError(f"Invalid FE in {sheet}!{fe.coordinate}: {fe.value!r}")
            percent = round(percent, 10)
        records.append(Record(*key, percent, "N.A." if percent is None else "recorded", sheet, sample.row))
    return records, sheet


def write_tidy(records, path):
    """Use one row per source condition and leave unavailable FE fields blank."""
    rows = sorted(records, key=lambda r: (CATALYSTS.index(r.catalyst),
                                         ELECTROLYTES.index(r.electrolyte), r.applied_potential_V))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(rows[0])))
        writer.writeheader()
        writer.writerows(asdict(record) for record in rows)


def plot(records, ranked, output_dir):
    potentials = sorted({record.applied_potential_V for record in records})
    values = {(r.catalyst, r.electrolyte, r.applied_potential_V): r.formamide_FE_percent
              for r in records if r.formamide_FE_percent is not None}
    top = max(0.1, math.ceil(ranked[0].formamide_FE_percent * 5) / 5)
    norm = Normalize(0, top)
    cmap = LinearSegmentedColormap.from_list("muted_teal", ["#F2F7F4", "#7BABA5", "#1E5A63"])
    cmap.set_bad(GREY)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(7.15, 4.65), facecolor="white")
    facets = fig.add_gridspec(2, 2, left=.103, right=.862, bottom=.527, top=.895,
                             wspace=.115, hspace=.27)
    tick_indices = np.unique(np.linspace(0, len(potentials) - 1, min(6, len(potentials))).round().astype(int))
    heatmap = None
    for i, electrolyte in enumerate(ELECTROLYTES):
        axis = fig.add_subplot(facets[i // 2, i % 2])
        matrix = np.ma.masked_invalid(np.array([
            [values.get((catalyst, electrolyte, v), np.nan) for v in potentials]
            for catalyst in CATALYSTS], dtype=float))
        # pcolormesh keeps the cell geometry vector-based in the PDF.
        heatmap = axis.pcolormesh(matrix, cmap=cmap, norm=norm, edgecolors="white", linewidth=.42)
        axis.set_ylim(len(CATALYSTS), 0)
        axis.set_yticks(np.arange(len(CATALYSTS)) + .5, CATALYSTS if i % 2 == 0 else [""] * len(CATALYSTS))
        axis.set_xticks(tick_indices + .5, [f"{potentials[j]:.2f}".rstrip("0").rstrip(".")
                                          for j in tick_indices] if i >= 2 else [""] * len(tick_indices))
        axis.set_title(electrolyte_label(electrolyte), loc="left", pad=3)
        axis.tick_params(length=0, pad=3)
        axis.spines[:].set_visible(False)
    fig.text(.4825, .450, "Applied potential (V)", ha="center")
    cax = fig.add_axes([.881, .527, .015, .368])
    cb = fig.colorbar(heatmap, cax=cax)
    cb.locator = MaxNLocator(nbins=4)
    cb.update_ticks()
    cb.set_label("Formamide FE (%)", labelpad=4)
    cb.ax.tick_params(length=2.4, width=.6, pad=2)
    cb.outline.set_linewidth(.4)
    fig.legend(handles=[Patch(facecolor=GREY, label="N.A. / unavailable")],
               frameon=False, loc="center right", bbox_to_anchor=(.868, .46),
               handlelength=1.0, borderaxespad=0)
    fig.text(.042, .938, "a", fontsize=12, fontweight="bold", va="baseline")
    fig.text(.103, .938, "Screening across electrolytes and potentials", fontweight="bold")

    axis = fig.add_axes([.103, .113, .759, .256])
    missing = [name for name in CATALYSTS if name not in {r.catalyst for r in ranked}]
    names = [record.catalyst for record in ranked] + missing
    for x, record in enumerate(ranked):
        y = record.formamide_FE_percent
        color = "#235E66" if x == 0 else "#829CA0"
        axis.vlines(x, 0, y, color=color, lw=1.4)
        axis.plot(x, y, "o", color=color, ms=4.8, clip_on=False)
        axis.annotate(f"{y:.2f}%\n{electrolyte_label(record.electrolyte)} · "
                      f"{record.applied_potential_V:.2f}".rstrip("0").rstrip(".").replace("-", "−") + " V",
                      (x, y), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom")
    for x, _ in enumerate(missing, start=len(ranked)):
        axis.text(x, .055, "N.A.", color="#627176", ha="center", va="bottom",
                  transform=axis.get_xaxis_transform())
    axis.set_xticks(range(len(names)), names)
    axis.set_xlim(-.5, len(names) - .5)
    axis.set_ylim(0, top * 1.42)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.set_ylabel("Formamide FE (%)", labelpad=6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=4)
    axis.tick_params(axis="y", length=2.5, width=.6, pad=3)
    fig.text(.042, .400, "b", fontsize=12, fontweight="bold", va="baseline")
    fig.text(.103, .400, "Highest recorded FE by catalyst", fontweight="bold")
    fig.savefig(output_dir / "experimental_screening_figure.pdf")
    fig.savefig(output_dir / "experimental_screening_figure.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--fe-unit", choices=("auto", "fraction", "percent"), default="auto",
                        help="Units of unformatted numeric FE cells only.")
    args = parser.parse_args()
    records, sheet = read_screening(args.workbook, args.fe_unit)
    numerical = [record for record in records if record.formamide_FE_percent is not None]
    if not numerical:
        raise ValueError("The screening sheet has no numerical FE values.")
    maxima = {}
    for record in numerical:
        previous = maxima.get(record.catalyst)
        if previous is None or record.formamide_FE_percent > previous.formamide_FE_percent:
            maxima[record.catalyst] = record
    ranked = sorted(maxima.values(), key=lambda r: -r.formamide_FE_percent)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tidy(records, args.output_dir / "experimental_screening_tidy.csv")
    plot(records, ranked, args.output_dir)
    best = ranked[0]
    print(f"Sheet: {sheet}; {len(records)} conditions, {len(numerical)} numerical FE values, "
          f"{len(records) - len(numerical)} unavailable.")
    print(f"Highest recorded FE: {best.catalyst}, {best.formamide_FE_percent:.2f}% "
          f"in {best.electrolyte} at {best.applied_potential_V:g} V (row {best.source_row}).")


if __name__ == "__main__":
    main()
