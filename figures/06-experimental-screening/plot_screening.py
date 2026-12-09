"""Regenerate the screening plot from the published tidy CSV."""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.scripts.plot_experimental_screening import Record, plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "rendered")
    args = parser.parse_args()
    with (HERE / "screening.csv").open(newline="", encoding="utf-8-sig") as f:
        records = [
            Record(row["catalyst"], row["electrolyte"], float(row["applied_potential_V"]),
                   float(row["formamide_FE_percent"]) if row["formamide_FE_percent"] else None,
                   row["status"], row["source_sheet"], int(row["source_row"]))
            for row in csv.DictReader(f)
        ]
    best = {}
    for record in records:
        value = record.formamide_FE_percent
        if value is not None and (
            record.catalyst not in best or value > best[record.catalyst].formamide_FE_percent
        ):
            best[record.catalyst] = record
    ranked = sorted(best.values(), key=lambda row: -row.formamide_FE_percent)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(records, ranked, args.output_dir)


if __name__ == "__main__":
    main()

