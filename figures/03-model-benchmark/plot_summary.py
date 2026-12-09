"""Render the six-fold benchmark summary table from the released metrics."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parent
METRICS = {
    "Total energy (eV)": "total_energy_mae_eV",
    "Force (eV/Å)": "force_mae_eV_A",
    "Endpoint / DFT clean (eV)": "endpoint_dft_clean_mae_eV",
    "Endpoint / predicted clean (eV)": "endpoint_predicted_clean_mae_eV",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def format_metric(center, spread):
    return f"{center:.3f} ± {spread:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline_energy = read(args.results / "energy_baselines_sixfold.json")
    baseline_forces = read(args.results / "energy_baselines_forces_sixfold.json")
    folds = read(args.results / "backbone_fold_metrics.json")

    columns = ["Ridge", "PaiNN", "GemNet-OC", "GemNet-OC\nenergy readout"]
    values = []
    for name in ("ridge", "painn", "gemnet_oc", "gemnet_oc_last_layer"):
        energy = baseline_energy[name]["metrics"]
        force = baseline_forces[name]
        total, dft_clean, predicted_clean = (
            energy[key] for key in (
                "total_or_restored_energy_MAE_eV",
                "endpoint_DFT_clean_MAE_eV",
                "endpoint_predicted_clean_MAE_eV",
            )
        )
        values.append([
            format_metric(total["mean_eV"], total["sample_sd_eV"]),
            format_metric(force["mean"], force["sample_sd"]),
            format_metric(dft_clean["mean_eV"], dft_clean["sample_sd_eV"]),
            format_metric(predicted_clean["mean_eV"], predicted_clean["sample_sd_eV"]),
        ])
    for backbone, label, tuning in (
        ("dpa", "DPA", "last two layers"),
        ("equiformer", "EquiformerV2", "last two blocks"),
    ):
        for mode, variant in (
            ("zero_shot", "pretrained"), ("plain", tuning), ("improved", "ARSNet")
        ):
            run = [row for row in folds if row["backbone"] == backbone and row["configuration"] == mode]
            if {row["fold"] for row in run} != set(range(1, 7)) or len(run) != 6:
                raise ValueError(f"Expected six folds for {backbone} {mode}")
            columns.append(f"{label}\n{variant}")
            series = [[row[metric] for row in run] for metric in METRICS.values()]
            values.append([format_metric(mean(x), stdev(x)) for x in series])

    fig, ax = plt.subplots(figsize=(16, 2.5), layout="constrained")
    ax.set_axis_off()
    ax.set_title("Overall performance | Six-fold mean ± sample standard deviation", loc="left")
    table = ax.table(cellText=list(zip(*values)), rowLabels=list(METRICS),
                     colLabels=columns, colLoc="center", cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=250, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

