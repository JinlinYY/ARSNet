"""Summarize matched test metrics across composition-family folds."""

from collections import defaultdict
from statistics import mean, stdev

from cv_training.common import ROOT, read, write


MODELS = ("ridge", "painn", "gemnet_oc", "gemnet_oc_last_layer")
METRICS = {
    "total_or_restored_energy_MAE_eV": "frames",
    "endpoint_DFT_clean_MAE_eV": "endpoints",
    "endpoint_predicted_clean_MAE_eV": "endpoints",
}


def main():
    summary = {}
    for model in MODELS:
        values = defaultdict(list)
        completed = []
        for fold in range(1, 7):
            path = ROOT / f"fold_{fold:02d}" / f"energy_baseline_{model}" / "best_test.json"
            if not path.is_file():
                continue
            result = read(path)
            completed.append(fold)
            for metric, count in METRICS.items():
                if result[metric] is not None:
                    values[metric].append((fold, result[metric], result[count]))
            for relation, stats in result["reactions"].items():
                values[relation].append((fold, stats["mae_eV"], stats["n"]))
        metrics = {}
        for name, rows in values.items():
            scores = [value for _, value, _ in rows]
            count = sum(n for _, _, n in rows)
            metrics[name] = dict(
                folds=[fold for fold, _, _ in rows],
                mean_eV=mean(scores),
                sample_sd_eV=stdev(scores) if len(scores) > 1 else None,
                pooled_n=count,
                pooled_mae_eV=sum(value * n for _, value, n in rows) / count,
            )
        summary[model] = dict(completed_folds=completed, metrics=metrics)
    write(ROOT / "energy_baselines_sixfold.json", summary)


if __name__ == "__main__":
    main()
