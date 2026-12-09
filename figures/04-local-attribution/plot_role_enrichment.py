"""Plot the role-enrichment panel from the released attribution results."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    source = json.loads((HERE / "local_importance_source.json").read_text(encoding="utf-8"))
    metrics = source["importance_analysis"]["role_enrichment_metrics"]
    roles = ["C fragment", "N fragment", "Near metal", "Far metal"]
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    for i, role in enumerate(roles):
        value = metrics[str(i)]
        ax.errorbar(value["mean"], i,
                    xerr=[[value["mean"] - value["lo"]], [value["hi"] - value["mean"]]],
                    fmt="o", capsize=3)
    ax.set_yticks(range(len(roles)), roles)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Log2 enrichment")
    fig.savefig(HERE / "role-enrichment.png", dpi=200)
