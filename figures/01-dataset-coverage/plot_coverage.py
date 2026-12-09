"""Plot the number of DFT configurations by surface and reaction state."""
import json
from pathlib import Path

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    data = json.loads((HERE / "coverage.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    image = ax.imshow(data["matrix"], aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(data["states"])), data["states"], rotation=35, ha="right")
    ax.set_yticks(range(len(data["surface_order"])), data["surface_order"])
    fig.colorbar(image, ax=ax, label="DFT configurations")
    fig.savefig(HERE / "coverage-panel.png", dpi=200)
