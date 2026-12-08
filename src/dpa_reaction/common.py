import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("DP_BACKEND", "pytorch")

DATASET = PROJECT / "data" / "training" / "opt_energy_force_successful_segments_20261001"
WORKSPACE = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT / "models" / "pretrained" / "dpa" / "DPA-3.3-1M.pt"
OUTPUT = PROJECT / "results" / "dpa"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset():
    from reaction_state_learning.finetune_final import FinalDataset
    return FinalDataset(DATASET)
