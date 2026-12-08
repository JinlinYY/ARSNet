import hashlib
import json
import os
from pathlib import Path
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('CV_CAMPAIGN', WORKSPACE.parent / 'results/cross_validation'))
PROJECT = Path(os.environ.get('CV_SCIENTIFIC_PROJECT', WORKSPACE))
DATA = Path(os.environ.get('CV_DATASET', WORKSPACE.parent / 'data/training/opt_energy_force_successful_segments_20261001'))
sys.path.insert(0, str(PROJECT))
MODELS = {
    'equiformer': Path(os.environ.get('CV_EQ_CHECKPOINT', WORKSPACE.parent / 'models/pretrained/equiformer/equiformerv2_31m_oc20_all_md.pt')),
    'dpa': Path(os.environ.get('CV_DPA_CHECKPOINT', WORKSPACE.parent / 'models/pretrained/dpa/DPA-3.3-1M.pt')),
}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(',', ':')).encode()).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)
