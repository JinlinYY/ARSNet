# ARSNet: Atom-aligned reaction-state learning for formamide electrocatalyst screening

ARSNet predicts the energies and atomic forces of surface structures. It uses role-aware local attention, atom-aligned changes across reaction states, and stoichiometrically balanced supervision. The DFT dataset contains 22,379 configurations across 19 metal and intermetallic surfaces.

## Data and trained models

Download the [DFT dataset](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-DFT-dataset.zip),
[EquiformerV2–ARSNet checkpoints](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-EquiformerV2-weights.zip), and
[DPA–ARSNet checkpoints](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-dpa-CV-weights.zip)
from [Release v1.0.0](https://github.com/JinlinYY/ARSNet/releases/tag/v1.0.0). Each checkpoint archive contains six trained models, one per composition-grouped test fold. Verify the archives with the release's SHA-256 manifest. Extract the dataset at the repository root to install the configurations and their matching evaluation plan.

## Training and evaluation

Run from the repository root with NumPy, ASE, and a CUDA-enabled PyTorch installation. Use a FairChem environment compatible with the EquiformerV2 foundation checkpoint or a DeePMD environment compatible with the DPA checkpoint. Obtain the original pretrained weights from their upstream projects. Set `CV_DATASET`, `CV_EQ_CHECKPOINT`, or `CV_DPA_CHECKPOINT` to override the default data and checkpoint locations.

```bash
export PYTHONPATH="$PWD/src"
python -m cv_training.experiment --backbone equiformer --mode improved --fold 1
```

Use `--backbone dpa` for DPA and `--mode plain` for conventional partial fine-tuning. Select folds 1–6 with `--fold`. The training procedure uses the validation set to select a checkpoint and reports the selected model's held-out test metrics.

[Methods](METHODS.md) describes the architecture, supervision, and evaluation. [Benchmark protocol](BASELINE_COMPARISON.md) specifies the baseline configurations and metrics. `experiments/scripts/run_energy_baselines.py` implements the additional energy baselines. The experimental screening plot script takes an experimental spreadsheet as input.
