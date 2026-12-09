# ARSNet: Atom-aligned reaction-state learning for formamide electrocatalyst screening

ARSNet predicts the energies and atomic forces of surface structures. It uses role-aware local attention, atom-aligned changes across reaction states, and stoichiometrically balanced supervision. The DFT dataset contains 22,379 configurations across 19 metal and intermetallic surfaces.

## Repository layout

| Directory | Contents |
|---|---|
| [`docs/`](docs/) | ARSNet methods and benchmark protocol |
| [`data/`](data/) | DFT dataset download, verification, and extraction |
| [`models/`](models/) | Trained checkpoint downloads and pretrained backbone locations |
| [`src/`](src/) | ARSNet, backbone adapters, and cross-validation training |
| [`experiments/`](experiments/) | Baseline evaluation and experimental screening scripts |
| [igures/](figures/) | Paper images, plotting data, and per-figure instructions |
| [esults/](results/) | Results by paper section and six-fold metrics |

Start with the [DFT dataset guide](data/README.md) or the [model weights guide](models/README.md). Both link to the versioned assets in [Release v1.0.0](https://github.com/JinlinYY/ARSNet/releases/tag/v1.0.0).

## Training and evaluation

Run from the repository root with NumPy, ASE, and a CUDA-enabled PyTorch installation. Use a FairChem environment compatible with the EquiformerV2 foundation checkpoint or a DeePMD environment compatible with the DPA checkpoint. Obtain the original pretrained weights from their upstream projects. Set `CV_DATASET`, `CV_EQ_CHECKPOINT`, or `CV_DPA_CHECKPOINT` to override the default data and checkpoint locations.

```bash
export PYTHONPATH="$PWD/src"
python -m cv_training.experiment --backbone equiformer --mode improved --fold 1
```

Use `--backbone dpa` for DPA and `--mode plain` for conventional partial fine-tuning. Select folds 1–6 with `--fold`. The training procedure uses the validation set to select a checkpoint and reports the selected model's held-out test metrics.

[Methods](docs/METHODS.md) describes the architecture, supervision, and evaluation. [Benchmark protocol](docs/BASELINE_COMPARISON.md) specifies the baseline configurations and metrics. `experiments/scripts/run_energy_baselines.py` implements the additional energy baselines. The experimental screening plot script takes an experimental spreadsheet as input.
