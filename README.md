# ARSNet

**Atom-aligned reaction-state learning for formamide electrocatalyst screening**

ARSNet predicts energies and atomic forces for metal surfaces with adsorbed reaction intermediates. The project studies how surface composition and local geometry affect coadsorption and C–N bond formation in formamide electrosynthesis.

[Methods](docs/METHODS.md) · [Dataset](data/README.md) · [Model weights](models/README.md) · [Results](results/README.md) · [Paper figures](figures/README.md)

![ARSNet architecture showing independent structure encoding and atom-aligned reaction-state supervision](figures/02-arsnet-architecture/figure.png)

## Research overview

The dataset contains **22,379 DFT configurations** spanning **19 metal and intermetallic surfaces**. It covers eight states, from clean surfaces and individual adsorbates to coadsorbed and C–N-bonded endpoints. The dataset includes periodic structures, total energies, atomic forces, fixed-coordinate masks, and relaxed endpoint metadata.

ARSNet combines three operations:

1. **Role-aware local attention** updates the atomic representations of the carbon-containing fragment, nitrogen-containing fragment, and nearby metal atoms.
2. **Atom-aligned state comparisons** track changes in the features and local geometries of matched atoms across reaction endpoints.
3. **Stoichiometrically balanced supervision** constrains coadsorption and C–N coupling energy differences during training. A trained model can evaluate each endpoint structure independently.

ARSNet supports EquiformerV2 and DPA backbones. The benchmark uses six composition-grouped folds, keeping facets, states, and trajectory frames from the same composition family together. This evaluates transfer to held-out compositions.

## Surface reaction pathways

The study compares two routes for forming a C–N bond on a catalyst surface. They share adsorbed NH₂ as the nitrogen-containing intermediate and differ in the carbon-containing intermediate. An asterisk denotes a surface-bound state; parentheses indicate two fragments coadsorbed on the same surface.

| Route | Separate adsorption states | Coadsorbed state | C–N-bonded endpoint |
|---|---|---|---|
| CO route | CO\* and NH₂\* | (CO + NH₂)\* | CONH₂\* |
| CHO route | CHO\* and NH₂\* | (CHO + NH₂)\* | HCONH₂\* |

For each route, the **coadsorption energy difference** compares the coadsorbed state plus a clean surface with the two separate adsorption states. The clean-surface term balances the number of surface slabs. The **C–N coupling energy difference** compares the bonded endpoint directly with the coadsorbed state at the same composition. A negative difference indicates energetic stabilization in the corresponding comparison. These quantities describe endpoint energetics; determining an activation barrier requires a transition-state calculation.

The two contrasts address different stages of screening. A surface can stabilize the coadsorbed pair while leaving the bonded endpoint less favorable relative to it. ARSNet evaluates both contrasts from independently predicted state energies. During training, the atom-alignment module tracks how the local environments of matched atoms change between the relevant endpoints.

See [Methods](docs/METHODS.md#balanced-reaction-relations) for the energy expressions and [Figure 5](figures/05-cn-coupling/README.md) for the analysis of local structural factors in C–N coupling.

## Downloads

| Resource | Download | Use |
|---|---|---|
| DFT dataset | [Dataset ZIP](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-DFT-dataset.zip) | Train or evaluate on the DFT configurations. The archive includes the matching six-fold plan. |
| EquiformerV2–ARSNet | [Checkpoint ZIP](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-EquiformerV2-weights.zip) | Six trained checkpoints used for the EquiformerV2–ARSNet benchmark column. |
| DPA–ARSNet | [Checkpoint ZIP](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-dpa-CV-weights.zip) | Six trained checkpoints used for the DPA–ARSNet benchmark column. |
| Results source data | [Results ZIP](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-results-data.zip) | Selected benchmark, attribution, matched-DFT, and screening results. |
| Publication figures | [Figure downloads](figures/README.md) | Figures 1–6 in PNG, SVG, and PDF, with per-figure source data and scripts. |

Verify the dataset and checkpoint archives using the [SHA-256 manifest](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-SHA256SUMS.txt). Follow the [dataset extraction guide](data/README.md) and [checkpoint placement guide](models/README.md).

## Reproduce the benchmark

### Set up the dataset and backbone

Clone the repository and extract the DFT archive **at the repository root**. Use the evaluation plan supplied with the archive so that the dataset and fold definitions match.

```bash
git clone https://github.com/JinlinYY/ARSNet.git
cd ARSNet
unzip /path/to/ARSNet-DFT-dataset.zip -d .
export PYTHONPATH="$PWD/src"
```

Training requires NumPy, ASE, and CUDA-enabled PyTorch. Use a FairChem environment compatible with the EquiformerV2 foundation checkpoint or a DeePMD environment compatible with the DPA checkpoint. Obtain the upstream pretrained weights before training. The released ARSNet checkpoints are the outputs of fine-tuning.

| Environment variable | Purpose |
|---|---|
| `CV_DATASET` | Override the extracted training dataset directory. |
| `CV_EQ_CHECKPOINT` | Specify the original EquiformerV2 checkpoint. |
| `CV_DPA_CHECKPOINT` | Specify the original DPA checkpoint. |
| `CV_CAMPAIGN` | Override the evaluation-plan and run-output directory. Supply the matching fold files when using a custom directory. |

### Train one fold

```bash
python -m cv_training.experiment --backbone equiformer --mode improved --fold 1
```

Use `--fold` 1–6 to select the held-out fold, `--backbone dpa` for the DPA variant, and `--mode plain` for conventional partial fine-tuning. Add `--smoke` to exercise a short training path once the dataset, backbone, and CUDA environment are available. The full run selects its checkpoint on the validation subset and writes `best_test.json` with the held-out metrics. With the default paths and seed, the command above writes to `results/cross_validation/fold_01/equiformer_improved_seed101/`.

The [benchmark protocol](docs/BASELINE_COMPARISON.md) defines the energy references, free-force component masks, baseline settings, and six-fold aggregation. The [baseline runner](experiments/scripts/run_energy_baselines.py) implements Ridge, PaiNN, and GemNet-OC comparisons.

## Results at a glance

The table reports the mean test MAE ± sample standard deviation across six folds. Each score uses the fold-specific trained checkpoint.

| Metric | DPA–ARSNet | EquiformerV2–ARSNet |
|---|---:|---:|
| Total energy (eV) | 6.244 ± 5.055 | 0.054 ± 0.006 |
| Atomic force (eV/Å) | 0.046 ± 0.013 | 0.015 ± 0.002 |
| Endpoint adsorption energy, DFT clean-surface reference (eV) | 6.233 ± 5.030 | 0.043 ± 0.010 |
| Endpoint adsorption energy, predicted clean-surface reference (eV) | 0.313 ± 0.172 | 0.328 ± 0.055 |

See the [full benchmark](figures/03-model-benchmark/README.md) for pretrained and partially fine-tuned backbones and additional baselines. [Fold-level metrics](results/cross_validation/backbone_fold_metrics.json) are available in the repository.

### Redraw selected panels

These commands use data checked into the corresponding figure directories. They require Matplotlib. The screening script also uses NumPy and openpyxl.

```bash
python figures/01-dataset-coverage/plot_coverage.py
python figures/03-model-benchmark/plot_summary.py --output benchmark-summary.png
python figures/04-local-attribution/plot_role_enrichment.py
python figures/06-experimental-screening/plot_screening.py --output-dir screening-plots
```

The [Results index](results/README.md) links each paper section to its experiment code, plotting code, and output data. End-to-end replay of the attribution and matched-DFT analyses also requires the original intermediate records and calculation directories. The figure guides identify which panels can be regenerated directly from released inputs.

## Repository map

| Directory | Contents |
|---|---|
| [`src/`](src/) | ARSNet model, backbone adapters, data loading, and training |
| [`experiments/`](experiments/) | Baseline, attribution, matched-DFT, and screening programs |
| [`results/`](results/) | Paper results index, evaluation plan, and fold-level metrics |
| [`figures/`](figures/) | Publication artwork, figure source data, and plotting scripts |
| [`data/`](data/) | Dataset download, verification, and extraction instructions |
| [`models/`](models/) | Trained-weight downloads and pretrained backbone locations |
| [`docs/`](docs/) | Method details and benchmark protocol |
