# DFT dataset

The dataset covers 22,379 configurations on 19 metal and intermetallic surfaces. It includes periodic structures, DFT total energies, atomic forces, fixed-coordinate masks, relaxed endpoint metadata, and six composition-grouped folds.

## Download and verify

1. Download [ARSNet-DFT-dataset.zip](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-DFT-dataset.zip) and the [SHA-256 manifest](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-SHA256SUMS.txt).
2. Compute the archive digest with `sha256sum ARSNet-DFT-dataset.zip` on Linux, `shasum -a 256 ARSNet-DFT-dataset.zip` on macOS, or `Get-FileHash ARSNet-DFT-dataset.zip -Algorithm SHA256` in PowerShell. Compare it with the matching manifest line.
3. Extract the archive **at the repository root**. It creates `data/training/opt_energy_force_successful_segments_20261001/` and supplies the matching plan and split files under `results/cross_validation/`. If prompted, use the archive version of those plan and split files.

The extracted training directory contains Extended XYZ files for reading structures, NPZ arrays for training, and JSON metadata for identifying frames and relaxed endpoints. For the six-fold benchmark, use the per-fold split files under `results/cross_validation/`. The training entry point uses the default directory above. Set `CV_DATASET` to the extracted training directory if it is stored elsewhere.

See the [benchmark protocol](../docs/BASELINE_COMPARISON.md) for fold and metric definitions.
