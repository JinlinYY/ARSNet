# Figure 3. Model benchmark

The [fold-level data](backbone_fold_metrics.json) cover DPA and EquiformerV2. The [energy metrics](energy_baselines_sixfold.json) and [force metrics](energy_baselines_forces_sixfold.json) cover the additional baselines. Run `python figures/03-model-benchmark/plot_summary.py --output benchmark-summary.png` to recreate the overall performance table. The published composite below also includes parity panels.

![Model benchmark](figure.png)

## Check against the manuscript

The script calculates the table from the released result files. Both ARSNet columns match the manuscript at the displayed precision. Across all ten configurations, 37 of the 40 mean and sample-standard-deviation pairs match. The three differences below are retained for traceability.

| Configuration | Endpoint reference | Recomputed from released results (eV) | Displayed in the manuscript figure (eV) |
|---|---|---:|---:|
| GemNet-OC pretrained | Predicted clean surface | 1.917 ± 0.028 | 1.917 ± 0.029 |
| EquiformerV2, last two blocks | DFT clean surface | 0.045 ± 0.016 | 0.045 ± 0.015 |
| EquiformerV2, last two blocks | Predicted clean surface | 0.769 ± 0.051 | 0.768 ± 0.051 |

The manuscript image above preserves the published values. The downloadable JSON files preserve the archived evaluation values used by the script.

## Download formats

[PNG](figure.png) · [SVG](figure.svg) · [PDF](figure.pdf)

The SVG and PDF embed the paper raster artwork at its original pixel dimensions.
