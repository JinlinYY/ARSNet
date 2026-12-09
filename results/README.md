# Paper results

Browse the [figure directories](../figures/) for the paper images, plotting data, and scripts in the repository.

This index follows Sections 2.1–2.6 and Figures 1–6 of *Atom-aligned reaction-state learning for formamide electrocatalyst screening*. The previews below show the paper figures, including the revised artwork for Figures 1, 4, 5, and 6. Their current data and plotting entry points are in the individual figure directories. Download the [results data archive](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-results-data.zip) and extract it at the repository root to install the plotting inputs under `results/`. The [dataset guide](../data/README.md) and [model guide](../models/README.md) cover structures, training labels, and checkpoints.

| Section | Result | Code and source data |
|---|---|---|
| 2.1 | Reaction-state dataset coverage | [Current coverage and endpoint energy plotting code](../figures/01-dataset-coverage/) |
| 2.2 | ARSNet architecture | [Model modules](../src/reaction_state_learning/model.py) and [methods](../docs/METHODS.md) |
| 2.3 | Composition-grouped benchmark | [Training](../src/cv_training/experiment.py), [energy baselines](../experiments/scripts/run_energy_baselines.py), [force evaluation](../experiments/benchmark/compute_force_metrics.py), [aggregation](../experiments/benchmark/aggregate_energy_baselines.py), [summary table plot](../experiments/benchmark/plot_summary.py), and [36 backbone fold records](cross_validation/backbone_fold_metrics.json) |
| 2.4 | Local atomic contributions and masking | [Attribution and replay](../experiments/local_center_importance/run_importance.py), [analysis](../experiments/local_center_importance/analyze_importance.py), [current stacked plotting code](../figures/04-local-attribution/), and the local-importance figure source data in the results archive |
| 2.5 | Local structural factors in C–N coupling | [Matched-structure inference](../experiments/dft_mechanism_validation/matched_inference.py), [matched DFT analysis](../experiments/dft_mechanism_validation/analyze_results.py), [mechanism analysis](../experiments/ml_dft_mechanism/analyze_ml_dft.py), [current mechanism plotting code](../figures/05-cn-coupling/), and matched predictions and figure source data in the results archive |
| 2.6 | Experimental catalyst screening | [Current screening composite and plotting code](../figures/06-experimental-screening/) and the tidy screening table in the results archive |

The public archive supplies selected figure inputs and derived numerical results. Full replay of the local-importance and matched-DFT workflows requires the original intermediate records and calculation directories. The screening plotting script accepts the source workbook; the released tidy CSV supplies the processed plotted values. The benchmark summary script renders the overall table from released metrics. The paper's complete benchmark figure, including its remaining panels, is available below.

<details>
<summary>Figure 1. Dataset construction and coverage</summary>

![Dataset construction and coverage](../figures/01-dataset-coverage/figure.png)

</details>

<details>
<summary>Figure 2. ARSNet architecture</summary>

![ARSNet architecture](../figures/02-arsnet-architecture/figure.png)

</details>

<details>
<summary>Figure 3. Energy and force benchmark</summary>

![Energy and force benchmark](../figures/03-model-benchmark/figure.png)

</details>

<details>
<summary>Figure 4. Local atomic contributions</summary>

![Local atomic contributions](../figures/04-local-attribution/figure.png)

</details>

<details>
<summary>Figure 5. Local structural factors in C–N coupling</summary>

![Local structural factors in C–N coupling](../figures/05-cn-coupling/figure.png)

</details>

<details>
<summary>Figure 6. Catalyst screening and experimental validation</summary>

![Catalyst screening and experimental validation](../figures/06-experimental-screening/figure.png)

</details>
