# Paper results

This index follows Sections 2.1–2.6 and Figures 1–6 of *Atom-aligned reaction-state learning for formamide electrocatalyst screening*. The previews below are taken from the figures in the December 8 manuscript. Download the [results data archive](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-results-data.zip) and extract it at the repository root to install the plotting inputs under `results/`. The [dataset guide](../data/README.md) and [model guide](../models/README.md) cover structures, training labels, and checkpoints.

| Section | Result | Code and source data |
|---|---|---|
| 2.1 | Reaction-state dataset coverage | [Coverage plot](../experiments/dataset/plot_coverage.py) and the coverage summary in the results archive |
| 2.2 | ARSNet architecture | [Model modules](../src/reaction_state_learning/model.py) and [methods](../docs/METHODS.md) |
| 2.3 | Composition-grouped benchmark | [Training](../src/cv_training/experiment.py), [energy baselines](../experiments/scripts/run_energy_baselines.py), [force evaluation](../experiments/benchmark/compute_force_metrics.py), [aggregation](../experiments/benchmark/aggregate_energy_baselines.py), [summary table plot](../experiments/benchmark/plot_summary.py), and [36 backbone fold records](cross_validation/backbone_fold_metrics.json) |
| 2.4 | Local atomic contributions and masking | [Attribution and replay](../experiments/local_center_importance/run_importance.py), [analysis](../experiments/local_center_importance/analyze_importance.py), [plotting](../experiments/local_center_importance/plot_importance.py), and the local-importance figure source data in the results archive |
| 2.5 | Local structural factors in C–N coupling | [Matched-structure inference](../experiments/dft_mechanism_validation/matched_inference.py), [matched DFT analysis](../experiments/dft_mechanism_validation/analyze_results.py), [mechanism analysis](../experiments/ml_dft_mechanism/analyze_ml_dft.py), [plotting](../experiments/ml_dft_mechanism/plot_ml_dft.py), and matched predictions and figure source data in the results archive |
| 2.6 | Experimental catalyst screening | [Screening plot](../experiments/scripts/plot_experimental_screening.py) and the tidy screening table in the results archive |

The public archive supplies selected figure inputs and derived numerical results. Full replay of the local-importance and matched-DFT workflows requires the original intermediate records and calculation directories. The screening plotting script accepts the source workbook; the released tidy CSV supplies the processed plotted values. The benchmark summary script renders the overall table from released metrics. The paper's complete benchmark figure, including its remaining panels, is available below.

<details>
<summary>Figure 1. Dataset construction and coverage</summary>

![Dataset construction and coverage](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-1.png)

</details>

<details>
<summary>Figure 2. ARSNet architecture</summary>

![ARSNet architecture](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-2.png)

</details>

<details>
<summary>Figure 3. Energy and force benchmark</summary>

![Energy and force benchmark](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-3.png)

</details>

<details>
<summary>Figure 4. Local atomic contributions</summary>

![Local atomic contributions](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-4.png)

</details>

<details>
<summary>Figure 5. Local structural factors in C–N coupling</summary>

![Local structural factors in C–N coupling](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-5.png)

</details>

<details>
<summary>Figure 6. Catalyst screening and experimental validation</summary>

![Catalyst screening and experimental validation](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/figure-6.png)

</details>
