# Model weights

Each archive contains six trained ARSNet checkpoints, one for each held-out composition fold. The checkpoints correspond to the two ARSNet columns in the overall performance table.

| Trained model | Download | Extraction destination |
|---|---|---|
| EquiformerV2–ARSNet | [ARSNet-EquiformerV2-weights.zip](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-EquiformerV2-weights.zip) | Extract at the repository root. The archive includes a `models/` directory and six numbered fold subdirectories. |
| DPA–ARSNet | [ARSNet-dpa-CV-weights.zip](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-dpa-CV-weights.zip) | Create `models/dpa_arsnet/` and extract there. The archive contains `fold_01/` through `fold_06/`. |

Download the [SHA-256 manifest](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-SHA256SUMS.txt) and compare each archive's SHA-256 against the corresponding line before extracting. Each fold directory contains a `best.pt` checkpoint. Match the fold number to the [cross-validation split definitions](../results/cross_validation/) when reproducing held-out evaluation.

## Pretrained backbones

The trained ARSNet checkpoints and original backbone checkpoints serve different purposes. The training entry point initializes the selected backbone with its upstream checkpoint. Obtain that file from the corresponding upstream project and place it at the default path below, or set the environment variable to its actual path.

| Backbone | Default path | Override |
|---|---|---|
| EquiformerV2 | `models/pretrained/equiformer/equiformerv2_31m_oc20_all_md.pt` | `CV_EQ_CHECKPOINT` |
| DPA | `models/pretrained/dpa/DPA-3.3-1M.pt` | `CV_DPA_CHECKPOINT` |

See the [training instructions](../README.md#training-and-evaluation) for environment requirements and fold selection.
