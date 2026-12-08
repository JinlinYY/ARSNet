# 甲酰胺电催化剂筛选与反应状态学习

本项目研究金属及金属间化合物表面上含碳、含氮中间体的共吸附与 C–N 成键。数据集包含 19 种表面上的 22,379 个 DFT 构型。ARSNet 结合局部原子角色、跨状态原子对齐及化学计量平衡的端点能差监督，预测能量与原子力。

| 研究内容 | 数据或程序 |
|---|---|
| DFT 构型、能量、力和固定坐标掩码 | data/training/ |
| 按组成分组的六折划分 | results/cross_validation/fold_*/split.json |
| DPA、EquiformerV2 微调与 ARSNet | src/cv_training/experiment.py |
| Ridge、PaiNN 与 GemNet-OC 对照 | experiments/scripts/run_energy_baselines.py |
| 实验筛选 | data/experimental/、experiments/scripts/plot_experimental_screening.py |

## 交叉验证

在项目根目录运行以下 PowerShell 命令。EquiformerV2 训练需要支持 CUDA 的 PyTorch、与检查点匹配的 FairChem 环境和对应的预训练权重。DPA 使用相应的 DeepMD 环境。训练入口按折读取构型与端点关系，并按验证集指标选择检查点。

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m cv_training.experiment --backbone equiformer --mode improved --fold 1
```

参数 improved 对应论文中的 ARSNet，plain 对应常规部分微调。fold 取 1 至 6。模型比较及指标定义见 [基线与评估方法](BASELINE_COMPARISON.md)。

## 实验筛选图

```powershell
$xlsx = (Get-ChildItem data/experimental -Filter '*.xlsx' | Select-Object -First 1).FullName
python experiments/scripts/plot_experimental_screening.py $xlsx --output-dir results/reproduced_screening
```

## 数据与模型权重

论文 DFT 数据和两种 ARSNet 主干的六折检查点可从 [GitHub Release v1.0.0](https://github.com/JinlinYY/ARSNet/releases/tag/v1.0.0) 下载。将数据包解压到仓库根目录，使用包内随数据校验值配套的六折计划。EquiformerV2–ARSNet 检查点见 [EquiformerV2–ARSNet 六折权重包](https://github.com/JinlinYY/ARSNet/releases/download/v1.0.0/ARSNet-EquiformerV2-weights.zip)，DPA 检查点见 DPA 六折权重包。重新训练所需的主干原始预训练权重由上游项目提供，实验绘图需要另行提供实验表格。训练入口可通过 `CV_DATASET`、`CV_EQ_CHECKPOINT` 和 `CV_DPA_CHECKPOINT` 指定外部文件。

完整训练从项目根目录运行，并将 src 加入 PYTHONPATH。通用依赖包括 NumPy、ASE 和 PyTorch，基线模型还使用 scikit-learn。FairChem 与 DeePMD 环境应与各自模型检查点匹配。

中文方法推导见 [ARSNet 方法说明](ARSNet方法说明.md)。
