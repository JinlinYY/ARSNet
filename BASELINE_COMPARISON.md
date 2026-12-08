# 甲酰胺催化剂筛选基线对比实验说明

## 数据与划分

沿用论文的六折组成族交叉验证。每折从训练组成族拟合模型，用验证组成族选择超参数或检查点，最后在该折留出的测试组成族上评估。同一组成族的晶面、反应状态和轨迹帧按组划分。所有模型按固定 DFT 构型评估。图中六折合计有 22,379 个测试构型、1,632,687 个自由笛卡尔力分量，以及 119 个通过几何筛选的吸附端点。

## 模型与训练设置

| 图中模型 | 配置 | 训练和评估方式 |
|---|---|---|
| Ridge | Descriptors | 用反应状态、裸表面元素组成、C/N 位点到表面的距离与按元素统计的平滑配位描述符，以及 C–N 距离做线性回归。训练集拟合标准化器和 Ridge，验证集从 α ∈ {0.1, 1, 10, 100} 中选择。 |
| PaiNN | From scratch | 随机初始化后逐折训练。模型包含 3 个消息传递层、128 个隐藏通道、64 个径向基，截断半径为 6 Å。使用参考化能量 MAE 训练，以验证集构型能量 MAE 选择检查点。 |
| GemNet-OC | Pretrained | 使用 OC20 S2EF 预训练检查点直接推理。 |
| GemNet-OC | Energy final layer | 冻结主干，缓存末层能量读出的输入特征，仅更新最终线性能量读出。用训练集参考化能量拟合，以验证集构型能量 MAE 选择检查点。 |
| DPA | Pretrained / Last 2 layers / ARSNet | 预训练配置直接推理。普通微调开放描述符网络最后两层和能量拟合网络，联合训练能量和力。ARSNet 在相同解冻范围上训练新增任务模块，并加入反应端点能差监督。 |
| EquiformerV2 | Pretrained / Last 2 blocks / ARSNet | 预训练配置直接推理。普通微调开放主干最后两个块、最终归一化层、能量头和力头，联合训练能量和力。ARSNet 在相同解冻范围上训练新增任务模块，并加入反应端点能差监督。 |

Ridge、PaiNN 和 GemNet-OC 能量末层微调使用项目参考化能量作为训练标签。GemNet-OC 直推沿用预训练模型的参考化输出。ARSNet 的关系训练用反应端点的原子对齐表征和 DFT 能差提供额外监督。

## 表格指标

设体系的 DFT 总能量为 (E)，同一表面的 DFT 裸表面能量为 (E_{mathrm{clean}})，项目的 CHON 元素储库参考项为 (R)。参考化能量为 (U=E-E_{mathrm{clean}}-R)。

- **构型总能量 MAE**。在测试轨迹帧上比较总能量。DPA 直接输出全体系总能量。EquiformerV2 和其他对照模型按各自实验口径将参考化输出加回项目 DFT 裸表面与储库参考项，再与 DFT 总能量比较。
- **端点吸附能 MAE，DFT 裸表面参考**。使用 DFT 裸表面能量和统一的 CHON 储库参考，比较通过筛选的吸附端点。
- **端点吸附能 MAE，预测裸表面参考**。用同一模型分别评价吸附端点和相应裸表面，按统一参考约定作差。对参考化输出，吸附端点与预测裸表面输出直接相减。对直接输出总能量的 DPA，还需扣除储库参考项。
- **自由力分量 MAE**。沿用论文的固定坐标掩码，只比较可移动的笛卡尔分量。对 Ridge 解析求能量的坐标负梯度，对 PaiNN 通过自动微分求负梯度，均使用原能量检查点。两组 GemNet-OC 都使用预训练的直接力头，末层微调仅更新能量，所以两组力指标在图示精度下相同。论文 DPA 的力由能量负梯度得到，EquiformerV2 使用原始等变力头。

先在每折内取 MAE，再对六个折的 MAE 等权计算均值和样本标准差。表中累计数量用于说明覆盖范围。图中保留三位小数，深绿色加粗标记最低平均 MAE，深蓝色加粗标记第二低，排名使用展示舍入前的数值。

## 如何解读对照

比较 ARSNet 的任务适配收益时，优先与同主干的常规部分微调对照。其他对照模型与论文原版还存在预训练来源、可训练参数范围和力标签使用方式的差异。尤其是构型总能量行，参考化模型恢复总能量时使用了 DFT 裸表面参考，而 DPA 直接输出全体系总能量。衡量模型自行提供裸表面参考时的端点精度，应看预测裸表面参考这一行。

其他对照模型的 CO/CHO 共吸附能和 C–N 偶联能另见能量汇总文件。图中端点吸附能对应单个端点的参考化能量，偶联能对应成键态与共吸附态之间的能差。

## 代码与结果

- [六折划分](results/cross_validation/FOLD_PLAN.json)
- [其他对照模型训练与能量评估](experiments/scripts/run_energy_baselines.py)
- [其他对照模型力评估](experiments/scripts/evaluate_energy_baseline_forces.py)
- [论文原版训练代码](src/cv_training/experiment.py)和[六折归档结果](results/cross_validation/reports/inputs)
- [其他对照模型六折能量结果](results/cross_validation/energy_baselines_sixfold.json)和[六折力结果](results/cross_validation/energy_baselines_forces_sixfold.json)
- [对比图 PDF](figures/cv_parity_matrix_Eq_right/Fig_CV_parity_matrix_Eq_right.pdf)

