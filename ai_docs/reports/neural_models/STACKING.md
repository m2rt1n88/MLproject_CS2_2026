# 神经网络与融合 融合（Stacking）

## 结论

**主候选 `logistic_regression_enhanced+lstm/mean` 通过前向筛选；开发验证 63.36% / log loss 0.6324，相对冻结 增强逻辑回归 的 Δ log loss = -0.00140（95% CI [-0.00364, +0.00084]）。**区间跨零，不能说融合比 增强逻辑回归 更好。

- 本次参与的基模型：增强逻辑回归、random_forest_31、mlp、lstm
- 选择依据：通过闸门的候选中，合并前向 log loss 最低
- 冻结 增强逻辑回归 的超参是用全部五折选出的（事后选择），所以这个对比对新模型偏保守
- 开发验证已被反复查看；只有主候选的成绩算正式结果，其余行都是诊断

**证据强度。** 前向筛选是选模型用的证据，不是无偏的测试成绩；开发验证是被反复查看过的开发证据。「4 折里 3 折或 4 折更低」只是筛选规则的计数，不是显著性检验。本报告不声称融合显著改善了任何指标。

## 方法与时间隔离

- **元学习器**（都满足换边互补 f(1−p) = 1 − f(p)）
    - mean：增强逻辑回归 与另一模型 50:50 概率平均
    - convex：非负且和为 1 的概率权重，最小化 log loss
    - logit：非负 logit 权重，无截距，最小化 log loss
    - 另有一个「全部基模型」的 logit 堆叠
- **对照**：增强逻辑回归 本身；scaled_logistic_regression_enhanced = 只学一个 logit 倍数的 增强逻辑回归
- **前向筛选**：第 k 折（k = 2..5）只用更早折、且早于该折首日 30 天以上的 OOF 行拟合，再给第 k 折打分
- **闸门**：合并前向 log loss 同时低于 增强逻辑回归 与 scaled_logistic_regression_enhanced，且对二者各自至少在 4 折中的 3 折更低
- **锁定**：选择结果和所有输入预测文件的 sha256 先写入 `stacking_selection.json`，之后才读 val；哈希变化时 `validate` 拒绝运行
- **验证**：锁定配方在全部 6,185 行 OOF 上拟合，val 只评估一次；Δ log loss 的 95% CI 按比赛日整天重采样（2,000 次，种子 2026）

## 前向筛选

表中 log loss 为各折与合并（折 2–5）数值；「胜」指逐折 log loss 低于对应参照的折数（共 4 折）。

| 候选 | 折2 | 折3 | 折4 | 折5 | 合并 acc | 合并 log loss | 合并 Brier | 胜 增强逻辑回归 | 胜 scaled | 过闸 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| logistic_regression_enhanced | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | - | - | 对照 |
| scaled_logistic_regression_enhanced | 0.6491 | 0.6545 | 0.6447 | 0.6699 | 61.38% | 0.65400 | 0.23103 | - | - | 对照 |
| logistic_regression_enhanced+random_forest_31/mean | 0.6518 | 0.6564 | 0.6475 | 0.6687 | 61.32% | 0.65567 | 0.23187 | 1 | 1 | 否 |
| logistic_regression_enhanced+random_forest_31/convex | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | 0 | 3 | 否 |
| logistic_regression_enhanced+random_forest_31/logit | 0.6491 | 0.6545 | 0.6447 | 0.6701 | 61.32% | 0.65406 | 0.23106 | 1 | 0 | 否 |
| logistic_regression_enhanced+mlp/mean | 0.6489 | 0.6553 | 0.6441 | 0.6659 | 61.26% | 0.65300 | 0.23066 | 1 | 3 | 否 |
| logistic_regression_enhanced+mlp/convex | 0.6482 | 0.6546 | 0.6439 | 0.6690 | 61.38% | 0.65329 | 0.23075 | 0 | 3 | 否 |
| logistic_regression_enhanced+mlp/logit | 0.6491 | 0.6545 | 0.6447 | 0.6699 | 61.38% | 0.65400 | 0.23103 | 1 | 1 | 否 |
| **logistic_regression_enhanced+lstm/mean** | 0.6468 | 0.6520 | 0.6425 | 0.6675 | 61.50% | 0.65166 | 0.23002 | 4 | 4 | 是 |
| logistic_regression_enhanced+lstm/convex | 0.6480 | 0.6540 | 0.6430 | 0.6683 | 61.50% | 0.65275 | 0.23051 | 4 | 4 | 是 |
| logistic_regression_enhanced+lstm/logit | 0.6512 | 0.6543 | 0.6438 | 0.6685 | 61.46% | 0.65406 | 0.23107 | 3 | 3 | 否 |
| logistic_regression_enhanced+all/logit | 0.6512 | 0.6543 | 0.6439 | 0.6686 | 61.50% | 0.65411 | 0.23110 | 2 | 3 | 否 |

增强逻辑回归 合并前向 log loss：0.65329。

## 开发验证

**加粗行是锁定的主候选**，其余为诊断，不能据此改选。Δ 为相对冻结 增强逻辑回归 的 log loss 差（负为更好）。

| 模型 | 身份 | acc | log loss | Brier | Δ log loss | 95% CI |
|---|---|---:|---:|---:|---:|---|
| logistic_regression_enhanced | 对照 | 63.26% | 0.63378 | 0.22182 | +0.00000 | [+0.00000, +0.00000] |
| scaled_logistic_regression_enhanced | 对照 | 63.26% | 0.63402 | 0.22191 | +0.00024 | [-0.00014, +0.00061] |
| logistic_regression_enhanced+random_forest_31/mean | 诊断 | 63.62% | 0.63528 | 0.22236 | +0.00150 | [-0.00214, +0.00513] |
| logistic_regression_enhanced+random_forest_31/convex | 诊断 | 63.36% | 0.63362 | 0.22174 | -0.00016 | [-0.00043, +0.00011] |
| logistic_regression_enhanced+random_forest_31/logit | 诊断 | 63.52% | 0.63401 | 0.22191 | +0.00023 | [-0.00015, +0.00061] |
| logistic_regression_enhanced+mlp/mean | 诊断 | 63.31% | 0.63459 | 0.22211 | +0.00081 | [-0.00054, +0.00213] |
| logistic_regression_enhanced+mlp/convex | 诊断 | 63.26% | 0.63382 | 0.22183 | +0.00004 | [-0.00010, +0.00018] |
| logistic_regression_enhanced+mlp/logit | 诊断 | 63.26% | 0.63402 | 0.22191 | +0.00024 | [-0.00014, +0.00061] |
| **logistic_regression_enhanced+lstm/mean** | **主候选** | **63.36%** | **0.63238** | 0.22122 | -0.00140 | [-0.00364, +0.00084] |
| logistic_regression_enhanced+lstm/convex | 诊断 | 63.41% | 0.63279 | 0.22139 | -0.00099 | [-0.00206, +0.00006] |
| logistic_regression_enhanced+lstm/logit | 诊断 | 63.31% | 0.63363 | 0.22172 | -0.00015 | [-0.00152, +0.00119] |
| logistic_regression_enhanced+all/logit | 诊断 | 63.31% | 0.63363 | 0.22172 | -0.00015 | [-0.00152, +0.00119] |
| random_forest_31 | 单模型（诊断） | 61.59% | 0.64419 | 0.22641 | +0.01041 | [+0.00336, +0.01763] |
| mlp | 单模型（诊断） | 63.47% | 0.63616 | 0.22271 | +0.00238 | [-0.00020, +0.00492] |
| lstm | 单模型（诊断） | 63.67% | 0.63362 | 0.22183 | -0.00016 | [-0.00474, +0.00432] |

## 学到的权重

全部 OOF 上拟合的权重（顺序同模型列，mean 为固定等权）。logit 权重之和不必为 1，大于 1 表示放大置信度。

- **logistic_regression_enhanced**：logistic_regression_enhanced → 1.000
- **scaled_logistic_regression_enhanced**：logistic_regression_enhanced → 0.972
- **logistic_regression_enhanced+random_forest_31/mean**：logistic_regression_enhanced+random_forest_31 → 0.500 / 0.500
- **logistic_regression_enhanced+random_forest_31/convex**：logistic_regression_enhanced+random_forest_31 → 0.965 / 0.035
- **logistic_regression_enhanced+random_forest_31/logit**：logistic_regression_enhanced+random_forest_31 → 0.972 / 0.001
- **logistic_regression_enhanced+mlp/mean**：logistic_regression_enhanced+mlp → 0.500 / 0.500
- **logistic_regression_enhanced+mlp/convex**：logistic_regression_enhanced+mlp → 0.950 / 0.050
- **logistic_regression_enhanced+mlp/logit**：logistic_regression_enhanced+mlp → 0.972 / 0.000
- **logistic_regression_enhanced+lstm/mean**：logistic_regression_enhanced+lstm → 0.500 / 0.500
- **logistic_regression_enhanced+lstm/convex**：logistic_regression_enhanced+lstm → 0.766 / 0.234
- **logistic_regression_enhanced+lstm/logit**：logistic_regression_enhanced+lstm → 0.734 / 0.202
- **logistic_regression_enhanced+all/logit**：logistic_regression_enhanced+random_forest_31+mlp+lstm → 0.734 / 0.000 / 0.000 / 0.202

前向各折（主候选 `logistic_regression_enhanced+lstm/mean`）的权重：

- 折 2（拟合 910 行）：0.500 / 0.500
- 折 3（拟合 2,404 行）：0.500 / 0.500
- 折 4（拟合 3,587 行）：0.500 / 0.500
- 折 5（拟合 4,702 行）：0.500 / 0.500

## 复现

```powershell
python -B -m scripts.stack_models select --bases random_forest_31,mlp,lstm
python -B -m scripts.stack_models validate
python -B -m unittest tests.test_stack_models -v
```
新增或重跑基模型预测后需 `select --force` 重新筛选再 `validate`。给测试期打分用 `scripts.stack_models.apply(selection, {模型名: 概率数组})`。
