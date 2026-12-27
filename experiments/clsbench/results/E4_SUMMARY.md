# E4 — RIAWELC 分类反事实（ResNet-18 冻结特征 + 线性探针）

- N = 24,407；official train 15,863 / valid 6,101 / test 2,443
- 指标：accuracy / macro-F1 / balanced accuracy / macro PR-AUC（均 %）；末列各类召回 CR / LP / ND / PO（%）
- 组级协议重复 3 个划分种子（[0, 1, 2]）× 5 折；线性探针 lbfgs 确定性最优，无初始化种子方差。

| 协议 | Acc | Macro-F1 | BalAcc | PR-AUC | 各类召回 |
|---|---:|---:|---:|---:|---|
| official → test | 98.4 | 98.4 | 98.6 | 99.8 | 97.1 / 98.9 / 99.8 / 98.4 |
| official → valid | 95.3 | 95.2 | 95.4 | 98.6 | 94.0 / 93.9 / 99.0 / 94.6 |
| radiograph-grouped 5 折（seed0 pooled OOF） | 89.2 | 88.6 | 88.8 | 93.1 | 87.1 / 80.0 / 95.1 / 92.8 |
| plate-grouped 5 折（seed0 pooled OOF） | 79.6 | 79.0 | 79.7 | 78.7 | 66.2 / 68.4 / 95.6 / 88.5 |

3 个划分种子下 pooled OOF 的均值±sd：

| 协议 | Acc | Macro-F1 | BalAcc | PR-AUC |
|---|---:|---:|---:|---:|
| radiograph-grouped 5 折 | 89.1±0.1 | 88.5±0.1 | 88.7±0.1 | 93.0±0.1 |
| plate-grouped 5 折 | 79.6±0.0 | 79.0±0.0 | 79.7±0.0 | 78.7±0.0 |

- Δ（official − radiograph-grouped，3 seed 均值）：Acc **+9.3 pp**，Macro-F1 **+9.8 pp**，PR-AUC **+6.8 pp**
- Δ（official − plate-grouped，3 seed 均值）：Acc **+18.8 pp**，Macro-F1 **+19.4 pp**，PR-AUC **+21.1 pp**
- official test Acc 95% CI（底片簇 bootstrap）：[0.9775, 0.9902]
- radiograph-grouped（seed0）Acc 95% CI：[0.8692, 0.9127]，Macro-F1 95% CI：[0.8617, 0.9043]，PR-AUC 95% CI：[0.9036, 0.9488]
- plate-grouped（seed0）Acc 95% CI：[0.7286, 0.8536]
