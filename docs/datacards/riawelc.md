# Data Card — RIAWELC（Radiographic Images for Automatic Weld Defects Classification）

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 任务 / 模态 | 4 类分类（CR 裂纹 / PO 气孔 / LP 未焊透 / ND 无缺陷），X 射线灰度 PNG |
| 规模 | 24,407 张（train 15,863 / valid 6,101 / test 2,443）；实测图像 227×227 8-bit 单通道（README 写 224×224，以实测为准） |
| 类别映射 | `Difetto1→CR(7,635)`、`Difetto2→PO(6,320)`、`Difetto4→LP(4,452)`、`NoDifetto→ND(6,000)` |
| 来源 | https://github.com/stefyste/RIAWELC （`Dataset_partitioned/RIAWELC_dataset.part01..19.rar`，19 个分卷，共 467.9 MiB；本仓库用 `raw.githubusercontent.com` 逐卷 Range 续传后 7-Zip 解包） |
| 本地落盘 | `data/raw/riawelc/parts/`（19 分卷）、`data/raw/riawelc/extracted/DB - Copy/{training,validation,testing}/{Difetto1,Difetto2,Difetto4,NoDifetto}/` |
| 引用 | Totino, Spagnolo, Perri, *RIAWELC: A Novel Dataset of Radiographic Images for Automatic Weld Defects Classification*, ICMECE 2022；Perri et al., *Welding Defects Classification Through a Convolutional Neural Network*, Manufacturing Letters |
| 许可 | 作者 README 声明 **freely released**，但仓库**没有 LICENSE 文件** → 本仓库/论文**不再分发图像**，只发布每张图的 sha256/dHash/家族 ID 与推荐划分 ID（`experiments/leakbench/results/riawelc/file_hashes.json`） |

## 2. 组成与来源结构（本次新解析）

- 文件名格式：`<底片>_Img<k>_A<a>_S<s>_[i][j].png`，如 `RRT-39R_Img4_A80_S5_[2][10].png`、`bam5_Img2_A80_S5_[3][10].png`。
  - **底片曝光 family**（`radiograph`）：`_A.._S..` 之前的前缀，如 `RRT-39R_Img4`、`bam5_Img2` —— 全库仅 **109** 个；
  - **试板 family**（`plate`）：去掉 `_Img<k>`，如 `RRT-39R`、`bam5` —— 全库仅 **29** 个；
  - `_A80_S5` 为拍摄/采集条件片段，`[i][j]` 是同一底片上的滑窗裁剪坐标（每张底片可产出数百个 227×227 ROI）。
- 71/109 个底片曝光内部含多类标签（同一底片上既有缺陷窗口也有无缺陷窗口）。

## 3. 审计结果（leakbench, E1；`experiments/leakbench/results/leak_cards/riawelc.md`）

| 口径 | valid（6,101） | test（2,443） |
|---|---:|---:|
| **精确重复（sha256，与 train 字节相同、同名同类）** | 0.0% | **100.0%（2,443/2,443）** |
| dHash≤8 最近邻 train | 37.8% | 100% |
| radiograph 家族·图级泄漏 | 100% | 100% |
| plate 家族·图级泄漏 | 100% | 100% |

- 精确重复：2,443 组 × 2 张 = 4,886 张；**每一张 official test 图都能在 official training 找到同名同类字节完全相同的文件**（已独立抽检复核：`bam5_Img2_A80_S5_[3][10].png` 等）。`validation` 无精确重复，但底片级仍 100% 泄漏。
- 家族重叠：底片曝光 train∩valid=107、train∩test=108（共 109）；试板 train∩valid=27、train∩test=28（共 29）。
- dHash 在 RIAWELC 上不可靠（E2：200 对盲评 76% 判“不确定”，有效 48 对不单调），故主证据是文件名元数据家族，dHash 只作辅助。

## 4. 反事实重划分（E4；`experiments/clsbench/`）

- 官方划分：train 15,863 / valid 6,101 / test 2,443（随机按裁剪图 65/25/10）。
- **推荐报告协议**：
  1. `radiograph-grouped 5-fold`：按 109 个底片曝光分组，同底片绝不跨折（每折 ~4,880 图；3 个划分种子）；
  2. `plate-grouped 5-fold`（更严）：按 29 块试板分组（同试板所有曝光不可见）。
- 冻结 ResNet-18（ImageNet-1K）+ 逻辑回归探针：official→test Acc 98.4% vs radiograph-grouped 89.1±0.1%（3 seed 均值）vs plate-grouped 79.6±0.0%；Macro-F1 98.4 → 88.5 → 79.0；PR-AUC 99.8 → 93.0 → 78.7；裂纹 CR 召回 97.1% → 87.1% → 66.2%。
- **结论：官方 test 分数主要反映训练集精确拷贝，不能作为泛化成绩报告。**

## 5. 已知问题 / 禁止事项

- 官方 `testing` 与 `training` 100% 字节级重复（数据打包/划分缺陷，可能使已发表 RIAWELC 精度被严重高估）；
- 全库只有 29 块试板 / 109 张底片，任何随机按图的划分都会共享底片——必须按 `radiograph` 或 `plate` 分组；
- 不要假设 224×224：实测 227×227；
- 不要再分发 PNG；引用时注明来源仓库与原论文；论文/补充材料只放哈希与 ID 清单。