# Data Card — Weld Surface Defect Detection Dataset（Zenodo 17402019，audit-only）

## 1. 基本信息

| 项 | 内容 |
|---|---|
| 任务 / 模态 | 3 类焊缝表面缺陷目标检测（咬边 undercut / 夹渣 slag inclusion / 飞溅 spatter），50MP 相机拍摄，YOLO 格式 |
| 来源 | Zenodo https://zenodo.org/records/17402019 （DOI `10.5281/zenodo.17402020`），文件 `Final_Dataset_YOLO_Test.zip`（5,936,906 B，md5 `d38507e847924cbda9fb007d89a6643e`） |
| 本地落盘 | `data/raw/weld-surface-defect-yolo/Final_Dataset_YOLO_Test.zip` |
| 许可 | **CC-BY-4.0** |
| 采集 | 50MP 相机三脚架固定 15 cm 垂直拍摄，手动对焦；由认证焊接检验师核验（数据集页面/论文描述） |

## 2. 实际内容（本次解包核验）

- 只发布了一个 **test split** 的 YOLO 导出 zip：内含 **90 张图像**（`images/` + `labels/`），与数据集文档所述"71 张原始图像"不一致（导出含增广/重切后的图）。
- 90 张图的文件名家族（去除 Roboflow `.rf.<hash>` 与扩展名）共 **53 个 family_fine** 组（最大 5 张）；粗家族（日期前缀）2 组（`20230612`、`IMG_20240516`）。
- 审计（`experiments/leakbench/results/weld-surface/audit.json`）：sha256 精确重复 0 组；dHash≤8 无跨组近邻（最大连通组=1）；**没有 train/valid 划分，无法计算跨划分泄漏**。

## 3. 在论文中的角色

- **audit-only 补充**：证明"只有单划分"的数据集在现有发布形态下无法做泄漏审计，也不能用于训练/评估分离的基准——作为预注册"没泄漏/无法审计也照报"的一行列入 Table 2。
- 不进入 E3/E4/E5 反事实基准；不建议把它当作检测基准（90 张 test 图、无训练划分）。

## 4. 已知问题

- 发布 zip 名为 `..._Test.zip` 且仅含 test 划分：无法复现训练，也无法评估泄漏；若作者后续发布 train/valid，可按相同 `leakbench` 适配器重审（`adapters.weld_surface_records()` 直接指向该 zip）。
- 文档写 71 张原始图、zip 内 90 张导出图：引用规模时须写清口径。
- CC-BY-4.0，可再分发须署名。