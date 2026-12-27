# Leak card — metal-arc-welding

- cycles: 209,185（labeled 96,408）
- runs: 68，experiments: 3
- labels: {'bad_0': 49742, 'good_1': 46666, 'unlabeled_-1': 112777}

## 协议 A：官方 run 级划分

| split | cycles | runs | experiments | item leak（run 复现于 train） |
|---|---:|---:|---|---:|
| train | 74,732 | 52 | [1, 2, 3] | — |
| valid | 10,614 | 8 | [1, 2, 3] | 0.0%（0/10614） |
| test | 11,062 | 8 | [1, 2, 3] | 0.0%（0/11062） |

run 重叠：{'train&valid': 0, 'train&test': 0, 'valid&test': 0}；experiment 在各划分：{'experiments_by_split': {'train': [1, 2, 3], 'valid': [1, 2, 3], 'test': [1, 2, 3]}, 'shared_across_splits': [1, 2, 3]}

## 协议 B：随机 cycle 划分（seed 0）

| split | cycles | runs | item leak（run 复现于 train） |
|---|---:|---:|---:|
| train | 77,126 | 68 | — |
| valid | 9,641 | 68 | 100.0% |
| test | 9,641 | 68 | 100.0% |

seed0 run 重叠：{'train&valid': 68, 'train&test': 68, 'valid&test': 68}
10 个 seed 平均：test item leak 100.0%（range [1.0, 1.0]），test run leak 100.0%
