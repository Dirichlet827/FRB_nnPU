# 基于正例与未标注样本学习的 CHIME/FRB 分类

[English](README.md) · [论文](https://doi.org/10.3847/1538-4357/ae4de6) · [数据来源](data/README.md) · [训练和核查细节](docs/methods.md)

本工程复现 Tang & Liu (2026, ApJ, 1000, 181) 的分类结果。模型从已确认重复源和未标注样本中学习，判断源在 CHIME 观测条件下表现出重复暴特征的可能性。

> **最新版与论文的差异**  
> 原程序在 `for z in redshift` 循环中逐源计算了横向共动距离 $D_M$，但循环结束后的两行代码沿用了最后一个源的红移。[最新版](frbnnpu/physics.py#L43) 改为逐源换算 $D_{L,i}=(1+z_i)D_{M,i}$ 和 $D_{A,i}=D_{M,i}/(1+z_i)$，因此能量、光度和亮温会有所变化。保留论文权重和原红移，仅修正距离换算，3,270 个源中有 55 个跨过 0.5 分类阈值。`paper` 用于复现论文，`corrected` 还从 DM 重算红移，并使用重新训练的模型。

## 快速运行

在本目录打开终端，使用 Python 3.12。工程已包含所需样本和模型权重，普通 CPU 即可运行。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m frbnnpu paper
```

Windows PowerShell 用户可用 `.venv\Scripts\Activate.ps1` 激活环境。结果保存在 `results/paper/`，包括七组图、逐源预测表、漏判名单和分类指标。

![论文训练集 ROC 和全样本特征重要性](docs/overview.png)

| 目的 | 命令 |
| --- | --- |
| 复现已发表结果 | `python -m frbnnpu paper` |
| 运行修正后的分析 | `python -m frbnnpu corrected` |
| 固定论文权重，单独检查距离修正的影响 | `python -m frbnnpu audit` |
| 生成所有结果和对照表 | `python -m frbnnpu all` |
| 跳过绘图和特征归因，快速核对数值 | `python -m frbnnpu all --no-figures` |
| 运行回归测试 | `python -m unittest discover -s tests -v` |

## 如何核对结果

论文归档模型保存的 π 为 **0.466987**，训练集 AUC 为 **0.91634**。预测分数 ≥ 0.5 的源归入高分组。

| 样本 | 行数 | 未标注低分 / 高分 | 已知重复低分 / 高分 | 已知重复源召回率 |
| --- | ---: | ---: | ---: | ---: |
| 训练集 | 519 | 155 / 327 | 0 / 37 | 37/37 |
| 测试集 | 2,769 | 1,078 / 1,659 | 5 / 27 | 27/32 |
| 全样本 | 3,270 | 1,268 / 1,922 | 9 / 71 | 71/80 |

未标注样本中可能包含尚未确认的重复源，因此 27/32 和 71/80 表示已知重复源的召回率。运行 `all` 后，`results/comparison.csv` 汇总三个模型的结果，`results/audit/fixed_weights.csv` 单独给出固定论文权重时的变化。

论文训练时的随机种子未留存。精确核对论文数字请加载归档权重。需要从头训练时，请按[训练说明](docs/methods.md#training)另建环境。引用本工作时，请同时注明[论文](https://doi.org/10.3847/1538-4357/ae4de6)与 [CHIME/FRB 数据来源](data/README.md)。
