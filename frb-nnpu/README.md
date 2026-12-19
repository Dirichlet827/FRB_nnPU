# CHIME/FRB classification with positive–unlabeled learning

[中文说明](README.zh-CN.md) · [Paper](https://doi.org/10.3847/1538-4357/ae4de6) · [Data](data/README.md) · [Training and checks](docs/methods.md)

This repository reproduces the analysis in **Tang & Liu (2026), The Astrophysical Journal, 1000, 181**. A neural network learns from confirmed repeaters and unlabeled sources. The classification describes repeater-like behavior under CHIME observing conditions.

> **Distance correction in the current code**  
> The original loop calculated the transverse comoving distance for each source. The next two lines reused the last redshift in the loop when converting to luminosity and angular diameter distances. The [updated code](frbnnpu/physics.py#L43) applies each source’s own redshift, $D_{L,i}=(1+z_i)D_{M,i}$ and $D_{A,i}=D_{M,i}/(1+z_i)$. This changes the inferred energy, luminosity and brightness temperature. With the published weights and redshifts held fixed, 55 of 3,270 classifications change at the 0.5 threshold. Use `paper` for the published numbers and `corrected` for the updated analysis, which also recomputes DM redshifts and uses a retrained model.

## Quick start

From the repository root, use Python 3.12 in a fresh environment. The selected data and weights are included. A CPU is sufficient.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m frbnnpu paper
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The replay checks the paper’s training AUC, classification counts and feature importance. It writes figures, source-level scores and metrics under `results/paper/`.

![Training ROC and feature importance reproduced from the archived network](docs/overview.png)

| Goal | Command |
| --- | --- |
| Reproduce the paper figures and tables | `python -m frbnnpu paper` |
| Evaluate the updated model on corrected inputs | `python -m frbnnpu corrected` |
| Isolate the distance correction at fixed weights | `python -m frbnnpu audit` |
| Compare all three models and run the audit | `python -m frbnnpu all` |
| Check results quickly without plots or attributions | `python -m frbnnpu all --no-figures` |
| Run regression tests | `python -m unittest discover -s tests -v` |

## Published checkpoint

The archived prior is **π = 0.466987** and the training ROC AUC is **0.91634**. A score of at least 0.5 defines a high-score prediction.

| Sample | Rows | Unlabeled low / high | Confirmed low / high | Confirmed-repeater recall |
| --- | ---: | ---: | ---: | ---: |
| Training | 519 | 155 / 327 | 0 / 37 | 37/37 |
| Test | 2,769 | 1,078 / 1,659 | 5 / 27 | 27/32 |
| Full | 3,270 | 1,268 / 1,922 | 9 / 71 | 71/80 |

Unlabeled sources may repeat. The fractions above measure recovery of confirmed repeaters. True precision cannot be inferred from these labels alone.

The `all` command writes `results/comparison.csv`, `results/audit/fixed_weights.csv` and separate folders for each model. See [methods and training](docs/methods.md) for the matched-seed comparison, the π update and the scope of reproducibility. For scientific use, cite the [paper](https://doi.org/10.3847/1538-4357/ae4de6) and [CHIME/FRB releases](data/README.md).
