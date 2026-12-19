# Reproduction and training notes

[Overview](../README.md) · [Analysis tables](../data/README.md) · [Distance calculation](../frbnnpu/physics.py) · [Training code](../frbnnpu/train.py)

## What each comparison measures

| Inputs and model | Final π | Training AUC | Test AUC | Test recall | Unlabeled test rows above threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original features, archived paper model | 0.466987 | 0.9163 | 0.7873 | 27/32 | 1,659 |
| Original features, retrained control | 0.486305 | 0.9169 | 0.7878 | 25/32 | 1,080 |
| Updated features, retrained model | 0.499738 | 0.8645 | 0.7542 | 25/32 | 1,166 |

The first row reproduces the reported experiment using the [archived checkpoint](../models/paper/metadata.json). The original seed, stopping epoch and per-run penalty setting were unavailable. The two retrained models share seed 20261218, 5,000 epochs, 15,000 updates and the same optimization settings. This single paired run illustrates sensitivity. Its variation cannot establish an uncertainty interval or the population fraction of repeating FRBs.

## Distance audit

The original processing block used its final redshift to scale the entire vector of transverse comoving distances. For a fixed redshift vector, the analytical change in log energy and log luminosity is

$$
\delta_i = 2\log_{10}\left(\frac{1+z_i}{1+z_{\mathrm{last}}}\right).
$$

Log brightness temperature changes by $-\delta_i$. The median absolute change is 0.155 dex in Catalog 2 and the maximum is 1.022 dex. The regression tests compare this identity with direct calculations in each processing block, reverse the row order and process rows individually.

Run `python -m frbnnpu audit` to keep all network weights fixed. In `results/audit/`, `fixed_weights.csv` reports the aggregate comparison. The other CSVs include per-row redshifts, shifts in dex, scores and classification switches.

- `paper` reads the archived inputs.
- `distance_only` recomputes energy, luminosity and brightness temperature with per-source distances at the archived redshifts. It preserves the original width and Q. The full-sample matrix changes from [[1268, 1922], [9, 71]] to [[1263, 1927], [9, 71]]. Fifty-five classifications switch in total, with a net increase of five high-score sources.
- `corrected` in this audit additionally inverts the DM relation and recomputes all features. The separate `python -m frbnnpu corrected` command also switches to the retrained weights.

The revised DM calculation uses the NE2001 excess DM directly, subtracting no additional Galactic disk term. It solves $\mathrm{DM}_{\rm exc}=30+70/(1+z)+\mathrm{DM}_{\rm IGM}(z)$ by quadrature and a bracketed root solver. The constants and units are defined in [physics.py](../frbnnpu/physics.py). The paper’s minimum redshift of 0.002248 applies to all smaller solutions, including nonpositive ones. The output flags 10 training and 54 full-sample rows at this floor. The assumed host and halo contributions remain fixed. The redshifts and derived quantities carry systematic uncertainty.

## Training

Use a separate environment for the TensorFlow code. These are the Linux CPU commands for the environment used to create the bundled runs. The main replay only needs the Python 3.12 dependencies in the README.

```bash
conda create -n frb-train python=3.7.16 pip
conda activate frb-train
python -m pip install -r requirements-train.txt
python -m frbnnpu.train --mode corrected --out runs/updated
python -m frbnnpu.train --mode paper --out runs/control
python -m frbnnpu run --run runs/updated --no-figures
python -m frbnnpu run --run runs/control --no-figures
python -m unittest discover -s tests -v
```

Each run requires a new output directory and saves `model.npz`, `run.json` and `history.csv`. To check the workflow quickly, add `--epochs 2` and choose a fresh directory. The bundled [control](../models/control/run.json) and [updated run](../models/corrected/run.json) provide complete training histories. Differences in TensorFlow, hardware and numeric libraries can change training trajectories.

The network consumes linear rest-frame width in ms, log₁₀ energy, log₁₀ luminosity, log₁₀ brightness temperature and Q, in that order. Three ReLU layers have 128, 64 and 32 units. Dropout at rate 0.3 follows the last two hidden layers. A sigmoid produces the score.

Positive and unlabeled rows are shuffled separately with buffer size 100 and batched in groups of 18. TensorFlow Dataset.zip pairs only three batches per epoch, with positive batch sizes 18, 18 and 1. Consequently each epoch consumes 54 unlabeled examples. Limited shuffling and early truncation exclude late rows in the original ordering. Preserve the row order for replication. Future studies should evaluate complete unlabeled coverage and repeated seeds.

### Prior update and loss

The prior starts at 0.1. The stored trainable parameter is $a=\log[\pi/(1-\pi)]$, with $\pi=\mathrm{sigmoid}(a)$. Adam updates the network and $a$ together at learning rate 0.001, using $\partial L/\partial a=\pi(1-\pi)\partial L/\partial\pi$. The code stops after a mean batch loss below 0.001 or at the epoch limit. There is no separate stopping condition for π.

The archived training function adds a soft penalty to the [nnPU risk](https://arxiv.org/abs/1703.00593) printed in the paper. For the supplied retraining runs,

$$
L=\pi R_P^+ + \max(0,R_U^- - \pi R_P^-) + [\max(0,0.6-S)]^2,
\qquad S=\frac{\pi\,\overline p_P}{\overline p_U+10^{-6}}.
$$

Each risk is mean binary cross-entropy on the indicated batch with target 1 or 0. The bars denote mean predicted scores. The threshold 0.6 acts on a surrogate score ratio. Its value comes from the archived training function’s default. The learned π depends on this objective and the sampling scheme.

## Files and validation

- `models/*/model.npz` contains four dense kernel/bias pairs `w0` through `w7` and the saved scalar `pi`. The paper arrays are the unmodified float32 weights extracted from the TensorFlow SavedModel. The separate prior record was paired by experiment identifier. No optimizer state is needed for inference.
- `results/<mode>/` contains source tables, the training ROC coordinates, missed known repeaters and `metrics.json`. Matrix rows follow unlabeled, confirmed. Columns follow low, high. Float32 sigmoid saturation can create slightly different tied ranks across libraries.
- `figures/` contains reconstructed PDFs and PNGs for distributions, ROC, two count matrices, feature importance, Q versus width and the density of their product. The plotting style and PU labels have been updated. Feature attribution uses the DeepLIFT rescale rule for dense layers with elementwise nonlinearities, averaging over all 3,270 reference rows as in the original DeepExplainer call. The implementation checks per-source additivity and the five mean absolute attributions against Figure 5.
- `sha256sum --check SHA256SUMS` verifies the input tables and model artifacts on Linux. The two optional TensorFlow tests check the prior gradient and compare the portable forward pass against Keras. The remaining tests run without TensorFlow.
