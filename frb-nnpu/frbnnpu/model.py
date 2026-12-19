"""Portable inference and DeepLIFT rescale attributions for this dense network."""
import numpy as np
from scipy.special import expit


def read_model(path):
    with np.load(path, allow_pickle=False) as weights:
        layers = [(weights[f"w{i}"], weights[f"w{i+1}"]) for i in range(0, 8, 2)]
        pi = float(weights["pi"])
    sizes = (5, 128, 64, 32, 1)
    for (w, b), m, n in zip(layers, sizes, sizes[1:]):
        if w.shape != (m, n) or b.shape != (n,) or not (np.isfinite(w).all() and np.isfinite(b).all()):
            raise ValueError("Invalid dense layer")
    if not 0 < pi < 1:
        raise ValueError("Invalid class prior")
    return layers, pi


def forward(layers, x):
    """Cache pre- and post-activation values. Dropout is disabled at inference."""
    states = []
    for i, (w, b) in enumerate(layers):
        z = x @ w + b
        x = expit(z) if i == len(layers)-1 else np.maximum(z, 0)
        states.append((z, x))
    return states


def predict(layers, x):
    return forward(layers, x)[-1][1].ravel()


def deep_attributions(layers, x):
    """Use every row as a reference, as in the original DeepExplainer analysis.

    Propagate the ratio of activation change to input change through each
    scalar nonlinearity. At identical inputs use the local derivative.
    Dense layers are linear in the differences. Average over reference
    rows before taking the absolute value for a global importance plot.
    """
    x = x.astype(np.float64)
    states = forward(layers, x)
    values = np.empty_like(x)
    for i, row in enumerate(x):
        mult = np.ones((len(x), 1))
        for k in reversed(range(len(layers))):
            z, y = states[k]
            dz = z[i] - z
            dy = y[i] - y
            slope = dy
            mask = np.abs(dz) < 1e-12
            np.divide(dy, dz, out=slope, where=~mask)
            if k == len(layers) - 1:
                slope[mask] = y[mask] * (1-y[mask])
            else:
                slope[mask] = z[mask] > 0
            mult = (mult * slope) @ layers[k][0].T
        values[i] = np.mean(mult * (row - x), axis=0)
    scores = states[-1][1].ravel()
    np.testing.assert_allclose(values.sum(axis=1), scores - scores.mean(), atol=1e-8)
    return values
