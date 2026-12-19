"""Optional TensorFlow training. The frozen reference files are never overwritten."""
import argparse
import csv
import json
import os
import platform
from pathlib import Path

for key in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf

from . import FEATURES, ROOT
from .data import inputs, load, prepare


def network():
    layers = tf.keras.layers
    return tf.keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])


def loss(p, u, pi, tau=0.6):
    bce = tf.keras.losses.binary_crossentropy
    pos = tf.reduce_mean(bce(tf.ones_like(p), p))
    neg_p = tf.reduce_mean(bce(tf.zeros_like(p), p))
    neg_u = tf.reduce_mean(bce(tf.zeros_like(u), u))
    risk = pi * pos + tf.maximum(neg_u - pi * neg_p, 0.0)
    proxy = pi * tf.reduce_mean(p) / (tf.reduce_mean(u) + 1e-6)
    return risk + tf.square(tf.maximum(0.0, tau - proxy))


def train(mode, out, epochs, seed):
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    rows = prepare(load("train"), mode)
    x = inputs(rows)
    tf.keras.utils.set_random_seed(seed)
    model = network()
    opt = tf.keras.optimizers.Adam()
    initial = 0.1
    a = tf.Variable(tf.math.log(initial / (1 - initial)), trainable=True, name="pi_logit")
    variables = model.trainable_variables + [a]

    # Preserve the original pairing. Each epoch ends as soon as P runs out.
    def batches(label):
        values = x[rows.label.to_numpy() == label]
        return tf.data.Dataset.from_tensor_slices(values).shuffle(100).batch(18)

    pairs = tf.data.Dataset.zip((batches(1), batches(0)))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "mean_loss", "pi"])
        for epoch in range(1, epochs + 1):
            losses = []
            for p, u in pairs:
                with tf.GradientTape() as tape:
                    pi = tf.sigmoid(a)
                    total = loss(model(p, training=True), model(u, training=True), pi)
                gradients = tape.gradient(total, variables)
                opt.apply_gradients(zip(gradients, variables))
                losses.append(total.numpy())
            value = float(tf.sigmoid(a))
            avg = float(np.mean(losses))
            if not np.isfinite(avg + value):
                raise FloatingPointError("Nonfinite training result")
            writer.writerow([epoch, avg, value])
            if epoch == 1 or epoch % 500 == 0 or epoch == epochs or avg < 0.001:
                print(f"epoch={epoch} loss={avg:.7g} pi={value:.8f}", flush=True)
                f.flush()
            if avg < 0.001:
                break
    arrays = {"w" + str(i): w for i, w in enumerate(model.get_weights())}
    np.savez_compressed(out / "model.npz", **arrays, pi=value)
    info = dict(mode=mode, seed=seed, epochs_requested=epochs, epochs_run=epoch,
                pi_initial=initial, pi_final=value, loss_final=avg,
                loss_threshold=0.001, tau=0.6, penalty_weight=1, learning_rate=0.001,
                batch_size=18, shuffle_buffer=100, optimizer="Adam",
                steps=int(opt.iterations.numpy()), features=FEATURES, tensorflow=tf.__version__,
                numpy=np.__version__, python=platform.python_version())
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("Saved training run to", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("paper", "corrected"), default="corrected")
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--out", type=Path, help="New directory for this run")
    args = parser.parse_args()
    target = args.out or ROOT / "runs" / f"{args.mode}-{args.seed}-{args.epochs}"
    train(args.mode, target, args.epochs, args.seed)
