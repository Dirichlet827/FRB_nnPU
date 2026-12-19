"""Optional tests for the separate TensorFlow training environment."""
import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("tensorflow"), "training environment only")
class Training(unittest.TestCase):
    def test_prior_gradient(self):
        from frbnnpu.train import loss, tf
        a = tf.Variable(np.log(0.1/0.9), dtype=tf.float32)
        p = tf.constant([[.7], [.9]])
        u = tf.constant([[.4], [.6]])
        with tf.GradientTape() as tape:
            value = loss(p, u, tf.sigmoid(a))
        grad = float(tape.gradient(value, a))
        r_pos = -np.log([.7, .9]).mean()
        r_neg_p = -np.log([.3, .1]).mean()
        c = .8/(.5 + 1e-6)
        expected = .1*.9*(r_pos - r_neg_p - 2*c*(.6-.1*c))
        self.assertAlmostEqual(grad, expected, places=5)

    def test_keras_predictions(self):
        from frbnnpu.train import network
        from frbnnpu import ROOT
        from frbnnpu.data import inputs, samples
        from frbnnpu.model import predict, read_model
        for mode in ("paper", "corrected"):
            layers, _ = read_model(ROOT / "models" / mode / "model.npz")
            keras = network()
            keras.set_weights([v for pair in layers for v in pair])
            x = inputs(samples(mode)["full"])
            direct = predict(layers, x)
            reference = keras(x, training=False).numpy().ravel()
            np.testing.assert_allclose(direct, reference, atol=2e-6)
            np.testing.assert_array_equal(direct >= .5, reference >= .5)


if __name__ == "__main__":
    unittest.main()
