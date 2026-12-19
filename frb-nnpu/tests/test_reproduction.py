"""Regression tests for units, order independence, paper counts and corrected inputs."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from frbnnpu import ROOT
from frbnnpu.data import inputs, load, prepare, samples
from frbnnpu.evaluate import classify, evaluate, roc
from frbnnpu.model import deep_attributions, predict, read_model
from frbnnpu.physics import Z_MIN, derive, distances, excess_dm, redshift


class Distances(unittest.TestCase):
    def test_one_factor_per_source(self):
        z = np.array([0.1, 0.5, 1.8])
        dm, dl, da = distances(z)
        np.testing.assert_allclose(dl, (1+z)*dm, rtol=1e-12)
        np.testing.assert_allclose(da, dm/(1+z), rtol=1e-12)
        np.testing.assert_allclose(dl, da*(1+z)**2, rtol=1e-12)

    def test_order_independent(self):
        obs = load("train").iloc[[0, 104, 482, 490, 515]]
        expected = prepare(obs, "corrected")
        reverse = prepare(obs.iloc[::-1], "corrected").loc[obs.index]
        pd.testing.assert_frame_equal(expected, reverse)
        for idx in obs.index:
            pd.testing.assert_frame_equal(expected.loc[[idx]], prepare(obs.loc[[idx]], "corrected"))

    def test_dm(self):
        for z in [0.001, Z_MIN, .05, .6, 2.5]:
            self.assertAlmostEqual(redshift(excess_dm(z)), max(z, Z_MIN), places=9)
        self.assertEqual(redshift(50), Z_MIN)
        with self.assertRaises(ValueError):
            redshift(np.nan)
        with self.assertRaises(ValueError):
            distances([0.1, -0.5])
        with self.assertRaises(ValueError):
            derive(load("train"), [0.2])

    def test_sign_and_size_of_distance_fix(self):
        # Independent analytical prediction using the stored last z of each old processing block.
        for table in ("train", "catalog2"):
            raw = load(table)
            fixed = prepare(raw, "distance_only")
            for _, obs in raw.groupby("origin", sort=False):
                delta = 2 * np.log10((1+obs.paper_z)/(1+obs.paper_z.iloc[-1]))
                for field, sign in [("log_energy", 1), ("log_luminosity", 1), ("log_tb", -1)]:
                    np.testing.assert_allclose(fixed.loc[obs.index, field] - obs["paper_"+field],
                                               sign*delta, atol=2e-7, rtol=0)

    def test_floor_and_new_repeaters(self):
        d = samples("corrected")
        self.assertEqual(int(d["full"].at_z_floor.sum()), 54)
        self.assertEqual(int(d["train"].at_z_floor.sum()), 10)
        group = d["train"].query("origin == 'repeaters2023'")
        self.assertEqual(len(group), 19)
        self.assertTrue((group.z > Z_MIN).all())
        self.assertEqual(group.z.nunique(), 19)


class Replay(unittest.TestCase):
    def test_ties(self):
        _, auc = roc([1, 0, 0, 1], np.array([1., .5, .5, .5]))
        self.assertAlmostEqual(auc, .75)

    def test_split_and_metrics(self):
        data = samples("paper")
        self.assertEqual(data["train"].tns_name.nunique(), 513)
        self.assertFalse(set(data["train"].tns_name) & set(data["test"].tns_name))
        with TemporaryDirectory() as tmp:
            result = evaluate("paper", Path(tmp), figures=False)
            self.assertEqual(result["samples"]["test"]["counts"], [1078, 1659, 5, 27])
            self.assertEqual(result["samples"]["full"]["counts"], [1268, 1922, 9, 71])
            self.assertEqual(len(pd.read_csv(Path(tmp) / "missed_repeaters.csv")), 9)
            self.assertEqual(round(result["pi"], 2), .47)

    def test_corrected_reference(self):
        layers, pi = read_model(ROOT / "models" / "corrected" / "model.npz")
        meta = json.loads((ROOT / "models" / "corrected" / "run.json").read_text())
        history = pd.read_csv(ROOT / "models" / "corrected" / "history.csv")
        self.assertEqual(len(history), meta["epochs_run"])
        self.assertAlmostEqual(pi, history.pi.iloc[-1])
        self.assertAlmostEqual(pi, meta["pi_final"])
        self.assertEqual(meta["steps"], len(history)*3)
        _, _, summary = classify(samples("corrected")["test"], layers)
        self.assertEqual(summary["counts"], [1571, 1166, 7, 25])

    def test_matched_seed(self):
        configs = [json.loads((ROOT / "models" / key / "run.json").read_text())
                   for key in ("control", "corrected")]
        self.assertEqual([c["mode"] for c in configs], ["paper", "corrected"])
        for field in ("seed", "epochs_run", "tau", "shuffle_buffer", "batch_size", "pi_initial"):
            self.assertEqual(configs[0][field], configs[1][field])
        layers, pi = read_model(ROOT / "models" / "control" / "model.npz")
        self.assertAlmostEqual(configs[0]["pi_final"], pi)
        _, _, metrics = classify(samples("paper")["test"], layers)
        self.assertEqual(metrics["counts"], [1657, 1080, 7, 25])

    def test_explanations_add_up(self):
        layers, _ = read_model(ROOT / "models" / "paper" / "model.npz")
        x = inputs(samples("paper")["full"].iloc[::170]).astype(float)
        phi = deep_attributions(layers, x)
        score = predict(layers, x)
        np.testing.assert_allclose(phi.sum(axis=1), score - score.mean(), atol=1e-8)


if __name__ == "__main__":
    unittest.main()
