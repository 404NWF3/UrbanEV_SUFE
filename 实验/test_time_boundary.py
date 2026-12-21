"""Change future observations and ensure fixed-time model inputs and selections do not move."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from data import Panel
from metrics import alarm_list
from neural_head.train_head import BatchSource
from tree_exp.features_ext import ExtFeatures
from tree_exp.final_fusion import contributions


class BoundaryTest(unittest.TestCase):
    def test_inputs(self):
        panel = Panel()
        first = panel.bounds["test"][0]
        ids = np.arange(first * panel.nz, (first + 1) * panel.nz)

        def inputs():
            x, _ = ExtFeatures(panel).build(ids, {"base", "price", "vol_dur2"})
            src = BatchSource(panel, "cpu", prior_version="v2", use_ext=True)
            seq, time, _, prior, *_ = src.batch(ids)
            return x, seq.numpy(), time.numpy(), prior.numpy()

        expected = inputs()
        load = pd.read_csv

        def modified(path, *args, **kwargs):
            df = load(path, *args, **kwargs)
            if path.name in ("volume.csv", "duration.csv", "e_price.csv", "s_price.csv"):
                df.iloc[first:] = 999
            return df

        panel.r[first:] = 1
        panel.state[first:] = True
        panel.window_view = np.lib.stride_tricks.sliding_window_view(
            np.ascontiguousarray(panel.r.T, dtype=np.float32), 168, axis=1
        )
        with patch("pandas.read_csv", side_effect=modified):
            changed = inputs()
        for a, b in zip(expected, changed):
            np.testing.assert_array_equal(a, b)

    def test_scaler_split(self):
        panel = Panel()
        for fold, boundary in (("rolling", "2022-11-01"), ("dec", "2022-12-01")):
            start = panel.time.get_loc(pd.Timestamp(boundary))
            n = (start - 168) * panel.nz

            def fake_features(source, ids, groups, n=n):
                arr = (ids % 11).astype(np.float32)[:, None]
                arr[n:] = 500
                return arr, ["sentinel"]

            with patch.object(ExtFeatures, "build", fake_features):
                src = BatchSource(panel, "cpu", prior_version="v2", use_ext=True, ext_fit=fold)
            values = src.ext.numpy()[168:start]
            self.assertAlmostEqual(float(values.mean()), 0, places=5)
            self.assertAlmostEqual(float(values.std()), 1, places=5)

    def test_future_scores(self):
        rng = np.random.default_rng(24)
        refs = rng.normal(size=(2, 2000))
        scores = rng.normal(size=(2, 6600))
        blend = sum(contributions(*refs, *scores))
        scores[:, 275:] += 100
        changed = sum(contributions(*refs, *scores))
        np.testing.assert_array_equal(blend[:275], changed[:275])
        np.testing.assert_array_equal(
            alarm_list(blend, 275, hourly=True)[:275], alarm_list(changed, 275, hourly=True)[:275]
        )


if __name__ == "__main__":
    unittest.main()
