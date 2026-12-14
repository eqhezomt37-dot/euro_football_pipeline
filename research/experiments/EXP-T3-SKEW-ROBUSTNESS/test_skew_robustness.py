"""Luna-3 实验变换边界与防泄漏不变量测试。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import run_skew_robustness as exp


class SkewRobustnessTests(unittest.TestCase):
    def setUp(self):
        self.pairs = pd.DataFrame({
            "match_id": [1, 1, 2, 2],
            "pair_id": ["a", "a", "b", "b"],
            "mkt_water_skew": [0.12, -0.12, 0.08, -0.08],
        })

    def test_jitter_is_strictly_antisymmetric_and_input_is_unchanged(self):
        original = self.pairs.copy(deep=True)
        changed = exp.apply_antisym_jitter(self.pairs, 0.035, 42)
        sums = changed.groupby(["match_id", "pair_id"], sort=False)["mkt_water_skew"].sum().to_numpy()
        np.testing.assert_allclose(sums, np.zeros(2), atol=1e-12, rtol=0.0)
        pd.testing.assert_frame_equal(self.pairs, original)
        pd.testing.assert_frame_equal(changed, exp.apply_antisym_jitter(self.pairs, 0.035, 42))

    def test_jitter_does_not_mutate_validation_frame(self):
        train = self.pairs.copy(deep=True)
        valid = self.pairs.copy(deep=True)
        before = valid.copy(deep=True)
        exp.apply_antisym_jitter(train, 0.020, 2024)
        pd.testing.assert_frame_equal(valid, before)

    def test_validation_shift_is_antisymmetric_and_survives_pair_difference(self):
        shifted = exp.apply_pair_shift(self.pairs, 0.015)
        before = self.pairs.groupby("pair_id", sort=False)["mkt_water_skew"].apply(lambda x: x.iloc[0] - x.iloc[1])
        after = shifted.groupby("pair_id", sort=False)["mkt_water_skew"].apply(lambda x: x.iloc[0] - x.iloc[1])
        np.testing.assert_allclose(after.to_numpy() - before.to_numpy(), np.full(2, 0.030), atol=1e-12)
        sums = shifted.groupby("pair_id", sort=False)["mkt_water_skew"].sum().to_numpy()
        np.testing.assert_allclose(sums, np.zeros(2), atol=1e-12)

    def test_scale_is_applied_after_standardization_at_half_strength(self):
        base = StandardScaler().fit(np.array([[0.0, 1.0], [1.0, 3.0], [2.0, 6.0]]))
        scaler = exp._ScaledScaler(base, 1, 0.5)
        raw = np.array([[1.0, 4.0], [2.0, 5.0]])
        result = scaler.transform(raw)
        expected = base.transform(raw)
        expected[:, 1] *= 0.5
        np.testing.assert_allclose(result, expected, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(result[:, 0], base.transform(raw)[:, 0], atol=0.0, rtol=0.0)

    def test_drop_variant_removes_only_skew_feature(self):
        cols = ("form", "mkt_water_skew", "water_edge_eff")
        domains = {"goal": ["form", "mkt_water_skew"], "card": ["water_edge_eff"]}
        wrapped = exp._feature_without_skew(lambda _: (cols, domains))
        new_cols, new_domains = wrapped("V3_3_LIVE_CLEAN")
        self.assertEqual(new_cols, ("form", "water_edge_eff"))
        self.assertEqual(new_domains, {"goal": ["form"], "card": ["water_edge_eff"]})
        self.assertEqual(cols, ("form", "mkt_water_skew", "water_edge_eff"))

    def test_config_matrix_is_exact(self):
        self.assertEqual([item["name"] for item in exp.CONFIGS], [
            "S0_ref", "S1_nojitter", "S2_jit_020", "S3_jit_035", "S4_scale_050", "S5_drop_skew",
        ])
        self.assertEqual([item["sigma"] for item in exp.CONFIGS], [0.008, 0.0, 0.020, 0.035, 0.015, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
