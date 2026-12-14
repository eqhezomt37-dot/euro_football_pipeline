"""Luna-4 边界测试：前向切分、候选 raw 对偶输出和 CatBoost 文件清理。"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from run_hparam_families import CANDIDATES, _fit_profiles, _prepare, inner_split


class HparamFamilyTests(unittest.TestCase):
    def test_inner_fold_is_forward_only(self):
        frame = pd.DataFrame({"rel_round": np.repeat(np.arange(1, 31), 2), "unit": 0.0})
        fit, valid = inner_split(frame, n_rounds=6)
        self.assertLess(fit["rel_round"].max(), valid["rel_round"].min())
        self.assertEqual(set(valid["rel_round"].unique()), set(range(25, 31)))

    def test_inner_fold_drops_labels_not_mature_at_validation_time(self):
        rounds = np.repeat(np.arange(1, 7), 2)
        kickoff = pd.date_range("2026-01-01", periods=len(rounds), freq="h", tz="UTC")
        decision = kickoff.copy()
        ready = pd.Series(kickoff - pd.Timedelta(minutes=10))
        ready.iloc[6] = kickoff[8] + pd.Timedelta(minutes=1)
        frame = pd.DataFrame({"rel_round": rounds, "unit": 0.0,
                              "kickoff_utc": kickoff, "decision_as_of_utc": decision,
                              "_label_ready_utc": ready})
        fit, valid = inner_split(frame, n_rounds=2)
        self.assertNotIn(6, fit.index)
        self.assertLess(pd.to_datetime(fit["_label_ready_utc"]).max(), valid["decision_as_of_utc"].min())

    def test_catboost_output_is_finite_antisymmetric_and_leaves_no_files(self):
        pair_ids = np.repeat(np.arange(40), 2)
        values = np.repeat(np.random.default_rng(4).normal(size=40), 2) * np.tile([1.0, -1.0], 40)
        frame = pd.DataFrame({"pair_id": pair_ids, "rel_round": np.repeat(np.arange(1, 41), 2),
                              "unit": values * 0.2, "f": values})
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                os.chdir(directory)
                X, _Xs, y, weights, targets = _prepare(frame, {"valid": frame}, ["f"], 41.0)
                result = _fit_profiles(X, y, weights, 42, targets)
                score = result["catboost_reg"]["valid"]
                self.assertTrue(np.isfinite(score).all())
                self.assertLess(np.max(np.abs(score[0::2] + score[1::2])), 1e-12)
                self.assertFalse(any(Path(directory).glob("catboost_info*")))
            finally:
                os.chdir(previous)

    def test_all_candidate_outputs_are_finite_and_pair_antisymmetric(self):
        pair_ids = np.repeat(np.arange(48), 2)
        values = np.repeat(np.random.default_rng(8).normal(size=48), 2) * np.tile([1.0, -1.0], 48)
        frame = pd.DataFrame({"pair_id": pair_ids, "rel_round": np.repeat(np.arange(1, 49), 2),
                              "unit": values * 0.1, "f": values})
        X, _Xs, y, weights, targets = _prepare(frame, {"valid": frame}, ["f"], 49.0)
        result = _fit_profiles(X, y, weights, 5, targets)
        self.assertEqual(set(result), set(CANDIDATES))
        for candidate in CANDIDATES:
            score = result[candidate]["valid"]
            self.assertTrue(np.isfinite(score).all())
            self.assertLess(np.max(np.abs(score[0::2] + score[1::2])), 1e-12)

    def test_production_resource_caps_and_no_huber_candidate(self):
        self.assertEqual(os.environ["OMP_NUM_THREADS"], "1")
        self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
        self.assertEqual(os.environ["MKL_NUM_THREADS"], "1")
        self.assertEqual(os.environ["NUMEXPR_NUM_THREADS"], "1")
        self.assertEqual(set(CANDIDATES), {"lgb_v33_default", "lgb_strong_reg", "lgb_depth4_reg", "catboost_reg"})


if __name__ == "__main__":
    unittest.main()
