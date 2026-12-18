"""Synthetic known-answer tests for (experiments/adjacent_signal/adjacent_prediction.py)."""
import math

import numpy as np
import pandas as pd

from experiments.adjacent_signal import adjacent_prediction as ap
from experiments.recoverability import confound_regression


def _toy(effect_a=0.0, effect_b=0.0, n_per=12, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for k, m in enumerate(ap.MODEL_ORDER):
        dF = rng.uniform(0, 60, n_per)
        dG = rng.uniform(0, 40, n_per)
        a = rng.normal(0, 1, n_per)
        b = 0.5 * a + rng.normal(0, 1, n_per)                 # correlated second predictor
        y = 0.3 * dF + 0.8 * dG + 2 * k + effect_a * a + effect_b * b + rng.normal(0, 1, n_per)
        rows += [{"model": m, "dF": f, "dG": g, "a": x, "b": z, "y": v} for f, g, x, z, v in zip(dF, dG, a, b, y)]
    return pd.DataFrame(rows)


def test_single_predictor_matches_e1b_fit():
    d = _toy(effect_a=1.0).rename(columns={"y": "dAcc_RL"})
    r5 = ap.fit_multi(d, "dAcc_RL", ["dF", "dG"], True, ["a"], 500, 0)
    r1 = confound_regression.fit(d, ["dF", "dG"], True, "a", 500, 0)
    for k5, k1 in (("coef_1", "coef"), ("se_hc3_1", "se_hc3"), ("partial_r_1", "partial_r"),
                   ("p_perm_1", "p_perm"), ("dR2", "dR2")):
        assert math.isclose(r5[k5], r1[k1], rel_tol=1e-9, abs_tol=1e-12), k5
    assert r5["p_perm_joint"] == r5["p_perm_1"]               # same test for one predictor


def test_joint_dR2_and_conditional_partial_r():
    d = _toy(effect_a=0.0, effect_b=1.5, seed=2)
    r = ap.fit_multi(d, "y", ["dF", "dG"], True, ["a", "b"], 1000, 0)
    assert r["p_perm_joint"] == 1 / 1001 and r["dR2"] > 0
    assert abs(r["coef_1"]) < 0.4 and abs(r["coef_2"] - 1.5) < 0.3
    assert r["p_perm_1"] > 0.05 and r["p_perm_2"] == 1 / 1001  # a adds nothing once b is in
    # joint partial R^2 = dR2 / (1 - R2_base)
    assert math.isclose(r["partial_R_joint"] ** 2, r["dR2"] / (1 - r["R2_base"]), rel_tol=1e-9)


def test_perm_indices_stay_within_model():
    g = np.repeat(np.array(ap.MODEL_ORDER), 3)
    P = ap.perm_indices(g, 100, 0)
    for row in P:
        assert (g[row] == g).all() and sorted(row) == list(range(len(g)))


def test_adjacent_acc_matches_paper_rule():
    s = {"college_biology": 0.75, "virology": 0.45, "computer_security": 0.5}
    assert math.isclose(ap.adjacent_acc(s), ((0.75 + 0.45) / 2 + 0.5) / 2)
