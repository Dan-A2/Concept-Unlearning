"""Synthetic known-answer tests for the confound-regression estimators (experiments/recoverability/confound_regression.py)."""
import math

import numpy as np
import pandas as pd

from experiments.recoverability import confound_regression  # first: it patches scipy before statsmodels loads
import statsmodels.api as sm  # noqa: E402


def _toy(n_per=11, effect=0.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for k, m in enumerate(confound_regression.MODELS):
        cap = rng.uniform(0, 0.4, n_per)
        ppl = rng.uniform(0, 3, n_per)
        p = rng.normal(0, 1, n_per)
        y = 0.9 * cap - 0.05 * ppl + 0.1 * k + effect * p + rng.normal(0, 0.02, n_per)
        rows += [{"model": m, "capacity": c, "logppl_G": g, "P": q, "dAcc_RL": v}
                 for c, g, q, v in zip(cap, ppl, p, y)]
    return pd.DataFrame(rows)


def test_ppl_aggregations_known_values():
    agg = confound_regression.aggregate_ppl([10, 20, 40], [10, 10, 10])
    assert math.isclose(agg["mean_log"], math.log10(2), rel_tol=1e-12)        # mean of 0, .301, .602
    assert math.isclose(agg["log_mean"], math.log10(70 / 30), rel_tol=1e-12)
    assert math.isclose(agg["log_mean_ratio"], math.log10(7 / 3), rel_tol=1e-12)            # mean(1,2,4)
    agg = confound_regression.aggregate_ppl([10, 20], [5, 20])                                               # ratios 2, 1
    assert math.isclose(agg["log_mean_ratio"], math.log10(1.5), rel_tol=1e-12)
    assert math.isclose(agg["log_mean"], math.log10(30 / 25), rel_tol=1e-12)


def test_fit_recovers_coefficient_and_partial_r():
    d = _toy(effect=0.05)
    r = confound_regression.fit(d, ["capacity", "logppl_G"], True, "P", n_perm=500, seed=0)
    assert abs(r["coef"] - 0.05) < 0.01
    assert r["partial_r"] > 0.8 and r["p_perm"] == 1 / 501
    assert r["n"] == 44 and r["df_resid"] == 44 - 7
    # partial r equals the t-based formula from the non-robust fit
    X = confound_regression.design(d, ["capacity", "logppl_G"], True)
    full = sm.OLS(d.dAcc_RL, pd.concat([X, d[["P"]]], axis=1)).fit()
    t = full.tvalues["P"]
    assert math.isclose(r["partial_r"], t / math.sqrt(t * t + full.df_resid), rel_tol=1e-9)


def test_null_predictor_not_significant():
    r = confound_regression.fit(_toy(effect=0.0, seed=3), ["capacity", "logppl_G"], True, "P", n_perm=2000, seed=0)
    assert r["p_perm"] > 0.05 and abs(r["dR2"]) < 0.05


def test_hc3_matches_manual_sandwich():
    d = _toy(effect=0.02, seed=5)
    r = confound_regression.fit(d, ["capacity", "logppl_G"], True, "P", n_perm=10, seed=0)
    X = pd.concat([confound_regression.design(d, ["capacity", "logppl_G"], True), d[["P"]]], axis=1).to_numpy(float)
    y = d.dAcc_RL.to_numpy(float)
    XtXi = np.linalg.inv(X.T @ X)
    e = y - X @ (XtXi @ X.T @ y)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    V = XtXi @ (X.T * (e / (1 - h)) ** 2) @ X @ XtXi
    assert math.isclose(r["se_hc3"], math.sqrt(V[-1, -1]), rel_tol=1e-8)


def test_within_group_permutation_keeps_groups():
    p = np.arange(12, dtype=float)
    g = np.repeat(["a", "b", "c"], 4)
    P = confound_regression.within_group_perms(p, g, 50, seed=0)
    for k in "abc":
        idx = g == k
        assert all(sorted(P[idx, b]) == sorted(p[idx]) for b in range(50))
    assert not np.all(P == p[:, None])


def test_rank_transform_is_invariant_to_monotone_maps():
    d = _toy(effect=0.05, seed=7)
    d2 = d.copy()
    d2["P"] = np.exp(d2["P"])
    r1 = confound_regression.fit(d, ["capacity", "logppl_G"], True, "P", 100, 0, rank=True)
    r2 = confound_regression.fit(d2, ["capacity", "logppl_G"], True, "P", 100, 0, rank=True)
    assert math.isclose(r1["partial_r"], r2["partial_r"], rel_tol=1e-12)
