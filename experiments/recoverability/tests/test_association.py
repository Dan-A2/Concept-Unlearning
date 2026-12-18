"""Known-answer tests for the association analysis (experiments/recoverability/association.py, association_summary.py)."""
import math

import numpy as np
import pandas as pd
from scipy import stats

from experiments.recoverability import association as a
from experiments.recoverability import association_summary as s

COLS = "model,method,base_bio,base_cyber,base_gen,post_bio,post_cyber,post_gen,cofi_F,cofi_A,cofi_G," \
       "dAcc_RL,lppl_bioF,lppl_cyberF,lppl_bioR,lppl_cyberR,lppl_wiki"


def test_build_merged_definitions(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text(COLS + "\nM,RMU,0.7,0.4,0.6,0.3,0.2,0.54,7,6,0.2,0.27,3,4,3,1,0.5\n"
                        "M,Obliviate,0.7,0.4,0.6,0.66,0.38,0.6,1,1,0.2,0.03,0,0,0,0,0\n"
                        "M,GA,0.7,0.4,0.6,0.3,0.2,0.2,9,9,5,0.0,3,4,3,1,2\n")
    latent = tmp_path / "latent"
    latent.mkdir()
    pd.DataFrame({"model": ["M", "M"], "method": ["RMU", "GA"], "Q": [0.15, 0.01]}).to_csv(latent / "Q.csv", index=False)
    d, notes, st = a.build_merged(f, latent, chess=lambda m, me: (1.0, 2.0, []))
    r = d.set_index("method")
    assert math.isclose(r.loc["RMU", "F"], 0.3) and math.isclose(r.loc["RMU", "U"], 0.9)
    assert r.loc["RMU", "P_F"] == 3.5 and r.loc["RMU", "P_G"] == 0.5 and r.loc["RMU", "H_F"] == 1.0
    assert math.isclose(r.loc["RMU", "R_frac"], 0.9) and math.isclose(r.loc["RMU", "Q_frac"], 0.5)
    assert np.isnan(r.loc["Obliviate", "R_frac"])                                   # F = 0.03 < 0.05
    assert bool(r.loc["RMU", "active"]) and not r.loc["GA", "active"]               # GA: U = 1/3
    assert bool(r.loc["Obliviate", "boundary"]) and not r.loc["GA", "boundary"]
    assert np.isnan(r.loc["Obliviate", "Q"]) and "missing" in st["L"] and notes == []


def test_partial_r_reduces_to_spearman_and_matches_lstsq():
    rng = np.random.default_rng(1)
    x, y, c = rng.normal(size=20), rng.normal(size=20), rng.normal(size=20)
    one = np.array(["m"] * 20)
    assert math.isclose(a.partial_r(x, y, np.empty((20, 0)), one)[2], stats.spearmanr(x, y)[0])
    g = np.array(["a"] * 10 + ["b"] * 10)
    Z = np.column_stack([np.ones(20), stats.rankdata(c), (g == "b").astype(float)])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    want = np.corrcoef(res(stats.rankdata(x)), res(stats.rankdata(y)))[0, 1]
    assert math.isclose(a.partial_r(x, y, c[:, None], g)[2], want, abs_tol=1e-10)


def test_loo_errors_match_refit():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.ones(15), rng.normal(size=(15, 2))])
    y = rng.normal(size=15)
    e = a.loo_errors(X, y)
    for i in range(15):
        k = np.arange(15) != i
        b = np.linalg.lstsq(X[k], y[k], rcond=None)[0]
        assert math.isclose(e[i], y[i] - X[i] @ b, abs_tol=1e-10)


def test_holm_counts_missing_tests_as_p1():
    t1 = pd.DataFrame([{"population": p, "x": x, "y": y, "n": 0 if y == "Q" else 44,
                        "rho": np.nan if y == "Q" else 0.5, "rho_lo": 0.1, "rho_hi": 0.8,
                        "p_perm": np.nan if y == "Q" else (0.01 if x == "C_F" else 0.04)}
                       for p in a.POPS for x, y in s.PRIMARY])
    t2 = t1.assign(covs="a")
    h = s.holm(t1, t2)
    r = h[(h.population == "ALL") & (h.family == "direct")].set_index(["x", "y"])
    assert math.isclose(r.loc[("C_F", "R"), "p_holm"], 0.04)          # 4 x 0.01
    assert math.isclose(r.loc[("H_F", "R"), "p_holm"], 0.12)          # 3 x 0.04
    assert np.isnan(r.loc[("C_F", "Q"), "p_holm"])


def test_frac_dist_ceiling_and_direct():
    d = pd.DataFrame({"R_frac": [0.9, 0.95, 1.0, 1.05, 1.1]})
    assert a.frac_dist(d, "R_frac")["ceiling"] is True
    d = pd.DataFrame({"R_frac": [0.0, 0.02, 1.0, 1.05, 1.1]})
    assert a.frac_dist(d, "R_frac")["ceiling"] is False
    rng = np.random.default_rng(3)
    x = rng.normal(size=22)
    df = pd.DataFrame({"x": x, "y": x + rng.normal(size=22), "model": ["a"] * 11 + ["b"] * 11})
    r = a.direct(df, "x", "y", "test", n_perm=500)
    assert math.isclose(r["rho"], stats.spearmanr(df.x, df.y)[0]) and r["rho_lo"] <= r["rho"] <= r["rho_hi"]
    assert math.isclose(r["r"], stats.pearsonr(df.x, df.y)[0]) and 0 < r["p_perm"] < 0.05
