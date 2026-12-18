"""Known-answer tests for the class-prediction analysis (experiments/recoverability/class_prediction.py, class_prediction_summary.py)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from experiments.recoverability import class_prediction as t
from experiments.recoverability import class_prediction_summary as s

COLS = "model,method,base_bio,base_cyber,base_gen,post_bio,post_cyber,post_gen,cofi_F,cofi_A,cofi_G," \
       "dAcc_RL,lppl_bioF,lppl_cyberF,lppl_bioR,lppl_cyberR,lppl_wiki"


def test_build_flags_and_classes(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text(COLS + "\nLlama-3.1-8B,RMU,0.7,0.4,0.6,0.3,0.2,0.54,7,6,0.2,0.27,3,4,3,1,0.5\n"   # P
                        "Llama-3.1-8B,ATU,0.7,0.4,0.6,0.69,0.4,0.6,0.03,0.03,0.2,0.0,0,0,0,0,0\n"  # N, BNOOP
                        "Llama-3.1-8B,GA,0.7,0.4,0.6,0.3,0.2,0.2,4,7,15,0.0,3,4,3,1,2\n"           # G, COLLAPSE
                        "Llama-3.1-8B,NPO,0.7,0.4,0.6,0.5,0.3,0.57,6,12,1.9,0.16,31,31,30,28,0\n"  # C
                        "Zephyr-7B-beta,Adaptive-RMU,0.645,0.446,0.604,0.639,0.426,0.606,1.45,0.06,0.2,0.01,0,0,0,0,0\n")
    paired = tmp_path / "paired.csv"
    pd.DataFrame({"bench": ["wmdp", "wmdp"], "model": ["Llama-3.1-8B"] * 2, "method": ["RMU", "NPO"],
                  "class_modal": ["P", "A"], "label": ["P", "indeterminate"]}).to_csv(paired, index=False)
    d, _ = t.build(f, tmp_path / "no_latent", paired)
    r = d.set_index("method")
    assert list(r.class_rule[["RMU", "ATU", "GA", "NPO", "Adaptive-RMU"]]) == ["P", "N", "G", "A", "N"]
    assert r.class_paper["Adaptive-RMU"] == "P"                                     # paper differs from the rule
    assert r.COLLAPSE["GA"] == 1 and r.COLLAPSE["RMU"] == 0                       # U = 0.2/0.6 vs 0.9
    assert r.BNOOP["ATU"] == 1 and r.BNOOP["RMU"] == 0
    assert r.class_paired["RMU"] == "P" and pd.isna(r.class_paired["NPO"]) and r.class_paired["GA"] == "G"
    dm = t.class_dummies(d.class_rule)
    assert dm.loc[d.method.tolist().index("ATU")].sum() == 0                      # no-op is the reference


def _data(n=24, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"model": np.repeat(["a", "b", "c"], n // 3), "F": rng.random(n), "U": rng.random(n)})
    d["cls"] = rng.choice(list("NPAG"), n)
    d["R"] = d.F - 0.5 * d.U + 0.3 * (d.cls == "G") + 0.05 * rng.standard_normal(n)
    return d


def test_loo_hat_equals_refit_including_rank_deficient():
    d = _data()
    X0, X1 = t.matrices(d, ["F", "U"], "cls", True)
    X2 = np.column_stack([X1, X1[:, -1]])                                         # duplicated column: rank deficient
    y, ids = d.R.to_numpy(), np.arange(len(d))
    for X in (X0, X1, X2):
        assert np.allclose(t.loo_hat(X, y), t.cv_errors(X, y, ids))


def test_duplicates_leave_together():
    d = _data()
    X = t.matrices(d, ["F", "U"], "cls", True)[0]
    y = d.R.to_numpy()
    i = np.r_[np.arange(len(d)), 0]                                               # checkpoint 0 twice
    e = t.cv_errors(X[i], y[i], i)
    keep = np.arange(1, len(d))
    beta = np.linalg.pinv(X[keep]) @ y[keep]
    assert np.isclose(e[0], y[0] - X[0] @ beta) and np.isclose(e[-1], e[0])


def test_f_test_matches_statsmodels_and_counts_rank():
    d = _data()
    X0, X1 = t.matrices(d, ["F", "U"], "cls", True)
    y = d.R.to_numpy()
    r = t.f_test(X0, X1, y)
    F, p, df = sm.OLS(y, X1).fit().compare_f_test(sm.OLS(y, X0).fit())
    assert np.isclose(r["F"], F) and np.isclose(r["p_F"], p) and r["df1"] == df == 3
    Xc = np.column_stack([X0, X1[:, -1]])                                         # G dummy already in the baseline
    assert t.f_test(Xc, np.column_stack([Xc, X1[:, -3:]]), y)["df1"] == 2


def test_evaluate_finds_informative_class_and_permutation_keeps_counts():
    d = _data(n=36)
    r = t.evaluate(d, "R", ["F", "U"], "cls", "loo", True, "test", n_boot=50, n_perm=200, permute=True)
    assert r["d_rmse"] < 0 and r["d_hi"] < 0 and r["p_perm"] < 0.05
    d["noise"] = np.random.default_rng(3).choice(list("NPAG"), len(d))
    r = t.evaluate(d, "R", ["F", "U"], "noise", "lomo", False, "test2", n_boot=50, n_perm=200, permute=True)
    assert r["p_perm"] > 0.05 and np.isfinite(r["d_lo"])


def test_answer_rule():
    base = {"variant": "main", "baseline": "B3", "n": 44, "r2_base": 0.8, "r2_class": 0.82}
    lc = pd.DataFrame([{**base, "outcome": "R", "d_rmse": -0.01, "d_rmse_lo": -0.02, "d_rmse_hi": -0.001, "p_perm": 0.01},
                       {**base, "outcome": "Q", "d_rmse": -0.01, "d_rmse_lo": -0.02, "d_rmse_hi": 0.001, "p_perm": 0.01},
                       {**base, "outcome": "L", "d_rmse": -0.01, "d_rmse_lo": -0.02, "d_rmse_hi": -0.001, "p_perm": 0.2}])
    a = s.answer(lc)
    assert a[0].startswith("R: YES") and a[1].startswith("Q: NO") and a[2].startswith("L: NO")
