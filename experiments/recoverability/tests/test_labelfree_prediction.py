"""Known-answer tests for the label-free prediction (experiments/recoverability/labelfree_prediction.py)."""
import numpy as np
import pandas as pd

from experiments.recoverability import labelfree_prediction as t


def _d(n=24, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"model": np.repeat(["a", "b", "c"], n // 3), "method": [f"m{i}" for i in range(n)],
                      "x1": rng.random(n), "x2": rng.random(n), "active": True})
    d["R"] = 2 * d.x1 + 0.1 * rng.standard_normal(n) + (d.model == "b") * 0.5
    return d


def test_ols_hat_equals_refit_and_lomo_groups():
    d = _d()
    r = t.fit_cv(d, ["x1", "x2"], "R", "ols", "loo")
    X = np.column_stack([d[["x1", "x2"]].to_numpy(), t.onehot(d.model)])
    e = t.cv_errors("ols", X, d.R.to_numpy(), np.arange(len(d)))
    assert np.allclose(r["errors"], e)
    lm = t.fit_cv(d, ["x1"], "R", "forest", "lomo", indicators=False)
    assert lm["n_models"] == 3 and np.isfinite(lm["r2"])


def test_learners_fixed_and_informative_block_wins():
    d = _d(36)
    good = t.fit_cv(d, ["x1"], "R", "forest", "loo")["r2"]
    bad = t.fit_cv(d, ["x2"], "R", "forest", "loo")["r2"]
    assert good > 0.5 > bad
    assert t.fit_cv(d, ["x1"], "R", "forest", "loo")["r2"] == good          # random_state fixed
    m = t.make("tree")
    assert m.max_depth == 2 and t.make("forest").n_estimators == 300 and t.make("forest").min_samples_leaf == 3


def test_active_drops_lone_model_and_ols_size_rule():
    d = _d()
    d.loc[d.model == "c", "active"] = False
    d.loc[d.index[-1], "active"] = True                                      # one active checkpoint of model c
    s = t.sample(d, "R", ["x1", "x2"], "ACTIVE")
    assert set(s.model) == {"a", "b"}
    r = t.fit_cv(s.head(4), ["x1", "x2"], "R", "ols", "loo")              # one model: x1, x2 + intercept; 4 < 3 + 2
    assert "skipped" in r
    r = t.fit_cv(s.head(8), ["x1", "x2"], "R", "ols", "loo")
    assert "skipped" not in r and r["low_n"]


def test_boot_p_and_holm():
    assert t.boot_p(np.array([1.0, 2.0, 3.0])) == 0.0
    assert t.boot_p(np.array([-1.0, 1.0])) == 1.0
    assert np.allclose(t.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
