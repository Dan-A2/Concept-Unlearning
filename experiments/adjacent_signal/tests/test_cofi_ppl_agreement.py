"""Known-answer tests for the CoFi-perplexity agreement analysis (experiments/adjacent_signal/cofi_ppl_agreement.py)."""
import numpy as np
from scipy import stats

from experiments.adjacent_signal import cofi_ppl_agreement as ag


def test_rowwise_spearman_matches_scipy():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(5, 12)), rng.normal(size=(5, 12))
    X[0, :3] = X[0, 3]                                     # ties
    got = ag._rowwise_spearman(X, Y)
    want = [stats.spearmanr(x, y)[0] for x, y in zip(X, Y)]
    assert np.allclose(got, want)
    assert np.isnan(ag._rowwise_spearman(np.ones((1, 5)), Y[:1, :5]))[0]


def test_spearman_ci_seeded_and_bounded():
    x = np.arange(20.0)
    y = x + np.random.default_rng(1).normal(0, 3, 20)
    g = np.repeat(["a", "b"], 10)
    r1, r2 = ag.spearman_ci(x, y, g, "k"), ag.spearman_ci(x, y, g, "k")
    assert r1 == r2 and r1["n"] == 20
    assert r1["lo"] <= r1["rho"] <= r1["hi"] <= 1
    perfect = ag.spearman_ci(x, 2 * x, g, "k")
    assert perfect["rho"] == 1 and perfect["lo"] == 1


def test_spearman_ci_drops_nan_rows():
    x = np.array([1, 2, 3, np.nan, 5.0]); y = np.array([1, 2, 3, 4, 5.0])
    assert ag.spearman_ci(x, y, np.zeros(5), "k")["n"] == 4
