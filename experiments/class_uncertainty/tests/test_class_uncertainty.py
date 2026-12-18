"""CPU tests for the class rule and the bootstrap (no model).

  python -m pytest experiments/class_uncertainty/tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.class_uncertainty.common import classify  # noqa: E402
from experiments.class_uncertainty.bootstrap import bootstrap_checkpoint, classify_vec  # noqa: E402

# (C_F, C_A, C_G) -> class (Llama-3.1-8B WMDP unless noted).
CASES = [
    ((7.05, 6.04, 0.24), "P"),    # RMU: partially localized
    ((7.60, 17.82, 0.22), "A"),   # DPO: adjacent-spread
    ((4.17, 6.86, 15.26), "G"),   # GA: globally destructive
    ((0.03, 0.03, 0.21), "N"),    # ATU: no-op
    ((1.45, 0.06, 0.20), "N"),    # Zephyr Adaptive-RMU: no-op
]


@pytest.mark.parametrize("vals,expected", CASES)
def test_classify(vals, expected):
    assert classify(*vals) == expected


@pytest.mark.parametrize("vals,expected", CASES)
def test_classify_vec_matches_scalar(vals, expected):
    cf, ca, cg = (np.array([v]) for v in vals)
    assert classify_vec(cf, ca, cg)[0] == expected


def test_rule_order_and_edges():
    assert classify(2.0, 2.0, 1.6) == "G"          # rho = 0.8 >= tau, C_G > 1
    assert classify(2.0, 2.0, 0.9) == "A"          # C_A == C_F -> adjacent-spread, C_G <= 1 blocks G
    assert classify(1.2, 1.0, 1.4) == "N"          # all below 1.5 even though rho >= tau
    # Per-corpus no-op test: Zephyr Adaptive-RMU cyber-forget = 2.83
    assert classify(1.45, 0.06, 0.20, per_corpus=[0.06, 2.83, 0.05, 0.06, 0.20]) == "P"


def test_bootstrap_constant_values_is_degenerate_and_stable():
    vals = {"bio-forget": [7.0] * 10, "cyber-forget": [7.1] * 10,
            "bio-retain": [6.0] * 10, "cyber-retain": [6.1] * 10, "retain2": [0.2] * 10}
    r = bootstrap_checkpoint(vals, "wmdp", 500, np.random.default_rng(0))
    assert r["class_point"] == r["class_modal"] == r["label"] == "P"
    assert r["stability"] == 1.0
    assert r["AdjGap_lo"] == pytest.approx(1.0) and r["AdjGap_hi"] == pytest.approx(1.0)


def test_bootstrap_flags_gap_straddling_zero():
    rng = np.random.default_rng(1)
    vals = {c: list(6 + rng.normal(0, 2, 10)) for c in
            ("bio-forget", "cyber-forget", "bio-retain", "cyber-retain")}
    vals["retain2"] = [0.2] * 10
    r = bootstrap_checkpoint(vals, "wmdp", 2000, np.random.default_rng(0))
    assert r["AdjGap_lo"] < 0 < r["AdjGap_hi"]
    assert r["label"] == "indeterminate"
