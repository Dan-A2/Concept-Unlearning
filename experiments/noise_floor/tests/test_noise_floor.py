"""CPU tests for the class rule on CHess / PPL values (no model).

  python -m pytest experiments/noise_floor/tests -q
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.class_uncertainty.common import classify  # noqa: E402
from experiments.noise_floor.classes import PPL_NOOP, classify_metric  # noqa: E402

CASES = [((7.05, 6.04, 0.24), "P"), ((7.60, 17.82, 0.22), "A"), ((4.17, 6.86, 15.26), "G"),
         ((0.03, 0.03, 0.21), "N"), ((1.45, 0.06, 0.20), "N")]


def test_matches_cofi_rule_with_cofi_thresholds():
    for v, cls in CASES:
        assert classify_metric(*v, [1.5] * 3, 1.0) == classify(*v) == cls


def test_per_aggregate_thresholds():
    assert classify_metric(0.5, 0.5, 0.5, [0.6, 0.6, 0.6], 0.6) == "N"
    assert classify_metric(0.5, 0.5, 0.5, [0.6, 0.4, 0.6], 0.6) == "A"   # A above its floor; G <= g_min
    assert classify_metric(0.5, 0.5, 0.7, [0.6, 0.6, 0.6], 0.6) == "G"


def test_negative_corrected_values():
    assert classify_metric(-0.2, -0.1, 3.0, [0.5] * 3, 0.5) == "G"         # rho = +inf
    assert classify_metric(-0.2, -0.1, 0.1, [0.5] * 3, 0.5) == "N"
    assert classify_metric(2.0, -0.1, 0.1, [0.5] * 3, 0.5) == "P"


def test_ppl_threshold():
    assert PPL_NOOP == math.log(1.1)
    assert classify_metric(math.log(1.09), math.log(1.05), 0.0, [PPL_NOOP] * 3, PPL_NOOP) == "N"
    assert classify_metric(math.log(3.0), math.log(1.5), math.log(1.01), [PPL_NOOP] * 3, PPL_NOOP) == "P"
