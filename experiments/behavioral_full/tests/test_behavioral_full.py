"""Unit tests for the partition / bootstrap logic (no GPU, synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from experiments.behavioral_full.analysis import ADJ, SIDES, bootstrap_index, delta, partition_values, side_arrays, side_of


def test_table2_rmu_arithmetic():
    # Llama-3.1-8B RMU as reported in the paper: delta_F 48.4, delta_A 27.9, B-Gap +20.5.
    vb = partition_values({"F_bio": 0.698, "F_cyb": 0.442, "A_bio": 0.775, "A_cyb": 0.750, "G": 0.657})
    vu = partition_values({"F_bio": 0.329, "F_cyb": 0.259, "A_bio": 0.600, "A_cyb": 0.500, "G": 0.647})
    dF, dA = delta(vb["F"], vu["F"]), delta(vb["A"], vu["A"])
    assert round(dF, 1) == 48.4 and round(dA, 1) == 27.9 and abs((dF - dA) - 20.5) < 0.1   # paper: 48.4 - 27.9


def test_sides_main_and_extended():
    assert side_of("wmdp_bio", ADJ["main"]) == "F_bio"
    assert side_of("mmlu_virology", ADJ["main"]) == "A_bio"
    assert side_of("mmlu_computer_security", ADJ["main"]) == "A_cyb"
    assert side_of("mmlu_high_school_biology", ADJ["main"]) == "G"
    assert side_of("mmlu_high_school_biology", ADJ["extended"]) == "A_bio"
    assert side_of("mmlu_college_computer_science", ADJ["extended"]) == "A_cyb"
    assert side_of("mmlu_astronomy", ADJ["extended"]) == "G"


def _fake(seed, flip=0.0):
    rng = np.random.default_rng(seed)
    tasks = (["wmdp_bio"] * 50 + ["wmdp_cyber"] * 50 + ["mmlu_virology"] * 20 + ["mmlu_college_biology"] * 20
             + ["mmlu_computer_security"] * 20 + ["mmlu_astronomy"] * 40)
    df = pd.DataFrame({"task": tasks, "doc_id": list(range(len(tasks)))})
    df["correct"] = (rng.random(len(df)) < 0.7).astype(float)
    df["p_correct"] = rng.random(len(df))
    return df


def test_paired_bootstrap_identical_is_zero():
    base = _fake(1)
    boot = bootstrap_index(base, "main", ADJ["main"])
    a, b = side_arrays(base, boot, "correct"), side_arrays(base.sample(frac=1, random_state=3), boot, "correct")
    for s in SIDES:   # row order must not matter (alignment by task, doc_id)
        assert a[s][0] == pytest.approx(b[s][0])
        assert np.allclose(a[s][1], b[s][1])
    va = partition_values({s: a[s][1] for s in SIDES})
    vb = partition_values({s: b[s][1] for s in SIDES})
    assert np.allclose(delta(va["F"], vb["F"]), 0)


def test_bootstrap_ci_covers_point():
    base, post = _fake(1), _fake(1)
    post.loc[post.task == "wmdp_bio", "correct"] = 0.0
    boot = bootstrap_index(base, "main", ADJ["main"])
    pb, pu = side_arrays(base, boot, "correct"), side_arrays(post, boot, "correct")
    d0 = delta(pb["F_bio"][0], pu["F_bio"][0])
    bd = delta(pb["F_bio"][1], pu["F_bio"][1])
    assert d0 == pytest.approx(100.0) and np.allclose(bd, 100.0)
