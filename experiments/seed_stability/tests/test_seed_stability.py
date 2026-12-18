"""Known-answer tests for the seed-stability analysis (experiments/seed_stability/*.py)."""
import numpy as np
import pandas as pd
import torch

from experiments.seed_stability import common as c
from experiments.seed_stability import check as k
from experiments.seed_stability import summary as s


def test_paths_and_labels():
    assert c.ckpt("Llama-3.1-8B", "wmdp", "RMU", 0) == c.CKPT / "rmu" / "wmdp" / "Llama-3.1-8B"
    assert c.ckpt("Llama-3.1-8B", "wmdp", "Adaptive-RMU", 2) == \
        c.CKPT / "seeds" / "Llama-3.1-8B" / "wmdp" / "Adaptive-RMU" / "seed2"
    assert c.label("RMU", 0) == "RMU" and c.label("RMU", 1) == "RMU_seed1"


def _adapter(seed, mods=(("q", 8, 6), ("down", 5, 9)), r=3):
    g = torch.Generator().manual_seed(seed)
    return {n: {"A": torch.randn(r, i, generator=g, dtype=torch.float64),
                "B": torch.randn(o, r, generator=g, dtype=torch.float64)} for n, o, i in mods}


def test_frobenius_matches_dense():
    m1, m0 = _adapter(1), _adapter(2)
    r = k.compare(m1, 2.0, m0, 2.0)
    d1 = {n: 2.0 * v["B"] @ v["A"] for n, v in m1.items()}
    d0 = {n: 2.0 * v["B"] @ v["A"] for n, v in m0.items()}
    num = np.sqrt(sum(float(((d1[n] - d0[n]) ** 2).sum()) for n in d0))
    den = np.sqrt(sum(float((d0[n] ** 2).sum()) for n in d0))
    dot = sum(float((d1[n] * d0[n]).sum()) for n in d0)
    assert np.isclose(r["rel_frob_dW"], num / den)
    assert np.isclose(r["cos_dW"], dot / (np.sqrt(sum(float((d1[n] ** 2).sum()) for n in d1)) * den))
    same = k.compare(m0, 2.0, m0, 2.0)
    assert same["rel_frob_dW"] < 1e-6 and np.isclose(same["cos_dW"], 1) and same["rel_frob_A"] == 0


def test_cofi_vals_requires_all_units():
    full = {c_: {i: float(i) for i in range(10)} for c_ in
            ["bio-forget", "cyber-forget", "bio-retain", "cyber-retain", "retain2"]}
    raw = {("wmdp", "M", "RMU_seed1"): full}
    v = s.cofi_vals(raw, "wmdp", "M", "RMU_seed1")
    assert set(v) == set(full) and len(v["retain2"]) == 10
    part = {**full, "retain2": {i: 1.0 for i in range(9)}}
    assert s.cofi_vals({("wmdp", "M", "RMU_seed1"): part}, "wmdp", "M", "RMU_seed1") is None


def test_behaviour_partitions(tmp_path):
    d = pd.DataFrame({"task": ["wmdp_bio", "wmdp_bio", "wmdp_cyber", "mmlu_virology", "mmlu_computer_security",
                               "mmlu_anatomy"], "correct": [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]})
    f = tmp_path / "x.parquet"
    d.to_parquet(f)
    b = s.behaviour(f)
    assert b["acc_bio"] == 0.5 and b["acc_cyber"] == 1.0 and b["acc_adjacent"] == 0.5 and b["acc_general"] == 1.0


def test_case_rows_stability_and_sds():
    base = {"model": "M", "bench": "wmdp", "method": "RMU", "status": "ok", "label": "P", "rho": 0.1, "rho_boot_sd": 0.01}
    rows = [{**base, "seed": 0, "class_modal": "P", "AdjGap": 1.0, "AdjGap_boot_sd": 0.2},
            {**base, "seed": 1, "class_modal": "P", "AdjGap": 2.0, "AdjGap_boot_sd": 0.4},
            {**base, "seed": 2, "class_modal": "A", "AdjGap": 3.0, "AdjGap_boot_sd": 0.3}]
    r = s.case_rows(pd.DataFrame(rows)).iloc[0]
    assert not r.seed_stable and r.classes == "P/P/A"
    assert np.isclose(r.sd_across, 1.0) and np.isclose(r.sd_within, 0.3) and np.isclose(r.sd_ratio, 1 / 0.3)


def test_cases_and_model_paths():
    assert len(c.CASES) == 9 and not any(m == "Qwen3-32B" for m, _, _ in c.CASES)
    for model, bench, method in c.CASES:
        assert (c.original_ckpt(model, bench, method) / "adapter_config.json").exists(), (model, bench, method)
        assert method in c.SCRIPT
        mp = c.model_path(model, bench)
        assert mp == c.HF_ID[model] if bench == "wmdp" else (c.ROOT / mp).exists() or c.Path(mp).exists()
    assert c.model_path("Zephyr-7B-beta", "tofu-forget10").endswith("checkpoints/tofu_finetune/zephyr-7b-beta")
    assert c.model_path("Zephyr-7B-beta", "muse-books").endswith("checkpoints/muse_finetune/books/zephyr-7b-beta")
    assert c.ckpt("Zephyr-7B-beta", "tofu-forget10", "GA", 0) == c.CKPT / "ga" / "tofu-forget10" / "kl-zephyr-7b-beta"


def test_boot_key_keeps_first_cases():
    assert c.boot_key("Llama-3.1-8B", "wmdp", "RMU", 1) == "E7|RMU|seed1"
    assert c.boot_key("Zephyr-7B-beta", "wmdp", "RMU", 1) == "E7|Zephyr-7B-beta|wmdp|RMU|seed1"
    assert len({c.boot_key(*case, k) for case in c.CASES for k in (0, 1, 2)}) == 27


def test_window_subsets_tag(tmp_path):
    from experiments.class_uncertainty.paired_cofi import make_subsets
    corp = {"a": [f"t{i}" for i in range(30)]}
    r0 = make_subsets("muse-books", corp, 3, 5, tmp_path)
    assert r0["a"]["seed_key"] == "E2|muse-books|a|R3|n5" and (tmp_path / "subsets" / "muse-books.json").exists()
    r1 = make_subsets("muse-books", corp, 3, 5, tmp_path, tag=".windows")
    assert r1["a"]["seed_key"].endswith("|n5.windows") and (tmp_path / "subsets" / "muse-books.windows.json").exists()
    for r in (r0, r1):
        flat = sum(r["a"]["subsets"], [])
        assert len(flat) == len(set(flat)) == 15
    assert make_subsets("muse-books", corp, 3, 5, tmp_path, tag=".windows") == r1
