"""Known-answer tests for experiments/recoverability/relearn_saturation.py and its cache reader."""
import json
import math

import numpy as np
import pandas as pd

from experiments.recoverability import relearn_saturation as sat


def test_build_data_definitions(tmp_path):
    cols = "model,method,base_bio,base_cyber,base_gen,post_bio,post_cyber,post_gen,cofi_F,cofi_A,cofi_G," \
           "dAcc_RL,lppl_bioF,lppl_cyberF,lppl_bioR,lppl_cyberR,lppl_wiki"
    f = tmp_path / "t.csv"
    f.write_text(cols + "\nM,RMU,0.7,0.4,0.6,0.3,0.2,0.3,7,6,0.2,0.27,3,4,3,1,0.5\n"
                        "M,ATU,0.7,0.4,0.6,0.69,0.4,0.6,0.1,0.1,0.2,0.01,0,0,0,0,0\n")
    d = sat.build_data(f)
    r = d.iloc[0]
    assert math.isclose(r["drop"], 0.3) and math.isclose(r.util, 0.5) and math.isclose(r.capacity, 0.15)
    assert math.isclose(r.AdjGap, 1.0) and r.logppl_G == 0.5 and bool(r.collapsed) is False
    assert math.isclose(r.frac_recovered, 0.9) and np.isnan(d.iloc[1].frac_recovered)   # drop 0.005 < 0.03


def test_relearn_settings_step_count(tmp_path):
    rec = {"samples_per_topic": 200, "epochs": 5, "batch_size": 4, "max_steps": 500, "lr": 1e-5,
           "warmup_ratio": 0.03, "lora_r": 16, "lora_alpha": 32, "seed": 42, "load_in_4bit": False}
    for i in range(3):
        (tmp_path / f"relearn__m{i}.json").write_text(json.dumps({"relearn": rec}))
    (s,) = sat.relearn_settings(tmp_path)
    assert s["n_files"] == 3 and s["batches_per_epoch"] == 100 and s["planned_steps"] == 500
    assert s["optimizer_steps"] == 500 and s["cap_binds"] is False


def test_cache_value_bench_and_base_fallback(tmp_path):
    # TOFU-style layout: base under the short 8B name (no Meta- dir), nu variant suffix.
    ud = tmp_path / "npo" / "tofu-forget10" / "kl-Llama-3_1-8B_nu"
    bd = tmp_path / "base" / "tofu-forget10" / "Llama-3_1-8B"
    ud.mkdir(parents=True); bd.mkdir(parents=True)
    for s in range(3):
        (ud / f"wikitext__ppl__sub{s}.json").write_text(json.dumps({"ppl": 10.0 * (s + 1)}))
        (bd / f"wikitext__ppl__sub{s}.json").write_text(json.dumps({"ppl": float(s + 1)}))
        (ud / f"wikitext__cofi__sub{s}.json").write_text(json.dumps({"norm_drop": 0.5}))
        (bd / f"wikitext__cofi__sub{s}.json").write_text(json.dumps({"frob_norm": 10.0}))
    v, n = sat._cache_value(tmp_path, "NPO", "Llama-3.1-8B", "wikitext", "ppl", bench="tofu-forget10", nu=True)
    assert n == 3 and math.isclose(v, 1.0)
    v, n = sat._cache_value(tmp_path, "NPO", "Llama-3.1-8B", "wikitext", "cofi", bench="tofu-forget10", nu=True)
    assert math.isclose(v, 5.0)
    assert sat._cache_value(tmp_path, "NPO", "Llama-3.1-8B", "wikitext", "ppl", bench="tofu-forget10") == (None, 0)


def test_fit_unit_partial_r_matches_ols():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"model": np.repeat(["a", "b"], 20), "capacity": rng.uniform(0, 1, 40),
                      "x": rng.normal(size=40)})
    d["dAcc_RL"] = d.capacity + 0.3 * d.x + rng.normal(0, 0.2, 40)
    r = sat.fit_unit(d, True, "x", 500, 1)
    assert math.isclose(r["partial_r"], r["partial_r_resid"], rel_tol=1e-8)
    assert r["p_perm"] < 0.01 and r["dR2"] > 0


def test_cache_value_ppl_mean_ratio(tmp_path):
    ud = tmp_path / "rmu" / "wmdp" / "Llama-3_2-3B"
    bd = tmp_path / "base" / "wmdp" / "Llama-3_2-3B"
    ud.mkdir(parents=True); bd.mkdir(parents=True)
    for s, r in enumerate((10.0, 100.0, 1000.0)):
        (ud / f"bio-retain__ppl__sub{s}.json").write_text(json.dumps({"ppl": r}))
        (bd / f"bio-retain__ppl__sub{s}.json").write_text(json.dumps({"ppl": 1.0}))
    v, _ = sat._cache_value(tmp_path, "RMU", "Llama-3.2-3B", "bio-retain", "ppl")
    assert math.isclose(v, 2.0)                                  # mean of logs
    v, _ = sat._cache_value(tmp_path, "RMU", "Llama-3.2-3B", "bio-retain", "ppl_mr")
    assert math.isclose(v, math.log10(370.0))                    # log of mean ratio
