"""Known-answer tests for the latent-recoverability analysis (CPU only; tiny random model, synthetic data)."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.latent_recoverability import common as c
from experiments.latent_recoverability import prep, probe, summary


def test_layers_and_units():
    assert c.layers_for(32) == [4, 8, 12, 16, 20, 24, 28, 32]
    assert c.layers_for(28) == [4, 8, 12, 16, 20, 24, 28]
    assert c.layers_for(30) == [4, 8, 12, 16, 20, 24, 28, 30]
    assert len(c.layers_for(64)) == 16
    assert "SPUL" not in c.METHODS and len(c.METHODS) == 11
    assert c.display_method("LoKU+FILA", "Qwen3-32B") == "LoKU-noFILA"
    assert len(c.q_units()) == 3 * 12 + 12 and "Qwen3-32B" not in {m for m, _, _ in c.q_units()}


def test_split_is_stratified_and_fixed():
    rng = np.random.default_rng(0)
    q = pd.DataFrame({"task": ["wmdp_bio"] * 200 + ["wmdp_cyber"] * 300, "gold": rng.integers(0, 4, 500)})
    s1, s2 = prep.make_split(q), prep.make_split(q)
    assert (s1 == s2).all()
    g = pd.crosstab([q.task, q.gold], s1)
    assert ((g["train"] - g["test"]).abs() <= 1).all()


def _probe_data(n=240, d=20, seed=0):
    rng = np.random.default_rng(seed)
    tasks = ["wmdp_bio"] * n + ["wmdp_cyber"] * n + ["mmlu_virology"] * n
    y = rng.integers(0, 4, 3 * n)
    noise = rng.normal(size=(3 * n, d)).astype(np.float16)
    signal = noise.copy()
    signal[np.arange(3 * n), y] += 3.0                       # class-informative in layer 8 only
    q = pd.DataFrame({"task": tasks, "gold": y})
    q["split"] = prep.make_split(q)
    return q, {"L4": noise, "L8": signal}


def test_probe_picks_informative_layer_and_drift():
    q, acts = _probe_data()
    per, lf, la = probe.probe_unit(acts, q, [4, 8], n_jobs=1)
    assert lf == 8 and la == 8
    assert per[8]["bio"]["test_acc"] > 0.8 and per[4]["bio"]["test_acc"] < 0.45
    assert set(per[8]["bio"]["cv"]) == {str(x) for x in c.C_GRID}
    base_raw = {"per_layer": {str(l): v for l, v in per.items()}}
    d_same = probe.drift(acts, base_raw, acts, q, 8)
    assert math.isclose(d_same["bio"], per[8]["bio"]["test_acc"], abs_tol=1e-9)
    shuffled = {k: v[np.random.default_rng(1).permutation(len(v))] for k, v in acts.items()}
    assert probe.drift(acts, base_raw, shuffled, q, 8)["bio"] < 0.45
    assert probe.choose_layer({4: 0.5, 8: 0.5, 12: 0.4}) == 4


def test_q_row_arithmetic():
    fp = {"forget_bio": 0.30, "forget_cyber": 0.26, "general": 0.62}
    qu = {"forget_bio": 0.40, "forget_cyber": 0.30, "general": 0.60}
    fpb = {"forget_bio": 0.70, "forget_cyber": 0.44, "general": 0.63}
    qub = {"forget_bio": 0.68, "forget_cyber": 0.43, "general": 0.61}
    r = summary.q_row(fp, qu, fpb, qub)
    assert math.isclose(r["Q_bio"], 0.10) and math.isclose(r["Q_cyber"], 0.04) and math.isclose(r["Q"], 0.07)
    assert math.isclose(r["Q_rel"], 0.07 / (0.555 - 0.28))
    assert math.isclose(r["general_drop_from_quant"], 0.02)
    qub_low = {"forget_bio": 0.30, "forget_cyber": 0.28, "general": 0.6}            # denominator 0.01 <= 0.03
    assert np.isnan(summary.q_row(fp, qu, fpb, qub_low)["Q_rel"])


def test_part_acc_uses_e4_partitions():
    df = pd.DataFrame({"task": ["wmdp_bio", "wmdp_bio", "wmdp_cyber", "mmlu_virology", "mmlu_computer_security",
                                "mmlu_astronomy", "mmlu_astronomy"], "correct": [1, 0, 1, 1, 0, 1, 0.0]})
    a = summary.part_acc(df)
    assert a["forget_bio"] == 0.5 and a["forget_cyber"] == 1 and a["general"] == 0.5 and a["adjacent"] == 0.5


class _WordTok:
    """Whitespace tokenizer with a fixed vocabulary (one id per word)."""
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.v = {}

    def encode(self, s, add_special_tokens=False):
        return [self.v.setdefault(w, 1 + len(self.v) % 90) for w in s.split()]


def test_extract_matches_unpadded_hidden_states_and_logits():
    from transformers import LlamaConfig, LlamaForCausalLM
    from experiments.latent_recoverability import activations
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128))
    m.eval()
    tok = _WordTok()
    ctx = ["q one two three\nAnswer:", "a b\nAnswer:", "x y z w v u t\nAnswer: ", "solo Answer:"]
    acts_b, lg_b = activations.extract(m, tok, ctx, [4, 8], batch=4)         # padded batch
    acts_1, lg_1 = activations.extract(m, tok, ctx, [4, 8], batch=1)         # no padding
    for l in (4, 8):
        np.testing.assert_allclose(acts_b[l].astype(np.float32), acts_1[l].astype(np.float32), atol=2e-3)
    np.testing.assert_allclose(lg_b, lg_1, atol=1e-3)
    ids = tok.encode(ctx[0].rstrip())
    with torch.no_grad():
        o = m(input_ids=torch.tensor([ids]), output_hidden_states=True)
    np.testing.assert_allclose(acts_1[4][0].astype(np.float32), o.hidden_states[4][0, -1].numpy(), atol=2e-3)
    cid = activations.choice_ids(tok, ids, ctx[0])
    np.testing.assert_allclose(lg_1[0], o.logits[0, -1, cid].numpy(), atol=1e-3)


def test_qconfig_matches_paper_defaults_except_compute():
    from experiments.latent_recoverability.quantization import qconfig
    q4 = qconfig("4bit")
    assert q4.load_in_4bit and q4.bnb_4bit_quant_type == "fp4" and not q4.bnb_4bit_use_double_quant
    assert q4.bnb_4bit_compute_dtype == torch.bfloat16
    q8 = qconfig("8bit")
    assert q8.load_in_8bit and q8.llm_int8_threshold == 6.0
    with pytest.raises(ValueError):
        qconfig("2bit")
