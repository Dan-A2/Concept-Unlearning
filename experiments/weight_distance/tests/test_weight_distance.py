import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.weight_distance.summary import spearman  # noqa: E402
from experiments.weight_distance.weights import ADJ_DATA, checkpoints, dw_frob2, module_key  # noqa: E402


def test_gram_norm_matches_dense():
    g = torch.Generator().manual_seed(0)
    A, B = torch.randn(16, 300, generator=g), torch.randn(200, 16, generator=g)
    dense = float(torch.linalg.norm((2.0 * B.double() @ A.double())) ** 2)
    assert abs(dw_frob2(A, B, 2.0) - dense) / dense < 1e-10


def test_module_key():
    assert module_key("base_model.model.model.layers.12.mlp.down_proj") == (12, "down_proj")
    assert module_key("model.layers.3.self_attn.q_proj.weight") == (3, "q_proj")
    assert module_key("model.layers.3.self_attn.q_proj.weight.absmax") == (3, "q_proj")
    assert module_key("model.embed_tokens.weight") is None


@pytest.mark.skipif(not ADJ_DATA.exists(), reason="needs adjacent_signal/cofi_ppl_agreement.py output and checkpoints/")
def test_checkpoints_map_to_existing_dirs():
    cks = checkpoints()
    assert len(cks) == 280
    assert all((c["path"] / "adapter_config.json").exists() for c in cks)
    assert len({c["unit"] for c in cks}) == 280
    q = [c for c in cks if c["method"] == "LoKU-noFILA"]
    assert q and all(c["dir"].startswith("nofila-") for c in q)
    assert not any("inject" in str(c["path"]) for c in cks)


def test_spearman_excludes_spul():
    tot = pd.DataFrame({"bench": "b", "model": "m", "method": ["GA", "GD", "NPO", "RMU", "DPO", "SPUL"],
                        "status": ["ok"] * 5 + ["spul_no_weight_delta"],
                        "dW_total": [1, 2, 3, 4, 5, 0.0], "cofi_F": [1, 2, 3, 4, 5, 99],
                        "cofi_A": [5, 4, 3, 2, 1, 99], "cofi_G": [1, 3, 2, 5, 4, np.nan]})
    sp = spearman(tot).set_index("metric")
    assert (sp.n == 5).all()
    assert np.isclose(sp.loc["cofi_F", "rho"], 1) and np.isclose(sp.loc["cofi_A", "rho"], -1)
