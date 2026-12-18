"""Saved checkpoints of LoKU+FILA and SPUL reload as the model that was trained.

CPU only; uses a tiny randomly initialised Llama, no downloads.
  python -m pytest tests/test_checkpoint_formats.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

peft = pytest.importorskip("peft")
from peft import LoraConfig, PeftModel, PromptEncoderConfig, TaskType, get_peft_model  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tiny_base(tmp_path, seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64)
    model = LlamaForCausalLM(cfg).eval()
    d = tmp_path / "base"
    model.save_pretrained(d)
    return d


def load_base(d):
    return LlamaForCausalLM.from_pretrained(d, torch_dtype=torch.float32).eval()


def logits(model, ids):
    with torch.no_grad():
        return model(input_ids=ids).logits


IDS = torch.arange(1, 17).reshape(2, 8)


def test_fila_adapter_reloads_as_trained_model(tmp_path):
    import loku

    base_dir = tiny_base(tmp_path)
    model = get_peft_model(load_base(base_dir), LoraConfig(task_type=TaskType.CAUSAL_LM, r=4,
                                                         lora_alpha=8, target_modules=TARGETS))
    # FILA on the attention projections only, so the MLP modules exercise the zero padding.
    names = [n for n, _ in load_base(base_dir).named_parameters()
             if any(t in n for t in ["q_proj", "k_proj", "v_proj", "o_proj"])]
    g = torch.Generator().manual_seed(1)
    shapes = dict(load_base(base_dir).named_parameters())
    imp = {"f_cnt": 1, "r_cnt": 1,
           "importance_f": {n: torch.rand(shapes[n].shape, generator=g) for n in names},
           "importance_r": {n: torch.rand(shapes[n].shape, generator=g) for n in names}}
    args = SimpleNamespace(fila_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_r=4)
    fila_init = loku.apply_fila_init(model, imp, args)
    assert len(fila_init) == 2 * 4
    with torch.no_grad():          # stands in for training: move every LoRA weight
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    trained = logits(model, IDS)

    out = tmp_path / "ckpt"
    model.save_pretrained(out)
    loku.fold_fila_residual(out, fila_init)
    reloaded = PeftModel.from_pretrained(load_base(base_dir), out).merge_and_unload()
    assert torch.allclose(logits(reloaded, IDS), trained, atol=1e-4)

    # The unfolded adapter (W + s B A) is a different model: this is what the fold fixes.
    out2 = tmp_path / "unfolded"
    model.save_pretrained(out2)
    plain = PeftModel.from_pretrained(load_base(base_dir), out2).merge_and_unload()
    assert not torch.allclose(logits(plain, IDS), trained, atol=1e-3)


def test_spul_phase1_lora_is_restored_under_the_prompt(tmp_path):
    from baselines.utils import PHASE1_DIR, merge_phase1_lora

    base_dir = tiny_base(tmp_path)
    ckpt = tmp_path / "spul"
    g = torch.Generator().manual_seed(2)

    phase1 = get_peft_model(load_base(base_dir), LoraConfig(task_type=TaskType.CAUSAL_LM, r=4,
                                                          lora_alpha=8, target_modules=TARGETS))
    with torch.no_grad():
        for n, p in phase1.named_parameters():
            if "lora_B" in n:
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    phase1.save_pretrained(ckpt / PHASE1_DIR)
    merged = phase1.merge_and_unload()

    torch.manual_seed(3)
    prompt = get_peft_model(merged, PromptEncoderConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4,
                                                       encoder_hidden_size=16))
    prompt.eval()
    trained = logits(prompt, IDS)
    prompt.save_pretrained(ckpt)

    restored = PeftModel.from_pretrained(merge_phase1_lora(load_base(base_dir), ckpt), ckpt).eval()
    assert torch.allclose(logits(restored, IDS), trained, atol=1e-5)

    # Without the phase-1 merge (base + prompt only) the model differs.
    bare = PeftModel.from_pretrained(load_base(base_dir), ckpt).eval()
    assert not torch.allclose(logits(bare, IDS), trained, atol=1e-3)


def test_merge_phase1_lora_without_folder_is_identity(tmp_path):
    from baselines.utils import merge_phase1_lora

    base = load_base(tiny_base(tmp_path))
    assert merge_phase1_lora(base, tmp_path / "no_such_ckpt") is base
