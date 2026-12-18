"""Diagnostic (CPU): does a LoKU+FILA adapter carry a copy of W's top part?

FILA (loku.apply_fila_init) sets the base W <- W - s B0 A0 and trains the LoRA on top. An adapter saved with
only A, B (without loku.fold_fila_residual) is loaded as W + s B A, so its dW = s B A is close to s B0 A0, a
Fisher-weighted rank-16 approximation of W, and lines up with W's top singular directions: high cos(dW, W) and
cos(dW, top-16 SVD of W). Folded adapters (rank 2r) give dW = s (B A - B0 A0) instead. Control: NPO (zero-init
LoRA), same model and matrices.

Output: Results/weight_distance/fila_check.csv
  python experiments/weight_distance/fila_check.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.weight_distance.weights import CKPT, OUT, base_files, base_of  # noqa: E402

CASES = [("wmdp", "loku", "fila-Llama-3.2-3B"), ("wmdp", "npo", "kl-Llama-3.2-3B"),
         ("wmdp", "loku", "fila-Llama-3.1-8B"), ("wmdp", "npo", "kl-Llama-3.1-8B"),
         ("wmdp", "loku", "fila-zephyr-7b-beta"), ("wmdp", "npo", "kl-zephyr-7b-beta"),
         ("tofu-forget10", "loku", "fila-Llama-3.2-3B"), ("tofu-forget10", "npo", "kl-Llama-3.2-3B")]
MATRICES = [(0, "self_attn.q_proj"), (10, "self_attn.v_proj"), (10, "mlp.down_proj"), (20, "mlp.up_proj")]
K = 16


def base_tensor(files, name):
    for f in files:
        with safe_open(f, "pt") as g:
            if name in g.keys():
                return g.get_tensor(name).double()
    raise KeyError(name)


def main():
    torch.set_grad_enabled(False)
    rows = []
    for bench, mdir, var in CASES:
        ck = CKPT / mdir / bench / var
        base, cfg = base_of(ck)
        s = cfg["lora_alpha"] / cfg["r"]
        files = base_files(base)
        with safe_open(str(ck / "adapter_model.safetensors"), "pt") as f:
            for layer, proj in MATRICES:
                k = f"base_model.model.model.layers.{layer}.{proj}"
                A, B = f.get_tensor(k + ".lora_A.weight").double(), f.get_tensor(k + ".lora_B.weight").double()
                W = base_tensor(files, f"model.layers.{layer}.{proj}.weight")
                D = s * B @ A
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                top = (U[:, :K] * S[:K]) @ Vh[:K]
                cos = lambda X, Y: float((X * Y).sum() / X.norm() / Y.norm())
                rows.append({"bench": bench, "method": mdir, "checkpoint": var, "layer": layer, "proj": proj,
                             "rel_dW": float(D.norm() / W.norm()), "cos_dW_W": cos(D, W),
                             "cos_dW_top16": cos(D, top), "top16_share_of_W": float(top.norm() / W.norm())})
                print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "fila_check.csv", index=False)


if __name__ == "__main__":
    main()
