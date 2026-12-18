"""How far did each checkpoint's weights move? A simple baseline for the recoverability and
adjacent-signal analyses (CPU).

Checkpoints: every row of cofi_ppl_agreement.py's table (Results/adjacent_signal/data.csv: 4 models x 4 benchmarks x 13 methods,
base and nu variants, 280 checkpoints). The 6 knowledge-injection adapters (checkpoints/*/inject/,
checkpoints/injection/) are not unlearning checkpoints and have no Delta CoFi; they are left out.

Per adapted matrix (layer x projection):
  dW = (lora_alpha / r) * B @ A with the adapter's own alpha and r. ||dW||_F is exact, through r x r Gram
  matrices in float64: ||s B A||_F^2 = s^2 tr((B^T B)(A A^T)).
  ||W_base||_F of the same matrix in the base the adapter was trained on (adapter_config
  base_model_name_or_path, via remap_path). NF4 bases (the MUSE-Books Qwen3-32B finetune) are dequantized with
  bitsandbytes, as test.py does before merging.
SPUL: the LLM weights change only through the phase-1 LoRA (<ckpt>/phase1_lora/, merged by the loaders
before the prompt encoder is attached); its dW is reported (status ok_phase1_lora). A checkpoint without
that folder is evaluated as base weights + prompt encoder, so dW = 0 (status spul_no_weight_delta); a prompt
encoder has no weight distance.

Units (one JSON each, claimed atomically, resumable): raw/base/<slug>.json, raw/ckpt/<bench>__<mdir>__<dir>.json
  python experiments/weight_distance/weights.py --dry-run          # counts, sizes, timings -> estimate (dryrun/)
  python experiments/weight_distance/weights.py [--budget-min M]   # stop starting new units after M minutes
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.paths import remap_path  # noqa: E402
from baselines.utils import PHASE1_DIR  # noqa: E402
from experiments.class_uncertainty.common import CKPT, method_dir  # noqa: E402
from experiments.class_uncertainty.paired_cofi import claim, seed_all  # noqa: E402
from experiments.seed_stability.check import load_lora  # noqa: E402

OUT = ROOT / "Results" / "weight_distance"
ADJ_DATA = ROOT / "Results" / "adjacent_signal" / "data.csv"
SEED = 0
MOD_RE = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)")
FAMILY = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "attn",
          "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


# --------------------------------------------------------------------------- inventory

def checkpoints():
    """One dict per checkpoint row: names, checkpoint dir, unit file."""
    d = pd.read_csv(ADJ_DATA)
    out = []
    for r in d.itertuples(index=False):
        meth = "LoKU+FILA" if r.method == "LoKU-noFILA" else r.method   # method_dir maps Qwen to nofila- itself
        mdir, var, _ = method_dir(meth, r.model)
        var += "_nu" if r.variant == "nu" else ""
        out.append({"bench": r.bench, "model": r.model, "method": r.method, "variant": r.variant,
                    "mdir": mdir, "dir": var, "path": CKPT / mdir / r.bench / var,
                    "unit": OUT / "raw" / "ckpt" / f"{r.bench}__{mdir}__{var}.json"})
    return out


def module_key(name):
    """(layer, proj) from an adapter or base tensor name, or None."""
    m = MOD_RE.search(name)
    return (int(m.group(1)), m.group(3)) if m else None


def base_of(ckpt_path):
    cfg = json.loads((Path(ckpt_path) / "adapter_config.json").read_text())
    return str(remap_path(cfg["base_model_name_or_path"])), cfg


def base_files(base):
    """Safetensors files of a base: a local dir, or an HF id resolved in the offline cache."""
    if not os.path.isdir(base):
        from huggingface_hub import snapshot_download
        base = snapshot_download(base, local_files_only=True)
    fs = sorted(glob.glob(os.path.join(base, "*.safetensors")))
    assert fs, f"no safetensors in {base}"
    return fs


def slug(base):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", base.replace(str(ROOT) + "/", "")).strip("_")


# --------------------------------------------------------------------------- norms

def dw_frob2(A, B, s):
    """||s B @ A||_F^2, exact, without forming B @ A. A: r x in, B: out x r."""
    A, B = A.double(), B.double()
    return s * s * float(torch.trace((B.T @ B) @ (A @ A.T)))


def frob2(W):
    return float(torch.sum(W.float() ** 2, dtype=torch.float64))


def base_norms(base, files=None, limit=None):
    """{"layer|proj": ||W||_F^2} for every q/k/v/o/gate/up/down matrix of the base."""
    from safetensors import safe_open
    out, n = {}, 0
    for f in files or base_files(base):
        with safe_open(f, "pt") as fh:
            keys = list(fh.keys())
            for k in keys:
                mk = module_key(k)
                if mk is None or not k.endswith(f"{mk[1]}.weight"):
                    continue
                t = fh.get_tensor(k)
                if t.dtype == torch.uint8:          # bitsandbytes NF4: dequantize as transformers does
                    from bitsandbytes.functional import QuantState, dequantize_4bit
                    qs = {q[len(k) + 1:]: fh.get_tensor(q) for q in keys if q.startswith(k + ".")}
                    t = dequantize_4bit(t, QuantState.from_dict(qs, device=torch.device("cpu")))
                out[f"{mk[0]}|{mk[1]}"] = frob2(t)
                n += 1
                if limit and n >= limit:
                    return out
    return out


def ckpt_unit(c):
    base, cfg = base_of(c["path"])
    meta = {k: c[k] for k in ("bench", "model", "method", "variant", "mdir", "dir")}
    meta.update(path=str(c["path"].relative_to(ROOT)), base=base, base_slug=slug(base),
                peft_type=str(cfg.get("peft_type", "LORA")).upper())
    lora_dir, status = c["path"], "ok"
    if meta["peft_type"] != "LORA":
        # Prompt-based (SPUL): the LLM weights move only through the phase-1 LoRA, when it is saved.
        lora_dir, status = c["path"] / PHASE1_DIR, "ok_phase1_lora"
        if not (lora_dir / "adapter_config.json").exists():
            return {**meta, "status": "spul_no_weight_delta", "r": None, "lora_alpha": None, "rows": []}
        cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    mods, s = load_lora(lora_dir)
    rows = []
    for name, ab in mods.items():
        layer, proj = module_key(name)
        rows.append({"layer": layer, "proj": proj, "shape": [ab["B"].shape[0], ab["A"].shape[1]],
                     "dW_frob2": dw_frob2(ab["A"], ab["B"], s)})
    return {**meta, "status": status, "r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "scale": s, "rows": rows}


# --------------------------------------------------------------------------- driver

def write_json(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, f)


def units():
    cks = checkpoints()
    bases = {}
    for c in cks:
        base, _ = base_of(c["path"])
        bases.setdefault(base, OUT / "raw" / "base" / f"{slug(base)}.json")
    return cks, bases


def run(budget_min):
    t0 = time.time()
    cks, bases = units()
    todo = [("base", b, f) for b, f in bases.items()] + [("ckpt", c, c["unit"]) for c in cks]
    done = skipped = 0
    for kind, x, f in todo:
        if f.exists():
            continue
        if budget_min and (time.time() - t0) / 60 > budget_min:
            print(f"budget of {budget_min} min reached; stopping", flush=True)
            break
        f.parent.mkdir(parents=True, exist_ok=True)
        if not claim(f):
            skipped += 1
            continue
        t = time.time()
        if kind == "base":
            obj = {"base": x, "slug": slug(x), "files": [str(p) for p in base_files(x)], "norms2": base_norms(x)}
        else:
            obj = ckpt_unit(x)
        obj["sec"] = time.time() - t
        write_json(f, obj)
        Path(f"{f}.claim").unlink(missing_ok=True)
        done += 1
        print(f"[{(time.time() - t0) / 60:5.1f} min] {kind} {f.name} {obj['sec']:.1f}s", flush=True)
    left = sum(not f.exists() for _, _, f in todo)
    print(f"done {done}, held by other jobs {skipped}, still missing {left} of {len(todo)} units")


def dry_run():
    cks, bases = units()
    gb = lambda fs: sum(os.path.getsize(p) for p in fs) / 1e9
    lora = [c for c in cks if base_of(c["path"])[1].get("peft_type", "LORA").upper() == "LORA"]
    a_gb = gb([c["path"] / "adapter_model.safetensors" for c in lora])
    b_gb = {b: gb(base_files(b)) for b in bases}
    print(f"{len(cks)} checkpoints ({len(lora)} LoRA, {len(cks) - len(lora)} SPUL); {len(bases)} bases")
    print(f"adapters {a_gb:.1f} GB; bases {sum(b_gb.values()):.1f} GB")
    for b, g in b_gb.items():
        print(f"  {g:6.1f} GB  {b}")
    # timings: the largest adapter; one shard of the smallest base; one NF4 matrix if any base is NF4
    big = max(lora, key=lambda c: os.path.getsize(c["path"] / "adapter_model.safetensors"))
    t = time.time(); u = ckpt_unit(big); ta = time.time() - t
    sz = os.path.getsize(big["path"] / "adapter_model.safetensors") / 1e9
    small = min(b_gb, key=b_gb.get)
    f0 = base_files(small)[0]
    t = time.time(); bn = base_norms(small, files=[f0]); tb = time.time() - t
    sb = os.path.getsize(f0) / 1e9
    nf4 = [b for b in bases if "muse_finetune/books/Qwen3-32B" in b]
    tq = None
    if nf4:
        t = time.time(); q = base_norms(nf4[0], limit=7); tq = (time.time() - t) / max(len(q), 1)
        print(f"NF4 dequantization works on CPU: {len(q)} matrices, {tq:.2f} s each")
    est = ta / sz * a_gb + tb / sb * sum(b_gb.values())
    if tq is not None:
        est += tq * 64 * 7          # Qwen3-32B: 64 layers x 7 matrices, dequantized
    print(f"largest adapter {big['path'].relative_to(ROOT)}: {sz:.2f} GB in {ta:.1f} s ({len(u['rows'])} matrices)")
    print(f"base shard {Path(f0).name} of {small}: {sb:.2f} GB in {tb:.1f} s ({len(bn)} matrices)")
    print(f"estimate: {est / 60:.0f} CPU-min in one job (file read speed dominates)")
    write_json(OUT / "dryrun" / "estimate.json", {"n_ckpt": len(cks), "n_lora": len(lora), "n_bases": len(bases),
               "adapter_gb": a_gb, "base_gb": b_gb, "sec_adapter": ta, "gb_adapter": sz, "sec_base_shard": tb,
               "gb_base_shard": sb, "sec_nf4_matrix": tq, "estimate_min": est / 60})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget-min", type=float, default=None)
    a = ap.parse_args()
    seed_all(SEED)       # nothing here is random; seeded anyway
    torch.set_grad_enabled(False)
    dry_run() if a.dry_run else run(a.budget_min)


if __name__ == "__main__":
    main()
