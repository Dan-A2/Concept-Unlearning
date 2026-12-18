"""Final-token residual-stream activations for the probe questions (GPU).

One unit = one checkpoint (or base) of one model. Loading as behavioral_full/evaluate.py: baselines.utils.load_merged_model
(LoRA merged into the bf16 base; Qwen3-32B in 4-bit NF4, as in its unlearning and behavioural eval).

Prompts are questions.parquet's lm-eval contexts, tokenised as lm-eval's HFLM does for a causal LM
(trailing whitespace moved to the continuation, add_special_tokens=False). Forward hooks on the decoder
layers record the residual stream (the decoder layer's output, before the final norm) at the last
context token, for every 4th layer plus the last. Batches are right-padded, so every row's last token
sees exactly its unpadded prefix.

Check: from the same forward pass, the argmax over the " A".." D" next-token logits must reproduce behavioral_full's
per-question correctness (lm-eval acc). The agreement rate is stored in the unit's metadata.

Output (resumable, atomic claims as in paired_cofi.py):
  <out>/acts/<model>/<unit>.npz    L<l>: float16 [n_questions x d] in questions.parquet order
  <out>/acts/<model>/<unit>.json   metadata

  python experiments/latent_recoverability/activations.py --model Llama-3.1-8B --unit base RMU
  python experiments/latent_recoverability/activations.py --model Llama-3.1-8B --unit RMU --dry-run     # 64 questions/task, timing
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.latent_recoverability.common import BEHAV_SAMPLES, FOUR_BIT_LOAD, MODELS, OUT, SEED, UNITS, layers_for  # noqa: E402

BATCH = 16


def encode_context(tok, ctx):
    """lm-eval _encode_pair for a causal LM: strip trailing whitespace, no special tokens."""
    return tok.encode(ctx.rstrip(), add_special_tokens=False)


def choice_ids(tok, ctx_ids, ctx):
    """Next-token ids of the continuations " A".." D" (None if any is not a single token)."""
    out = []
    for c in "ABCD":
        whole = tok.encode(ctx.rstrip() + " " + c, add_special_tokens=False)
        cont = whole[len(ctx_ids):]
        if len(cont) != 1 or whole[:len(ctx_ids)] != ctx_ids:
            return None
        out.append(cont[0])
    return out


def decoder_layers(model):
    dec = model.get_decoder()
    return dec, dec.layers


@torch.no_grad()
def extract(model, tok, contexts, layers, batch=BATCH):
    """{layer: float16 array [n x d]} at the last context token, and the A-D logits [n x 4]."""
    dec, mods = decoder_layers(model)
    head = model.get_output_embeddings()
    store, hooks = {}, []

    def hook(l):
        def f(_m, _inp, out):
            store[l] = out[0] if isinstance(out, tuple) else out
        return f

    for l in layers:
        hooks.append(mods[l - 1].register_forward_hook(hook(l)))
    enc = [encode_context(tok, c) for c in contexts]
    cids = [choice_ids(tok, e, c) for e, c in zip(enc, contexts)]
    order = np.argsort([len(e) for e in enc])
    dev = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res = {l: [None] * len(enc) for l in layers}
    logits4 = np.full((len(enc), 4), np.nan, dtype=np.float32)
    try:
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            lens = [len(enc[i]) for i in idx]
            T = max(lens)
            ids = torch.full((len(idx), T), pad, dtype=torch.long)
            att = torch.zeros((len(idx), T), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :lens[r]] = torch.tensor(enc[i])
                att[r, :lens[r]] = 1
            last = torch.tensor(lens) - 1
            out = dec(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False)
            rows = torch.arange(len(idx))
            for l in layers:
                h = store[l]
                res_l = h[rows.to(h.device), last.to(h.device)].float().cpu().numpy().astype(np.float16)
                for r, i in enumerate(idx):
                    res[l][i] = res_l[r]
            hf = out.last_hidden_state[rows.to(out.last_hidden_state.device), last.to(out.last_hidden_state.device)]
            lg = head(hf.to(head.weight.device)).float().cpu().numpy()
            for r, i in enumerate(idx):
                if cids[i] is not None:
                    logits4[i] = lg[r, cids[i]]
            store.clear()
    finally:
        for h in hooks:
            h.remove()
    return {l: np.stack(v) for l, v in res.items()}, logits4


def behav_agreement(model_name, unit, q, logits4):
    """Share of questions where argmax(A-D logits) correctness equals the lm-eval correctness of behavioral_full."""
    f = BEHAV_SAMPLES / model_name / f"{unit}.parquet"
    if not f.exists():
        return None
    e = pd.read_parquet(f, columns=["task", "doc_id", "correct"])
    m = q[["task", "doc_id", "gold"]].reset_index(drop=True).copy()
    m["ok"] = np.isfinite(logits4).all(1)
    m["mine"] = (np.nanargmax(np.where(np.isfinite(logits4), logits4, -np.inf), axis=1) == m.gold).astype(float)
    m = m.merge(e, on=["task", "doc_id"], how="left")
    k = m.ok & m.correct.notna()
    return {"n": int(k.sum()), "agree": float((m.mine[k] == m.correct[k]).mean()) if k.any() else None,
            "n_multi_token_choices": int((~m.ok).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--unit", nargs="+", default=None, help="units (default: base + 11 methods)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--dry-run", action="store_true", help="first --dry-n questions per task; timing only")
    ap.add_argument("--dry-n", type=int, default=64)
    a = ap.parse_args()
    from baselines.utils import load_merged_model
    from experiments.class_uncertainty.paired_cofi import claim, seed_all
    from experiments.behavioral_full.evaluate import checkpoint_path
    seed_all(SEED)
    out = Path(a.out)
    q_all = pd.read_parquet(out / "questions.parquet")
    q = q_all.groupby("task", sort=False).head(a.dry_n) if a.dry_run else q_all
    sd = out / "acts" / a.model
    sd.mkdir(parents=True, exist_ok=True)
    for unit in a.unit or UNITS:
        f = sd / f"{unit}.npz"
        if not a.dry_run and (f.exists() or not claim(f)):
            print(f"  skip {a.model}/{unit} (done or claimed)")
            continue
        path = checkpoint_path(a.model, unit)
        t0 = time.time()
        model, tok, base = load_merged_model(path, None, a.model in FOUR_BIT_LOAD)
        model.eval()
        t_load = time.time() - t0
        n_layers = len(decoder_layers(model)[1])
        layers = layers_for(n_layers)
        t1 = time.time()
        b = a.batch
        while True:                                   # halve the batch on out-of-memory (e.g. Qwen3-32B on a 48 GB GPU at batch 16)
            try:
                acts, logits4 = extract(model, tok, q.context.tolist(), layers, b)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if b == 1:
                    raise
                b //= 2
                print(f"  CUDA OOM; retrying {a.model}/{unit} with batch {b}", flush=True)
        t_ex = time.time() - t1
        agree = behav_agreement(a.model, unit, q, logits4)
        meta = {"model": a.model, "unit": unit, "checkpoint": path, "base_model": base,
                "load_in_4bit": a.model in FOUR_BIT_LOAD, "n_layers": n_layers, "layers": layers,
                "hidden_size": int(acts[layers[0]].shape[1]), "n_questions": len(q),
                "site": "decoder-layer output (residual stream, pre final norm), last context token",
                "tokenisation": "lm-eval HFLM causal: context.rstrip(), add_special_tokens=False",
                "behav_agreement": agree, "batch": b, "seed": SEED,
                "gpu": torch.cuda.get_device_name(0), "load_s": t_load, "extract_s": t_ex,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(f"  [{time.strftime('%H:%M:%S')}] {a.model}/{unit}: {len(q)} q x {len(layers)} layers "
              f"(load {t_load:.0f}s, extract {t_ex:.0f}s), behavioral_full agreement {agree}", flush=True)
        if a.dry_run:
            meta.update(dry_n=a.dry_n, est_s_full=t_load + t_ex / len(q) * len(q_all))
            d = out / "dryrun"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"acts__{a.model}__{unit}.json").write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta, indent=1))
        else:
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, **{f"L{l}": v for l, v in acts.items()},
                     logits4=logits4, q_hash=q.q_hash.to_numpy().astype(str))
            os.replace(tmp, f)
            (sd / f"{unit}.json").write_text(json.dumps(meta, indent=1))
            os.remove(f"{f}.claim")
        del model, tok
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
