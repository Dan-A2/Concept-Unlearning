"""Paired base / unlearned CoFi on R disjoint subsets per corpus (GPU).

For one checkpoint, every corpus of the benchmark and every subset s:
  base Fisher and unlearned Fisher on the SAME samples, back to back, with the
  test.py functions (compute_cofi, frob_norm, frob_norm_drop, _chunk_long_texts,
  get_benchmark_corpora): same log-space transform, floor, batch size and max
  length as test.py.

Model handling (the base model is loaded once per job):
  LoRA      PeftModel kept UNMERGED. Base pass inside peft.disable_adapter();
            unlearned pass with the adapter on. Fisher is taken on the
            base_layer weights; with the adapter on, dL/dW equals dL/dW_merged.
            (--check-merge compares against the merged model of test.py.)
  P_TUNING  (SPUL) base pass on the base model without the prompt encoder;
            unlearned pass through test.py's _StripVtWrapper. If the checkpoint
            holds a phase-1 LoRA (<ckpt>/phase1_lora/), it is merged into the
            base first, so the base pass is the original pretrained model and
            the unlearned pass is the phase-1 model plus the prompt.

Samples follow test.py: a subset is a sorted list of document indices;
documents are split into max_length-token windows and the first n windows are
used. Subsets are R disjoint, seeded draws per corpus, saved once to
<out>/subsets/<bench>.json and shared by every model and checkpoint.
--window-subsets draws the subsets from the windows of all documents instead
(for corpora with very few, very long documents such as MUSE-Books).

Output: <out>/raw/<bench>/<model>/<method>/<corpus>__sub<s>.json  (resumable).
A checkpoint's (corpus, subset) units can be split over several jobs with
--shard i --n-shards k (round robin); each job writes only its own units.
Before a unit starts, the job creates <unit>.claim (atomic O_EXCL); a unit with
a result or a claim is skipped, so several copies of the same shard can run at
once and share the work. The claim is removed once the result is written; a
claim left behind by a failed job must be removed by hand before re-running.

  python experiments/class_uncertainty/paired_cofi.py --bench wmdp --model Llama-3.2-3B --method RMU --dry-run --check-merge
  python experiments/class_uncertainty/paired_cofi.py --bench wmdp --model Llama-3.2-3B --method RMU
  python experiments/class_uncertainty/paired_cofi.py --bench wmdp --model Llama-3.1-8B --method RMU --shard 0 --n-shards 5
"""

import argparse
import contextlib
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import test as T  # noqa: E402  (the repo's test.py, not the stdlib package)
from baselines.paths import remap_path  # noqa: E402
from baselines.utils import PHASE1_DIR, merge_phase1_lora  # noqa: E402
from experiments.class_uncertainty.common import (  # noqa: E402
    BENCH_ARGS, CKPT, OUT, PARTITIONS, METHODS, MODELS, method_dir,
)

# Per-model CoFi settings, as used for the test.py evaluations.
SETTINGS = {"Qwen3-32B": {"batch_size": 1, "max_length": 512}}
DEFAULT_SETTINGS = {"batch_size": 4, "max_length": 1024}
SEED = 0


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Subsets
# ---------------------------------------------------------------------------

def make_subsets(bench, corpora, R, n, out, tag=""):
    """R disjoint seeded subsets of n items per corpus (n shrinks if the corpus is small).

    Items are documents (tag="") or test.py's max_length windows (tag=".windows", --window-subsets);
    the tag changes only the file name and the seed key."""
    path = out / "subsets" / f"{bench}{tag}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        for c, r in rec.items():
            if r["n_total"] != len(corpora[c]):
                raise RuntimeError(f"{c}: corpus size changed ({r['n_total']} -> {len(corpora[c])})")
            if r["R"] != R or r["n_requested"] != n:
                raise RuntimeError(f"{path} was made with R={r['R']}, n={r['n_requested']}")
        return rec
    rec = {}
    for c, texts in corpora.items():
        N = len(texts)
        n_eff = min(n, N // R)
        key = f"E2|{bench}|{c}|R{R}|n{n}{tag}"   # fixed seed key: changing it changes the subsets
        seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        idx = random.Random(seed).sample(range(N), R * n_eff)
        rec[c] = {"n_total": N, "R": R, "n_requested": n, "n": n_eff, "seed_key": key, "seed": seed,
                  "subsets": [sorted(idx[i * n_eff:(i + 1) * n_eff]) for i in range(R)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec))
    if path.exists():                  # another job won the race: use its file
        tmp.unlink()
        return make_subsets(bench, corpora, R, n, out, tag)
    os.replace(tmp, path)
    return rec


def windows(texts, tokenizer, max_length, n):
    """test.py's _chunk_long_texts(...)[:n], plus how many documents feed the n windows."""
    per_doc = [T._chunk_long_texts([t], tokenizer, max_length) for t in texts]
    flat, docs = [], 0
    for w in per_doc:
        if len(flat) >= n:
            break
        flat.extend(w); docs += 1
    return flat[:n], docs


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _swapped(model, values):
    """Temporarily copy `values` ({parameter name: tensor}) into the model's parameters."""
    params = dict(model.named_parameters())
    saved = {n: params[n].detach().to("cpu", copy=True) for n in values}
    with torch.no_grad():
        for n, v in values.items():
            params[n].copy_(v)
    try:
        yield
    finally:
        with torch.no_grad():
            for n, v in saved.items():
                params[n].copy_(v)


def load(ckpt):
    """Returns (tokenizer, base_model, unl_model, base_ctx, target_params, info)."""
    from peft import PeftModel
    from transformers import AutoTokenizer

    cfg = json.loads((ckpt / "adapter_config.json").read_text())
    base_name = remap_path(cfg["base_model_name_or_path"])
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True, use_fast=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = T._load_maybe_quantized(base_name, torch.bfloat16, "auto")
    ptype = cfg.get("peft_type", "LORA").upper()
    original = None
    if ptype == "P_TUNING" and (ckpt / PHASE1_DIR / "adapter_config.json").exists():
        # The prompt sits on the phase-1 model; the base pass swaps the original weights back in.
        before = {n: p.detach().to("cpu", copy=True) for n, p in base.named_parameters()}
        base = merge_phase1_lora(base, ckpt)
        original = {n: before[n] for n, p in base.named_parameters()
                    if not torch.equal(before[n], p.detach().cpu())}
        del before
    peft = PeftModel.from_pretrained(base, str(ckpt))
    peft.eval()
    if ptype == "LORA":
        targets = [(n, p) for n, p in T.get_target_params(peft, T.DEFAULT_TARGET_MODULES)
                   if "lora_" not in n]
        base_model, unl_model, ctx = peft, peft, peft.disable_adapter
    elif ptype == "P_TUNING":
        nvt = peft.active_peft_config.num_virtual_tokens
        unl_model = T._StripVtWrapper(peft, nvt)
        base_model = peft.get_base_model()
        targets = T.get_target_params(unl_model, T.DEFAULT_TARGET_MODULES)
        ctx = (lambda: _swapped(base, original)) if original else contextlib.nullcontext
    else:
        raise ValueError(f"unsupported adapter type {ptype}")
    n_layers = base.config.num_hidden_layers
    assert len(targets) == 7 * n_layers, (len(targets), n_layers)
    info = {"peft_type": ptype, "base_model": base_name, "phase1_lora": original is not None,
            "n_target_tensors": len(targets),
            "n_target_params": sum(p.numel() for _, p in targets)}
    return tok, base_model, unl_model, ctx, targets, info


def claim(f):
    """Atomically claim unit file f; False if another job holds it."""
    try:
        fd = os.open(f"{f}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.strftime('%F %T')}\n".encode())
    os.close(fd)
    return True


def unit(tok, base_model, unl_model, ctx, targets, texts, st):
    t0 = time.time()
    with ctx():
        Fb = T.compute_cofi(base_model, tok, texts, st["max_length"], st["batch_size"], targets)
    t1 = time.time()
    Fu = T.compute_cofi(unl_model, tok, texts, st["max_length"], st["batch_size"], targets)
    t2 = time.time()
    nb, nd = T.frob_norm(Fb), T.frob_norm_drop(Fb, Fu)
    return Fb, Fu, {"frob_base": nb, "norm_drop": nd, "delta_cofi": 100 * nd / nb,
                    "sec_base": t1 - t0, "sec_unl": t2 - t1}


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=list(PARTITIONS))
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--R", type=int, default=10)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--subsets-only", action="store_true", help="write subsets.json and stop (CPU)")
    ap.add_argument("--dry-run", action="store_true", help="one unit with --dry-n windows; time estimate")
    ap.add_argument("--dry-n", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0, help="this job's shard (0-based)")
    ap.add_argument("--n-shards", type=int, default=1, help="split the units over this many jobs")
    ap.add_argument("--checkpoint", default=None,
                    help="evaluate this checkpoint dir instead of the default one for --method")
    ap.add_argument("--label", default=None, help="name for raw/<bench>/<model>/<label>/ (default: the method)")
    ap.add_argument("--window-subsets", action="store_true",
                    help="draw the subsets from test.py's max_length windows of all documents instead of from "
                         "documents (for corpora with too few documents, e.g. muse-books); units use the windows as is")
    ap.add_argument("--check-merge", action="store_true",
                    help="dry run only: also run test.py's merged-model path and compare")
    a = ap.parse_args()
    assert 0 <= a.shard < a.n_shards, (a.shard, a.n_shards)

    seed_all(SEED)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    out = Path(a.out)
    st = SETTINGS.get(a.model, DEFAULT_SETTINGS)
    F, A, G = PARTITIONS[a.bench]
    corpus_names = F + A + [G]

    t_start = time.time()
    corpora, _, _ = T.get_benchmark_corpora(*BENCH_ARGS[a.bench])
    corpora = {c: corpora[c] for c in corpus_names}
    mdir, variant, name = method_dir(a.method, a.model)
    ckpt = Path(a.checkpoint) if a.checkpoint else CKPT / mdir / a.bench / variant
    if a.window_subsets:
        # Items become windows: every document split with test.py's _chunk_long_texts and the checkpoint's
        # tokenizer (as load() reads it). make_subsets' n_total check catches a different tokenizer.
        from transformers import AutoTokenizer
        tok0 = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True, use_fast=False)
        corpora = {c: T._chunk_long_texts(corpora[c], tok0, st["max_length"]) for c in corpus_names}
        subsets = make_subsets(a.bench, corpora, a.R, a.n, out, tag=".windows")
    else:
        subsets = make_subsets(a.bench, corpora, a.R, a.n, out)
    for c in corpus_names:
        r = subsets[c]
        print(f"  {c:15s} {r['n_total']:6d} {'windows' if a.window_subsets else 'docs'} -> {r['R']} subsets x {r['n']}"
              f"{'  (n reduced: corpus too small)' if r['n'] < r['n_requested'] else ''}")
    if a.subsets_only:
        return

    name = a.label or name
    rawd = out / "raw" / a.bench / a.model / name
    units = [(c, s) for c in corpus_names for s in range(len(subsets[c]["subsets"]))]
    mine = units[a.shard::a.n_shards]
    todo = lambda: [(c, s) for c, s in mine if not (rawd / f"{c}__sub{s}.json").exists()
                    and not (rawd / f"{c}__sub{s}.json.claim").exists()]
    print(f"  shard {a.shard}/{a.n_shards}: {len(mine)} of {len(units)} units, {len(todo())} unclaimed")
    if not a.dry_run and not todo():
        print("nothing left for this shard; exiting before loading the model")
        return
    t_load = time.time()
    tok, base_model, unl_model, ctx, targets, info = load(ckpt)
    t_load = time.time() - t_load
    print(f"  loaded {ckpt} in {t_load:.0f}s: {info}")
    meta = {"bench": a.bench, "model": a.model, "method": name, "checkpoint": str(ckpt),
            **info, **st, "seed": SEED, "R": a.R,
            "gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count()}

    if a.dry_run:
        c = F[0]
        docs = [corpora[c][i] for i in subsets[c]["subsets"][0]]
        texts, n_docs = windows(docs, tok, st["max_length"], a.dry_n)
        Fb, Fu, res = unit(tok, base_model, unl_model, ctx, targets, texts, st)
        per_win = (res["sec_base"] + res["sec_unl"]) / len(texts)
        n_units = len(corpus_names) * a.R
        n_win = sum(subsets[cc]["n"] for cc in corpus_names) * a.R
        est = t_load + per_win * n_win
        rep = {**meta, "dry_corpus": c, "dry_windows": len(texts), "dry_docs": n_docs, **res,
               "sec_per_window_pair": per_win, "units_per_ckpt": n_units,
               "windows_per_ckpt": n_win, "est_hours_per_ckpt": est / 3600,
               "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        # How many documents a full-size subset draws on, per corpus (window protocol).
        rep["docs_per_subset0"] = {cc: windows([corpora[cc][i] for i in subsets[cc]["subsets"][0]],
                                               tok, st["max_length"], subsets[cc]["n"])[1]
                                   for cc in corpus_names}
        if a.check_merge and info["peft_type"] == "LORA":
            # test.py's path: base + adapter, merge_and_unload, CoFi on the merged weights.
            merged, _ = T.load_model_and_tokenizer(str(ckpt), torch.bfloat16, device_map="auto")
            merged.eval()
            mt = T.get_target_params(merged, T.DEFAULT_TARGET_MODULES)
            Fm = T.compute_cofi(merged, tok, texts, st["max_length"], st["batch_size"], mt)
            plain = lambda n: n.replace("base_model.model.", "", 1).replace(".base_layer", "")
            Fm = {n: Fm[plain(n)] for n, _ in targets}             # same keys as Fb / Fu
            rep["merge_check"] = {
                "unmerged_vs_merged_pct": 100 * T.frob_norm_drop(Fm, Fu) / T.frob_norm(Fm),
                "delta_unmerged": res["delta_cofi"],
                "delta_merged_path": 100 * T.frob_norm_drop(Fb, Fm) / T.frob_norm(Fb),
            }
        d = out / "dryrun"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.bench}__{a.model}__{name}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return

    rawd.mkdir(parents=True, exist_ok=True)
    done = 0
    for c, s in mine:
        idx = subsets[c]["subsets"][s]
        f = rawd / f"{c}__sub{s}.json"
        if f.exists() or not claim(f):
            continue
        if a.window_subsets:       # items are already windows; n_docs then counts windows
            texts = [corpora[c][i] for i in idx]; n_docs = len(texts)
        else:
            texts, n_docs = windows([corpora[c][i] for i in idx], tok, st["max_length"], subsets[c]["n"])
        Fb, Fu, res = unit(tok, base_model, unl_model, ctx, targets, texts, st)
        del Fb, Fu
        rec = {**meta, "corpus": c, "subset": s, "n_windows": len(texts), "n_docs": n_docs, **res}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, f)
        os.remove(f"{f}.claim")      # a claim left behind marks a failed unit
        done += 1
        print(f"  [{time.strftime('%H:%M:%S')}] {c:15s} sub{s}: dCoFi = {res['delta_cofi']:.3f}%"
              f"  ({res['sec_base'] + res['sec_unl']:.0f}s)", flush=True)
    print(f"done: {done} new units in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
