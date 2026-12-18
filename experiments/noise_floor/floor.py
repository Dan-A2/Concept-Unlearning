"""Noise floors of CHess and CoFi on the BASE model, WMDP (GPU).

CHess floor, per (corpus, subset s) of test.py's 3 x 200 subsets:
  H1 = CHess(base, same samples, probe seed A), H2 = CHess(base, same samples, seed B)
  dCHess_null = 100 * ||H1 - H2|| / ||H1||       (test.py frob_norm_drop / frob_norm)
  Samples, settings and probe seeding follow test.py exactly: _subset_texts ->
  _chess_subsample -> _chunk_long_texts(...)[:n_chess]; compute_chess with
  base_seed (probe seed per batch and probe = md5(f"{seed}|{corpus}__sub{s}|{batch}|{h}")).

CoFi floor, per corpus: 3 NEW disjoint subsets of 200 documents (test.py's 3
subsets overlap: e.g. ~36 of 200 cyber-forget documents are shared by each pair);
windows as in test.py (_chunk_long_texts(...)[:200]); F_i = compute_cofi on subset i;
  dCoFi_null(i, j) = 100 * ||F_i - F_j|| / ||F_i||   for the 3 pairs.

As in test.py, the "base" side of each comparison (H1, F_i) has its norm taken in
fp32 and is then kept in fp16 (test.py stores base tensors as fp16 .pt and
computes drops against them); the other side stays fp32.

Output (one JSON per unit, resumable, atomic claims as in paired_cofi.py):
  <out>/raw/<model>/chess__<corpus>__sub<s>.json
  <out>/raw/<model>/cofi__<corpus>.json

  python experiments/noise_floor/floor.py --model Llama-3.1-8B --kind chess --dry-run
  python experiments/noise_floor/floor.py --model Llama-3.1-8B --kind chess --shard 0 --n-shards 5
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import test as T  # noqa: E402  (the repo's test.py)
from baselines.paths import remap_path  # noqa: E402
from experiments.class_uncertainty.common import CKPT, MODELS, PARTITIONS, method_dir  # noqa: E402
from experiments.class_uncertainty.paired_cofi import claim, seed_all  # noqa: E402

OUT = ROOT / "Results" / "noise_floor"
BENCH = "wmdp"
SUBSETS = [0, 1, 2]
N_PER_SUB = 200                 # test.py --n-samples-per-subset
SEED = 0                        # torch / numpy / random
PROBE_SEEDS = (1, 2)            # the two Rademacher probe seeds
COFI_R, COFI_N = 3, 200         # new disjoint subsets for the CoFi floor

# test.py settings per model; CHess without gradient checkpointing.
CHESS = {"Qwen3-32B": dict(K=1, batch=1, max_len=512, n=50)}
CHESS_DEFAULT = dict(K=4, batch=8, max_len=512, n=200)
COFI = {"Qwen3-32B": dict(batch=1, max_len=512)}
COFI_DEFAULT = dict(batch=4, max_len=1024)


def base_model_path(model):
    """The base model test.py used for this model on WMDP (from the ATU adapter)."""
    mdir, variant, _ = method_dir("ATU", model)
    cfg = json.loads((CKPT / mdir / BENCH / variant / "adapter_config.json").read_text())
    return remap_path(cfg["base_model_name_or_path"])


def paper_chess_texts(corpora, c, s, st, tok):
    """test.py's base CHess samples for (corpus, subset). Never writes to cofi_cache."""
    p = T._subset_index_path(c, s)
    assert p.exists(), f"missing paper subset {p}"
    sub = T._subset_texts(corpora[c], c, s, N_PER_SUB)
    sub = T._chess_subsample(sub, c, s, st["n"])
    return T._chunk_long_texts(sub, tok, st["max_len"])[:st["n"]]


def disjoint_subsets(c, N):
    key = f"E3|{BENCH}|{c}|cofi-floor|R{COFI_R}|n{COFI_N}"
    seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    n = min(COFI_N, N // COFI_R)
    idx = random.Random(seed).sample(range(N), COFI_R * n)
    return key, seed, [sorted(idx[i * n:(i + 1) * n]) for i in range(COFI_R)]


def to_half(d):
    """test.py _save_pt / _load_pt round trip: fp32 -> fp16 (back to fp32 inside frob_norm_drop)."""
    for k in d:
        d[k] = d[k].half()
    return d


def save(f, rec):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, f)
    os.remove(f"{f}.claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--kind", required=True, choices=["chess", "cofi"])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="time a few batches of one unit; estimate")
    ap.add_argument("--dry-batches", type=int, default=2)
    a = ap.parse_args()
    seed_all(SEED)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    T._BENCHMARK = BENCH
    out = Path(a.out)
    rawd = out / "raw" / a.model
    rawd.mkdir(parents=True, exist_ok=True)
    F, A, G = PARTITIONS[BENCH]
    names = F + A + [G]
    st = (CHESS if a.kind == "chess" else COFI).get(
        a.model, CHESS_DEFAULT if a.kind == "chess" else COFI_DEFAULT)

    if a.kind == "chess":
        units = [(c, s) for c in names for s in SUBSETS]
        fname = lambda u: rawd / f"chess__{u[0]}__sub{u[1]}.json"
    else:
        units = [(c, None) for c in names]
        fname = lambda u: rawd / f"cofi__{u[0]}.json"
    mine = units[a.shard::a.n_shards]
    todo = [u for u in mine if not fname(u).exists() and not Path(f"{fname(u)}.claim").exists()]
    print(f"  {a.kind} shard {a.shard}/{a.n_shards}: {len(mine)} of {len(units)} units, {len(todo)} unclaimed")
    if not a.dry_run and not todo:
        print("nothing left; exiting before loading the model")
        return

    t0 = time.time()
    corpora, _, _ = T.get_benchmark_corpora("wmdp", None, None)
    base = base_model_path(a.model)
    model, tok = T.load_model_and_tokenizer(base, torch.bfloat16, device_map="auto")
    model.eval()
    targets = T.get_target_params(model, T.DEFAULT_TARGET_MODULES)
    t_load = time.time() - t0
    meta = {"model": a.model, "base_model": base, "bench": BENCH, "kind": a.kind, **st,
            "seed": SEED, "n_target_params": sum(p.numel() for _, p in targets),
            "gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count()}
    print(f"  loaded {base} in {t_load:.0f}s; {meta}")

    def chess(texts, seed, c, s):
        return T.compute_chess(model, tok, texts, st["max_len"], st["batch"], targets, st["K"],
                               use_checkpointing=False, base_seed=seed, corpus_name=f"{c}__sub{s}")

    if a.dry_run:
        c = F[0]
        if a.kind == "chess":
            texts = paper_chess_texts(corpora, c, 0, st, tok)[:st["batch"] * a.dry_batches]
            t1 = time.time(); H1 = chess(texts, PROBE_SEEDS[0], c, 0); dt = time.time() - t1
            H2 = chess(texts, PROBE_SEEDS[1], c, 0)
            per_batch = dt / a.dry_batches
            batches = sum(-(-min(st["n"], N_PER_SUB) // st["batch"]) for _ in units)
            est = t_load + per_batch * batches * len(PROBE_SEEDS)
            res = {"dry_delta": 100 * T.frob_norm_drop(H1, H2) / T.frob_norm(H1)}
        else:
            docs = [corpora[c][i] for i in disjoint_subsets(c, len(corpora[c]))[2][0]]
            texts = T._chunk_long_texts(docs, tok, st["max_len"])[:st["batch"] * a.dry_batches]
            t1 = time.time(); T.compute_cofi(model, tok, texts, st["max_len"], st["batch"], targets)
            per_batch = (time.time() - t1) / a.dry_batches
            batches = len(units) * COFI_R * -(-COFI_N // st["batch"])
            est = t_load + per_batch * batches
            res = {}
        rep = {**meta, **res, "load_s": t_load, "sec_per_batch": per_batch, "batches_total": batches,
               "est_hours_model": est / 3600, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        d = out / "dryrun"; d.mkdir(parents=True, exist_ok=True)
        (d / f"{a.model}__{a.kind}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return

    for u in mine:
        f = fname(u)
        if f.exists() or not claim(f):
            continue
        c, s = u
        t1 = time.time()
        if a.kind == "chess":
            texts = paper_chess_texts(corpora, c, s, st, tok)
            H1 = chess(texts, PROBE_SEEDS[0], c, s)
            n1 = T.frob_norm(H1); H1 = to_half(H1)
            H2 = chess(texts, PROBE_SEEDS[1], c, s)
            n2, nd = T.frob_norm(H2), T.frob_norm_drop(H1, H2)
            del H1, H2
            rec = {**meta, "corpus": c, "subset": s, "probe_seeds": PROBE_SEEDS, "n_samples": len(texts),
                   "frob_1": n1, "frob_2": n2, "norm_drop": nd, "delta_null": 100 * nd / n1,
                   # n2 from fp32 H2, nd against fp16 H1: the symmetric version is approximate.
                   "delta_null_sym": 100 * nd / n2, "sec": time.time() - t1}
        else:
            key, seed, subs = disjoint_subsets(c, len(corpora[c]))
            Fs, norms, n_win = [], [], []
            for idx in subs:
                texts = T._chunk_long_texts([corpora[c][i] for i in idx], tok, st["max_len"])[:COFI_N]
                n_win.append(len(texts))
                Fi = T.compute_cofi(model, tok, texts, st["max_len"], st["batch"], targets)
                norms.append(T.frob_norm(Fi)); Fs.append(to_half(Fi))
            pairs = {}
            for i in range(COFI_R):
                for j in range(i + 1, COFI_R):
                    pairs[f"{i}-{j}"] = 100 * T.frob_norm_drop(Fs[i], Fs[j]) / norms[i]
            del Fs
            rec = {**meta, "corpus": c, "subset_seed_key": key, "subset_seed": seed, "subsets": subs,
                   "n_windows": n_win, "frob": norms, "delta_null_pairs": pairs,
                   "delta_null": sum(pairs.values()) / len(pairs), "sec": time.time() - t1}
        save(f, rec)
        print(f"  [{time.strftime('%H:%M:%S')}] {a.kind} {c} {'' if s is None else f'sub{s}'}: "
              f"floor = {rec['delta_null']:.3f}%  ({rec['sec']:.0f}s)", flush=True)
    print(f"done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
