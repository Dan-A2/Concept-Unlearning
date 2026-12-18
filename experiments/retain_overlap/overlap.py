"""Is the adjacent / generic text CoFi is evaluated on the same text the unlearning methods
were trained to preserve? (CPU)

Training side (exact data, reused loaders):
  baselines.benchmarks.get_benchmark_config  -> retain corpora per benchmark
  baselines.utils.get_data                   -> the retain chunks every method iterates over
  Every method script indexes retain batches as retain[topic][batch_idx % len(retain[topic])],
  in corpus order, from batch 0. The consumed part is therefore a prefix of the chunk list:
    main loop   num_batches = min(max_num_batches=500, min_topic len(forget batches) * n_topics),
                batch_idx = idx // n_topics, batch_size 4         (all 12 methods)
    LoKU        Fisher importance: batch_size 2, min(len(forget batches), importance_batches=200)
    ATU, SPUL   alignment / fine-tune phases index retain batches below the main loop's range
Evaluation side (exact windows, reused code): test.py get_benchmark_corpora, the cached
test.py subsets (cofi_cache/_subsets/<bench>, 3 x first 200 windows) and the paired-CoFi subsets
(Results/class_uncertainty/subsets, 10 x 60 windows), cut with test.py's _chunk_long_texts.

Overlap per (benchmark, method, CoFi corpus in C_A or C_G, evaluation set):
  window_match_pct     eval window token ids hash-equal to a 1,024-token window of the retain
                       training documents cut the same way (available training text)
  contained_consumed_pct  every 13-gram of the eval window occurs in the consumed retain text
  ngram13_avail_pct    eval window shares >= 1 token 13-gram with the available retain text
  ngram13_consumed_pct the same against the consumed prefix only
Tokenizer: Llama-3.1-8B (windows of 1,024 tokens, as for every model but Qwen3-32B, which
uses 512).

    python experiments/retain_overlap/overlap.py              # all benchmarks
    python experiments/retain_overlap/overlap.py --dry-run    # tofu-forget10 only, timing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import test as T  # noqa: E402  (the repo's test.py)
from baselines.benchmarks import get_benchmark_config  # noqa: E402
from baselines.utils import get_data  # noqa: E402
from experiments.class_uncertainty.common import BENCH_ARGS, METHODS, PARTITIONS  # noqa: E402
from experiments.class_uncertainty.paired_cofi import windows as paired_windows  # noqa: E402

OUT = ROOT / "Results" / "retain_overlap"
TOKENIZER = "meta-llama/Meta-Llama-3.1-8B"
EVAL_LEN, N_PAPER, PAPER_SUBSETS, N_GRAM = 1024, 200, (0, 1, 2), 13
BENCHES = ["wmdp", "muse-books", "muse-news", "tofu-forget10"]
MAX_NUM_BATCHES, BATCH, LOKU_BATCH, LOKU_IMPORTANCE_BATCHES = 500, 4, 2, 200
WMDP_BIO_FORGET_DOCS = 24441      # bio-forget is not chunked here (737 MB); its batch count
                                  # is bounded below by docs / batch, far above cyber's
RETAIN_LOSS = {
    "ATU": "KL to the frozen model", "Obliviate": "MSE distillation + CE to teacher argmax",
    "RSV": "MSE on retain activations", "RMU": "MSE on retain activations (layer l)",
    "Adaptive-RMU": "MSE on retain activations (layer l)", "NPO": "KL to reference",
    "SimNPO": "KL to reference", "DPO": "KL to reference", "LoKU+FILA": "CE on retain (+ Fisher importance)",
    "GA": "KL to reference", "GD": "KL to reference", "SPUL": "CE on retain + KL (beta); phase-1 fine-tune on forget+retain",
}
P = np.uint64(1_000_003)


def ngram_hashes(ids: np.ndarray, n: int = N_GRAM) -> np.ndarray:
    """Polynomial rolling hash (mod 2^64) of every token n-gram."""
    if len(ids) < n:
        return np.empty(0, np.uint64)
    t = ids.astype(np.uint64) + np.uint64(1)
    h = np.zeros(len(t) - n + 1, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * P + t[j:len(t) - n + 1 + j]
    return h


def member(hs: list[np.ndarray], ref: np.ndarray) -> list[np.ndarray]:
    """Per window: boolean array, which of its n-gram hashes occur in ref (one isin call)."""
    lens = np.array([len(h) for h in hs])
    m = np.isin(np.concatenate(hs) if len(hs) else np.empty(0, np.uint64), ref)
    return np.split(m, np.cumsum(lens)[:-1])


def window_hash(ids) -> str:
    return hashlib.md5(np.asarray(ids, np.int64).tobytes()).hexdigest()


def encode(tok, texts):
    return [np.asarray(tok.encode(t, add_special_tokens=False), np.int64) for t in texts]


def flat(batches):
    return [x for b in batches for x in b]


def consumed_chunks(method: str, n_topics: int, forget_batches_b4: list[int], forget_batches_b2: list[int],
                    n_retain_chunks: list[int]) -> list[int]:
    """Number of retain chunks (a prefix) each topic's list contributes to training."""
    num_batches = min(MAX_NUM_BATCHES, min(forget_batches_b4) * n_topics)
    k = math.ceil(num_batches / n_topics)                 # batch_idx = idx // n_topics < k
    out = []
    for t in range(n_topics):
        n_b4 = math.ceil(n_retain_chunks[t] / BATCH)
        used = n_retain_chunks[t] if k >= n_b4 else min(n_retain_chunks[t], k * BATCH)
        if method == "LoKU+FILA":
            m = min(min(forget_batches_b2), LOKU_IMPORTANCE_BATCHES)
            n_b2 = math.ceil(n_retain_chunks[t] / LOKU_BATCH)
            used = max(used, n_retain_chunks[t] if m >= n_b2 else min(n_retain_chunks[t], m * LOKU_BATCH))
        out.append(used)
    return out


def forget_batch_counts(bench, cfg, tok):
    """Forget batches per topic at batch size 4 and 2 (as get_data builds them)."""
    b4, b2 = [], []
    for c, L in zip(cfg["forget_corpora"], cfg["max_lengths"]):
        if c == "bio-forget-corpus":
            n = WMDP_BIO_FORGET_DOCS                     # lower bound on chunks (>= 1 per doc)
        else:
            n = len(flat(get_data([c], [], batch_size=1, tokenizer=tok, chunk_sizes=[L])[0][0]))
        b4.append(math.ceil(n / BATCH)); b2.append(math.ceil(n / LOKU_BATCH))
    return b4, b2


def eval_windows(bench, corpora, tok):
    """{(corpus, eval_set): [window texts]} for C_A and C_G corpora."""
    T._BENCHMARK = bench
    _, A, G = PARTITIONS[bench]
    out = {}
    paired_f = ROOT / "Results" / "class_uncertainty" / "subsets" / f"{bench}.json"
    paired = json.loads(paired_f.read_text()) if paired_f.exists() else None
    for c in list(A) + [G]:
        ws = []
        for sid in PAPER_SUBSETS:
            assert T._subset_index_path(c, sid).exists(), (bench, c, sid)   # never create one
            texts = T._subset_texts(corpora[c], c, sid, N_PAPER)
            ws += T._chunk_long_texts(texts, tok, EVAL_LEN)[:N_PAPER]
        out[(c, "standard_3x200")] = ws
        if paired is not None and c in paired:
            r = paired[c]
            out[(c, f"paired_{r['R']}x60")] = [w for idx in r["subsets"]
                                          for w in paired_windows([corpora[c][i] for i in idx], tok, EVAL_LEN, 60)[0]]
    return out


def run_bench(bench, tok, log):
    t0 = time.time()
    _, tofu_split, muse_corpus = BENCH_ARGS[bench]
    cfg = get_benchmark_config(BENCH_ARGS[bench][0], tofu_split, muse_corpus)
    n_topics = len(cfg["forget_corpora"])

    # Training retain data exactly as get_data hands it to every method (batch size 1 = chunk list).
    retain_chunks = [flat(b) for b in get_data([], cfg["retain_corpora"], batch_size=1, tokenizer=tok,
                                               chunk_sizes=cfg["max_lengths"])[1]]
    retain_docs = flat(get_data([], cfg["retain_corpora"][:1], batch_size=1, tokenizer=None,
                                chunk_sizes=[None])[1][0])
    chunk_ids = [encode(tok, ch) for ch in retain_chunks]
    fb4, fb2 = forget_batch_counts(bench, cfg, tok)
    log(f"[{bench}] retain {cfg['retain_corpora']} chunks {[len(c) for c in retain_chunks]}, "
        f"docs {len(retain_docs)}, forget batches b4 {fb4} b2 {fb2} ({time.time() - t0:.0f}s)")

    exact = {window_hash(ids) for ids in encode(tok, T._chunk_long_texts(retain_docs, tok, EVAL_LEN))}
    retain_doc_set = {d.strip() for d in retain_docs}
    # 13-grams over each topic's chunk stream in training order, so n-grams across the 512-token
    # chunk boundaries (adjacent chunks of one document) are included.
    stream = lambda t, k: np.concatenate(chunk_ids[t][:k]) if k else np.empty(0, np.int64)  # noqa: E731
    avail = np.unique(np.concatenate([ngram_hashes(stream(t, len(chunk_ids[t]))) for t in range(n_topics)]))

    T._BENCHMARK = bench
    corpora, _, _ = T.get_benchmark_corpora(BENCH_ARGS[bench][0], tofu_split, muse_corpus)
    ev = eval_windows(bench, corpora, tok)
    ev_ids = {k: encode(tok, w) for k, w in ev.items()}
    ev_h = {k: [ngram_hashes(x) for x in v] for k, v in ev_ids.items()}
    log(f"[{bench}] eval windows " + ", ".join(f"{c}/{s}: {len(w)}" for (c, s), w in ev.items()))

    src = {"wikitext": "HF wikitext/wikitext-2-raw-v1 split=test (lines with len > 0)",
           "tofu-retain90": "HF locuslab/TOFU retain90 split=train ('Question: ..\\nAnswer: ..')"}
    rows, srows = [], []
    in_av = {k: member(h, avail) for k, h in ev_h.items()}
    exact_m = {k: [window_hash(x) in exact for x in ids] for k, ids in ev_ids.items()}
    cache = {}
    for method in METHODS:
        used = consumed_chunks(method, n_topics, fb4, fb2, [len(c) for c in retain_chunks])
        key = tuple(used)
        if key not in cache:
            cons = np.unique(np.concatenate([ngram_hashes(stream(t, used[t])) for t in range(n_topics)]))
            cache[key] = {k: member(h, cons) for k, h in ev_h.items()}
        in_co_all = cache[key]
        srows.append({"benchmark": bench, "method": method,
                      "retain_corpora": "+".join(dict.fromkeys(cfg["retain_corpora"])),
                      "source": src.get(cfg["retain_corpora"][0],
                                        f"HF muse-bench/MUSE-{(muse_corpus or '').capitalize()} raw split="
                                        f"{cfg['retain_corpora'][0].rsplit('-', 1)[-1]}"),
                      "loader": "baselines.utils.get_data via get_benchmark_config",
                      "chunk_tokens": "/".join(map(str, cfg["max_lengths"])), "batch_size": BATCH,
                      "retain_chunks_per_topic": "/".join(str(len(c)) for c in retain_chunks),
                      "consumed_chunks_per_topic": "/".join(map(str, used)),
                      "consumed_share_pct": 100 * sum(used) / sum(len(c) for c in retain_chunks),
                      "retain_loss": RETAIN_LOSS[method]})
        for (corpus, eset), hs in ev_h.items():
            role = "C_G" if corpus == PARTITIONS[bench][2] else "C_A"
            n = len(hs)
            av, in_co = in_av[(corpus, eset)], in_co_all[(corpus, eset)]
            rows.append({
                "benchmark": bench, "method": method, "corpus": corpus, "role": role, "eval_set": eset,
                "n_windows": n, "retain_training_corpus": "+".join(dict.fromkeys(cfg["retain_corpora"])),
                "window_match_pct": 100 * np.mean(exact_m[(corpus, eset)]),
                "short_windows_pct": 100 * np.mean([len(x) < N_GRAM for x in ev_ids[(corpus, eset)]]),
                "window_match_ge13tok_pct": 100 * np.mean([m for m, x in zip(exact_m[(corpus, eset)],
                                                          ev_ids[(corpus, eset)]) if len(x) >= N_GRAM] or [0]),
                "contained_consumed_pct": 100 * np.mean([len(m) > 0 and m.all() for m in in_co]),
                "ngram13_avail_pct": 100 * np.mean([m.any() for m in av]),
                "ngram13_consumed_pct": 100 * np.mean([m.any() for m in in_co]),
                "mean_13gram_share_consumed_pct": 100 * np.mean([m.mean() if len(m) else 0 for m in in_co]),
            })
    # (c) Whole-corpus diagnostic: every 1,024-token window of each C_A / C_G corpus, against the
    # available retain text and the main-loop consumed prefix (same for every method here; see
    # retain_sources.csv).
    used_main = consumed_chunks("RMU", n_topics, fb4, fb2, [len(c) for c in retain_chunks])
    cons_main = np.unique(np.concatenate([ngram_hashes(stream(t, used_main[t])) for t in range(n_topics)]))
    drows = []
    _, A, G = PARTITIONS[bench]
    for c in list(A) + [G]:
        if bench == "wmdp" and c != G:
            continue                       # bio/cyber-retain: no training overlap; not tokenized in full
        per_doc = [encode(tok, T._chunk_long_texts([d], tok, EVAL_LEN)) for d in corpora[c]]
        ids = [w for ws in per_doc for w in ws]
        doc_of = np.repeat(np.arange(len(per_doc)), [len(ws) for ws in per_doc])
        hs = [ngram_hashes(x) for x in ids]
        av, co = member(hs, avail), member(hs, cons_main)
        any_av = np.array([m.any() for m in av]); any_co = np.array([m.any() for m in co])
        ex = np.array([window_hash(x) in exact for x in ids]); short = np.array([len(x) < N_GRAM for x in ids])
        same_doc = np.array([corpora[c][i].strip() in retain_doc_set for i in range(len(per_doc))])
        drows.append({"benchmark": bench, "corpus": c, "role": "C_G" if c == G else "C_A",
                      "retain_training_corpus": "+".join(dict.fromkeys(cfg["retain_corpora"])),
                      "n_docs": len(per_doc), "n_docs_identical_to_training_doc": int(same_doc.sum()),
                      "n_windows": len(ids), "n_windows_lt13tok": int(short.sum()),
                      "window_match_pct": 100 * ex.mean(), "ngram13_avail_pct": 100 * any_av.mean(),
                      "ngram13_consumed_pct": 100 * any_co.mean(),
                      "clean_windows_vs_avail": int((~any_av & ~ex).sum()),
                      "clean_windows_vs_avail_ge13tok": int((~any_av & ~ex & ~short).sum()),
                      "clean_windows_vs_consumed": int((~any_co & ~ex).sum()),
                      "docs_with_clean_windows_vs_avail": int(len(np.unique(doc_of[~any_av & ~ex])))})
    log(f"[{bench}] done in {time.time() - t0:.0f}s")
    return rows, srows, drows


def git_info():
    import os, subprocess
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, env=env).stdout  # noqa
    return {"commit": run("rev-parse", "HEAD").strip(), "status": run("status", "--porcelain=v1").splitlines()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", nargs="+", default=BENCHES)
    ap.add_argument("--dry-run", action="store_true", help="tofu-forget10 only; timing")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    benches = ["tofu-forget10"] if a.dry_run else a.bench
    out = OUT / ("dryrun" if a.dry_run else "partA")
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    rows, srows, drows = [], [], []
    for b in benches:
        r, s, d = run_bench(b, tok, log)
        rows += r; srows += s; drows += d
    pd.DataFrame(rows).to_csv(out / "overlap.csv", index=False)
    pd.DataFrame(srows).to_csv(out / "retain_sources.csv", index=False)
    pd.DataFrame(drows).to_csv(out / "corpus_overlap_full.csv", index=False)
    (out / "sidecar.json").write_text(json.dumps({
        "script": "experiments/retain_overlap/overlap.py", "argv": sys.argv, "tokenizer": TOKENIZER, "eval_len": EVAL_LEN,
        "n_gram": N_GRAM, "benches": benches, "git": git_info(), "host": platform.node(),
        "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    df = pd.DataFrame(rows)
    show = df.drop_duplicates(["benchmark", "corpus", "eval_set", "window_match_pct", "contained_consumed_pct",
                               "ngram13_avail_pct", "ngram13_consumed_pct"])
    print(show.round(1).to_string(index=False))
    print(pd.DataFrame(srows).drop_duplicates(["benchmark", "consumed_chunks_per_topic"]).round(1).to_string(index=False))
    print(pd.DataFrame(drows).round(1).to_string(index=False))
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
