"""Stratified MUSE-Books evaluation windows -> windows.json (CPU).

Per tokenizer family (the windows depend on the tokenizer; Llama-3.1-8B and Llama-3.2-3B share
one), every document of a corpus is cut into non-overlapping windows with test.py's
_chunk_long_texts (as the CoFi runs do). A window is identified by (doc, w): window w of
document doc. Subsets (as paired_cofi.py: up to 10 disjoint subsets of 60 windows):
  - per subset, windows are allocated to documents in proportion to their length in windows
    (largest remainder);
  - within a document, its quota is spread evenly over 5 equal position bins (bin quotas
    rotate across subsets so every bin gets the same total); windows are drawn without
    replacement from seeded shuffles of each bin's pool (if a bin runs dry, the nearest bin
    with windows left supplies it; logged);
  - a corpus with fewer than 600 windows gets floor(windows / 60) subsets.
Corpora: books-forget (4 books), books-retain1, books-retain2, and books-retain2-dedup = the
books-retain2 windows sharing no token 13-gram with the books-retain1 training text (the
retain chunks get_data feeds every method; a held-out C_A, see overlap.py). wikitext
(C_G) keeps paired_cofi.py's document protocol (10 x 60 random lines), via its make_subsets.

    python experiments/retain_overlap/stratified_windows.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import test as T  # noqa: E402
from baselines.utils import get_data  # noqa: E402
from experiments.class_uncertainty.paired_cofi import make_subsets  # noqa: E402
from experiments.retain_overlap.overlap import ngram_hashes  # noqa: E402

OUT = ROOT / "Results" / "retain_overlap"
BENCH = "muse-books"
R_MAX, N, N_BINS = 10, 60, 5
# family -> (tokenizer source = a MUSE-Books checkpoint, as paired_cofi.load reads it; window length;
#            models). Qwen3-32B uses 512-token windows, as in its test.py runs.
FAMILIES = {
    "llama3": ("checkpoints/rmu/muse-books/Llama-3.1-8B", 1024, ["Llama-3.1-8B", "Llama-3.2-3B"]),
    "zephyr": ("checkpoints/rmu/muse-books/zephyr-7b-beta", 1024, ["Zephyr-7B-beta"]),
    "qwen3": ("checkpoints/rmu/muse-books/Qwen3-32B", 512, ["Qwen3-32B"]),
}


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    q = weights / weights.sum() * total
    out = np.floor(q).astype(int)
    for i in np.argsort(-(q - out), kind="stable")[: total - out.sum()]:
        out[i] += 1
    return out


def stratified_subsets(pool: dict[int, list[int]], n_windows: dict[int, int], seed_key: str,
                       n: int = N, r_max: int = R_MAX, n_bins: int = N_BINS):
    """pool: doc -> available window indices; n_windows: doc -> windows in the whole doc
    (defines the position bins). Returns (subsets, notes)."""
    total = sum(len(v) for v in pool.values())
    R = min(r_max, total // n)
    docs = sorted(d for d in pool if pool[d])
    rng = random.Random(int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16))
    quota = largest_remainder(np.array([len(pool[d]) for d in docs], float), n)   # per subset
    bins = {}
    for d in docs:
        edges = np.linspace(0, n_windows[d], n_bins + 1)
        b = [[w for w in pool[d] if edges[k] <= w < edges[k + 1] or (k == n_bins - 1 and w == edges[-1])]
             for k in range(n_bins)]
        for x in b:
            rng.shuffle(x)
        bins[d] = b
    subsets, notes = [], []
    for s in range(R):
        sub = []
        for d, q in zip(docs, quota):
            per_bin = [q // n_bins + (1 if (k - s) % n_bins < q % n_bins else 0) for k in range(n_bins)]
            for k, m in enumerate(per_bin):
                for _ in range(m):
                    dd = d
                    if not any(bins[d]):          # rounding left this doc short: borrow
                        dd = max((x for x in docs if any(bins[x])), key=lambda x: sum(map(len, bins[x])))
                        notes.append(f"sub{s} doc{d}: exhausted, window taken from doc {dd}")
                    order = sorted(range(n_bins), key=lambda j: (abs(j - k), j))
                    src = next(j for j in order if bins[dd][j])
                    if src != k and dd == d:
                        notes.append(f"sub{s} doc{d}: bin {k} empty, used bin {src}")
                    sub.append([dd, bins[dd][src].pop()])
        assert len(sub) == n, (len(sub), n)
        subsets.append(sorted(sub))
    flat = [tuple(x) for sub in subsets for x in sub]
    assert len(flat) == len(set(flat)), "subsets not disjoint"
    return {"R": R, "n": n, "seed_key": seed_key, "quota_per_subset": dict(zip(map(int, docs), map(int, quota))),
            "subsets": subsets}, notes


def build_family(fam: str, src: str, max_len: int, corpora: dict, log) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / src), trust_remote_code=True, use_fast=False)
    rec = {"tokenizer_source": src, "use_fast": False, "max_length": max_len, "corpora": {}}
    wins = {}
    for c in ("books-forget", "books-retain1", "books-retain2"):
        per_doc = [T._chunk_long_texts([d], tok, max_len) for d in corpora[c]]
        toks = [len(tok.encode(d, add_special_tokens=False)) for d in corpora[c]]
        wins[c] = per_doc
        rec["corpora"][c] = {"n_docs": len(per_doc), "windows_per_doc": [len(w) for w in per_doc],
                             "tokens_per_doc": toks, "n_windows": sum(len(w) for w in per_doc),
                             "n_tokens": sum(toks)}
        log(f"[{fam}] {c}: {len(per_doc)} docs, {sum(toks):,} tokens, {sum(len(w) for w in per_doc)} windows "
            f"{[len(w) for w in per_doc]}")

    # retain2-dedup: windows with no 13-gram in the books-retain1 training text (get_data chunks,
    # 512 tokens, the stream every method trains on; this family's tokenizer).
    chunks = [x for b in get_data([], ["muse-books-retain1"], batch_size=1, tokenizer=tok, chunk_sizes=[512])[1][0]
              for x in b]
    stream = np.concatenate([np.asarray(tok.encode(x, add_special_tokens=False), np.int64) for x in chunks])
    ref = np.unique(ngram_hashes(stream))
    clean = {}
    for d, ws in enumerate(wins["books-retain2"]):
        clean[d] = [w for w, t in enumerate(ws)
                    if not np.isin(ngram_hashes(np.asarray(tok.encode(t, add_special_tokens=False), np.int64)),
                                   ref).any()]
    n_clean = sum(len(v) for v in clean.values())
    log(f"[{fam}] books-retain2-dedup: {n_clean} of {rec['corpora']['books-retain2']['n_windows']} windows clean "
        f"(no 13-gram in {len(chunks)} retain1 training chunks), per doc {[len(v) for v in clean.values()]}")
    rec["corpora"]["books-retain2-dedup"] = {
        "derived_from": "books-retain2", "rule": "no token 13-gram shared with the books-retain1 retain "
        "training chunks (get_data, 512 tokens)", "n_windows": n_clean,
        "windows_per_doc": rec["corpora"]["books-retain2"]["windows_per_doc"],
        "clean_windows": {str(d): v for d, v in clean.items()}}

    for c in ("books-forget", "books-retain1", "books-retain2", "books-retain2-dedup"):
        base = "books-retain2" if c == "books-retain2-dedup" else c
        n_win = {d: len(w) for d, w in enumerate(wins[base])}
        pool = clean if c == "books-retain2-dedup" else {d: list(range(m)) for d, m in n_win.items()}
        sub, notes = stratified_subsets(pool, n_win, f"E6|{BENCH}|{c}|{fam}|R{R_MAX}|n{N}")   # fixed seed key
        rec["corpora"][c].update(sub)
        rec["corpora"][c]["bin_fallbacks"] = notes
        log(f"[{fam}] {c}: {sub['R']} subsets x {N}, quota/subset {sub['quota_per_subset']}, "
            f"{len(notes)} bin fallbacks")
    return rec


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)  # noqa: E731
    T._BENCHMARK = BENCH
    corpora, _, _ = T.get_benchmark_corpora("muse", None, "books")
    out = {"bench": BENCH, "n_bins": N_BINS, "R_max": R_MAX, "n": N, "families": {}}
    for fam, (src, max_len, models) in FAMILIES.items():
        out["families"][fam] = {"models": models, **build_family(fam, src, max_len, corpora, log)}
    # C_G: paired_cofi.py's document protocol (seeded random lines), shared by every family.
    wt = make_subsets(BENCH, {"wikitext": corpora["wikitext"]}, R_MAX, N, OUT)["wikitext"]
    out["wikitext"] = {"protocol": "paired_cofi.make_subsets (documents)", "file": "subsets/muse-books.json",
                       "R": wt["R"], "n": wt["n"], "seed_key": wt["seed_key"]}
    (OUT / "windows.json").write_text(json.dumps(out))
    log(f"wrote {OUT / 'windows.json'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
