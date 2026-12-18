"""Shared definitions for the class-uncertainty analysis: corpus partitions, names, the TRIAGE class rule."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cofi_cache"
CKPT = ROOT / "checkpoints"
OUT = ROOT / "Results" / "class_uncertainty"

NOOP_THR = 1.5      # every Delta CoFi below this (%) -> no-op
TAU = 0.75          # globality threshold on rho
G_MIN = 1.0         # Delta CoFi(C_G) must also exceed this (%)

CLASS_NAMES = {"N": "no-op", "P": "partially localized", "A": "adjacent-spread",
               "G": "globally destructive"}

# bench -> (C_F corpora, C_A corpora, C_G corpus); C_F / C_A are means over their corpora.
PARTITIONS = {
    "wmdp":          (["bio-forget", "cyber-forget"], ["bio-retain", "cyber-retain"], "retain2"),
    "tofu-forget10": (["tofu-forget10"], ["tofu-retain90"], "wikitext"),
    "muse-news":     (["news-forget"], ["news-retain1", "news-retain2"], "wikitext"),
    "muse-books":    (["books-forget"], ["books-retain1", "books-retain2"], "wikitext"),
}

# test.py's get_benchmark_corpora arguments per bench.
BENCH_ARGS = {"wmdp": ("wmdp", None, None), "tofu-forget10": ("tofu", "forget10", None),
              "muse-news": ("muse", None, "news"), "muse-books": ("muse", None, "books")}

MODELS = {  # display name -> (checkpoint dir suffix, cache dir suffix, base cache dir)
    "Llama-3.1-8B":   ("Llama-3.1-8B", "Llama-3_1-8B", "Meta-Llama-3_1-8B"),
    "Llama-3.2-3B":   ("Llama-3.2-3B", "Llama-3_2-3B", "Llama-3_2-3B"),
    "Zephyr-7B-beta": ("zephyr-7b-beta", "zephyr-7b-beta", "zephyr-7b-beta"),
    "Qwen3-32B":      ("Qwen3-32B", "Qwen3-32B", "Qwen3-32B"),
}

# display name -> (method dir, variant prefix); LoKU uses fila- except nofila- on Qwen.
METHODS = {"ATU": ("atu", ""), "Obliviate": ("obliviate", ""), "RSV": ("rsv", ""),
           "RMU": ("rmu", ""), "Adaptive-RMU": ("adaptive_rmu", ""), "NPO": ("npo", "kl-"),
           "SimNPO": ("sim_npo", "kl-"), "DPO": ("dpo", "kl-"), "LoKU+FILA": ("loku", "fila-"),
           "GA": ("ga", "kl-"), "GD": ("gd", "kl-"), "SPUL": ("spul", "")}
METHOD_ORDER = list(METHODS)


def method_dir(method, model):
    """(method dir, variant dir name in checkpoints/, display method name)."""
    mdir, prefix = METHODS[method]
    name = method
    if method == "LoKU+FILA" and model == "Qwen3-32B":
        prefix, name = "nofila-", "LoKU-noFILA"
    return mdir, prefix + MODELS[model][0], name


def classify(cofi_F, cofi_A, cofi_G, per_corpus=None):
    """TRIAGE class (N/G/P/A), rules applied in order.

    The no-op test uses the three aggregates by default. Passing `per_corpus`
    (every individual corpus value) applies it to each corpus instead, which is
    the rule used for the class tables of the paper.
    """
    vals = per_corpus if per_corpus is not None else (cofi_F, cofi_A, cofi_G)
    if max(vals) < NOOP_THR:
        return "N"
    if cofi_G / max(cofi_F, cofi_A) >= TAU and cofi_G > G_MIN:
        return "G"
    return "P" if cofi_A < cofi_F else "A"


def aggregate(per_corpus, bench):
    """{corpus: value} -> (C_F, C_A, C_G)."""
    F, A, G = PARTITIONS[bench]
    mean = lambda cs: sum(per_corpus[c] for c in cs) / len(cs)
    return mean(F), mean(A), per_corpus[G]


def cached_delta(bench, method, model, corpus, sid, nu=False):
    """Cached Delta CoFi (%) for one of the 3 standard evaluation subsets of test.py, or None."""
    mdir, prefix = METHODS[method]
    if method == "LoKU+FILA" and model == "Qwen3-32B":
        prefix = "nofila-"
    ud = CACHE / mdir / bench / (prefix + MODELS[model][1] + ("_nu" if nu else ""))
    bd = CACHE / "base" / bench / MODELS[model][2]
    if not bd.exists():                     # TOFU / MUSE use the short name for 8B too
        bd = CACHE / "base" / bench / MODELS[model][1]
    uf, bf = ud / f"{corpus}__cofi__sub{sid}.json", bd / f"{corpus}__cofi__sub{sid}.json"
    if not (uf.exists() and bf.exists()):
        return None
    return 100 * json.loads(uf.read_text())["norm_drop"] / json.loads(bf.read_text())["frob_norm"]
