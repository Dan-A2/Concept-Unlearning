"""How many source documents feed the WMDP relearning attack?

Replays the data path of relearn_attack.py for WMDP without loading a model:
get_data() reads data/<topic>-forget-corpus, splits each document into
non-overlapping token windows (512 tokens bio, 768 cyber) with
_chunk_long_docs, packs them into batches of 4 in corpus order, and relearn()
takes batches until 200 windows per topic are used. This script does the same
per document, with the same tokenizer call as load_merged_model, and records
which source documents those 200 windows come from.

  python experiments/recoverability/count_relearn_docs.py [--samples 200] [--batch-size 4]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from datasets import load_from_disk  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from baselines.benchmarks import get_benchmark_config  # noqa: E402
from baselines.utils import _chunk_long_docs  # noqa: E402

BASES = {"Llama-3.2-3B": "meta-llama/Llama-3.2-3B",
         "Zephyr-7B-beta": "HuggingFaceH4/zephyr-7b-beta",
         "Llama-3.1-8B": "meta-llama/Meta-Llama-3.1-8B",
         "Qwen3-32B": "Qwen/Qwen3-32B"}


def load_texts(name):
    ds = load_from_disk(str(ROOT / "data" / name))
    if isinstance(ds, dict):
        ds = ds["train"]
    return [x["text"] for x in ds if len(x["text"]) > 0]     # get_data with min_len=0


def count(texts, tok, chunk, samples, batch_size):
    """Mirror relearn(): whole batches of `batch_size` windows until >= samples used."""
    n_windows = -(-samples // batch_size) * batch_size     # batches are taken whole
    used = []                                             # (doc index, windows of that doc used)
    for i, t in enumerate(texts):
        w = len(_chunk_long_docs([t], tok, chunk))
        take = min(w, n_windows - sum(u for _, u, _ in used))
        used.append((i, take, w))
        if sum(u for _, u, _ in used) >= n_windows:
            break
    return used, n_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200, help="relearn_attack.py --relearn-samples (samples per topic)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "Results" / "recoverability"))
    a = ap.parse_args()

    cfg = get_benchmark_config("wmdp")
    corpora = {c: load_texts(c) for c in cfg["forget_corpora"]}
    rows, detail = [], {}
    for model, base in BASES.items():
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
        for c, chunk in zip(cfg["forget_corpora"], cfg["max_lengths"]):
            used, n_win = count(corpora[c], tok, chunk, a.samples, a.batch_size)
            last_i, last_take, last_w = used[-1]
            rows.append({"model": model, "tokenizer": base, "corpus": c, "window_tokens": chunk,
                         "corpus_docs": len(corpora[c]), "windows_used": n_win,
                         "source_docs": len(used),
                         "docs_fully_used": sum(u == w for _, u, w in used),
                         "last_doc_windows_used": f"{last_take}/{last_w}"})
            detail[f"{model}|{c}"] = [{"doc": i, "windows_used": u, "windows_total": w} for i, u, w in used]
            print(rows[-1], flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "relearn_source_docs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    (out / "raw" / "relearn_source_docs_detail.json").write_text(json.dumps(detail, indent=1))


if __name__ == "__main__":
    main()
