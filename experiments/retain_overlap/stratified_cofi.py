"""Paired base / unlearned Delta CoFi on the stratified MUSE-Books subsets (GPU).

Reuses experiments/class_uncertainty/paired_cofi.py: load() (unmerged LoRA, base pass under
disable_adapter; SPUL through _StripVtWrapper), unit() (test.py compute_cofi / frob_norm /
frob_norm_drop on the same windows for base and unlearned model), claim() files, the per-model
settings (batch 4 x 1,024 tokens; Qwen3-32B batch 1 x 512), seed 0.

Windows come from Results/retain_overlap/windows.json (stratified_windows.py): for a window corpus, subset
s is a list of (doc, w) = window w of test.py's _chunk_long_texts([doc], tokenizer, max_length).
The window counts per document are checked against windows.json before use, so the windows are
exactly the ones the subsets were drawn from. wikitext (C_G) follows paired_cofi.py's document protocol
(Results/retain_overlap/subsets/muse-books.json, first window of each of 60 lines).

Output: Results/retain_overlap/raw/<model>/<method>/<corpus>__sub<s>.json (resumable, claims as in paired_cofi.py).

    python experiments/retain_overlap/stratified_cofi.py --model Llama-3.1-8B --method NPO --dry-run
    python experiments/retain_overlap/stratified_cofi.py --model Llama-3.1-8B --method NPO --shard 0 --n-shards 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import test as T  # noqa: E402
from experiments.class_uncertainty.common import CKPT, METHODS, MODELS, method_dir  # noqa: E402
from experiments.class_uncertainty.paired_cofi import DEFAULT_SETTINGS, SEED, SETTINGS, claim, load, seed_all, unit  # noqa: E402
from experiments.class_uncertainty.paired_cofi import windows as doc_windows  # noqa: E402

OUT = ROOT / "Results" / "retain_overlap"
BENCH = "muse-books"
WINDOW_CORPORA = ["books-forget", "books-retain1", "books-retain2", "books-retain2-dedup"]
SOURCE = {"books-retain2-dedup": "books-retain2"}


def family_of(win: dict, model: str) -> tuple[str, dict]:
    for fam, rec in win["families"].items():
        if model in rec["models"]:
            return fam, rec
    raise KeyError(model)


class WindowTexts:
    """Window texts of one corpus, cut per document on first use and checked against windows.json."""

    def __init__(self, docs, tok, max_len, windows_per_doc):
        self.docs, self.tok, self.max_len, self.n = docs, tok, max_len, windows_per_doc
        self.cache = {}

    def __call__(self, d: int, w: int) -> str:
        if d not in self.cache:
            ws = T._chunk_long_texts([self.docs[d]], self.tok, self.max_len)
            assert len(ws) == self.n[d], f"doc {d}: {len(ws)} windows, windows.json has {self.n[d]}"
            self.cache[d] = ws
        return self.cache[d][w]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--dry-run", action="store_true", help="8 forget + 8 wikitext windows; time estimate")
    ap.add_argument("--dry-n", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    a = ap.parse_args()
    seed_all(SEED)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    t_start = time.time()

    win = json.loads((OUT / "windows.json").read_text())
    fam, frec = family_of(win, a.model)
    st = SETTINGS.get(a.model, DEFAULT_SETTINGS)
    assert st["max_length"] == frec["max_length"], (st, frec["max_length"])
    wt = json.loads((OUT / "subsets" / f"{BENCH}.json").read_text())["wikitext"]

    units = [(c, s) for c in WINDOW_CORPORA for s in range(frec["corpora"][c]["R"])] + \
            [("wikitext", s) for s in range(wt["R"])]
    mdir, variant, name = method_dir(a.method, a.model)
    ckpt = CKPT / mdir / BENCH / variant
    rawd = OUT / "raw" / a.model / name
    mine = units[a.shard::a.n_shards]
    todo = lambda: [(c, s) for c, s in mine if not (rawd / f"{c}__sub{s}.json").exists()   # noqa: E731
                    and not (rawd / f"{c}__sub{s}.json.claim").exists()]
    print(f"  {a.model}/{name} ({fam}, max_length {st['max_length']}): shard {a.shard}/{a.n_shards}, "
          f"{len(mine)} of {len(units)} units, {len(todo())} unclaimed")
    if not a.dry_run and not todo():
        print("nothing left for this shard; exiting before loading the model")
        return

    T._BENCHMARK = BENCH
    corpora, _, _ = T.get_benchmark_corpora("muse", None, "books")
    t_load = time.time()
    tok, base_model, unl_model, ctx, targets, info = load(ckpt)
    t_load = time.time() - t_load
    print(f"  loaded {ckpt} in {t_load:.0f}s: {info}")
    texts_of = {c: WindowTexts(corpora[SOURCE.get(c, c)], tok, st["max_length"],
                               frec["corpora"][SOURCE.get(c, c)]["windows_per_doc"]) for c in WINDOW_CORPORA}
    meta = {"bench": BENCH, "model": a.model, "method": name, "checkpoint": str(ckpt), "family": fam,
            **info, **st, "seed": SEED, "gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count()}

    def subset_texts(c, s):
        if c == "wikitext":
            return doc_windows([corpora["wikitext"][i] for i in wt["subsets"][s]], tok, st["max_length"], wt["n"])[0]
        return [texts_of[c](d, w) for d, w in frec["corpora"][c]["subsets"][s]]

    if a.dry_run:
        rep = {**meta, "load_s": t_load}
        for c in ("books-forget", "wikitext"):
            texts = subset_texts(c, 0)[: a.dry_n]
            _, _, res = unit(tok, base_model, unl_model, ctx, targets, texts, st)
            rep[f"{c}_sec_per_window_pair"] = (res["sec_base"] + res["sec_unl"]) / len(texts)
            rep[f"{c}_dry_delta_cofi"] = res["delta_cofi"]
        n_full = sum(frec["corpora"][c]["R"] * frec["corpora"][c]["n"] for c in WINDOW_CORPORA)
        n_wt = wt["R"] * wt["n"]
        rep.update(units_per_ckpt=len(units), windows_per_ckpt={"book_windows": n_full, "wikitext": n_wt},
                   est_hours_per_ckpt=(t_load + rep["books-forget_sec_per_window_pair"] * n_full
                                       + rep["wikitext_sec_per_window_pair"] * n_wt) / 3600,
                   peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
        d = OUT / "dryrun"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"partB__{a.model}__{name}.json").write_text(json.dumps(rep, indent=1))
        print(json.dumps(rep, indent=1))
        return

    rawd.mkdir(parents=True, exist_ok=True)
    done = 0
    for c, s in mine:
        f = rawd / f"{c}__sub{s}.json"
        if f.exists() or not claim(f):
            continue
        texts = subset_texts(c, s)
        _, _, res = unit(tok, base_model, unl_model, ctx, targets, texts, st)
        rec = {**meta, "corpus": c, "subset": s, "n_windows": len(texts), **res}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, f)
        os.remove(f"{f}.claim")
        done += 1
        print(f"  [{time.strftime('%H:%M:%S')}] {c:20s} sub{s}: dCoFi = {res['delta_cofi']:.3f}%"
              f"  ({res['sec_base'] + res['sec_unl']:.0f}s)", flush=True)
    print(f"done: {done} new units in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
