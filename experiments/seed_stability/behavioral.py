"""Behavioural evaluation of a retrained-seed checkpoint (wmdp_bio, wmdp_cyber, all MMLU; lm-eval 0.4.5, 0-shot).

Reuses behavioral_full/evaluate.py (evaluate(), rows_from_samples()) and baselines.utils.load_merged_model,
so the numbers are comparable with the original checkpoints' results in Results/behavioral_full/samples/<model>/<method>.parquet.

Output: <out>/behavioral/<model>/<method>_seed<k>.parquet (+ .json)
  python experiments/seed_stability/behavioral.py --model Llama-3.1-8B --method RMU --seed 1
  python experiments/seed_stability/behavioral.py --model Llama-3.1-8B --method RMU --seed 1 --checkpoint <dir> --dry-run    # 10 q/task, timing
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.seed_stability.common import CASES, NEW_SEEDS, OUT, SEED, ckpt, label  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted({c[0] for c in CASES if c[1] == "wmdp"}))
    ap.add_argument("--method", required=True, choices=sorted({c[2] for c in CASES if c[1] == "wmdp"}))
    ap.add_argument("--seed", type=int, required=True, choices=NEW_SEEDS)
    ap.add_argument("--checkpoint", default=None, help="override the checkpoint dir (dry run)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-limit", type=int, default=10)
    a = ap.parse_args()
    assert (a.model, "wmdp", a.method) in CASES, f"not a WMDP seed-stability case: {a.model} {a.method}"
    from baselines.utils import load_merged_model
    from experiments.class_uncertainty.paired_cofi import seed_all
    from experiments.behavioral_full.evaluate import BATCH, TASKS, evaluate, rows_from_samples
    seed_all(SEED)
    path = a.checkpoint or str(ckpt(a.model, "wmdp", a.method, a.seed))
    lab = label(a.method, a.seed)
    sd = Path(a.out) / ("dryrun" if a.dry_run else "behavioral") / a.model
    sd.mkdir(parents=True, exist_ok=True)
    f = sd / f"{lab}.parquet"
    if f.exists() and not a.dry_run:
        print(f"  {f} exists; skipping")
        return
    t0 = time.time()
    model, tok, base = load_merged_model(path, None, False)
    t_load = time.time() - t0
    t1 = time.time()
    r = evaluate(model, tok, a.dry_limit if a.dry_run else None)
    t_eval = time.time() - t1
    df = pd.DataFrame(rows_from_samples(r["samples"]))
    acc = {t: v.get("acc,none") for t, v in r["results"].items() if t in ("wmdp_bio", "wmdp_cyber", "mmlu")}
    meta = {"model": a.model, "method": a.method, "seed": a.seed, "label": lab, "checkpoint": path,
            "base_model": base, "tasks": TASKS, "batch_size": BATCH, "eval_seed": SEED, "n_questions": len(df),
            "acc": acc, "gpu": torch.cuda.get_device_name(0), "load_s": t_load, "eval_s": t_eval}
    if a.dry_run:
        meta.update(dry_limit=a.dry_limit, est_hours=(t_load + t_eval / len(df) * (1273 + 1987 + 14042)) / 3600)
    tmp = f.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, f)
    f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
