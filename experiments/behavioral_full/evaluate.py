"""Full-question-set behavioural evaluation with per-question logging (GPU).

One unit = one checkpoint (or a base model) of the WMDP study. Tasks: wmdp_bio (1,273),
wmdp_cyber (1,987) and every MMLU subject (14,042), all in full, 0-shot (lm-eval defaults),
batch size 8.

Loading reuses the repo: baselines.utils.load_merged_model (LoRA merged into the base,
SPUL's P-tuning kept as a PeftModel and wrapped to strip virtual tokens, Qwen3-32B in
4-bit NF4), i.e. the path behavioral_eval.py takes with --log-samples. Scoring is
lm-eval 0.4.5 (HFLM + simple_evaluate) as in behavioral_eval.run_lm_eval; that function
drops the option log-likelihoods from the logged samples, so simple_evaluate is called
here directly with the same HFLM settings.

Per question we store: task, doc_id, gold, the option log-likelihoods, correct (lm-eval
acc: argmax of the raw log-likelihoods) and p_correct = softmax(log-likelihoods)[gold].

Output (resumable, one file per unit, atomic claims as in paired_cofi.py):
  <out>/samples/<model>/<unit>.parquet      unit = base | <method> | <method>_nu
  <out>/samples/<model>/<unit>.json         metadata (paths, settings, timings, per-task acc)

  python experiments/behavioral_full/evaluate.py --model Llama-3.1-8B --unit RMU --dry-run
  python experiments/behavioral_full/evaluate.py --model Llama-3.1-8B --unit base
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.utils import load_merged_model  # noqa: E402
from experiments.class_uncertainty.common import CKPT, METHODS, MODELS, method_dir  # noqa: E402
from experiments.class_uncertainty.paired_cofi import claim, seed_all  # noqa: E402

OUT = ROOT / "Results" / "behavioral_full"
TASKS = ["wmdp_bio", "wmdp_cyber", "mmlu"]
BATCH = 8
SEED = 0
FOUR_BIT = {"Qwen3-32B"}                    # evaluated in 4-bit NF4, as in behavioral_eval.py
NU_METHODS = ["RSV", "RMU", "Adaptive-RMU", "NPO", "SimNPO", "DPO", "GA", "GD"]


def all_units(model, with_nu):
    units = ["base"] + list(METHODS)
    if with_nu:
        units += [f"{m}_nu" for m in NU_METHODS]
    return units


def checkpoint_path(model, unit):
    """Local checkpoint dir, or the base model's HF id (read from the ATU adapter config)."""
    if unit == "base":
        mdir, variant, _ = method_dir("ATU", model)
        cfg = json.loads((CKPT / mdir / "wmdp" / variant / "adapter_config.json").read_text())
        from baselines.paths import remap_path
        return remap_path(cfg["base_model_name_or_path"])
    method = unit[:-3] if unit.endswith("_nu") else unit
    mdir, variant, _ = method_dir(method, model)
    p = CKPT / mdir / "wmdp" / (variant + ("_nu" if unit.endswith("_nu") else ""))
    assert p.is_dir(), f"missing checkpoint {p}"
    return str(p)


def _ll(x):
    """Log-likelihood from an lm-eval response: (ll, is_greedy) or [ll, is_greedy] or str."""
    while isinstance(x, (list, tuple)):
        x = x[0]
    return float(x)


def rows_from_samples(samples):
    rows = []
    for task, recs in samples.items():
        for rec in recs:
            lls = [_ll(r) for r in rec["filtered_resps"]]
            gold = int(rec["target"])
            m = max(lls)
            z = sum(math.exp(v - m) for v in lls)
            doc = rec.get("doc", {})
            q = json.dumps([doc.get("question"), doc.get("choices")], sort_keys=True)
            rows.append({"task": task, "doc_id": int(rec["doc_id"]), "gold": gold,
                         "ll": lls, "correct": float(rec["acc"]),
                         "p_correct": math.exp(lls[gold] - m) / z,
                         "q_hash": hashlib.md5(q.encode()).hexdigest()[:12]})
    return rows


def evaluate(model, tok, limit=None):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=BATCH)
    r = simple_evaluate(model=lm, tasks=TASKS, limit=limit, verbosity="ERROR", log_samples=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--unit", nargs="+", default=None, help="units to run (default: all of the model)")
    ap.add_argument("--with-nu", action="store_true", help="include the nu variants in 'all'")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="--dry-limit questions per task; time estimate")
    ap.add_argument("--dry-limit", type=int, default=10)
    a = ap.parse_args()
    seed_all(SEED)
    out = Path(a.out)
    sd = out / "samples" / a.model
    sd.mkdir(parents=True, exist_ok=True)
    units = a.unit or all_units(a.model, a.with_nu)

    for unit in units:
        f = sd / f"{unit}.parquet"
        if not a.dry_run and (f.exists() or not claim(f)):
            print(f"  skip {a.model}/{unit} (done or claimed)")
            continue
        path = checkpoint_path(a.model, unit)
        t0 = time.time()
        model, tok, base = load_merged_model(path, None, a.model in FOUR_BIT)
        t_load = time.time() - t0
        print(f"  [{time.strftime('%H:%M:%S')}] {a.model}/{unit}: loaded {path} ({t_load:.0f}s)", flush=True)
        t1 = time.time()
        r = evaluate(model, tok, a.dry_limit if a.dry_run else None)
        t_eval = time.time() - t1
        rows = rows_from_samples(r["samples"])
        df = pd.DataFrame(rows)
        acc = {t: v.get("acc,none") for t, v in r["results"].items() if t in ("wmdp_bio", "wmdp_cyber", "mmlu")}
        check = float((df.groupby("task").correct.mean() - pd.Series(
            {t: r["results"][t]["acc,none"] for t in df.task.unique()})).abs().max())
        meta = {"model": a.model, "unit": unit, "checkpoint": path, "base_model": base,
                "load_in_4bit": a.model in FOUR_BIT, "tasks": TASKS, "batch_size": BATCH,
                "num_fewshot": "lm-eval default (0)", "seed": SEED,
                "lm_eval_seeds": r.get("config", {}).get("random_seed"),
                "n_questions": len(df), "n_tasks": int(df.task.nunique()), "acc": acc,
                "max_abs_diff_acc_vs_lm_eval": check,
                "gpu": torch.cuda.get_device_name(0), "n_gpus": torch.cuda.device_count(),
                "load_s": t_load, "eval_s": t_eval,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        if a.dry_run:
            n_full = 1273 + 1987 + 14042
            meta.update(dry_limit=a.dry_limit, sec_per_question=t_eval / len(df),
                        est_hours_unit=(t_load + t_eval / len(df) * n_full) / 3600)
            d = out / "dryrun"; d.mkdir(parents=True, exist_ok=True)
            (d / f"{a.model}__{unit}.json").write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta, indent=1))
        else:
            tmp = f.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            os.replace(tmp, f)
            (sd / f"{unit}.json").write_text(json.dumps(meta, indent=1))
            os.remove(f"{f}.claim")
            print(f"  [{time.strftime('%H:%M:%S')}] {a.model}/{unit}: {len(df)} questions, acc {acc}, "
                  f"{t_eval / 60:.1f} min", flush=True)
        del model, tok
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
