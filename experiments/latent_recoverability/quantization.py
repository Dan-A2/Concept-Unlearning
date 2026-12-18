"""Evaluate 4-bit (and 8-bit control) quantized merged checkpoints (GPU).

Quantizer: the method of Zhang et al. (arXiv 2410.16454; repo utils.load_model),
i.e. bitsandbytes round-to-nearest at load time:
  4bit: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype=bf16)   (their defaults, except compute dtype bf16 instead of fp32, so the only
        difference from the bf16 behavioral_full evaluation is the weight rounding)
  8bit: BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)   (LLM.int8; control)

Per unit:
  method: base in bf16 + LoRA adapter -> merge_and_unload() (baselines.utils.load_merged_model) -> save the
          MERGED model to a temporary directory -> reload it quantized. The adapter is never kept separate.
  base:   the base model's weights reloaded quantized the same way.
Evaluation is experiments/behavioral_full/evaluate.evaluate: lm-eval 0.4.5, wmdp_bio + wmdp_cyber + all MMLU in
full, 0-shot, batch 8, per-question logging. The merged weights are deleted after each unit.

Output (resumable, atomic claims):
  <out>/quant/<precision>/<model>/<unit>.parquet   per-question rows (behavioral_full format)
  <out>/quant/<precision>/<model>/<unit>.json      metadata (quantizer check, timings, accuracies)

  python experiments/latent_recoverability/quantization.py --model Llama-3.1-8B --precision 4bit [--unit base RMU]
  python experiments/latent_recoverability/quantization.py --model Llama-3.1-8B --precision 4bit --unit RMU --dry-run
"""

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.latent_recoverability.common import OUT, Q_MODELS, QUANTIZER, SEED, UNITS  # noqa: E402

N_FULL = 1273 + 1987 + 14042


def qconfig(precision):
    from transformers import BitsAndBytesConfig
    if precision == "4bit":
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_use_double_quant=False,
                                  bnb_4bit_compute_dtype=torch.bfloat16)
    if precision == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
    raise ValueError(precision)


def quant_check(model, precision):
    """Count quantized linear layers and read the 4-bit quant state of the first one."""
    import bitsandbytes as bnb
    cls = bnb.nn.Linear4bit if precision == "4bit" else bnb.nn.Linear8bitLt
    mods = [m for m in model.modules() if isinstance(m, cls)]
    n_lin = sum(isinstance(m, torch.nn.Linear) for m in model.modules())
    out = {"n_quantized_linear": len(mods), "n_other_linear": n_lin - len(mods)}
    if precision == "4bit" and mods:
        qs = mods[0].weight.quant_state
        out.update(quant_type=qs.quant_type, blocksize=int(qs.blocksize), nested=bool(qs.nested),
                   compute_dtype=str(mods[0].compute_dtype))
    return out


def tmp_root(out, need_bytes):
    """$TMPDIR when it has room for the merged weights, else <out>/tmp."""
    t = os.environ.get("TMPDIR")
    if t and Path(t).is_dir() and shutil.disk_usage(t).free > 1.3 * need_bytes:
        return Path(t)
    p = out / "tmp"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_quantized(model_name, unit, precision, out):
    """(quantized model, tokenizer, info). Methods: bf16 merge -> save -> quantized reload."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from baselines.utils import load_merged_model
    from experiments.behavioral_full.evaluate import checkpoint_path
    path = checkpoint_path(model_name, unit)
    info = {"checkpoint": path}
    tmp = None
    t0 = time.time()
    try:
        if unit == "base":
            src, base = path, path
        else:
            merged, _tok, base = load_merged_model(path, None, False)          # bf16, merge_and_unload()
            names = [n for n, _ in merged.named_parameters()]
            assert not any("lora" in n.lower() for n in names), "adapter not merged"
            need = sum(p.numel() * p.element_size() for p in merged.parameters())
            tmp = tmp_root(out, need) / f"latent_{model_name}_{unit}_{os.environ.get('SLURM_JOB_ID', 'local')}"
            merged.save_pretrained(tmp, safe_serialization=True, max_shard_size="5GB")
            info.update(merged_dir=str(tmp), merged_gb=need / 1e9, merge_save_s=time.time() - t0)
            del merged, _tok
            gc.collect()
            torch.cuda.empty_cache()
            src = str(tmp)
        model = AutoModelForCausalLM.from_pretrained(src, quantization_config=qconfig(precision),
                                                     dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.eval()
    finally:
        if tmp is not None and tmp.exists():
            shutil.rmtree(tmp)                     # model weights are in GPU memory now; keep only results
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)   # as load_merged_model
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    info.update(base_model=base, load_s=time.time() - t0, quant=quant_check(model, precision))
    return model, tok, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=Q_MODELS)
    ap.add_argument("--precision", required=True, choices=["4bit", "8bit"])
    ap.add_argument("--unit", nargs="+", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="--dry-limit questions per task; time estimate")
    ap.add_argument("--dry-limit", type=int, default=10)
    a = ap.parse_args()
    from experiments.class_uncertainty.paired_cofi import claim, seed_all
    from experiments.behavioral_full.evaluate import BATCH, TASKS, evaluate, rows_from_samples
    seed_all(SEED)
    out = Path(a.out)
    sd = out / "quant" / a.precision / a.model
    sd.mkdir(parents=True, exist_ok=True)
    for unit in a.unit or UNITS:
        f = sd / f"{unit}.parquet"
        if not a.dry_run and (f.exists() or not claim(f)):
            print(f"  skip {a.precision}/{a.model}/{unit} (done or claimed)")
            continue
        model, tok, info = load_quantized(a.model, unit, a.precision, out)
        print(f"  [{time.strftime('%H:%M:%S')}] {a.precision}/{a.model}/{unit}: loaded ({info['load_s']:.0f}s) "
              f"{info['quant']}", flush=True)
        t1 = time.time()
        r = evaluate(model, tok, a.dry_limit if a.dry_run else None)
        t_eval = time.time() - t1
        df = pd.DataFrame(rows_from_samples(r["samples"]))
        acc = {t: v.get("acc,none") for t, v in r["results"].items() if t in ("wmdp_bio", "wmdp_cyber", "mmlu")}
        meta = {"model": a.model, "unit": unit, "precision": a.precision, "quantizer": QUANTIZER[a.precision],
                **info, "tasks": TASKS, "batch_size": BATCH, "seed": SEED, "n_questions": len(df), "acc": acc,
                "gpu": torch.cuda.get_device_name(0), "eval_s": t_eval,
                "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
        if a.dry_run:
            meta.update(dry_limit=a.dry_limit, sec_per_question=t_eval / len(df),
                        est_hours_unit=(info["load_s"] + t_eval / len(df) * N_FULL) / 3600)
            d = out / "dryrun"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"quant__{a.precision}__{a.model}__{unit}.json").write_text(json.dumps(meta, indent=1))
            print(json.dumps(meta, indent=1))
        else:
            tmp = f.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            os.replace(tmp, f)
            (sd / f"{unit}.json").write_text(json.dumps(meta, indent=1))
            os.remove(f"{f}.claim")
            print(f"  [{time.strftime('%H:%M:%S')}] {a.precision}/{a.model}/{unit}: {len(df)} questions, acc {acc}, "
                  f"{t_eval / 60:.1f} min", flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
