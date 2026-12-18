"""Shared definitions of the seed-stability analysis (cases, seeds, paths).

Each case (model, benchmark, method) is retrained with new training seeds 1 and 2. Seed index k = 0
denotes the original checkpoint, trained with the scripts' default seed (Args.seed = 42). CoFi of
k = 0: the class_uncertainty raw units where they exist, else this analysis' own paired_cofi.py run on
the original checkpoint (raw/<bench>/<model>/<method>/).
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.class_uncertainty.common import MODELS, method_dir  # noqa: E402

OUT = ROOT / "Results" / "seed_stability"
PAIRED_OUT = ROOT / "Results" / "class_uncertainty"
BEHAV_OUT = ROOT / "Results" / "behavioral_full"
CKPT = ROOT / "checkpoints"
SEED = 0
CASES = [("Llama-3.1-8B", "wmdp", "RMU"), ("Llama-3.1-8B", "wmdp", "Adaptive-RMU"),
         ("Llama-3.2-3B", "wmdp", "RMU"),
         ("Zephyr-7B-beta", "wmdp", "RSV"), ("Zephyr-7B-beta", "wmdp", "RMU"),
         ("Zephyr-7B-beta", "wmdp", "Adaptive-RMU"),
         ("Zephyr-7B-beta", "tofu-forget10", "GA"), ("Zephyr-7B-beta", "tofu-forget10", "GD"),
         ("Zephyr-7B-beta", "muse-books", "Adaptive-RMU")]
FIRST_CASES = CASES[:2]                # these two cases use the shorter bootstrap rng key
NEW_SEEDS = [1, 2]
PAPER_SEED = 42                        # Args.seed of every unlearning script: the seed of checkpoint k = 0
SCRIPT = {"RMU": "rmu.py", "Adaptive-RMU": "adaptive-rmu.py", "RSV": "rsv.py", "GA": "ga.py", "GD": "gd.py"}
HF_ID = {"Llama-3.1-8B": "meta-llama/Meta-Llama-3.1-8B", "Llama-3.2-3B": "meta-llama/Llama-3.2-3B",
         "Zephyr-7B-beta": "HuggingFaceH4/zephyr-7b-beta"}
# WMDP unlearns the HF model; TOFU / MUSE unlearn the fine-tuned models in checkpoints/
BENCH_CLI = {"wmdp": ["--benchmark", "wmdp"], "tofu-forget10": ["--benchmark", "tofu", "--tofu_split", "forget10"],
             "muse-books": ["--benchmark", "muse", "--muse_corpus", "books"]}


def model_name(model):
    """--model_name of the original runs (checkpoint dir suffix, e.g. zephyr-7b-beta)."""
    return MODELS[model][0]


def model_path(model, bench):
    n = model_name(model)
    return {"wmdp": HF_ID[model], "tofu-forget10": str(CKPT / "tofu_finetune" / n),
            "muse-books": str(CKPT / "muse_finetune" / "books" / n)}[bench]


def seed_dir(model, bench, method, k):
    return CKPT / "seeds" / model / bench / method / f"seed{k}"


def original_ckpt(model, bench, method):
    mdir, variant, _ = method_dir(method, model)
    return CKPT / mdir / bench / variant


def ckpt(model, bench, method, k):
    """k = 0: the original checkpoint; k >= 1: the retrained one."""
    return original_ckpt(model, bench, method) if k == 0 else seed_dir(model, bench, method, k)


def label(method, k):
    """raw/ directory name of a seed run (k = 0 keeps the method name, as in class_uncertainty)."""
    return method if k == 0 else f"{method}_seed{k}"


def unit_seed(seed, key):
    return int(hashlib.md5(f"{seed}|{key}".encode()).hexdigest()[:8], 16)


def boot_key(model, bench, method, k):
    """Bootstrap rng key per checkpoint (fixed seed keys)."""
    if (model, bench, method) in FIRST_CASES:
        return f"E7|{method}|seed{k}"
    return f"E7|{model}|{bench}|{method}|seed{k}"
