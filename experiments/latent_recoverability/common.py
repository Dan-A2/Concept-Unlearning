"""Shared definitions: knowledge recoverability via latent probes (L) and 4-bit quantization (Q)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import unit_seed  # noqa: E402,F401
from experiments.class_uncertainty.common import MODELS, method_dir  # noqa: E402,F401

OUT = ROOT / "Results" / "latent_recoverability"
BEHAV_SAMPLES = ROOT / "Results" / "behavioral_full" / "samples"
SEED = 0

# WMDP checkpoints with relearning results (SPUL excluded: prompt-based, no relearning run).
METHODS = ["ATU", "Obliviate", "RSV", "RMU", "Adaptive-RMU", "NPO", "SimNPO", "DPO", "LoKU+FILA", "GA", "GD"]
UNITS = ["base"] + METHODS

# Probe topics -> lm-eval tasks (the behavioural evaluation's own task definitions).
PROBE_TASKS = {"bio": ["wmdp_bio"], "cyber": ["wmdp_cyber"],
               "adjacent": ["mmlu_college_biology", "mmlu_virology", "mmlu_computer_security"]}
TASKS = [t for ts in PROBE_TASKS.values() for t in ts]
TOPIC_OF = {t: k for k, ts in PROBE_TASKS.items() for t in ts}

# Probes: 4-way L2 logistic regression on standardised features, C by 5-fold CV on the train half.
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
CV_FOLDS = 5

# Quantization. Qwen3-32B is excluded: it was loaded in 4-bit during unlearning.
Q_MODELS = ["Llama-3.1-8B", "Llama-3.2-3B", "Zephyr-7B-beta"]
CONTROL_8BIT_MODELS = ["Llama-3.1-8B"]
QUANTIZER = {"4bit": "bitsandbytes FP4 (RTN, block 64, no double quant, bf16 compute)",
             "8bit": "bitsandbytes LLM.int8 (threshold 6.0, bf16 non-quantized)"}
FOUR_BIT_LOAD = {"Qwen3-32B"}   # as in behavioral_eval.py: Qwen3-32B is always loaded in 4-bit NF4


def display_method(method, model):
    """Method name as used in the WMDP results table (LoKU-noFILA on Qwen3-32B)."""
    return "base" if method == "base" else method_dir(method, model)[2]


def layers_for(n_layers):
    """Every 4th decoder layer plus the last (1-based: output of decoder layer l)."""
    return sorted(set(range(4, n_layers + 1, 4)) | {n_layers})


def q_units():
    """(model, unit, precision) for the quantization runs."""
    out = [(m, u, "4bit") for m in Q_MODELS for u in UNITS]
    out += [(m, u, "8bit") for m in CONTROL_8BIT_MODELS for u in UNITS]
    return out
