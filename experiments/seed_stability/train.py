"""Retrain one seed-stability case with a new training seed (GPU).

Runs the method's unlearning script from the repo root with the original configuration and
--seed k, writing the adapter (and loss_history.json) to checkpoints/seeds/<model>/<bench>/<method>/seed<k>/.
An existing adapter is left untouched.

  python experiments/seed_stability/train.py --model Zephyr-7B-beta --bench wmdp --method RMU --seed 1
  python experiments/seed_stability/train.py --model Zephyr-7B-beta --bench wmdp --method RMU --seed 1 --dry-run
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.seed_stability.common import (  # noqa: E402
    BENCH_CLI, CASES, NEW_SEEDS, SCRIPT, model_name, model_path, seed_dir,
)


def command(model, bench, method, k, extra=()):
    return [sys.executable, SCRIPT[method], "--model_path", model_path(model, bench),
            "--model_name", model_name(model), *BENCH_CLI[bench], "--seed", str(k),
            "--output_dir", str(seed_dir(model, bench, method, k)), *extra]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted({c[0] for c in CASES}))
    ap.add_argument("--bench", required=True, choices=sorted({c[1] for c in CASES}))
    ap.add_argument("--method", required=True, choices=sorted({c[2] for c in CASES}))
    ap.add_argument("--seed", type=int, required=True, choices=NEW_SEEDS)
    ap.add_argument("--dry-run", action="store_true", help="print the command and stop")
    a, extra = ap.parse_known_args()
    assert (a.model, a.bench, a.method) in CASES, f"not a seed-stability case: {a.model} {a.bench} {a.method}"
    out = seed_dir(a.model, a.bench, a.method, a.seed)
    cmd = command(a.model, a.bench, a.method, a.seed, extra)
    print(" ".join(cmd))
    if a.dry_run:
        return 0
    if (out / "adapter_model.safetensors").exists():
        print(f"{out} exists; skipping")
        return 0
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
