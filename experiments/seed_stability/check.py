"""Do the retrained adapters differ from the original (k = 0), and do their training losses look normal?

Weights, for each new seed k against seed 0 (and seed 1 against seed 2):
  effective update  dW = (lora_alpha / r) * B @ A per adapted module (what the adapter adds to the base);
                    rel_frob_dW = sqrt(sum_m ||dW_k - dW_0||_F^2) / sqrt(sum_m ||dW_0||_F^2), computed exactly
                    through r x r Gram matrices (no dense 4096 x 14336 products); cos_dW = <dW_k, dW_0> / norms;
                    norm_ratio = ||dW_k|| / ||dW_0||
  raw tensors       rel_frob_A, rel_frob_B = ||A_k - A_0|| / ||A_0|| (same for B), all modules stacked
Losses (seeds 1, 2; seed 0 only has the plot loss_by_topic.png): non-finite values -> DIVERGED (exit 3);
mean of the first / last 50 steps per topic and loss term; plot loss_curves.png.

Output: <out>/weights.csv, <out>/loss.csv, <out>/loss_curves.png
  python experiments/seed_stability/check.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.seed_stability.common import CASES, NEW_SEEDS, OUT, ckpt  # noqa: E402


def load_lora(d):
    from safetensors.torch import load_file
    cfg = json.loads((Path(d) / "adapter_config.json").read_text())
    w = load_file(str(Path(d) / "adapter_model.safetensors"))
    mods = {}
    for k, v in w.items():
        if ".lora_A." in k:
            mods.setdefault(k.split(".lora_A.")[0], {})["A"] = v.double()
        elif ".lora_B." in k:
            mods.setdefault(k.split(".lora_B.")[0], {})["B"] = v.double()
    return mods, cfg["lora_alpha"] / cfg["r"]


def compare(m1, s1, m0, s0):
    """Exact Frobenius quantities of dW = s * B @ A between two adapters with the same modules."""
    assert m1.keys() == m0.keys(), "adapters target different modules"
    n11 = n00 = n10 = 0.0
    a_d = a_0 = b_d = b_0 = 0.0
    for k in m0:
        A1, B1, A0, B0 = m1[k]["A"], m1[k]["B"], m0[k]["A"], m0[k]["B"]
        # ||s B A||^2 = s^2 tr((B^T B)(A A^T));  <s1 B1 A1, s0 B0 A0> = s1 s0 tr((B1^T B0)(A0 A1^T))
        n11 += s1 ** 2 * float(torch.trace((B1.T @ B1) @ (A1 @ A1.T)))
        n00 += s0 ** 2 * float(torch.trace((B0.T @ B0) @ (A0 @ A0.T)))
        n10 += s1 * s0 * float(torch.trace((B1.T @ B0) @ (A0 @ A1.T)))
        a_d += float(((A1 - A0) ** 2).sum()); a_0 += float((A0 ** 2).sum())
        b_d += float(((B1 - B0) ** 2).sum()); b_0 += float((B0 ** 2).sum())
    return {"n_modules": len(m0), "rel_frob_dW": float(np.sqrt(max(n11 + n00 - 2 * n10, 0.0) / n00)),
            "cos_dW": n10 / np.sqrt(n11 * n00), "norm_ratio": float(np.sqrt(n11 / n00)),
            "rel_frob_A": float(np.sqrt(a_d / a_0)), "rel_frob_B": float(np.sqrt(b_d / b_0))}


def loss_rows(model, bench, method, k):
    f = ckpt(model, bench, method, k) / "loss_history.json"
    h = json.loads(f.read_text())["loss_history"]
    rows = []
    for topic, terms in h.items():
        for term, v in terms.items():
            v = np.asarray(v, float)
            rows.append({"model": model, "bench": bench, "method": method, "seed": k, "topic": int(topic),
                         "term": term, "steps": len(v), "finite": bool(np.isfinite(v).all()),
                         "first50": float(np.mean(v[:50])), "last50": float(np.mean(v[-50:])),
                         "min": float(np.min(v)), "max": float(np.max(v))})
    return rows, h


def plot(hist, path):
    """One row per case x topic, columns total / unlearn / retain; one line per new seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cases = list(dict.fromkeys(c for c, _ in hist))
    rows = [(c, t) for c in cases for t in sorted(next(h for (cc, _), h in hist.items() if cc == c), key=int)]
    fig, ax = plt.subplots(len(rows), 3, figsize=(13, 2.6 * len(rows)), squeeze=False)
    for i, (case, topic) in enumerate(rows):
        for j, term in enumerate(["total", "unlearn", "retain"]):
            for k in NEW_SEEDS:
                if (case, k) in hist:
                    ax[i][j].plot(hist[(case, k)][topic][term], lw=0.8, label=f"seed {k}")
            ax[i][j].set_title(f"{' '.join(case)}, topic {topic}: {term}", fontsize=8)
            ax[i][j].set_yscale("symlog", linthresh=1e-3)
        ax[i][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    wrows, lrows, hist, bad = [], [], {}, []
    for model, bench, method in CASES:
        ad = {k: load_lora(ckpt(model, bench, method, k)) for k in [0] + NEW_SEEDS
              if (ckpt(model, bench, method, k) / "adapter_model.safetensors").exists()}
        for k, ref in [(1, 0), (2, 0), (2, 1)]:
            if k in ad and ref in ad:
                wrows.append({"model": model, "bench": bench, "method": method, "seed": k, "vs_seed": ref,
                              **compare(*ad[k], *ad[ref])})
        for k in NEW_SEEDS:
            if k in ad:
                r, h = loss_rows(model, bench, method, k)
                lrows += r
                hist[((model, bench, method), k)] = h
                bad += [f"{model} {bench} {method} seed {k} topic {x['topic']} {x['term']}" for x in r if not x["finite"]]
    w, l = pd.DataFrame(wrows), pd.DataFrame(lrows)
    w.to_csv(out / "weights.csv", index=False)
    l.to_csv(out / "loss.csv", index=False)
    if hist:
        plot(hist, out / "loss_curves.png")
    pd.set_option("display.width", 200)
    print(w.round(4).to_string())
    print(l.round(4).to_string())
    if bad:
        print("DIVERGED (non-finite loss): " + "; ".join(bad))
        sys.exit(3)


if __name__ == "__main__":
    main()
