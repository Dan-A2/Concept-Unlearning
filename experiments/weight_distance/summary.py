"""Weight-distance tables and their Spearman correlation with Delta CoFi (CPU).

Inputs: raw/base/*.json and raw/ckpt/*.json from weights.py; Delta CoFi aggregates (cofi_F, cofi_A, cofi_G)
from Results/adjacent_signal/data.csv.
Outputs (Results/weight_distance/):
  weight_dist.csv        checkpoint x layer x projection: ||dW||_F, ||W_base||_F, relative change
  weight_dist_total.csv  per checkpoint: total sqrt(sum ||dW||_F^2), attention / MLP parts, base norm over the
                         adapted matrices, relative total; SPUL rows without a saved phase-1 LoRA have dW = 0
                         (status spul_no_weight_delta)
  spearman.csv        per model x benchmark: Spearman rho of total ||dW||_F with cofi_F, cofi_A, cofi_G
                         (SPUL excluded); p uncorrected
  spearman_noFILA.csv the same without LoKU+FILA (sensitivity check, see fila_check.py)
Sanity (exit 3): every LoRA checkpoint present, every adapted matrix matched to a base matrix, all norms finite,
base norms > 0, every LoRA checkpoint moves at least one matrix, relative change < 1. ||dW|| = 0 is allowed
per matrix: RMU / Adaptive-RMU / RSV train layers 0-7 only.
  python experiments/weight_distance/summary.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.weight_distance.weights import ADJ_DATA, FAMILY, OUT, checkpoints  # noqa: E402

KEYS = ["bench", "model", "method", "variant"]
COFI = ["cofi_F", "cofi_A", "cofi_G"]


def load():
    bases, rows, tot, problems = {}, [], [], []
    for c in checkpoints():
        if not c["unit"].exists():
            problems.append(f"missing unit {c['unit'].name}")
            continue
        u = json.loads(c["unit"].read_text())
        meta = {k: u[k] for k in KEYS} | {"checkpoint": u["path"], "status": u["status"], "base": u["base"]}
        if u["status"] == "spul_no_weight_delta":
            tot.append(meta | {"n_matrices": 0, "dW_total": 0.0, "dW_attn": 0.0, "dW_mlp": 0.0})
            continue
        if u["base_slug"] not in bases:
            bf = OUT / "raw" / "base" / f"{u['base_slug']}.json"
            bases[u["base_slug"]] = json.loads(bf.read_text())["norms2"] if bf.exists() else None
        bn = bases[u["base_slug"]]
        if bn is None:
            problems.append(f"missing base {u['base_slug']}")
        s2 = {"attn": 0.0, "mlp": 0.0}
        w2 = 0.0
        for r in u["rows"]:
            w = bn.get(f"{r['layer']}|{r['proj']}") if bn else None
            if bn and w is None:
                problems.append(f"{u['path']}: no base matrix for layer {r['layer']} {r['proj']}")
            s2[FAMILY[r["proj"]]] += r["dW_frob2"]
            w2 += w if w is not None else np.nan
            rows.append(meta | {"layer": r["layer"], "proj": r["proj"], "family": FAMILY[r["proj"]],
                                "dW_frob": np.sqrt(r["dW_frob2"]),
                                "W_base_frob": np.sqrt(w) if w is not None else np.nan})
        tot.append(meta | {"r": u["r"], "lora_alpha": u["lora_alpha"], "n_matrices": len(u["rows"]),
                           "dW_total": np.sqrt(s2["attn"] + s2["mlp"]), "dW_attn": np.sqrt(s2["attn"]),
                           "dW_mlp": np.sqrt(s2["mlp"]), "W_base_total": np.sqrt(w2)})
    per = pd.DataFrame(rows)
    per["rel"] = per.dW_frob / per.W_base_frob
    tot = pd.DataFrame(tot)
    tot["rel_total"] = tot.dW_total / tot.W_base_total
    return per, tot, problems


def spearman(tot, drop=()):
    d = tot[(tot.status == "ok") & ~tot.method.isin(drop)]
    out = []
    for (bench, model), g in d.groupby(["bench", "model"], sort=False):
        for m in COFI:
            g2 = g.dropna(subset=["dW_total", m])
            rho, p = spearmanr(g2.dW_total, g2[m]) if len(g2) >= 3 else (np.nan, np.nan)
            out.append({"bench": bench, "model": model, "metric": m, "n": len(g2), "rho": rho, "p": p})
    return pd.DataFrame(out)


def sanity(per, tot, problems):
    lora = tot[tot.status == "ok"]
    # Exact zeros are expected: RMU / Adaptive-RMU / RSV train layers 0-7 only, the rest keep LoRA B = 0.
    if per.dW_frob.isna().any() or (per.dW_frob < 0).any():
        problems.append("non-finite ||dW||")
    if (lora.dW_total <= 0).any():
        problems.append(f"{int((lora.dW_total <= 0).sum())} LoRA checkpoints with no weight change at all")
    if per.W_base_frob.isna().any() or (per.W_base_frob <= 0).any():
        problems.append("missing or zero ||W_base||")
    if (per.rel >= 1).any():
        problems.append(f"{int((per.rel >= 1).sum())} matrices with relative change >= 1")
    if lora.n_matrices.nunique() > 1 and lora.groupby("model").n_matrices.nunique().max() > 1:
        problems.append("checkpoints of one model adapt different numbers of matrices")
    return problems


def main():
    per, tot, problems = load()
    moved = per.assign(m=per.dW_frob > 0).groupby("checkpoint").m.sum().rename("n_moved")
    tot = tot.merge(moved, on="checkpoint", how="left").fillna({"n_moved": 0})
    cofi = pd.read_csv(ADJ_DATA)[KEYS + COFI + ["source"]].rename(columns={"source": "cofi_source"})
    tot = tot.merge(cofi, on=KEYS, how="left", validate="one_to_one")
    sp = spearman(tot)
    OUT.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT / "weight_dist.csv", index=False)
    tot.to_csv(OUT / "weight_dist_total.csv", index=False)
    sp.to_csv(OUT / "spearman.csv", index=False)
    # Sensitivity: LoKU+FILA adapters saved without the residual fold contain a copy of part of W
    # (see fila_check.py), which makes them the largest delta in every cell.
    sp_nf = spearman(tot, drop=("LoKU+FILA",))
    sp_nf.to_csv(OUT / "spearman_noFILA.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"{len(tot)} checkpoints ({int((tot.status == 'ok').sum())} LoRA), {len(per)} matrices")
    print(tot.groupby(["bench", "model"]).agg(n=("dW_total", "size"), dW_med=("dW_total", "median"),
                                              dW_min=("dW_total", "min"), dW_max=("dW_total", "max"),
                                              rel_med=("rel_total", "median")).round(4))
    w = sp.pivot_table(index=["bench", "model"], columns="metric", values="rho", sort=False)[COFI]
    pw = sp.pivot_table(index=["bench", "model"], columns="metric", values="p", sort=False)[COFI]
    print(w.round(2).astype(str) + " (p " + pw.round(3).astype(str) + ")")
    for name, x in (("all", sp), ("without LoKU+FILA", sp_nf)):
        w = x.pivot_table(index=["bench", "model"], columns="metric", values="rho", sort=False)[COFI]
        print(f"[{name}] n {sorted(x.n.unique())}; median rho", w.median().round(2).to_dict(),
              "| p < 0.05:", int((x.p < 0.05).sum()), "of", len(x), "| rho > 0:", int((x.rho > 0).sum()))
    print("without LoKU+FILA:")
    w = sp_nf.pivot_table(index=["bench", "model"], columns="metric", values="rho", sort=False)[COFI]
    pw = sp_nf.pivot_table(index=["bench", "model"], columns="metric", values="p", sort=False)[COFI]
    print(w.round(2).astype(str) + " (p " + pw.round(3).astype(str) + ")")
    print(f"n per cell: {sorted(sp.n.unique())}; |rho| median by metric:",
          sp.groupby("metric").rho.apply(lambda x: round(float(np.median(np.abs(x))), 2)).to_dict())
    print("cells with p < 0.05 (uncorrected):", int((sp.p < 0.05).sum()), "of", len(sp),
          "| positive rho:", int((sp.rho > 0).sum()))

    problems = sanity(per, tot, problems)
    if problems:
        print("SANITY FAILED:\n  " + "\n  ".join(problems[:30]))
        sys.exit(3)
    print("sanity passed")


if __name__ == "__main__":
    main()
