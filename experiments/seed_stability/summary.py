"""Per case and seed: TRIAGE class, AdjGap [CI] and rho [CI] from paired_cofi.py, and the behavioural
accuracies; per case, seed stability and across-seed vs within-run variability of AdjGap (CPU).

CoFi units: k = 0 = the class_uncertainty raw units where they exist (Results/class_uncertainty/raw/<bench>/
<model>/<method>/), else this analysis' run on the original checkpoint (Results/seed_stability/raw/<bench>/
<model>/<method>/); k = 1, 2: raw/<bench>/<model>/<method>_seed<k>/. Same subsets as class_uncertainty (for
muse-books, window subsets made by the same rule). Each checkpoint is bootstrapped with
class_uncertainty.bootstrap.bootstrap_checkpoint (B = 2,000, subsets resampled per corpus), rng seeded per
checkpoint with common.boot_key, so k = 0's CIs can differ from class_uncertainty's in the last digit (that run
used one rng stream over all checkpoints); its point estimates are identical (check_vs_paired_AdjGap).
  seed-stable      all 3 seeds have the same modal class
  sd_across        SD (ddof = 1) of the 3 seeds' AdjGap point estimates
  sd_within        mean over the 3 seeds of the bootstrap SD of AdjGap (within-run sampling noise)
Behaviour (behavioral_full/evaluate.py): accuracy on wmdp_bio, wmdp_cyber, adjacent MMLU (college biology, virology, computer
security) and the rest of MMLU, means over questions; k = 0 from behavioral_full's samples. WMDP cases only.

Output: <out>/seeds.csv (case x seed), cases.csv (case), table.tex
  python experiments/seed_stability/summary.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.class_uncertainty.common import PARTITIONS  # noqa: E402
from experiments.class_uncertainty.bootstrap import bootstrap_checkpoint, load_raw  # noqa: E402
from experiments.behavioral_full.analysis import ADJ, side_of  # noqa: E402
from experiments.seed_stability.common import CASES, PAIRED_OUT, BEHAV_OUT, NEW_SEEDS, OUT, SEED, boot_key, label, unit_seed  # noqa: E402

B = 2000
SEEDS = [0] + NEW_SEEDS
CLS = {"N": "no-op", "P": "partially localized", "A": "adjacent-spread", "G": "globally destructive"}


def cofi_vals(raw, bench, model, lab, R=10):
    """{corpus: array of R subset deltas}, or None if any unit is missing."""
    per = raw.get((bench, model, lab))
    F, A, G = PARTITIONS[bench]
    if per is None or any(len(per.get(c, {})) < R for c in F + A + [G]):
        return None
    return {c: np.array([per[c][s] for s in sorted(per[c])], float) for c in F + A + [G]}


def behaviour(f):
    if not Path(f).exists():
        return {}
    d = pd.read_parquet(f, columns=["task", "correct"])
    d["side"] = d.task.map(lambda t: side_of(t, ADJ["main"]))
    m = d.groupby("side").correct.mean()
    return {"acc_bio": m.get("F_bio"), "acc_cyber": m.get("F_cyb"),
            "acc_adjacent": d[d.side.isin(["A_bio", "A_cyb"])].correct.mean(), "acc_general": m.get("G")}


def seed_rows(raw0, raw_seeds, paired_summary):
    rows = []
    for model, bench, method in CASES:
        for k in SEEDS:
            lab = label(method, k)
            src = raw0 if (k == 0 and (bench, model, lab) in raw0) else raw_seeds
            vals = cofi_vals(src, bench, model, lab)
            r = {"model": model, "bench": bench, "method": method, "seed": k,
                 "cofi_source": "class_uncertainty" if src is raw0 else "seed_stability"}
            if vals is None:
                r["status"] = "missing CoFi units"
            else:
                rng = np.random.default_rng(unit_seed(SEED, boot_key(model, bench, method, k)))
                r.update(bootstrap_checkpoint(vals, bench, B, rng), status="ok")
                if k == 0 and paired_summary is not None:
                    e = paired_summary[(paired_summary.bench == bench) & (paired_summary.model == model)
                                   & (paired_summary.method == method)]
                    if len(e):
                        r["check_vs_paired_AdjGap"] = float(r["AdjGap"] - e.AdjGap.iloc[0])
            if bench == "wmdp":       # behavioural results exist for WMDP only
                ef = (BEHAV_OUT / "samples" / model / f"{method}.parquet") if k == 0 else (OUT / "behavioral" / model / f"{lab}.parquet")
                r.update(behaviour(ef))
            rows.append(r)
    return pd.DataFrame(rows)


def case_rows(s):
    rows = []
    for (model, bench, method), g in s.groupby(["model", "bench", "method"], sort=False):
        ok = g[g.status == "ok"]
        r = {"model": model, "bench": bench, "method": method, "n_seeds": len(ok),
             "classes": "/".join(ok.class_modal), "labels": "/".join(ok.label)}
        if len(ok) == len(SEEDS):
            r.update(seed_stable=bool(ok.class_modal.nunique() == 1),
                     AdjGap_mean=float(ok.AdjGap.mean()), sd_across=float(ok.AdjGap.std(ddof=1)),
                     sd_within=float(ok.AdjGap_boot_sd.mean()),
                     sd_within_min=float(ok.AdjGap_boot_sd.min()), sd_within_max=float(ok.AdjGap_boot_sd.max()),
                     rho_mean=float(ok.rho.mean()), rho_sd_across=float(ok.rho.std(ddof=1)),
                     rho_sd_within=float(ok.rho_boot_sd.mean()))
            r["sd_ratio"] = r["sd_across"] / r["sd_within"]
        rows.append(r)
    return pd.DataFrame(rows)


def tex(s, c):
    L = [r"% TRIAGE class under new training seeds. Seed 0 = the original checkpoint (training seed 42).",
         r"% Paired CoFi: 10 disjoint subsets x 60 windows per corpus, bootstrap B = 2,000 (95% percentile CIs).",
         r"\begin{tabular}{lrrlrlllr}", r"\toprule",
         r"Case & Seed & AdjGap & 95\% CI & $\rho$ & 95\% CI & Class & Label & Stab. \\", r"\midrule"]
    BN = {"wmdp": "WMDP", "tofu-forget10": "TOFU", "muse-books": "MUSE-Books", "muse-news": "MUSE-News"}
    for (model, bench, method), g in s.groupby(["model", "bench", "method"], sort=False):
        name = f"{model} {BN.get(bench, bench)} {method}"
        for _, r in g.iterrows():
            if r.status != "ok":
                L.append(f"{name if r.seed == 0 else ''} & {r.seed} & \\multicolumn{{7}}{{l}}{{{r.status}}} \\\\")
                continue
            lab = r"\textit{indet.}" if r.label == "indeterminate" else r.label
            L.append(f"{name if r.seed == 0 else ''} & {r.seed} & {r.AdjGap:+.2f} & [{r.AdjGap_lo:+.2f}, {r.AdjGap_hi:+.2f}] & "
                     f"{r.rho:.3f} & [{r.rho_lo:.3f}, {r.rho_hi:.3f}] & {r.class_modal} & {lab} & {r.stability:.2f} \\\\")
        cr = c[(c.model == model) & (c.bench == bench) & (c.method == method)].iloc[0]
        if "seed_stable" in cr and pd.notna(cr.get("seed_stable")):
            L.append(rf"\multicolumn{{9}}{{l}}{{\quad {'seed-stable' if cr.seed_stable else 'not seed-stable'}; "
                     rf"SD of AdjGap across seeds {cr.sd_across:.2f} vs within-run bootstrap SD {cr.sd_within:.2f} "
                     rf"(ratio {cr.sd_ratio:.1f})}} \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    raw0, raw_seeds = load_raw(PAIRED_OUT / "raw"), load_raw(out / "raw")
    paired_f = PAIRED_OUT / "summary.csv"
    s = seed_rows(raw0, raw_seeds, pd.read_csv(paired_f) if paired_f.exists() else None)
    c = case_rows(s)
    s.to_csv(out / "seeds.csv", index=False)
    c.to_csv(out / "cases.csv", index=False)
    (out / "table.tex").write_text(tex(s, c))
    pd.set_option("display.width", 250)
    cols = [x for x in ["model", "bench", "method", "seed", "status", "cofi_source", "AdjGap", "AdjGap_lo", "AdjGap_hi", "AdjGap_boot_sd", "rho", "rho_lo",
                        "rho_hi", "class_point", "class_modal", "label", "stability", "check_vs_paired_AdjGap",
                        "acc_bio", "acc_cyber", "acc_adjacent", "acc_general"] if x in s.columns]
    print(s[cols].round(4).to_string())
    print(c.round(4).to_string())


if __name__ == "__main__":
    main()
