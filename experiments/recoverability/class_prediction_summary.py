"""Summary of class_prediction.py: raw/class_prediction.json -> class_prediction_loocv.csv, class_prediction_crosstab.csv, class_prediction_table.tex (booktabs), and the plain answer.

Answer rule: the class "improves prediction beyond B3" for an outcome only if
delta RMSE < 0, its 95% bootstrap CI lies below 0, and the permutation p < 0.05.

  python experiments/recoverability/class_prediction_summary.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.class_prediction import BASELINES, CLS, OUT, PRIMARY  # noqa: E402

NAMES = {"main": "Main (rule classes, LOO, model FE)", "a_paper": "(a) classes reported in the paper",
         "b_paired": "(b) paired-bootstrap classes, indeterminate dropped", "c_lomo": "(c) leave-one-model-out, no FE",
         "d_Rfrac": "(d) $R_\\mathrm{frac} = R/F$, $F \\ge 0.05$"}
CLASS_NAMES = {"N": "no-op", "P": "partially localized", "A": "adjacent-spread", "G": "globally destructive"}


def thin_notes(u):
    """'estimate rests on n = k checkpoints' for class dummies behind fewer than 5 checkpoints."""
    sup = u["support"]
    notes = [f"{CLASS_NAMES[c[-1]]}: estimate rests on n = {sup['counts'].get(c[-1], 0)} checkpoints"
             for c in CLS if sup["counts"].get(c[-1], 0) < 5]
    notes += [f"{CLASS_NAMES.get(k[-1], k)} dummy identical to {'/'.join(v)}" if k in CLS
              else f"no-op (reference) identical to {'/'.join(v)}" for k, v in sup["identical_to_flag"].items()]
    return "; ".join(notes)


def loocv_frame(units):
    rows = []
    for u in units:
        if not u["n"]:
            continue
        rows.append({"variant": u["variant"], "outcome": u["y"], "baseline": u["baseline"],
                     "terms": "+".join(BASELINES[u["baseline"]]), "cv": u["cv"], "model_fe": u["fe"],
                     "class_source": u["class_col"], "n": u["n"], "n_models": u["n_models"],
                     "rmse_base": u["rmse_base"], "r2_base": u["r2_base"],
                     "rmse_class": u["rmse_class"], "r2_class": u["r2_class"],
                     "d_rmse": u["d_rmse"], "d_rmse_lo": u["d_lo"], "d_rmse_hi": u["d_hi"],
                     "p_perm": u.get("p_perm"), "F": u["F"], "df1": u["df1"], "df2": u["df2"], "p_F": u["p_F"],
                     **{f"n_{c}": u["support"]["counts"].get(c, 0) for c in "NPAG"},
                     "notes": thin_notes(u)})
    return pd.DataFrame(rows)


def crosstab_frame(diag):
    ct = diag["crosstab"]
    df = pd.DataFrame(ct["values"], index=[CLASS_NAMES[c] for c in ct["index"]], columns=ct["columns"])
    df.index.name = "class_rule"
    g = diag["G_vs_COLLAPSE"]
    df.loc["globally destructive vs COLLAPSE", :] = pd.NA
    df = df.reset_index()
    df["note"] = ""
    df.loc[df.class_rule == "globally destructive vs COLLAPSE", "note"] = \
        f"G {g['G']}, COLLAPSE {g['COLLAPSE']}, both {g['both']}, agreement {g['agreement']:.3f}"
    return df


def f4(x):
    return "--" if x is None or pd.isna(x) else f"{x:.4f}"


def f3(x):
    return "--" if x is None or pd.isna(x) else f"{x:.3f}"


def pf(x):
    return "--" if x is None or pd.isna(x) else ("$<$0.001" if x < 0.001 else f"{x:.3f}")


def tex(lc):
    L = [r"% Does the TRIAGE class (from CoFi) add predictive value beyond behaviour? OLS, leave-one-checkpoint-out",
         r"% CV with model fixed effects unless stated. Delta RMSE = RMSE(B_k + CLASS) - RMSE(B_k); negative = class helps.",
         r"% CI: within-model bootstrap (B = 2,000) with the LOO rerun in each draw. p_perm: 10,000 within-model shuffles",
         r"% of the class labels (B3 only). p_F: nested F-test of the class dummies (df1 = added design rank).",
         r"\begin{tabular}{llrrrlrr}", r"\toprule",
         r"Outcome & Baseline & $n$ & LOO $R^2$ & LOO $R^2$ (+class) & $\Delta$RMSE [95\% CI] & $p_\mathrm{perm}$ & $p_F$ (df) \\",
         r"\midrule"]
    def row(r, label):
        y = r.outcome.replace("_frac", r"$_\mathrm{frac}$")
        return (f"{y} & {label} & {r.n} & {f3(r.r2_base)} & {f3(r.r2_class)} & "
                f"{f4(r.d_rmse)} [{f4(r.d_rmse_lo)}, {f4(r.d_rmse_hi)}] & {pf(r.p_perm)} & {pf(r.p_F)} ({r.df1}) \\\\")
    m = lc[lc.variant == "main"]
    for y in m.outcome.unique():
        for _, r in m[m.outcome == y].iterrows():
            L.append(row(r, r.baseline + (r" (primary)" if r.baseline == PRIMARY else "")))
        L.append(r"\addlinespace")
    L += [r"\midrule", r"\multicolumn{8}{l}{\emph{Robustness, B3 vs B3 + class}} \\"]
    for v in ["a_paper", "b_paired", "c_lomo", "d_Rfrac"]:
        L.append(rf"\multicolumn{{8}}{{l}}{{{NAMES[v]}}} \\")
        for _, r in lc[lc.variant == v].iterrows():
            L.append(row(r, "B3"))
    L += [r"\bottomrule", r"\end{tabular}"]
    notes = sorted({n for s in lc.notes for n in s.split("; ") if n})
    L += [r"% Notes: " + n for n in notes]
    return "\n".join(L) + "\n"


def answer(lc):
    lines = []
    for y in ["R", "Q", "L"]:
        r = lc[(lc.variant == "main") & (lc.outcome == y) & (lc.baseline == PRIMARY)]
        if r.empty:
            lines.append(f"{y}: not available")
            continue
        r = r.iloc[0]
        yes = r.d_rmse < 0 and r.d_rmse_hi < 0 and r.p_perm < 0.05
        lines.append(f"{y}: {'YES' if yes else 'NO'} - LOO R^2 {r.r2_base:.3f} (B3) vs {r.r2_class:.3f} (B3 + class), "
                     f"delta RMSE {r.d_rmse:+.4f} [{r.d_rmse_lo:+.4f}, {r.d_rmse_hi:+.4f}], permutation p = {r.p_perm:.3f}, "
                     f"n = {r.n}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    res = json.loads((out / "raw" / "class_prediction.json").read_text())
    lc = loocv_frame(res["units"])
    lc.to_csv(out / "class_prediction_loocv.csv", index=False)
    crosstab_frame(res["diagnostics"]).to_csv(out / "class_prediction_crosstab.csv", index=False)
    (out / "class_prediction_table.tex").write_text(tex(lc))
    pd.set_option("display.width", 250)
    print(lc.drop(columns=["terms", "class_source", "model_fe"]).round(4).to_string())
    print("\n".join(["", "Does the TRIAGE class improve prediction beyond behaviour (B3)?"] + answer(lc)))
    (out / "class_prediction_answer.txt").write_text("\n".join(answer(lc)) + "\n")


if __name__ == "__main__":
    main()
