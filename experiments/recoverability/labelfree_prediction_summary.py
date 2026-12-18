"""Summary of labelfree_prediction.py: raw/labelfree/*.json -> labelfree_spearman.csv, labelfree_loocv.csv, labelfree_primary.csv, labelfree_table.tex, labelfree_bars.pdf,
labelfree_answer.txt (the 5-line plain summary).

  python experiments/recoverability/labelfree_prediction_summary.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.labelfree_prediction import BLOCKS, LEARNERS, OUT, OUTCOMES, P2, REFERENCE  # noqa: E402

LABEL_FREE = [b for b in BLOCKS if b not in REFERENCE]
LCOL = {"ols": "#4C72B0", "tree": "#DD8452", "forest": "#55A868"}
LNAME = {"ols": "OLS", "tree": "Tree (depth 2)", "forest": "Forest"}


def load(rd):
    core = json.loads((rd / "core.json").read_text())
    perms = [json.loads(f.read_text()) for f in sorted(rd.glob("perm__*.json"))]
    return core, perms


def frames(core, perms):
    sp = pd.DataFrame(core["spearman"])
    cv = pd.DataFrame(core["loo"] + core["lomo"])
    pr = pd.DataFrame([{"test": "P1", **r} for r in core["P1"]] + [{"test": "P2", **r} for r in core["P2"]])
    pm = {(p["block"], p["y"]): p for p in perms}
    pr["perm_share_ge"] = [pm.get((r.block, r.y), {}).get("share_ge") if r.test == "P2" else np.nan
                           for r in pr.itertuples()]
    pr["perm_n"] = [pm.get((r.block, r.y), {}).get("n_perm") if r.test == "P2" else np.nan for r in pr.itertuples()]
    return sp, cv, pr


def f3(x):
    return "--" if x is None or pd.isna(x) else f"{x:.3f}"


def pf(x):
    return "--" if x is None or pd.isna(x) else ("$<$0.001" if x < 0.001 else f"{x:.3f}")


def tex(cv, pr):
    a = cv[(cv.population == "ALL") & (cv.y.isin(OUTCOMES))]
    L = [r"% Label-free prediction of recoverability (WMDP; R, L: n = 44; Q: n = 33). LOO R^2 = 1 - PRESS / SS_total.",
         r"% LOO learners include model indicators; LOMO (train on 3 models, predict the 4th) does not. BEHAV = {F, U} is a",
         r"% reference, not a label-free competitor.",
         r"\begin{tabular}{l" + "rrrr" * len(OUTCOMES) + "}", r"\toprule",
         "Block & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{y}}}" for y in OUTCOMES) + r" \\",
         " & " + " & ".join(["OLS & Tree & Forest & Forest$_\\mathrm{LOMO}$"] * len(OUTCOMES)) + r" \\", r"\midrule"]
    for blk in list(BLOCKS):
        cells = []
        for y in OUTCOMES:
            for lrn, cvn in [("ols", "LOO"), ("tree", "LOO"), ("forest", "LOO"), ("forest", "LOMO")]:
                r = a[(a.block == blk) & (a.y == y) & (a.learner == lrn) & (a.cv == cvn)]
                cells.append(f3(r.r2.iloc[0]) if len(r) and "r2" in r and pd.notna(r.r2.iloc[0]) else "--")
        name = blk + (r" (reference)" if blk in REFERENCE else "")
        if blk in REFERENCE:
            L.append(r"\midrule")
        L.append(f"{name} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", r"\multicolumn{" + str(1 + 4 * len(OUTCOMES)) + r"}{l}{\emph{Primary tests (Holm within P1 and within P2)}} \\"]
    for r in pr.itertuples():
        if r.test == "P1":
            L.append(rf"\multicolumn{{{1 + 4 * len(OUTCOMES)}}}{{l}}{{P1 {r.y}: $\rho$({r.metric}) $-$ $\rho$({r.vs}) = "
                     rf"{r.d_rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}], Holm $p$ = {pf(r.p_holm)}}} \\")
        else:
            L.append(rf"\multicolumn{{{1 + 4 * len(OUTCOMES)}}}{{l}}{{P2 {r.y}: forest $R^2$({r.block}) $-$ $R^2$({r.vs}) = "
                     rf"{r.d_r2:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}], Holm $p$ = {pf(r.p_holm)}, permutation share = {f3(r.perm_share_ge)}}} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L).replace("_F", r"\_F") + "\n"


def bars(cv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = cv[(cv.population == "ALL") & (cv.cv == "LOO")]
    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(4.6 * len(OUTCOMES), 3.6), sharey=True)
    lo = -0.6
    for ax, y in zip(axes, OUTCOMES):
        x = np.arange(len(LABEL_FREE))
        w = 0.26
        for j, lrn in enumerate(LEARNERS):
            v = [a[(a.y == y) & (a.block == b) & (a.learner == lrn)].r2 for b in LABEL_FREE]
            v = np.array([s.iloc[0] if len(s) and pd.notna(s.iloc[0]) else np.nan for s in v])
            ax.bar(x + (j - 1) * w, np.clip(v, lo, None), w * 0.92, color=LCOL[lrn], label=LNAME[lrn])
            for xi, vi in zip(x, v):
                if np.isfinite(vi) and vi < lo:
                    ax.text(xi + (j - 1) * w, lo + 0.02, f"{vi:.1f}", rotation=90, fontsize=6, ha="center", va="bottom")
            ref = a[(a.y == y) & (a.block == "BEHAV") & (a.learner == lrn)].r2
            if len(ref) and pd.notna(ref.iloc[0]):
                ax.axhline(ref.iloc[0], color=LCOL[lrn], ls="--", lw=1)
        ax.axhline(0, color="#444", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(LABEL_FREE, rotation=35, ha="right", fontsize=8)
        n = a[(a.y == y)].n.iloc[0]
        ax.set_title(f"{y} (n = {n})", fontsize=10)
        ax.set_ylim(lo, 1.0)
        ax.grid(axis="y", color="#ddd", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("LOO $R^2$ (model indicators included)")
    axes[0].legend(fontsize=8, title="dashed: BEHAV {F, U}", title_fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=130)


def answer(sp, cv, pr):
    a = cv[(cv.population == "ALL") & (cv.cv == "LOO") & (cv.learner == "forest")]
    lm = cv[(cv.population == "ALL") & (cv.cv == "LOMO") & (cv.learner == "forest")]
    s = sp[(sp.population == "ALL")]
    lines = []
    for y in OUTCOMES:
        rho = {x: s[(s.x == x) & (s.y == y)].rho.iloc[0] for x in ["cofi_F", "H_F", "P_F"]}
        best_rank = max(rho, key=lambda k: abs(rho[k]))
        p1 = pr[(pr.test == "P1") & (pr.y == y)]
        sig1 = [f"{r.metric} vs P_F {r.d_rho:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] Holm p={r.p_holm:.3f}" for r in p1.itertuples()]
        r2 = {b: a[(a.y == y) & (a.block == b)].r2.iloc[0] for b in LABEL_FREE}
        best = max(r2, key=r2.get)
        p2 = pr[(pr.test == "P2") & (pr.y == y)]
        sig2 = [f"{r.block} vs PPL {r.d_r2:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] Holm p={r.p_holm:.3f}" for r in p2.itertuples()]
        beh = a[(a.y == y) & (a.block == "BEHAV")].r2.iloc[0]
        lines.append(f"{y}: ranking - strongest forget metric {best_rank} (rho cofi_F {rho['cofi_F']:+.2f}, H_F {rho['H_F']:+.2f}, "
                     f"P_F {rho['P_F']:+.2f}; {'; '.join(sig1)}). Prediction - best label-free block {best} (forest LOO R^2 "
                     f"{r2[best]:.3f}; BEHAV {beh:.3f}; {'; '.join(sig2)}).")
    lomo = {y: lm[lm.y == y].set_index("block").r2 for y in OUTCOMES}
    lines.append("Unseen model (leave-one-model-out forest, no indicators): " + "; ".join(
        f"{y} best {lomo[y][LABEL_FREE].idxmax()} R^2 {lomo[y][LABEL_FREE].max():.3f} (BEHAV {lomo[y]['BEHAV']:.3f})"
        for y in OUTCOMES) + ".")
    lines.append("P2 permutation check (share of within-model shuffles with forest LOO R^2 >= observed): " + "; ".join(
        f"{r.block}->{r.y} {f3(r.perm_share_ge)}" for r in pr[pr.test == "P2"].itertuples()) + ".")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    core, perms = load(out / "raw" / "labelfree")
    sp, cv, pr = frames(core, perms)
    sp.to_csv(out / "labelfree_spearman.csv", index=False)
    cv.drop(columns=[c for c in ["models"] if c in cv.columns]).to_csv(out / "labelfree_loocv.csv", index=False)
    pr.to_csv(out / "labelfree_primary.csv", index=False)
    (out / "labelfree_table.tex").write_text(tex(cv, pr))
    bars(cv, out / "labelfree_bars.pdf")
    pd.set_option("display.width", 250)
    print(sp[sp.population == "ALL"].pivot(index="x", columns="y", values="rho").round(3).to_string())
    print(cv[(cv.population == "ALL") & cv.y.isin(OUTCOMES)].pivot_table(index="block", columns=["y", "learner", "cv"],
                                                                          values="r2").round(3).to_string())
    print(cv[cv.population == "ACTIVE"][["y", "block", "n", "r2", "skipped"]].to_string())
    print(pr.round(4).to_string())
    lines = answer(sp, cv, pr)
    print("\n".join([""] + lines))
    (out / "labelfree_answer.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
