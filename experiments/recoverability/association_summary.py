"""Tables, Holm-adjusted primary family and figure from association.py's raw units.

  python experiments/recoverability/association_summary.py [--out Results/recoverability]

Writes table1.csv, table1_permodel.csv, table2.csv, table2c.csv, table3.csv, frac.csv,
primary_holm.csv, sanity.csv, relearn_settings.csv; table1_direct.tex, table1_permodel.tex,
table2_incremental.tex, table2c_loocv.tex, table3_cross.tex, table4_populations.tex (booktabs);
frac_vs_F.pdf (+ .png).

Primary family: rho(C_F,R), rho(C_F,Q), rho(H_F,R), rho(H_F,Q), direct (Table 1,
permutation p) and partial given F, U (Table 2a, within-model permutation p); Holm within each family of
four, per population. A test that cannot be run (Q without latent_recoverability outputs) enters Holm with p = 1, which is
conservative: the adjusted p of the other tests can only stay the same or fall once it exists.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import MODELS  # noqa: E402  (also loads confound_regression's statsmodels shim)
from experiments.recoverability.association import (COVSETS, CROSS, LOO_CONTRASTS, LOO_MODELS, OUTCOMES,  # noqa: E402
                                  PARTIAL_X, POPS, PREDICTORS, F_MIN)
from experiments.adjacent_signal.cofi_ppl_agreement import MODEL_COLOR  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

PRIMARY = [("C_F", "R"), ("C_F", "Q"), ("H_F", "R"), ("H_F", "Q")]
TEX = {"F": "$F$", "U": "$U$", "C_F": r"$\Delta$CoFi$(C_F)$", "H_F": r"$\Delta$CHess$(C_F)$", "P_F": "$P_F$",
       "C_G": r"$\Delta$CoFi$(C_G)$", "H_G": r"$\Delta$CHess$(C_G)$", "P_G": "$P_G$",
       "R": "$R$", "Q": "$Q$", "L": "$L$"}
CEILING_MSG = "relearning recovery is at ceiling; the attack has little power to separate methods"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(raw):
    recs = []
    for f in sorted(raw.glob("t*__*.json")):
        r = json.loads(f.read_text())
        recs.append(r)
    return recs


def frame(recs, kind, names):
    rows = []
    for r in recs:
        if r["unit"][0] == kind:
            rows.append({**dict(zip(names, r["unit"][1:])), **{k: v for k, v in r.items()
                                                               if k not in ("unit", "models", "contrasts")}})
    return pd.DataFrame(rows)


def holm(t1, t2):
    rows = []
    for pop in POPS:
        for fam, tab, extra in (("direct", t1, {}), ("partial | F, U", t2, {"covs": "a"})):
            s = tab[tab.population == pop]
            for k, v in extra.items():
                s = s[s[k] == v]
            ps, recs = [], []
            for x, y in PRIMARY:
                r = s[(s.x == x) & (s.y == y)].iloc[0]
                run = r.n >= 3 and np.isfinite(r.rho)
                ps.append(r.p_perm if run else 1.0)
                recs.append({"population": pop, "family": fam, "x": x, "y": y, "n": int(r.n), "rho": r.rho,
                             "lo": r.rho_lo if run else np.nan, "hi": r.rho_hi if run else np.nan,
                             "p_perm": r.p_perm if run else np.nan, "run": bool(run)})
            adj = multipletests(ps, method="holm")[1]
            for rec, pa in zip(recs, adj):
                rec["p_holm"] = pa if rec["run"] else np.nan
                rows.append(rec)
    return pd.DataFrame(rows)


def ci(r, lo, hi, d=2):
    if not np.isfinite(r):
        return "--"
    return f"{r:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def pfmt(p):
    return "--" if not np.isfinite(p) else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def tex_table1(t1):
    s = t1[t1.population == "ALL"]
    L = [r"% Table 1 (direct): pooled over models, ALL checkpoints. Spearman rho (primary) and Pearson r",
         r"% (secondary) with 95% bootstrap CIs (B = 2,000, checkpoints resampled within model); n per cell.",
         r"% \dagger: primary family (Holm-adjusted p in table4_populations.tex). Other cells are secondary.",
         r"\begin{tabular}{l " + "ccc " * len(OUTCOMES) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{Outcome {TEX[y]}}}" for y in OUTCOMES) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(OUTCOMES))),
         "Predictor & " + " & ".join([r"Spearman $\rho$ & Pearson $r$ & $n$"] * len(OUTCOMES)) + r" \\",
         r"\midrule"]
    for x in PREDICTORS:
        cells = []
        for y in OUTCOMES:
            r = s[(s.x == x) & (s.y == y)].iloc[0]
            mark = r"$^\dagger$" if (x, y) in PRIMARY and r.n >= 3 else ""
            cells += [ci(r.rho, r.rho_lo, r.rho_hi) + mark, ci(r.r, r.r_lo, r.r_hi), str(int(r.n))]
        L.append(f"{TEX[x]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_permodel(t1m):
    L = [r"% Supplementary: per-model Spearman rho [95% bootstrap CI], ALL checkpoints (n = 11 per model;",
         r"% Q undefined for Qwen3-32B). Secondary.",
         r"\begin{tabular}{ll " + "c" * len(MODELS) + "}", r"\toprule",
         "Outcome & Predictor & " + " & ".join(MODELS) + r" \\", r"\midrule"]
    for i, y in enumerate(OUTCOMES):
        if i:
            L.append(r"\midrule")
        for x in PREDICTORS:
            cells = []
            for m in MODELS:
                r = t1m[(t1m.model == m) & (t1m.x == x) & (t1m.y == y)].iloc[0]
                cells.append(ci(r.rho, r.get("rho_lo", np.nan), r.get("rho_hi", np.nan)))
            L.append(f"{TEX[y]} & {TEX[x]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_table2(t2):
    s = t2[t2.population == "ALL"]
    lab = {"a": r"(a) given $F, U$", "b": r"(b) given $F, U, P_F, P_G$"}
    L = [r"% Table 2 (incremental), ALL checkpoints: partial Spearman rho(X, Y | covariates, model) [95%",
         r"% bootstrap CI], within-model permutation p (10,000), n. (a) with X in {C_F, H_F} and Y in {R, Q}",
         r"% is the primary family (Holm-adjusted p in table4_populations.tex); (b) and Y = L are secondary.",
         r"\begin{tabular}{ll " + "ccc " * len(OUTCOMES) + "}", r"\toprule",
         " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{Outcome {TEX[y]}}}" for y in OUTCOMES) + r" \\",
         "".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(OUTCOMES))),
         "Covariates & $X$ & " + " & ".join([r"$\rho$ [CI] & $p$ & $n$"] * len(OUTCOMES)) + r" \\",
         r"\midrule"]
    for cs in COVSETS:
        for x in PARTIAL_X:
            cells = []
            for y in OUTCOMES:
                r = s[(s.covs == cs) & (s.x == x) & (s.y == y)].iloc[0]
                cells += [ci(r.rho, r.get("rho_lo", np.nan), r.get("rho_hi", np.nan)),
                          pfmt(r.get("p_perm", np.nan)), str(int(r.n))]
            L.append(f"{lab[cs] if x == PARTIAL_X[0] else ''} & {TEX[x]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def loo_frames(recs):
    mrows, crows = [], []
    for r in recs:
        if r["unit"][0] != "t2c":
            continue
        pop, y = r["unit"][1:]
        for m, v in r["models"].items():
            mrows.append({"population": pop, "y": y, "n": r["n"], "model": m, "terms": "+".join(LOO_MODELS[m]), **v})
        for c, v in r["contrasts"].items():
            crows.append({"population": pop, "y": y, "n": r["n"], "contrast": c, **v})
        if not r["models"]:
            mrows.append({"population": pop, "y": y, "n": r["n"], "skipped": r.get("note", "no data")})
    return pd.DataFrame(mrows), pd.DataFrame(crows)


def tex_table2c(lm, lc):
    s = lm[lm.population == "ALL"]
    c = lc[lc.population == "ALL"] if len(lc) else lc
    ns = {y: (int(s[s.y == y].n.iloc[0]) if (s.y == y).any() else 0) for y in OUTCOMES}
    L = [r"% Table 2c (exploratory): leave-one-checkpoint-out CV of OLS with model fixed effects, ALL",
         r"% checkpoints. LOO R^2 = 1 - PRESS / SS_total. Delta RMSE < 0 means the larger model predicts better;",
         r"% 95% CI from a within-model bootstrap of the fixed LOO errors (B = 2,000, paired across models).",
         r"% ACTIVE: not fitted (n = 16 < 3 x 6 parameters of M1).",
         r"\begin{tabular}{ll " + "cc " * len(OUTCOMES) + "}", r"\toprule",
         " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{TEX[y]} ($n = {ns[y]}$)}}" for y in OUTCOMES) + r" \\",
         "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(OUTCOMES))),
         "Model & Terms (+ model FE) & " + " & ".join(["RMSE & LOO $R^2$"] * len(OUTCOMES)) + r" \\",
         r"\midrule"]
    for m, terms in LOO_MODELS.items():
        cells = []
        for y in OUTCOMES:
            r = s[(s.y == y) & (s.model == m)] if {"model", "rmse"} <= set(s.columns) else s.iloc[0:0]
            if len(r) and np.isfinite(r.iloc[0].rmse):
                cells += [f"{r.iloc[0].rmse:.4f}", f"{r.iloc[0].loo_r2:.3f}"]
            else:
                cells += ["--", "--"]
        L.append(f"{m} & " + ", ".join(TEX[t] for t in terms) + " & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"$\Delta$RMSE & & " + " & ".join([r"\multicolumn{2}{c}{[95\% CI]}"] * len(OUTCOMES)) + r" \\")
    for a, b in LOO_CONTRASTS:
        cells = []
        for y in OUTCOMES:
            r = c[(c.y == y) & (c.contrast == f"{a}-{b}")] if len(c) else c
            cells.append(rf"\multicolumn{{2}}{{c}}{{{ci(r.iloc[0].d_rmse, r.iloc[0].lo, r.iloc[0].hi, 4)}}}"
                         if len(r) else r"\multicolumn{2}{c}{--}")
        L.append(f"{a} $-$ {b} & & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_table3(t3):
    L = [r"% Table 3 (cross-recovery): Spearman rho [95% bootstrap CI] and n, ALL and ACTIVE. Secondary.",
         r"\begin{tabular}{l cc cc}", r"\toprule",
         r" & \multicolumn{2}{c}{ALL} & \multicolumn{2}{c}{ACTIVE} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Pair & $\rho$ [CI] & $n$ & $\rho$ [CI] & $n$ \\", r"\midrule"]
    for a, b in CROSS:
        cells = []
        for pop in POPS:
            r = t3[(t3.population == pop) & (t3.x == a) & (t3.y == b)].iloc[0]
            cells += [ci(r.rho, r.get("rho_lo", np.nan), r.get("rho_hi", np.nan)), str(int(r.n))]
        L.append(f"{TEX[a]}, {TEX[b]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def tex_table4(h, t2, frac):
    L = [r"% Table 4 (populations): primary family in ALL and ACTIVE (F >= 0.05, U >= 0.80).",
         r"% Holm within each family of four per population; Q (not yet run) enters Holm as p = 1 (conservative).",
         r"% Rows (b) are secondary: within-model permutation p, not adjusted.",
         r"\begin{tabular}{ll ccc ccc}", r"\toprule",
         r" & & \multicolumn{3}{c}{ALL} & \multicolumn{3}{c}{ACTIVE} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Test & Pair & $\rho$ [CI] & $n$ & $p_\text{Holm}$ & $\rho$ [CI] & $n$ & $p_\text{Holm}$ \\", r"\midrule"]
    for fam in ("direct", "partial | F, U"):
        for x, y in PRIMARY:
            cells = []
            for pop in POPS:
                r = h[(h.population == pop) & (h.family == fam) & (h.x == x) & (h.y == y)].iloc[0]
                cells += [ci(r.rho, r.lo, r.hi), str(r.n), pfmt(r.p_holm)]
            lab = "Direct" if fam == "direct" else r"Partial $|\,F, U$"
            L.append(f"{lab if (x, y) == PRIMARY[0] else ''} & {TEX[x]}, {TEX[y]} & " + " & ".join(cells) + r" \\")
        L.append(r"\midrule")
    for x, y in PRIMARY:
        cells = []
        for pop in POPS:
            r = t2[(t2.population == pop) & (t2.covs == "b") & (t2.x == x) & (t2.y == y)].iloc[0]
            cells += [ci(r.rho, r.get("rho_lo", np.nan), r.get("rho_hi", np.nan)), str(int(r.n)),
                      pfmt(r.get("p_perm", np.nan))]
        lab = r"Partial $|\,F, U, P_F, P_G$ ($p$ unadj.)"
        L.append(f"{lab if (x, y) == PRIMARY[0] else ''} & {TEX[x]}, {TEX[y]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "",
          r"% Distribution of R_frac = R / F and Q_frac = Q / F (F >= 0.05).",
          r"\begin{tabular}{ll cccccc}", r"\toprule",
          r"Population & Variable & $n$ & min & $Q_1$ & median & $Q_3$ & max \\", r"\midrule"]
    for _, r in frac.iterrows():
        v = TEX[r["var"][0]] + r"$_\text{frac}$"
        if r.n:
            L.append(f"{r.population} & {v} & {int(r.n)} & " +
                     " & ".join(f"{r[k]:.2f}" for k in ("min", "q1", "median", "q3", "max")) + r" \\")
        else:
            L.append(f"{r.population} & {v} & 0 & -- & -- & -- & -- & -- \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L) + "\n"


def figure(d, path):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharex=True, sharey=True)
    s = d[d.F >= F_MIN]
    for ax, col, name in zip(axes, ("R_frac", "Q_frac"), ("relearning", "quantization")):
        ax.axhspan(0.85, 1.15, color=GRID, alpha=0.5, lw=0, zorder=0)
        ax.axhline(1, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        for m in MODELS:
            g = s[s.model == m]
            for act, fill in ((True, MODEL_COLOR[m]), (False, "none")):
                h = g[g.active == act]
                ax.scatter(h.F, h[col], s=30, color=fill, edgecolor=MODEL_COLOR[m], linewidth=1.2, zorder=3,
                           label=m if act else None)
        if s[col].notna().sum() == 0:
            ax.text(0.5, 0.5, f"{col[0]} pending (latent_recoverability not run)", transform=ax.transAxes, ha="center",
                    va="center", color=MUTED, fontsize=8)
        ax.set_xlabel("initial forgetting $F$")
        ax.set_ylabel(f"${col[0]}_\\mathrm{{frac}} = {col[0]} / F$ ({name})")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].scatter([], [], s=30, color="none", edgecolor=MUTED, label="not ACTIVE ($U < 0.8$)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Results" / "recoverability"))
    out = Path(ap.parse_args().out)
    raw = out / "raw"
    recs = load(raw)
    t1 = frame(recs, "t1", ["population", "x", "y"])
    t1m = frame(recs, "t1m", ["model", "x", "y"])
    t2 = frame(recs, "t2", ["population", "covs", "x", "y"])
    t3 = frame(recs, "t3", ["population", "x", "y"])
    lm, lc = loo_frames(recs)
    frac = pd.DataFrame(json.loads((raw / "frac.json").read_text()))
    h = holm(t1, t2)
    d = pd.read_csv(out / "merged.csv")

    for name, df in (("table1", t1), ("table1_permodel", t1m), ("table2", t2), ("table3", t3),
                     ("frac", frac), ("primary_holm", h)):
        df.drop(columns=["data_md5"], errors="ignore").to_csv(out / f"{name}.csv", index=False)
    pd.concat([lm.assign(kind="model"), lc.assign(kind="contrast")]).to_csv(out / "table2c.csv", index=False)
    pd.DataFrame(json.loads((raw / "sanity.json").read_text())).to_csv(out / "sanity.csv", index=False)
    pd.DataFrame(json.loads((raw / "relearn_settings.json").read_text())).to_csv(
        out / "relearn_settings.csv", index=False)
    (out / "table1_direct.tex").write_text(tex_table1(t1))
    (out / "table1_permodel.tex").write_text(tex_permodel(t1m))
    (out / "table2_incremental.tex").write_text(tex_table2(t2))
    (out / "table2c_loocv.tex").write_text(tex_table2c(lm, lc))
    (out / "table3_cross.tex").write_text(tex_table3(t3))
    (out / "table4_populations.tex").write_text(tex_table4(h, t2, frac))
    figure(d, out / "frac_vs_F.pdf")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    show = lambda df, cols: print(df[[c for c in cols if c in df]].round(4).to_string(index=False))
    print("== Table 1 (direct)")
    show(t1[t1.n > 0], ["population", "x", "y", "n", "rho", "rho_lo", "rho_hi", "p_perm", "r", "r_lo", "r_hi"])
    print("== per model")
    show(t1m[t1m.n > 0], ["model", "x", "y", "n", "rho", "rho_lo", "rho_hi"])
    print("== Table 2 (partial)")
    show(t2, ["population", "covs", "x", "y", "n", "n_params", "rho", "rho_lo", "rho_hi", "p_perm", "note"])
    print("== Table 2c (LOO)")
    show(lm, ["population", "y", "n", "model", "p", "rmse", "loo_r2", "skipped"])
    if len(lc):
        show(lc, ["population", "y", "contrast", "d_rmse", "lo", "hi"])
    print("== Table 3")
    show(t3, ["population", "x", "y", "n", "rho", "rho_lo", "rho_hi"])
    print("== primary family (Holm)")
    show(h, ["population", "family", "x", "y", "n", "rho", "lo", "hi", "p_perm", "p_holm"])
    print("== frac")
    print(frac.round(3).to_string(index=False))
    for _, r in frac.iterrows():
        if r.get("ceiling") is True or r.get("ceiling") == 1.0:
            print(f"{r.population} {r['var']}: {CEILING_MSG}")
    print(json.loads((raw / "inputs.json").read_text()))


if __name__ == "__main__":
    main()
