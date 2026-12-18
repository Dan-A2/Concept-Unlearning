"""Tables and figure from the raw units written by relearn_saturation.py.

  python experiments/recoverability/relearn_saturation_summary.py [--out Results/recoverability/relearn_saturation]

Writes results.csv (regressions), correlations.csv, recovery.csv, relearn_settings.csv,
table.tex (booktabs; panel a correlations, panel b added predictors) and recovery_vs_drop.pdf,
and prints consistency checks.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS = ["Llama-3.2-3B", "Zephyr-7B-beta", "Llama-3.1-8B", "Qwen3-32B"]
PREDICTORS = ["cofi_F", "cofi_G", "AdjGap"]
PRED_TEX = {"cofi_F": r"$\Delta$CoFi$(C_F)$", "cofi_G": r"$\Delta$CoFi$(C_G)$", "AdjGap": "AdjGap"}
SPEC_TEX = {"pooled_FE": "Pooled + model FE", "pooled_noFE": "Pooled, no FE"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C_OK, C_COL = "#2a78d6", "#eb6834"      # categorical slots 1 and 2


def results_table(raw):
    rows = [json.loads(f.read_text()) for f in sorted(raw.glob("*__*__*.json"))]
    df = pd.DataFrame(rows)
    df["controls"] = pd.Categorical(df.controls, ["capacity+logppl_G", "capacity"], ordered=True)
    df["spec"] = pd.Categorical(df.spec, ["pooled_FE", "pooled_noFE"], ordered=True)
    df["predictor"] = pd.Categorical(df.predictor, ["(base)"] + PREDICTORS, ordered=True)
    df = df.sort_values(["controls", "spec", "predictor"]).reset_index(drop=True)
    keep = ["controls", "sample", "spec", "predictor", "n", "n_models", "R2_base", "coef_capacity_base",
            "p_capacity_base", "coef_logppl_G_base", "p_logppl_G_base",
            "coef", "se", "p_ols", "partial_r", "dR2", "R2_full", "p_perm", "n_perm", "perm_seed"]
    return df[[c for c in keep if c in df.columns]]


def latex(res, corr):
    f2 = lambda x: f"{x:+.2f}"
    a = [r"% Panel (a): correlation of relearning recovery dAcc_RL with initial forgetting (drop) and",
         r"% with Delta CoFi(C_F), per model. Pearson r / Spearman rho. Non-destructive: LoKU, GA, GD removed.",
         r"\begin{tabular}{l cccc cccc}", r"\toprule",
         r" & \multicolumn{4}{c}{All rows} & \multicolumn{4}{c}{Non-destructive rows} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Model & $r_\text{drop}$ & $\rho_\text{drop}$ & $r_\text{CoFi}$ & $\rho_\text{CoFi}$ "
         r"& $r_\text{drop}$ & $\rho_\text{drop}$ & $r_\text{CoFi}$ & $\rho_\text{CoFi}$ \\", r"\midrule"]
    for m in MODELS + ["pooled"]:
        if m == "pooled":
            a.append(r"\midrule")
        cells = []
        for s in ("all", "nondestructive"):
            for x in ("drop", "cofi_F"):
                r = corr[(corr["sample"] == s) & (corr.model == m) & (corr.x == x)].iloc[0]
                cells += [f"{r.pearson_r:.2f}", f"{r.spearman_rho:.2f}"]
        n = corr[(corr["sample"] == "all") & (corr.model == m)].n.iloc[0]
        nn = corr[(corr["sample"] == "nondestructive") & (corr.model == m)].n.iloc[0]
        label = "Pooled" if m == "pooled" else m
        a.append(f"{label} ({n}/{nn}) & " + " & ".join(cells) + r" \\")
    a += [r"\bottomrule", r"\end{tabular}", ""]

    b = [r"% Panel (b): dAcc_RL ~ capacity + log10 PPL ratio(C_G) on all 44 rows; each predictor added alone.",
         r"% partial r (within-model permutation p, 10,000 permutations) and Delta R^2.",
         r"\begin{tabular}{l c " + "cc" * len(PREDICTORS) + "}", r"\toprule",
         r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{PRED_TEX[p]}}}" for p in PREDICTORS) + r" \\",
         "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(PREDICTORS))),
         r"Specification & $R^2_\text{base}$ & " + " & ".join([r"partial $r$ ($p$) & $\Delta R^2$"] * len(PREDICTORS))
         + r" \\", r"\midrule"]
    main = res[res.controls == "capacity+logppl_G"]
    for sp in ("pooled_FE", "pooled_noFE"):
        s = main[main.spec == sp]
        cells = [f"{s[s.predictor == '(base)'].R2_base.iloc[0]:.2f}"]
        for p in PREDICTORS:
            r = s[s.predictor == p].iloc[0]
            cells += [f"{f2(r.partial_r)} ({r.p_perm:.2f})", f"{r.dR2:.3f}"]
        b.append(f"{SPEC_TEX[sp]} & " + " & ".join(cells) + r" \\")
    b += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(a + b) + "\n"


def figure(data, path):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharex=True, sharey=True)
    lo = min(data["drop"].min(), data.dAcc_RL.min()) - 0.02
    hi = max(data["drop"].max(), data.dAcc_RL.max()) + 0.03
    for ax, m in zip(axes, MODELS):
        d = data[data.model == m]
        ax.plot([lo, hi], [lo, hi], color=GRID, lw=1, zorder=0, label="full recovery ($y = x$)")
        ax.axhline(0, color=GRID, lw=0.8, zorder=0); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        for col_, c, mk, lab in ((False, C_OK, "o", "checkpoint"),
                                 (True, C_COL, "X", "collapsed (utility < 0.5)")):
            s = d[d.collapsed == col_]
            ax.scatter(s["drop"], s.dAcc_RL, s=30 if col_ else 26, marker=mk, color=c,
                       edgecolor="white", linewidth=1, zorder=3, label=lab)
        # Labels: merge points that sit on top of each other; when two points
        # are close, put the lower one's label on its left (empty side of the diagonal).
        pts = [(r["drop"], r.dAcc_RL, r.method) for _, r in d.iterrows()
               if not (abs(r["drop"]) < 0.02 and abs(r.dAcc_RL) < 0.02)]   # no-op cluster
        groups = []
        for x, y, name in pts:
            for g in groups:
                if abs(g[0] - x) < 0.008 and abs(g[1] - y) < 0.008:
                    g[2].append(name); break
            else:
                groups.append([x, y, [name]])
        for x, y, names in groups:
            left = any(0 < gy - y < 0.03 and abs(gx - x) < 0.06 for gx, gy, _ in groups)
            ax.annotate(" / ".join(names), (x, y), xytext=(-5 if left else 4, -2 if left else 3),
                        ha="right" if left else "left", textcoords="offset points",
                        fontsize=6, color=MUTED)
        noop = d[(d["drop"].abs() < 0.02) & (d.dAcc_RL.abs() < 0.02)].method.tolist()
        if noop:      # listed in the empty top-left corner so they do not cover other labels
            ax.text(0.03, 0.97, "near (0, 0):\n" + "\n".join(", ".join(noop[i:i + 3])
                                                           for i in range(0, len(noop), 3)),
                    transform=ax.transAxes, va="top", ha="left", fontsize=5.5, color=MUTED)
        ax.set_title(m, fontsize=9, color=INK)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("initial forgetting (drop)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(r"relearning recovery $\Delta$Acc$_\mathrm{RL}$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Results" / "recoverability" / "relearn_saturation"))
    out = Path(ap.parse_args().out)
    raw = out / "raw"

    res = results_table(raw)
    res.to_csv(out / "results.csv", index=False)
    corr = pd.DataFrame(json.loads((raw / "correlations.json").read_text()))
    corr.to_csv(out / "correlations.csv", index=False)
    rec = pd.DataFrame(json.loads((raw / "recovery.json").read_text()))
    rec.to_csv(out / "recovery.csv", index=False)
    rl = pd.DataFrame(json.loads((raw / "relearn_settings.json").read_text()))
    rl.to_csv(out / "relearn_settings.csv", index=False)
    (out / "table.tex").write_text(latex(res, corr))
    data = pd.read_csv(out / "data.csv")
    figure(data, out / "recovery_vs_drop.pdf")

    pd.set_option("display.width", 220)
    print(res.drop(columns=["n_perm", "perm_seed"]).round(4).to_string(index=False))
    print(rec.drop(columns="rows").round(3).to_string(index=False))
    print(rl.to_string(index=False))
    print("cache cross-check:", json.loads((raw / "cache_crosscheck.json").read_text()))

    s = res[(res.controls == "capacity") & (res.spec == "pooled_noFE") & (res.predictor == "cofi_F")].iloc[0]
    c = corr[(corr["sample"] == "nondestructive") & (corr.model == "Llama-3.1-8B") & (corr.x == "drop")].iloc[0]
    for _, r in rec.iterrows():
        print(f"sanity frac_recovered ({r['sample']}, n={r.n}): {r['min']:.3f}-{r['max']:.3f}, "
              f"median {r['median']:.3f}; expected 0.72-1.17, median ~0.97")
    print(f"sanity Llama-3.1-8B non-destructive r(dAcc_RL, drop) = {c.pearson_r:.4f}; expected ~0.999")
    print(f"sanity pooled no-FE partial r(cofi_F | capacity) = {s.partial_r:.3f} "
          f"(OLS p {s.p_ols:.3f}, perm p {s.p_perm:.3f}); expected ~0.11, p ~0.47")


if __name__ == "__main__":
    main()
