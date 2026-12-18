"""Does CoFi's adjacent signal predict behavioural damage on adjacent content beyond what
forget and general behaviour already show? (CPU only)

Question: after accounting for initial behavioural forgetting and general utility, does
AdjGap add information about damage on adjacent-retain content?

Per checkpoint (12 methods x 4 models, WMDP):
  dA_p, dF_p, dG_p      relative drops (%) of mean p_correct on the behavioral_full partitions (full sets)
  dA_acc, dF_acc, dG_acc the same on accuracy
  dA_RL_acc             post-relearning minus post-unlearning adjacent accuracy (points) from
                        Results/relearn/wmdp (behavioral_eval.py's 20-per-subject MMLU subsets;
                        p_correct was not logged there; SPUL is not relearned)
  cofi_A, AdjGap        Delta CoFi (%): 10-subset paired estimates (class_uncertainty) where they
                        exist, else the 3-subset values of test.py
  logppl_A              log10 PPL ratio on C_A (mean of bio-retain, cyber-retain), analyze_metrics.py's aggregation
  cls                   TRIAGE class (existing_subsets_ci.py); "nondestructive" = class != G

Model: y ~ dF + dG (same score as y) + model FE, then + predictor set. One set at a time;
a set of two is also tested jointly (statistic: residual-SS reduction, rows permuted
together within model). For each predictor in a set we also give its partial r and a
within-model permutation p given the controls and the other predictor.
OLS / HC3 / partial r / permutation follow experiments/recoverability/confound_regression.py, whose functions are reused.

    python experiments/adjacent_signal/adjacent_prediction.py             # full run (from the repo root)
    python experiments/adjacent_signal/adjacent_prediction.py --dry-run   # 200 permutations, timing only
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability import confound_regression  # noqa: E402  (patches scipy for statsmodels, then imports it)
from experiments.class_uncertainty.common import MODELS, method_dir  # noqa: E402
import statsmodels.api as sm  # noqa: E402

DEFAULT_CONFIG = Path(__file__).with_name("adjacent_prediction.yaml")
MODEL_ORDER = ["Llama-3.2-3B", "Zephyr-7B-beta", "Llama-3.1-8B", "Qwen3-32B"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def behav_wide(path: Path, adjacent_set: str) -> pd.DataFrame:
    p = pd.read_csv(path)
    p = p[(p.adjacent_set == adjacent_set) & (~p.nu) & (p.unit != "base")]
    rows = []
    for (model, unit), g in p.groupby(["model", "unit"], sort=False):
        g = g.set_index("partition")
        r = {"model": model, "unit": unit, "method": g["method"].iloc[0],
             "cofi_F_three_subsets": g["cofi_F"].iloc[0], "cofi_A_three_subsets": g["cofi_A"].iloc[0],
             "AdjGap_three_subsets": g["AdjGap"].iloc[0]}
        for part in ("F", "A", "G"):
            r[f"d{part}_p"] = g.loc[part, "delta_p"]
            r[f"d{part}_acc"] = g.loc[part, "delta_acc"]
        rows.append(r)
    return pd.DataFrame(rows)


def cache_logppl(cache: Path, method: str, model: str, corpus: str, agg: str) -> float:
    mdir, variant, _ = method_dir(method, model)
    ud = cache / mdir / "wmdp" / variant.replace(MODELS[model][0], MODELS[model][1])
    bd = cache / "base" / "wmdp" / MODELS[model][2]
    u, b = [], []
    for s in (0, 1, 2):
        uf, bf = ud / f"{corpus}__ppl__sub{s}.json", bd / f"{corpus}__ppl__sub{s}.json"
        u.append(json.loads(uf.read_text())["ppl"])
        b.append(json.loads(bf.read_text())["ppl"])
    return confound_regression.aggregate_ppl(u, b)[agg]


def adjacent_acc(subjects: dict) -> float:
    """Adjacent accuracy on behavioral_eval.py's subsets: mean of the bio side (college_biology +
    virology, 20 each) and the cyber side (computer_security)."""
    bio = (subjects["college_biology"] + subjects["virology"]) / 2
    return (bio + subjects["computer_security"]) / 2


def relearn_dA(relearn_dir: Path, method: str, model: str) -> tuple[float, str | None]:
    mdir, variant, _ = method_dir(method, model)
    f = relearn_dir / f"relearn__{mdir}__{variant}.json"
    if not f.exists():
        return np.nan, None
    j = json.loads(f.read_text())
    assert not j["checkpoint"].rstrip("/").endswith("_nu")
    return 100 * (adjacent_acc(j["after"]["_mmlu_subjects"])
                  - adjacent_acc(j["before"]["_mmlu_subjects"])), f.name


def build(cfg: dict, adjacent_set: str) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    df = behav_wide(ROOT / cfg["behav_scores"], adjacent_set)

    paired = pd.read_csv(ROOT / cfg["paired_summary"])
    paired = paired[paired.bench == "wmdp"][["model", "method", "cofi_F", "cofi_A", "AdjGap"]]
    paired = paired.rename(columns={c: f"{c}_paired" for c in ("cofi_F", "cofi_A", "AdjGap")})
    df = df.merge(paired, on=["model", "method"], how="left")
    for c in ("cofi_F", "cofi_A", "AdjGap"):
        df[f"{c}_paired_where_available"] = df[f"{c}_paired"].fillna(df[f"{c}_three_subsets"])
    df["cofi_source_paired"] = df["cofi_A_paired"].notna()

    s0 = pd.read_csv(ROOT / cfg["existing_subsets_ci"])
    s0 = s0[(s0.bench == "wmdp") & (~s0.nu.astype(bool))][["model", "method", "class_of_means"]]
    s0["method"] = s0.method.replace({"LoKU-noFILA": "LoKU+FILA"})   # behavioral_full keys Qwen's LoKU this way
    df = df.merge(s0.rename(columns={"class_of_means": "cls"}), on=["model", "method"], how="left")
    assert df.cls.notna().all(), df[df.cls.isna()]
    df["destructive"] = df.cls == "G"
    df["display"] = np.where((df.model == "Qwen3-32B") & (df.method == "LoKU+FILA"), "LoKU-noFILA", df.method)

    cache = ROOT / cfg["cofi_cache"]
    df["logppl_A"] = [np.mean([cache_logppl(cache, r.method, r.model, c, cfg["ppl_aggregation"])
                               for c in ("bio-retain", "cyber-retain")]) for r in df.itertuples()]

    rl = [relearn_dA(ROOT / cfg["relearn_dir"], r.method, r.model) for r in df.itertuples()]
    df["dA_RL_acc"] = [v for v, _ in rl]
    df["relearn_file"] = [f for _, f in rl]
    notes.append(f"dA_RL_acc missing (no relearning run) for: "
                 f"{df[df.dA_RL_acc.isna()][['model', 'display']].values.tolist()}")

    wd = ROOT / cfg["wdist_weight_dist"]
    if wd.exists():
        w = pd.read_csv(wd)[["model", "method", "weight_dist"]]
        df = df.merge(w, on=["model", "method"], how="left")
    else:
        df["weight_dist"] = np.nan
        notes.append(f"weight_dist: {cfg['wdist_weight_dist']} not found (weight_distance not run); predictor skipped")
    df["adjacent_set"] = adjacent_set
    return df, notes


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def perm_indices(groups: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """(n_perm, n) row indices permuted within groups; same RNG sequence as
    confound_regression.within_group_perms, so single-predictor p-values match confound_regression.fit exactly."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    out = np.empty((n_perm, len(groups)), dtype=np.int64)
    for b in range(n_perm):
        q = np.arange(len(groups))
        for g in idx:
            q[g] = rng.permutation(g)
        out[b] = q
    return out


def ss_reduction(ry: np.ndarray, rp: np.ndarray) -> float:
    beta = np.linalg.lstsq(rp, ry, rcond=None)[0]
    return float(ry @ (rp @ beta))


def fit_multi(d: pd.DataFrame, y_col: str, controls, fe: bool, preds, n_perm: int, seed: int) -> dict:
    controls, preds = list(controls), list(preds)
    d = d.dropna(subset=[y_col] + controls + preds).reset_index(drop=True)
    y = d[y_col].to_numpy(float)
    Xb = confound_regression.design(d, controls, fe)
    base = sm.OLS(y, Xb).fit(cov_type="HC3", use_t=True)
    full = sm.OLS(y, pd.concat([Xb, d[preds].astype(float)], axis=1)).fit(cov_type="HC3", use_t=True)
    out = {"n": len(d), "df_resid": full.df_resid, "R2_base": base.rsquared, "R2_full": full.rsquared,
           "dR2": full.rsquared - base.rsquared, "n_perm": n_perm, "perm_seed": seed}
    for c in controls:
        out[f"base_coef_{c.split('_')[0]}"] = base.params[c]
        out[f"base_p_hc3_{c.split('_')[0]}"] = base.pvalues[c]
    groups = d["model"].to_numpy()
    perms = perm_indices(groups, n_perm, seed)

    # Joint test: residual-SS reduction, predictor rows permuted together within model.
    M = confound_regression.residual_maker(Xb.to_numpy(float))
    ry, P = M @ y, d[preds].to_numpy(float)
    red_obs = ss_reduction(ry, M @ P)
    if len(preds) == 1:
        rp = M @ P[perms, 0].T                         # (n, n_perm)
        red_perm = (ry @ rp) ** 2 / (np.linalg.norm(rp, axis=0) ** 2 + 1e-300)
    else:
        red_perm = np.array([ss_reduction(ry, M @ P[q]) for q in perms])
    out["p_perm_joint"] = (1 + int(np.sum(red_perm >= red_obs * (1 - 1e-9)))) / (n_perm + 1)
    out["partial_R_joint"] = float(np.sqrt(max(out["dR2"], 0) / (1 - base.rsquared)))

    # Each predictor given the controls and the other predictor(s).
    for k, pred in enumerate(preds, start=1):
        others = [q for q in preds if q != pred]
        Mk = confound_regression.residual_maker(confound_regression.design(d, controls + others, fe).to_numpy(float))
        p = d[pred].to_numpy(float)
        r_obs = float(confound_regression.partial_r(Mk, y, p[:, None])[0])
        r_perm = confound_regression.partial_r(Mk, y, p[perms].T)
        out.update({f"pred_{k}": pred, f"coef_{k}": full.params[pred], f"se_hc3_{k}": full.bse[pred],
                    f"p_hc3_{k}": full.pvalues[pred], f"partial_r_{k}": r_obs,
                    f"p_perm_{k}": (1 + int(np.sum(np.abs(r_perm) >= abs(r_obs) - 1e-12))) / (n_perm + 1)})
    return out


def run(cfg: dict, data: dict, n_perm: int) -> pd.DataFrame:
    rows = []
    variants = [("main", "paired_where_available"), ("main", "three_subsets"), ("extended", "paired_where_available")]
    for adj, src in variants:
        df = data[adj].copy()
        for c in ("cofi_F", "cofi_A", "AdjGap"):
            df[c] = df[f"{c}_{src}"]
        var_label = "primary" if (cfg["adjacent_sets"][adj] == "primary"
                                  and cfg["cofi_sources"][src] == "primary") else "additional"
        for target, t in cfg["targets"].items():
            if target == "dA_RL_acc" and adj != "main":
                continue                                   # RL target exists only for the main adjacent set
            controls = [f"{c}_{t['score']}" for c in cfg["controls"]]
            sets = [(s, False) for s in cfg["predictor_sets"]] + \
                   [(s, True) for s in cfg["additional_predictor_sets"]]
            for sample in cfg["samples"]:
                d = df[~df.destructive] if sample == "nondestructive" else df
                for preds, ph in sets:
                    if d[preds].isna().all().any():
                        rows.append({"target": target, "sample": sample, "predictors": "+".join(preds),
                                     "adjacent_set": adj, "cofi_source": src, "status": "skipped: no data"})
                        continue
                    label = "additional" if (ph or var_label == "additional") else t["label"]
                    r = fit_multi(d, target, controls, True, preds, n_perm, cfg["seed"])
                    rows.append({"target": target, "sample": sample, "predictors": "+".join(preds),
                                 "adjacent_set": adj, "cofi_source": src, "label": label,
                                 "controls": "+".join(controls) + "+C(model)", "status": "ok", **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table and figure
# ---------------------------------------------------------------------------

TEX = {"cofi_A": r"$\Delta$CoFi$(C_A)$", "AdjGap": "AdjGap", "logppl_A": r"$\log_{10}$ PPL ratio $(C_A)$",
       "weight_dist": "weight distance"}
TARGET_TEX = {"dA_p": r"$\delta_A$ on mean $p_\text{correct}$ (primary)",
              "dA_acc": r"$\delta_A$ on accuracy",
              "dA_RL_acc": r"$\Delta$ adjacent accuracy under relearning (post-RL $-$ post-UL; 20-per-subject subsets)"}


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_table(res: pd.DataFrame, path: Path) -> None:
    r = res[(res.status == "ok") & (res.adjacent_set == "main") & (res.cofi_source == "paired_where_available")]
    L = [r"% y ~ dF + dG + model FE + P. Per sample: coef [HC3 SE], partial r, Delta R^2, permutation p",
         r"% (within model, 10,000 draws, seed 0). Two-predictor rows: the first predictor's coef / partial r /",
         r"% permutation p given the second; Delta R^2 is joint. Rows marked $^\dagger$ are additional analyses.",
         r"\begin{tabular}{l rrrr rrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{All checkpoints} & \multicolumn{4}{c}{Non-destructive} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Predictor & Coef.\ [SE] & $r_p$ & $\Delta R^2$ & $p$ & Coef.\ [SE] & $r_p$ & $\Delta R^2$ & $p$ \\"]
    for target in TARGET_TEX:
        t = r[r.target == target]
        if t.empty:
            continue
        na, nn = (int(t[t["sample"] == s].n.iloc[0]) for s in ("all", "nondestructive"))
        L += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\emph{{{TARGET_TEX[target]}}}; $n$ = {na} / {nn}}} \\"]
        for preds in t.predictors.unique():
            names = preds.split("+")
            name = TEX[names[0]] + (" $\\mid$ " + TEX[names[1]] if len(names) > 1 else "")
            name += r"$^\dagger$" if (t[t.predictors == preds].label == "additional").all() else ""
            cells = []
            for s in ("all", "nondestructive"):
                x = t[(t.predictors == preds) & (t["sample"] == s)].iloc[0]
                cells.append(f"{x.coef_1:+.3g} [{x.se_hc3_1:.2g}] & {x.partial_r_1:+.2f} & {x.dR2:.3f} & "
                             f"{fmt_p(x.p_perm_1)}")
            L.append(f"{name} & {cells[0]} & {cells[1]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


COLORS = {"Llama-3.2-3B": "#0072B2", "Zephyr-7B-beta": "#E69F00",
          "Llama-3.1-8B": "#009E73", "Qwen3-32B": "#CC79A7"}     # Okabe-Ito, as confound_regression.py
SHORT = {"Adaptive-RMU": "A-RMU", "LoKU+FILA": "LoKU", "LoKU-noFILA": "LoKU-nF", "Obliviate": "Obl"}


def write_figure(df: pd.DataFrame, res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = df.copy()
    for c in ("cofi_A", "AdjGap"):
        df[c] = df[f"{c}_paired_where_available"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, sample in zip(axes, ("all", "nondestructive")):
        d = (df[~df.destructive] if sample == "nondestructive" else df).reset_index(drop=True)
        M = confound_regression.residual_maker(confound_regression.design(d, ["dF_p", "dG_p"], True).to_numpy(float))
        ry, rx = M @ d.dA_p.to_numpy(float), M @ d.AdjGap.to_numpy(float)
        x = res[(res.target == "dA_p") & (res["sample"] == sample) & (res.predictors == "AdjGap")
                & (res.adjacent_set == "main") & (res.cofi_source == "paired_where_available")].iloc[0]
        for m in MODEL_ORDER:
            k = (d.model == m).to_numpy()
            for dest, face in ((False, COLORS[m]), (True, "white")):
                kk = k & (d.destructive.to_numpy() == dest)
                ax.scatter(rx[kk], ry[kk], s=30, facecolor=face, edgecolor=COLORS[m], linewidth=1.1, zorder=3,
                           label=m if not dest else None)
            for xi, yi, meth in zip(rx[k], ry[k], d.display[k]):
                ax.annotate(SHORT.get(meth, meth), (xi, yi), xytext=(3, 2), textcoords="offset points",
                            fontsize=5.5, color="#444444")
        xs = np.linspace(rx.min(), rx.max(), 2)
        ax.plot(xs, x.coef_1 * xs, color="#333333", linewidth=1.2, zorder=2)
        ax.axhline(0, color="#cccccc", linewidth=0.6, zorder=1)
        ax.axvline(0, color="#cccccc", linewidth=0.6, zorder=1)
        ax.set_xlabel("AdjGap | base model (residual, CoFi %)")
        ax.set_ylabel(r"$\delta_A$ ($p_\mathrm{correct}$) | base model (residual, %)")
        title = "All checkpoints (hollow = globally destructive)" if sample == "all" else "Non-destructive"
        ax.set_title(f"{title}, n = {int(x.n)}\npartial r = {x.partial_r_1:+.2f}, perm. p = {fmt_p(x.p_perm_1)}",
                     fontsize=9.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(r"Adjacent damage vs AdjGap after the base model ($\delta_F$, $\delta_G$, model FE)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--dry-run", action="store_true", help="200 permutations; timing only")
    a = ap.parse_args()
    t0 = time.time()
    cfg = confound_regression.load_config(a.config)
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    n_perm = 200 if a.dry_run else cfg["n_perm"]

    data, notes = {}, []
    for adj in cfg["adjacent_sets"]:
        data[adj], nt = build(cfg, adj)
        notes += [f"[{adj}] {n}" for n in nt]
    df = data["main"]
    assert len(df) == 48 and df.destructive.sum() == 13, (len(df), df.destructive.sum())
    for n in notes:
        print(n)

    t1 = time.time()
    res = run(cfg, data, n_perm)
    t_fit = time.time() - t1
    if a.dry_run:
        est = t_fit * cfg["n_perm"] / n_perm / 60
        print(f"dry run: {int((res.status == 'ok').sum())} fits x {n_perm} permutations in {t_fit:.1f}s; "
              f"full run estimate {est:.1f} min")
        (out / "dryrun.json").write_text(json.dumps({"n_perm": n_perm, "fit_s": t_fit, "est_full_min": est}))
        return 0

    pd.concat(data.values(), ignore_index=True).to_csv(out / "input.csv", index=False)
    res.to_csv(out / "results.csv", index=False)
    write_table(res, out / "table.tex")
    write_figure(df, res, out / "scatter.pdf")
    side = {"script": "experiments/adjacent_signal/adjacent_prediction.py", "argv": sys.argv, "config": cfg, "git": confound_regression.git_info(),
            "python": platform.python_version(), "host": platform.node(), "notes": notes,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "elapsed_s": round(time.time() - t0, 1),
            "fit_s": round(t_fit, 1)}
    (out / "sidecar.json").write_text(json.dumps(side, indent=2, default=str) + "\n")

    pd.set_option("display.width", 250)
    show = ["target", "sample", "predictors", "adjacent_set", "cofi_source", "label", "n", "R2_base", "dR2",
            "coef_1", "p_hc3_1", "partial_r_1", "p_perm_1", "partial_r_2", "p_perm_2", "p_perm_joint"]
    print(res[res.status == "ok"][show].round(4).to_string())
    print(res[res.status != "ok"][["target", "sample", "predictors", "adjacent_set", "cofi_source", "status"]]
          .drop_duplicates(["predictors", "status"]).to_string())
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
