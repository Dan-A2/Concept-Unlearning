"""Does any CoFi quantity explain relearning recovery beyond initial forgetting, retained
utility, WikiText perplexity and per-model offsets? (CPU only)

Question: using the existing checkpoints, does CoFi carry information about recovery
after accounting for initial forgetting and retained utility (accuracy and perplexity)?

Inputs are read from this repo without modifying them: the 44-row WMDP results table, the
cached per-subset perplexity/CHess values in cofi_cache/, and the relearning result
JSONs. Outputs go only to Results/recoverability/confound_regression/. No model is run.

Primary specification (confound_regression.yaml):
    dAcc_RL ~ capacity + logppl_G + C(model) + P,   P in predictors, one at a time.
Secondary: S1 drop + util separately, S2 no model FE, S3 non-destructive rows, S4 ranks.
Per (spec, P): n, residual df, R^2 base and delta R^2, coef of P with HC3 SE and p
(t with residual df), partial r (Frisch-Waugh residual correlation) and a permutation
p-value (P permuted within model, statistic |partial r|).

The cache formulas (log10 PPL ratio per subset; 100 * norm_drop / frob_norm for CHess)
and the permutation scheme are the ones of experiments/recoverability/relearn_saturation.py (_cache_value,
fit_unit). The perplexity aggregation is that of analyze_metrics.py (see confound_regression.yaml).

    python experiments/recoverability/confound_regression.py                  # full run (from the repo root)
    python experiments/recoverability/confound_regression.py --dry-run        # 200 permutations, timing only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy._lib._util as _scipy_util
from scipy import stats

if not hasattr(_scipy_util, "_lazywhere"):
    # scipy >= 1.16 removed this private helper, which statsmodels 0.14.4 imports at load time
    # (only its discrete distributions use it, not OLS/HC3). Restore it for that combination.
    def _lazywhere(cond, arrays, f, fillvalue=np.nan, f2=None):
        cond, *arrays = np.broadcast_arrays(np.asarray(cond, bool), *map(np.asarray, arrays))
        out = np.full(cond.shape, fillvalue, dtype=np.result_type(*arrays, np.float64))
        out[cond] = f(*(a[cond] for a in arrays))
        if f2 is not None:
            out[~cond] = f2(*(a[~cond] for a in arrays))
        return out
    _scipy_util._lazywhere = _lazywhere

import statsmodels.api as sm  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("confound_regression.yaml")


def load_config(path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def git_info(repo: Path = ROOT) -> dict:
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    run = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True,  # noqa: E731
                                    env=env, check=True).stdout
    return {"commit": run("rev-parse", "HEAD").strip(),
            "status_porcelain": run("status", "--porcelain=v1").splitlines()}


def write_sidecar(path: Path, cfg: dict, args: dict, started: float, extra: dict) -> None:
    rec = {"script": "experiments/recoverability/confound_regression.py", "argv": sys.argv, "args": args, "config": cfg,
           "git": git_info(), "python": platform.python_version(), "host": platform.node(),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "elapsed_s": round(time.time() - started, 1), **extra}
    path.write_text(json.dumps(rec, indent=2, default=str) + "\n")

# CSV names -> cofi_cache / relearn naming (as in relearn_saturation.py).
MODEL_DIR = {"Llama-3.2-3B": "Llama-3_2-3B", "Zephyr-7B-beta": "zephyr-7b-beta",
             "Llama-3.1-8B": "Llama-3_1-8B", "Qwen3-32B": "Qwen3-32B"}
BASE_DIR = {"Llama-3.1-8B": "Meta-Llama-3_1-8B"}
RELEARN_MODEL = {"Llama-3.2-3B": "Llama-3.2-3B", "Zephyr-7B-beta": "zephyr-7b-beta",
                 "Llama-3.1-8B": "Llama-3.1-8B", "Qwen3-32B": "Qwen3-32B"}
METHOD_DIR = {"ATU": ("atu", ""), "Obliviate": ("obliviate", ""), "RSV": ("rsv", ""),
              "RMU": ("rmu", ""), "Adaptive-RMU": ("adaptive_rmu", ""),
              "NPO": ("npo", "kl-"), "SimNPO": ("sim_npo", "kl-"), "DPO": ("dpo", "kl-"),
              "GA": ("ga", "kl-"), "GD": ("gd", "kl-"),
              "LoKU+FILA": ("loku", "fila-"), "LoKU-noFILA": ("loku", "nofila-")}
MODELS = ["Llama-3.2-3B", "Zephyr-7B-beta", "Llama-3.1-8B", "Qwen3-32B"]
AGGS = ["mean_log", "log_mean", "log_mean_ratio"]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Perplexity / CHess from the cache
# ---------------------------------------------------------------------------

def aggregate_ppl(ppl_unl, ppl_base) -> dict:
    """Aggregations over subsets (same subsets for both models).
    mean_log: mean_s log10(u_s / b_s).  log_mean: log10(mean_s u_s / mean_s b_s).
    log_mean_ratio: log10(mean_s (u_s / b_s)), TRIAGE's analyze_metrics.py (mean of the
    per-subset ratios, log10 for display)."""
    u, b = np.asarray(ppl_unl, float), np.asarray(ppl_base, float)
    return {"mean_log": float(np.mean(np.log10(u / b))),
            "log_mean": float(math.log10(u.mean() / b.mean())),
            "log_mean_ratio": float(math.log10(np.mean(u / b)))}


def _dirs(cache: Path, method: str, model: str):
    mdir, prefix = METHOD_DIR[method]
    return (cache / mdir / "wmdp" / f"{prefix}{MODEL_DIR[model]}",
            cache / "base" / "wmdp" / BASE_DIR.get(model, MODEL_DIR[model]))


def cache_ppl(cache: Path, method: str, model: str, corpus: str) -> dict:
    ud, bd = _dirs(cache, method, model)
    u, b = [], []
    for s in (0, 1, 2):
        uf, bf = ud / f"{corpus}__ppl__sub{s}.json", bd / f"{corpus}__ppl__sub{s}.json"
        if uf.exists() and bf.exists():
            ju, jb = json.loads(uf.read_text()), json.loads(bf.read_text())
            assert ju.get("subset_id", s) == jb.get("subset_id", s) == s
            u.append(ju["ppl"]); b.append(jb["ppl"])
    if len(u) != 3:
        return {**{g: np.nan for g in AGGS}, "n_subsets": len(u)}
    return {**aggregate_ppl(u, b), "n_subsets": 3}


def cache_chess(cache: Path, method: str, model: str, corpus: str) -> tuple[float, int]:
    """Delta CHess in % = 100 * norm_drop / frob_norm(base), mean over subsets."""
    ud, bd = _dirs(cache, method, model)
    vals = []
    for s in (0, 1, 2):
        uf, bf = ud / f"{corpus}__chess__sub{s}.json", bd / f"{corpus}__chess__sub{s}.json"
        if uf.exists() and bf.exists():
            vals.append(100 * json.loads(uf.read_text())["norm_drop"]
                        / json.loads(bf.read_text())["frob_norm"])
    return (float(np.mean(vals)) if vals else np.nan), len(vals)


# ---------------------------------------------------------------------------
# Input table
# ---------------------------------------------------------------------------

def derive(df: pd.DataFrame, frac_min_drop: float, destructive) -> pd.DataFrame:
    df = df.copy()
    df["drop"] = ((df.base_bio - df.post_bio) + (df.base_cyber - df.post_cyber)) / 2
    df["util"] = df.post_gen / df.base_gen
    df["capacity"] = df["drop"] * df["util"]
    df["AdjGap"] = df.cofi_F - df.cofi_A
    df["frac_recovered"] = np.where(df["drop"] > frac_min_drop, df.dAcc_RL / df["drop"], np.nan)
    df["destructive"] = df.method.isin(destructive)
    return df


def add_cache_columns(df: pd.DataFrame, cache: Path, corpora) -> pd.DataFrame:
    df = df.copy()
    for c in corpora:
        recs = [cache_ppl(cache, r.method, r.model, c) for r in df.itertuples()]
        for agg in AGGS:
            df[f"logppl_{c}__{agg}"] = [x[agg] for x in recs]
        df[f"logppl_{c}__n_subsets"] = [x["n_subsets"] for x in recs]
    for c in ("bio-forget", "cyber-forget"):
        recs = [cache_chess(cache, r.method, r.model, c) for r in df.itertuples()]
        df[f"chess_{c}"] = [v for v, _ in recs]
        df[f"chess_{c}__n_subsets"] = [n for _, n in recs]
    df["chess_F"] = (df["chess_bio-forget"] + df["chess_cyber-forget"]) / 2
    return df


def set_ppl_columns(df: pd.DataFrame, agg: str) -> pd.DataFrame:
    df = df.copy()
    df["logppl_G"] = df[f"logppl_retain2__{agg}"]
    df["logppl_F"] = (df[f"logppl_bio-forget__{agg}"] + df[f"logppl_cyber-forget__{agg}"]) / 2
    df["logppl_A"] = (df[f"logppl_bio-retain__{agg}"] + df[f"logppl_cyber-retain__{agg}"]) / 2
    df["ppl_aggregation"] = agg
    return df


def ppl_table_check(df: pd.DataFrame, table: dict, tol: float) -> pd.DataFrame:
    rows = []
    for model, vals in table.items():
        for method, ref in vals.items():
            r = df[(df.model == model) & (df.method == method)]
            assert len(r) == 1, (model, method)
            r = r.iloc[0]
            row = {"model": model, "method": method, "paper_table": ref}
            for agg in AGGS:
                v = r[f"logppl_retain2__{agg}"]
                row[agg] = v
                row[f"{agg}_ok"] = bool(abs(v - ref) <= tol)
            rows.append(row)
    return pd.DataFrame(rows)


def relearn_check(df: pd.DataFrame, relearn_dir: Path) -> pd.DataFrame:
    """Match every input row to its relearning JSON; confirm base (non-nu) runs and values."""
    rows = []
    for r in df.itertuples():
        mdir, prefix = METHOD_DIR[r.method]
        f = relearn_dir / f"relearn__{mdir}__{prefix}{RELEARN_MODEL[r.model]}.json"
        j = json.loads(f.read_text())
        rec, cfg = j["recovery"], j["relearn"]
        d_bio, d_cyb = rec["wmdp_bio_acc"]["delta"], rec["wmdp_cyber_acc"]["delta"]
        rows.append({
            "model": r.model, "method": r.method, "file": f.name, "label": j["label"],
            "checkpoint": j["checkpoint"], "is_nu": j["checkpoint"].rstrip("/").endswith("_nu"),
            "dAcc_RL_input": r.dAcc_RL, "dAcc_RL_json": (d_bio + d_cyb) / 2,
            "post_bio_input": r.post_bio, "post_bio_json": j["before"]["wmdp_bio"]["acc"],
            "post_cyber_input": r.post_cyber, "post_cyber_json": j["before"]["wmdp_cyber"]["acc"],
            **{f"cfg_{k}": v for k, v in cfg.items()},
        })
    out = pd.DataFrame(rows)
    out["dAcc_ok"] = (out.dAcc_RL_input - out.dAcc_RL_json).abs() <= 5e-4
    # input accuracies are rounded to 3 dp; 6e-4 allows for values on the 0.0005 boundary
    out["post_ok"] = ((out.post_bio_input - out.post_bio_json).abs() <= 6e-4) & \
                     ((out.post_cyber_input - out.post_cyber_json).abs() <= 6e-4)
    out["n_relearn_files_in_dir"] = len(list(relearn_dir.glob("relearn__*.json")))
    return out


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def design(d: pd.DataFrame, controls, fe: bool) -> pd.DataFrame:
    X = d[list(controls)].astype(float)
    if fe:
        X = pd.concat([X, pd.get_dummies(d["model"], drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X, has_constant="add")


def rank_transform(d: pd.DataFrame, cols) -> pd.DataFrame:
    d = d.copy()
    for c in cols:
        d[c] = stats.rankdata(d[c].to_numpy(float))       # average ranks over the sample
    return d


def within_group_perms(p: np.ndarray, groups: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """(n, n_perm) matrix; each column permutes p within each group."""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    P = np.empty((len(p), n_perm))
    for b in range(n_perm):
        q = p.copy()
        for g in idx:
            q[g] = p[rng.permutation(g)]
        P[:, b] = q
    return P


def residual_maker(X: np.ndarray) -> np.ndarray:
    return np.eye(len(X)) - X @ np.linalg.pinv(X)


def partial_r(M: np.ndarray, y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Correlation of y and each column of P after both are residualised on the controls."""
    ry, rp = M @ y, M @ P
    return (ry @ rp) / (np.linalg.norm(ry) * np.linalg.norm(rp, axis=0) + 1e-300)


def fit(d: pd.DataFrame, controls, fe: bool, pred: str | None, n_perm: int, seed: int,
        rank: bool = False) -> dict:
    controls = list(controls)
    cols = ["dAcc_RL"] + controls + ([pred] if pred else [])
    d = d.dropna(subset=cols).reset_index(drop=True)
    if rank:
        d = rank_transform(d, cols)
    y = d["dAcc_RL"].to_numpy(float)
    Xb = design(d, controls, fe)
    base = sm.OLS(y, Xb).fit(cov_type="HC3", use_t=True)
    out = {"n": len(d), "R2_base": base.rsquared, "df_resid_base": base.df_resid}
    for c in controls:
        out.update({f"base_coef_{c}": base.params[c], f"base_se_hc3_{c}": base.bse[c],
                    f"base_p_hc3_{c}": base.pvalues[c]})
    if pred is None:
        out["df_resid"] = base.df_resid
        return out
    Xf = pd.concat([Xb, d[[pred]].astype(float)], axis=1)
    full = sm.OLS(y, Xf).fit(cov_type="HC3", use_t=True)
    p = d[pred].to_numpy(float)
    M = residual_maker(Xb.to_numpy(float))
    r_obs = float(partial_r(M, y, p[:, None])[0])
    r_perm = partial_r(M, y, within_group_perms(p, d["model"].to_numpy(), n_perm, seed))
    out.update({
        "df_resid": full.df_resid, "R2_full": full.rsquared, "dR2": full.rsquared - base.rsquared,
        "coef": full.params[pred], "se_hc3": full.bse[pred], "p_hc3": full.pvalues[pred],
        "partial_r": r_obs, "n_perm": n_perm, "perm_seed": seed,
        "p_perm": (1 + int(np.sum(np.abs(r_perm) >= abs(r_obs) - 1e-12))) / (n_perm + 1),
    })
    return out


def run_specs(df: pd.DataFrame, specs: dict, predictors, n_perm: int, seed: int) -> pd.DataFrame:
    rows = []
    for name, s in specs.items():
        d = df[~df.destructive] if s["sample"] == "nondestructive" else df
        for pred in [None] + list(predictors):
            r = fit(d, s["controls"], s["fe"], pred, n_perm, seed, s["rank"])
            rows.append({"spec": name, "label": s["label"], "controls": "+".join(s["controls"]),
                         "model_fe": s["fe"], "sample": s["sample"], "rank": s["rank"],
                         "ppl_aggregation": df["ppl_aggregation"].iloc[0],
                         "predictor": pred or "(none: base model)", **r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Descriptives, table, figure
# ---------------------------------------------------------------------------

def correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in MODELS + ["pooled"]:
        d = df if m == "pooled" else df[df.model == m]
        for x in ("drop", "capacity", "cofi_F"):
            pr, pp = stats.pearsonr(d[x], d.dAcc_RL)
            sr, sp = stats.spearmanr(d[x], d.dAcc_RL)
            rows.append({"model": m, "x": x, "n": len(d), "pearson_r": pr, "pearson_p": pp,
                         "spearman_r_s": sr, "spearman_p": sp})
    return pd.DataFrame(rows)


PRED_TEX = {"cofi_F": r"$\Delta$CoFi$(C_F)$", "cofi_A": r"$\Delta$CoFi$(C_A)$",
            "cofi_G": r"$\Delta$CoFi$(C_G)$", "AdjGap": "AdjGap",
            "chess_F": r"$\Delta$CHess$(C_F)$", "logppl_F": r"$\log_{10}$ PPL ratio $(C_F)$",
            "logppl_A": r"$\log_{10}$ PPL ratio $(C_A)$"}


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_table(res: pd.DataFrame, path: Path, n_perm: int) -> None:
    pr = res[res.spec == "primary"]
    base = pr[pr.predictor.str.startswith("(none")].iloc[0]
    lines = [
        "% Primary specification: dAcc_RL ~ capacity + log10 PPL ratio (WikiText) + model FE + P.",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Predictor $P$ & Coef.\ [HC3 SE] & Partial $r$ & $\Delta R^2$ & Perm.\ $p$ \\", r"\midrule"]
    for _, r in pr[~pr.predictor.str.startswith("(none")].iterrows():
        lines.append(f"{PRED_TEX[r.predictor]} & {r.coef:+.3g} [{r.se_hc3:.2g}] & "
                     f"{r.partial_r:+.2f} & {r.dR2:.3f} & {fmt_p(r.p_perm)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% n = {int(base.n)}, base R^2 = {base.R2_base:.3f}, residual df with P = "
              f"{int(base.df_resid) - 1}; permutation: P shuffled within model, {n_perm} draws, seed 0."]
    path.write_text("\n".join(lines) + "\n")


COLORS = {"Llama-3.2-3B": "#0072B2", "Zephyr-7B-beta": "#E69F00",
          "Llama-3.1-8B": "#009E73", "Qwen3-32B": "#CC79A7"}     # Okabe-Ito, CVD-safe
SHORT = {"Adaptive-RMU": "A-RMU", "LoKU+FILA": "LoKU", "LoKU-noFILA": "LoKU-nF",
         "Obliviate": "Obl", "SimNPO": "SimNPO"}


def write_figure(df: pd.DataFrame, res: pd.DataFrame, spec: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    preds = ["cofi_F", "AdjGap"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    M = residual_maker(design(df, spec["controls"], spec["fe"]).to_numpy(float))
    ry = M @ df.dAcc_RL.to_numpy(float)
    for ax, pred in zip(axes, preds):
        rp = M @ df[pred].to_numpy(float)
        r = res[(res.spec == "primary") & (res.predictor == pred)].iloc[0]
        for m in MODELS:
            k = (df.model == m).to_numpy()
            ax.scatter(rp[k], ry[k], s=28, color=COLORS[m], edgecolor="white", linewidth=0.8,
                       label=m, zorder=3)
            for x, yv, meth in zip(rp[k], ry[k], df.method[k]):
                ax.annotate(SHORT.get(meth, meth), (x, yv), xytext=(3, 2),
                            textcoords="offset points", fontsize=5.5, color="#444444")
        xs = np.linspace(rp.min(), rp.max(), 2)
        ax.plot(xs, r.coef * xs, color="#333333", linewidth=1.2, zorder=2)
        ax.axhline(0, color="#cccccc", linewidth=0.6, zorder=1)
        ax.axvline(0, color="#cccccc", linewidth=0.6, zorder=1)
        ax.set_xlabel(f"{pred} | controls (residual)")
        ax.set_ylabel(r"$\Delta$Acc$_{RL}$ | controls (residual)")
        ax.set_title(f"{pred}: partial r = {r.partial_r:+.2f}, perm. p = {fmt_p(r.p_perm)}",
                     fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle("Added-variable plots, primary specification "
                 "(controls: capacity, log10 WikiText PPL ratio, model FE)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--dry-run", action="store_true", help="200 permutations, no outputs except timing")
    a = ap.parse_args()
    t0 = time.time()
    cfg = load_config(a.config)
    triage = ROOT
    out = ROOT / cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    n_perm = 200 if a.dry_run else cfg["n_perm"]

    inp = triage / cfg["input_csv"]
    df = pd.read_csv(inp)
    assert len(df) == 44 and df.method.nunique() == 12, (len(df), df.method.unique())
    df = derive(df, cfg["frac_min_drop"], cfg["destructive"])
    df = add_cache_columns(df, triage / cfg["cofi_cache"], cfg["ppl_corpora"])
    missing = [c for c in df.columns if c.endswith("__n_subsets") and (df[c] != 3).any()]
    assert not missing, f"incomplete cache subsets: {missing}"

    # Check against the paper's perplexity table: choose the first aggregation that reproduces it; stop if none does.
    ppl_tab = ppl_table_check(df, cfg["ppl_table_wikitext"], cfg["ppl_table_tol"])
    ppl_tab.to_csv(out / "ppl_table_check.csv", index=False)
    chosen = next((g for g in cfg["ppl_aggregations"] if ppl_tab[f"{g}_ok"].all()), None)
    print(ppl_tab.round(3).to_string())
    if chosen is None:
        print("STOP: neither perplexity aggregation reproduces the paper's perplexity table (see ppl_table_check.csv)")
        return 3
    others = [g for g in AGGS if g != chosen]
    print(f"perplexity aggregation reproducing the paper's perplexity table: {chosen}")
    df = set_ppl_columns(df, chosen)

    rl = relearn_check(df, triage / cfg["relearn_dir"])
    rl.to_csv(out / "relearn_check.csv", index=False)
    assert not rl.is_nu.any() and rl.dAcc_ok.all() and rl.post_ok.all(), \
        rl[~(rl.dAcc_ok & rl.post_ok) | rl.is_nu]

    t1 = time.time()
    res = run_specs(df, cfg["specs"], cfg["predictors"], n_perm, cfg["seed"])
    # Additional rows: primary spec with each other perplexity aggregation for logppl_G
    # (control) and logppl_F/A (predictors).
    for g in others:
        ph = run_specs(set_ppl_columns(df, g), {f"alt_ppl_{g}": {
            **cfg["specs"]["primary"], "label": "additional"}}, cfg["predictors"], n_perm, cfg["seed"])
        res = pd.concat([res, ph], ignore_index=True)
    t_fit = time.time() - t1
    if a.dry_run:
        print(f"dry run: {len(res)} fits x {n_perm} permutations in {t_fit:.1f}s; "
              f"full run estimate {t_fit * cfg['n_perm'] / n_perm / 60:.1f} min")
        return 0

    df.to_csv(out / "input.csv", index=False)
    res.to_csv(out / "results.csv", index=False)
    correlations(df).to_csv(out / "correlations.csv", index=False)
    fr = df.frac_recovered.dropna()
    desc = {"frac_recovered_n": int(fr.size), "min": fr.min(), "max": fr.max(), "median": fr.median(),
            "expected": cfg["frac_expected"],
            "rows_with_drop_le_threshold": df[df.frac_recovered.isna()][["model", "method"]].values.tolist()}
    (out / "descriptives.json").write_text(json.dumps(desc, indent=1, default=float))
    write_table(res, out / "table.tex", n_perm)
    write_figure(df, res, cfg["specs"]["primary"], out / "partial.pdf")
    write_sidecar(out / "sidecar.json", cfg, vars(a), started=t0, extra={
        "inputs": {"input.csv": {"path": str(inp), "md5": md5(inp)}},
        "ppl_aggregation": chosen, "fit_seconds": round(t_fit, 1)})

    pd.set_option("display.width", 250)
    show = ["spec", "predictor", "n", "df_resid", "R2_base", "dR2", "coef", "se_hc3", "p_hc3",
            "partial_r", "p_perm"]
    print(res[show].round(4).to_string())
    print(json.dumps(desc, indent=1, default=float))
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
