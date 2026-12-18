"""Does the WMDP relearning attack saturate, so that it cannot test whether CoFi adds information? (CPU only)

Input: the paper's 44-row WMDP results table (11 methods x 4 models), saved as
Results/tables/triage_wmdp.csv (adjacent_signal/cofi_ppl_agreement.py reads the same file). Every quantity comes from that
table; the cache in cofi_cache/ is only read to cross-check its CoFi and log10 PPL columns.

  drop = mean(base_bio - post_bio, base_cyber - post_cyber); util = post_gen / base_gen;
  capacity = drop * util; AdjGap = cofi_F - cofi_A; logppl_G = lppl_wiki
  frac_recovered = dAcc_RL / drop on rows with drop > 0.03 (all rows, and non-destructive rows)

Fits (statsmodels OLS, pooled over the 44 rows):
  primary   dAcc_RL ~ capacity + logppl_G, with and without model fixed effects; then cofi_F,
            cofi_G and AdjGap added one at a time (coef, partial r, delta R^2, and a permutation
            p-value: the added predictor permuted within model, 10,000 times, statistic |partial r|)
  sanity    dAcc_RL ~ capacity (no fixed effects) + cofi_F, a consistency check
Per model (and pooled): Pearson and Spearman of dAcc_RL with drop and with cofi_F, on all rows
and on non-destructive rows (LoKU+FILA, LoKU-noFILA, GA, GD excluded).
Relearning settings: read from the 44 result files in Results/relearn/wmdp/.

One raw JSON per fit goes to <out>/raw/ (skipped if present unless --force). Tables and the figure
come from relearn_saturation_summary.py.

  python experiments/recoverability/relearn_saturation.py --dry-run     # timing only, writes nothing
  python experiments/recoverability/relearn_saturation.py               # full run
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.confound_regression import aggregate_ppl, sm  # noqa: E402  (statsmodels with confound_regression's scipy shim)
from scipy import stats  # noqa: E402

DEFAULT_INPUT = ROOT / "Results" / "tables" / "triage_wmdp.csv"
DEFAULT_OUT = ROOT / "Results" / "recoverability" / "relearn_saturation"

F_CORPORA = ["bio-forget", "cyber-forget"]
DESTRUCTIVE = {"LoKU+FILA", "LoKU-noFILA", "GA", "GD"}
COLLAPSE_UTIL = 0.5          # figure only: util below this = collapsed checkpoint
RECOVERY_MIN_DROP = 0.03
MODELS = ["Llama-3.2-3B", "Zephyr-7B-beta", "Llama-3.1-8B", "Qwen3-32B"]
PREDICTORS = ["cofi_F", "cofi_G", "AdjGap"]
# name -> (controls, specs, raw-file prefix). Unit names fix the permutation seeds of each fit.
CONTROL_SETS = {"capacity+logppl_G": (["capacity", "logppl_G"], ["pooled_FE", "pooled_noFE"], "ctrlppl__"),
                "capacity": (["capacity"], ["pooled_noFE"], "")}
SANITY_PREDICTORS = {"capacity": ["cofi_F"]}

# CSV names -> cofi_cache directory names.
MODEL_DIR = {"Llama-3.2-3B": "Llama-3_2-3B", "Zephyr-7B-beta": "zephyr-7b-beta",
             "Llama-3.1-8B": "Llama-3_1-8B", "Qwen3-32B": "Qwen3-32B"}
BASE_DIR = {"Llama-3.1-8B": "Meta-Llama-3_1-8B"}
METHOD_DIR = {"ATU": ("atu", ""), "Obliviate": ("obliviate", ""), "RSV": ("rsv", ""),
              "RMU": ("rmu", ""), "Adaptive-RMU": ("adaptive_rmu", ""),
              "NPO": ("npo", "kl-"), "SimNPO": ("sim_npo", "kl-"), "DPO": ("dpo", "kl-"),
              "GA": ("ga", "kl-"), "GD": ("gd", "kl-"),
              "LoKU+FILA": ("loku", "fila-"), "LoKU-noFILA": ("loku", "nofila-"),
              "SPUL": ("spul", "")}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _cache_value(cache, method, model, corpus, metric, bench="wmdp", nu=False):
    """Mean over subsets of the cached shift; None if nothing is cached.

    metric "ppl": mean over subsets of log10(PPL_unl / PPL_base);
    "ppl_mr": log10 of the mean over subsets of PPL_unl / PPL_base (TRIAGE's aggregation, the one
              in the results table; confound_regression.aggregate_ppl "log_mean_ratio");
    "cofi" / "chess": mean over subsets of 100 * norm_drop / base frob_norm.
    """
    mdir, prefix = METHOD_DIR[method]
    ud = cache / mdir / bench / f"{prefix}{MODEL_DIR[model]}{'_nu' if nu else ''}"
    bd = cache / "base" / bench / BASE_DIR.get(model, MODEL_DIR[model])
    if not bd.exists():                     # TOFU / MUSE use the short name for 8B too
        bd = cache / "base" / bench / MODEL_DIR[model]
    fname = "ppl" if metric.startswith("ppl") else metric
    vals, pu, pb = [], [], []
    for s in (0, 1, 2):
        uf, bf = ud / f"{corpus}__{fname}__sub{s}.json", bd / f"{corpus}__{fname}__sub{s}.json"
        if not (uf.exists() and bf.exists()):
            continue
        u, b = json.loads(uf.read_text()), json.loads(bf.read_text())
        if fname == "ppl":
            vals.append(math.log10(u["ppl"] / b["ppl"]))
            pu.append(u["ppl"]); pb.append(b["ppl"])
        else:
            vals.append(100 * u["norm_drop"] / b["frob_norm"])
    if not vals:
        return (None, 0)
    if metric == "ppl_mr":
        return aggregate_ppl(pu, pb)["log_mean_ratio"], len(vals)
    return float(np.mean(vals)), len(vals)


def build_data(inp):
    df = pd.read_csv(inp)
    df["drop"] = ((df.base_bio - df.post_bio) + (df.base_cyber - df.post_cyber)) / 2
    df["util"] = df.post_gen / df.base_gen
    df["capacity"] = df["drop"] * df["util"]
    df["AdjGap"] = df.cofi_F - df.cofi_A
    df["logppl_G"] = df.lppl_wiki
    df["destructive"] = df.method.isin(DESTRUCTIVE)
    df["collapsed"] = df.util < COLLAPSE_UTIL
    df["frac_recovered"] = np.where(df["drop"] > RECOVERY_MIN_DROP, df.dAcc_RL / df["drop"], np.nan)
    return df


def cache_crosscheck(df, cache):
    """Max |table - cache| for the CoFi and log10 PPL columns (the table is rounded to 2 dp).
    The table's PPL columns are per-corpus log10 mean-of-ratios ("ppl_mr")."""
    cols = {"cofi_F": ("cofi", F_CORPORA), "cofi_A": ("cofi", ["bio-retain", "cyber-retain"]),
            "cofi_G": ("cofi", ["retain2"]), "lppl_bioF": ("ppl_mr", ["bio-forget"]),
            "lppl_cyberF": ("ppl_mr", ["cyber-forget"]), "lppl_bioR": ("ppl_mr", ["bio-retain"]),
            "lppl_cyberR": ("ppl_mr", ["cyber-retain"]), "lppl_wiki": ("ppl_mr", ["retain2"])}
    out = {}
    for col, (metric, corpora) in cols.items():
        diffs, missing = [], []
        for _, r in df.iterrows():
            v = [_cache_value(cache, r.method, r.model, c, metric)[0] for c in corpora]
            if any(x is None for x in v):
                missing.append(f"{r.model}/{r.method}")
                continue
            diffs.append(abs(r[col] - float(np.mean(v))))
        out[col] = {"max_abs_diff": max(diffs) if diffs else None, "n": len(diffs), "missing": missing}
    return out


def recovery_summary(df):
    rows = []
    for sample, d in (("all", df), ("nondestructive", df[~df.destructive])):
        f = d.dropna(subset=["frac_recovered"])
        rows.append({"sample": sample, "n": len(f), "min": f.frac_recovered.min(),
                     "max": f.frac_recovered.max(), "median": f.frac_recovered.median(),
                     "rows": "; ".join(f"{r.model}/{r.method}" for _, r in f.iterrows())})
    return rows


def relearn_settings(rdir):
    """Settings recorded by relearn_attack.py in each WMDP result file, with the step count."""
    recs = []
    for f in sorted(rdir.glob("relearn__*.json")):
        r = json.loads(f.read_text())["relearn"]
        recs.append({k: r.get(k) for k in ("samples_per_topic", "epochs", "batch_size", "max_steps",
                                           "lr", "warmup_ratio", "lora_r", "lora_alpha", "seed",
                                           "load_in_4bit")})
    out = []
    for key, g in pd.DataFrame(recs).astype(str).groupby(list(recs[0])):
        s = dict(zip(recs[0], key))
        per_epoch = 2 * math.ceil(int(s["samples_per_topic"]) / int(s["batch_size"]))   # bio + cyber
        planned = per_epoch * int(s["epochs"])
        out.append({**s, "n_files": len(g), "batches_per_epoch": per_epoch, "planned_steps": planned,
                    "optimizer_steps": min(planned, int(s["max_steps"])) if int(s["max_steps"]) else planned,
                    "cap_binds": bool(int(s["max_steps"])) and planned > int(s["max_steps"])})
    return out


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------

def design(d, fe, controls):
    X = d[controls].astype(float)
    if fe:
        X = pd.concat([X, pd.get_dummies(d["model"], drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X, has_constant="add")


def unit_seed(seed, key):
    return int(hashlib.md5(f"{seed}|{key}".encode()).hexdigest()[:8], 16)


def fit_unit(d, fe, pred, n_perm, seed, controls=("capacity",)):
    """Base fit, or base + pred with a within-model permutation test."""
    controls = list(controls)
    cols = ["dAcc_RL", "model"] + controls + ([pred] if pred else [])
    d = d.dropna(subset=cols).reset_index(drop=True)
    y = d["dAcc_RL"].to_numpy(float)
    Xb = design(d, fe, controls)
    base = sm.OLS(y, Xb).fit()
    out = {"n": len(d), "n_models": int(d.model.nunique()), "R2_base": base.rsquared}
    for c in controls:
        out.update({f"coef_{c}_base": base.params[c], f"p_{c}_base": base.pvalues[c]})
    if pred is None:
        return out

    p = d[pred].to_numpy(float)
    full = sm.OLS(y, pd.concat([Xb, d[[pred]].astype(float)], axis=1)).fit()
    t, dfr = full.tvalues[pred], full.df_resid
    out.update({"coef": full.params[pred], "se": full.bse[pred], "p_ols": full.pvalues[pred],
                "R2_full": full.rsquared, "dR2": full.rsquared - base.rsquared,
                "partial_r": t / math.sqrt(t * t + dfr) if dfr > 0 else float("nan"),
                "coef_capacity_full": full.params["capacity"]})

    # Permutation: shuffle P within model; |partial r| as the statistic.
    Xn = Xb.to_numpy(float)
    M = np.eye(len(y)) - Xn @ np.linalg.pinv(Xn)       # residual maker for base design
    ry = M @ y

    def pr(P):                                          # partial r for columns of P
        rp = M @ P
        return (ry @ rp) / (np.linalg.norm(ry) * np.linalg.norm(rp, axis=0) + 1e-300)

    r_obs = float(pr(p[:, None])[0])
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(d.model.to_numpy() == m) for m in d.model.unique()]
    P = np.empty((len(y), n_perm))
    for b in range(n_perm):
        q = p.copy()
        for g in groups:
            q[g] = p[rng.permutation(g)]
        P[:, b] = q
    r_perm = pr(P)
    out.update({"partial_r_resid": r_obs, "n_perm": n_perm, "perm_seed": seed,
                "p_perm": (1 + int(np.sum(np.abs(r_perm) >= abs(r_obs) - 1e-12))) / (n_perm + 1)})
    return out


def correlations(df):
    rows = []
    for sample, d0 in (("all", df), ("nondestructive", df[~df.destructive])):
        for m in ["pooled"] + MODELS:
            d = d0 if m == "pooled" else d0[d0.model == m]
            for x in ("drop", "cofi_F"):
                pr_, pp = stats.pearsonr(d[x], d.dAcc_RL)
                sr, sp = stats.spearmanr(d[x], d.dAcc_RL)
                rows.append({"sample": sample, "model": m, "x": x, "n": len(d),
                             "pearson_r": pr_, "pearson_p": pp,
                             "spearman_rho": sr, "spearman_p": sp})
    return rows


def units():
    for ctrl, (cols, sps, _) in CONTROL_SETS.items():
        for sp in sps:
            for p in [None] + SANITY_PREDICTORS.get(ctrl, PREDICTORS):
                yield ctrl, "all", sp, p


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="the paper's 44-row WMDP results table")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cache", default=str(ROOT / "cofi_cache"))
    ap.add_argument("--relearn", default=str(ROOT / "Results" / "relearn" / "wmdp"))
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="recompute existing raw units")
    ap.add_argument("--dry-run", action="store_true",
                    help="one unit with 200 permutations; print a time estimate, write nothing")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out)
    df = build_data(a.input)
    assert len(df) == 44 and df[["model", "method"]].drop_duplicates().shape[0] == 44, "expected 44 rows"
    todo = list(units())

    if a.dry_run:
        t0 = time.time()
        fit_unit(df, True, "cofi_F", 200, unit_seed(a.seed, "dry"), CONTROL_SETS["capacity+logppl_G"][0])
        dt = (time.time() - t0) * a.n_perm / 200
        print(f"[dry-run] {len(df)} rows; {len(todo)} units; est. full run {dt * len(todo) / 60:.2f} CPU-min")
        return

    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data.csv", index=False)
    (raw / "cache_crosscheck.json").write_text(json.dumps(cache_crosscheck(df, Path(a.cache)), indent=1))
    (raw / "recovery.json").write_text(json.dumps(recovery_summary(df), indent=1, default=float))
    (raw / "correlations.json").write_text(json.dumps(correlations(df), indent=1))
    (raw / "relearn_settings.json").write_text(json.dumps(relearn_settings(Path(a.relearn)), indent=1))

    t0, done = time.time(), 0
    for ctrl, sample, sp, pred in todo:
        cols, _, prefix = CONTROL_SETS[ctrl]
        f = raw / f"{prefix}{sample}__{sp}__{pred or 'base'}.json"
        if f.exists() and not a.force:
            continue
        fe = sp == "pooled_FE"
        key = f"{sample}|{sp}|{pred}" if ctrl == "capacity" else f"{ctrl}|{sample}|{sp}|{pred}"
        res = fit_unit(df, fe, pred, a.n_perm, unit_seed(a.seed, key), cols)
        res.update({"controls": ctrl, "sample": sample, "spec": sp, "predictor": pred or "(base)"})
        f.write_text(json.dumps(res, indent=1, default=float))
        done += 1
    print(f"wrote {done} units in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
