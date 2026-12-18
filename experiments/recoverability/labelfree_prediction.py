"""Label-free prediction of knowledge recoverability (CPU only). Without a behavioural benchmark
(no F, U), which model-internal or fluency metric best tracks R, Q and L?

Data (WMDP, 44 checkpoints = 11 methods x 4 models; Q: 33, Qwen3-32B excluded):
  association.build_merged: F, U, R, P_F, P_G, Q, L, R_frac, Q_frac (F >= 0.05), active (F >= 0.05, U >= 0.80)
  table: cofi_F, cofi_A, cofi_G; P_A = mean(lppl_bioR, lppl_cyberR)
  cofi_cache (cofi_ppl_agreement.cache_row): H_F, H_A, H_G = Delta CHess on forget / adjacent (bio, cyber retain) / WikiText
Blocks (raw values): PPL {P_F, P_A, P_G}; CoFi {cofi_F, cofi_A, cofi_G}; CHess {H_F, H_A, H_G}; PPL+CoFi;
  PPL+CHess; CoFi+CHess; PPL+CoFi+CHess. Reference only: BEHAV {F, U}.
Learners (every block, model one-hot indicators as features): OLS (indicators = fixed effects); tree
  max_depth 2; forest 300 trees, min_samples_leaf 3; random_state 0; no tuning.
Evaluation:
  spearman  every predictor (+ F, U) x outcome x population (ALL; ACTIVE): Spearman and Pearson with
            within-model bootstrap CIs (association.direct: cofi_ppl_agreement.spearman_ci, B = 2,000)
  loo       leave-one-checkpoint-out, block x learner x outcome: RMSE, R^2 = 1 - PRESS / SS_total
            (ACTIVE: OLS only; models with < 2 checkpoints dropped; OLS fitted when n >= parameters + 2,
            fits with n < 3 x parameters flagged low_n)
  lomo      leave-one-model-out, tree and forest WITHOUT model indicators
  P1        rho(cofi_F, Y) - rho(P_F, Y) and rho(H_F, Y) - rho(P_F, Y), Y in {R, Q, L}: paired within-model
            bootstrap (B = 2,000, both rhos on the same resample); p = two-sided bootstrap p; Holm over the 6
  P2        forest LOO R^2(CoFi) - R^2(PPL), R^2(CHess) - R^2(PPL): paired within-model bootstrap of the LOO
            squared errors (R^2 recomputed on each resample); p = two-sided bootstrap p; Holm over the 6
  perm      P2 check: CoFi / CHess block rows shuffled within model 1,000 times, forest LOO R^2 recomputed;
            share of permutations >= observed
Secondary outcomes R_frac, Q_frac (F >= 0.05): spearman and loo only.
Sanity check first (outcome R, reference configuration: PPL = {P_F, P_G}, CoFi as above, OLS with model indicators,
tree / forest without): exit 3 if it differs from the expected values by more than 0.005.

Units (resumable, atomic claims; several jobs can share them): <out>/raw/labelfree/core.json, perm__<block>__<Y>.json
  python experiments/recoverability/labelfree_prediction.py --dry-run          # sanity + timing of one forest LOO; writes nothing
  python experiments/recoverability/labelfree_prediction.py [--budget-min 45]  # then labelfree_prediction_summary.py
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import unit_seed  # noqa: E402
from experiments.recoverability.association import OUT, TABLE, _ci, build_merged, direct, loo_errors, strat_idx  # noqa: E402
from experiments.adjacent_signal.cofi_ppl_agreement import B, _rowwise_spearman, cache_row  # noqa: E402

SEED, N_PERM_DIRECT, N_PERM_P2 = 0, 10000, 1000
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
_PPL, _COFI, _CHESS = ["P_F", "P_A", "P_G"], ["cofi_F", "cofi_A", "cofi_G"], ["H_F", "H_A", "H_G"]
BLOCKS = {"PPL": _PPL, "CoFi": _COFI, "CHess": _CHESS, "PPL+CoFi": _PPL + _COFI, "PPL+CHess": _PPL + _CHESS,
          "CoFi+CHess": _COFI + _CHESS, "PPL+CoFi+CHess": _PPL + _COFI + _CHESS, "BEHAV": ["F", "U"]}
REFERENCE = {"BEHAV"}
LEARNERS = ["ols", "tree", "forest"]
OUTCOMES = ["R", "Q", "L"]
SECONDARY = ["R_frac", "Q_frac"]
PREDICTORS = _PPL + _COFI + _CHESS + ["F", "U"]
P1 = [("cofi_F", "P_F"), ("H_F", "P_F")]
P2 = [("CoFi", "PPL"), ("CHess", "PPL")]
SANITY = {"rho": {"cofi_F": 0.51, "P_F": 0.15, "P_G": -0.07, "F": 0.50},
          "loo": {("PPL", "ols"): 0.057, ("CoFi", "ols"): 0.117, ("PPL", "tree"): 0.378, ("CoFi", "tree"): 0.245,
                  ("PPL", "forest"): 0.441, ("CoFi", "forest"): 0.249, ("PPL+CoFi", "forest"): 0.406}}
SANITY_TOL = 0.005


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build(table=TABLE, chess_row=None):
    """All variables; chess_row(model, method) -> (H_F, H_A, H_G, notes), default cofi_ppl_agreement.cache_row."""
    if chess_row is None:
        def chess_row(model, method):
            r, miss = cache_row("wmdp", model, method, False)
            return r["chess_F"], r["chess_A"], r["chess_G"], [m for m in miss if "/chess" in m]
    d, _, latent = build_merged(table, chess=lambda m, me: (np.nan, np.nan, []))
    t = pd.read_csv(table)
    t["P_A"] = (t.lppl_bioR + t.lppl_cyberR) / 2
    d = d.merge(t[["model", "method", "cofi_F", "cofi_A", "cofi_G", "P_A"]], on=["model", "method"],
                validate="one_to_one")
    notes, h = [], []
    for m, me in zip(d.model, d.method):
        a, b, c, n = chess_row(m, me)
        h.append((a, b, c))
        notes += [f"{m}/{me}: {x}" for x in n]
    d[["H_F", "H_A", "H_G"]] = np.array(h, float)
    missing = d.loc[d[_CHESS].isna().any(axis=1), ["model", "method"]].to_dict("records")
    return d, {"latent": latent, "chess_notes": notes, "chess_missing_rows": missing}


def onehot(models):
    u = sorted(set(models))
    return np.column_stack([(np.asarray(models) == m).astype(float) for m in u[1:]])


# ---------------------------------------------------------------------------
# Learners and cross-validation
# ---------------------------------------------------------------------------

def make(learner):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    return {"ols": lambda: LinearRegression(),
            "tree": lambda: DecisionTreeRegressor(max_depth=2, random_state=0),
            "forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0)}[learner]()


def cv_errors(learner, X, y, groups):
    """Out-of-group prediction errors (groups = row ids for LOO, model names for LOMO)."""
    e = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g
        e[te] = y[te] - make(learner).fit(X[~te], y[~te]).predict(X[te])
    return e


def r2(e, y):
    return float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))


def design(s, cols, learner, indicators):
    X = s[cols].to_numpy(float)
    return np.column_stack([X, onehot(s.model)]) if indicators and s.model.nunique() > 1 else X


def fit_cv(s, cols, y, learner, scheme, indicators=True):
    """LOO (scheme 'loo') or LOMO; OLS LOO through the hat matrix (identical to refitting)."""
    yv = s[y].to_numpy(float)
    X = design(s, cols, learner, indicators)
    p = X.shape[1] + 1
    out = {"n": len(s), "n_models": int(s.model.nunique()), "p": p}
    out["low_n"] = bool(len(s) < 3 * p)                 # flagged, not skipped (fitted whenever LOO is defined)
    if learner == "ols" and len(s) < p + 2:
        return {**out, "skipped": f"n = {len(s)} < {p} parameters + 2"}
    if learner == "ols" and scheme == "loo":
        e = loo_errors(np.column_stack([np.ones(len(s)), X]), yv)            # association helper
        if e is None:
            return {**out, "skipped": "a checkpoint has leverage 1"}
    else:
        e = cv_errors(learner, X, yv, np.arange(len(s)) if scheme == "loo" else s.model.to_numpy())
    return {**out, "rmse": float(np.sqrt(np.mean(e ** 2))), "r2": r2(e, yv), "errors": e.tolist()}


def sample(d, y, cols, pop="ALL"):
    s = d[["model", "method", y, *cols, "active"]].dropna(subset=[y, *cols])
    if pop == "ACTIVE":
        s = s[s.active]
        k = s.model.map(s.model.value_counts())
        s = s[k >= 2]                                   # a lone checkpoint of a model has leverage 1 under FE
    return s.reset_index(drop=True)


def frac_sample(d, y):
    return d if y in OUTCOMES else d[d.F >= 0.05]


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

def sanity(d):
    s = sample(d, "R", _PPL + _COFI + ["F"])
    got = {"rho": {x: float(stats.spearmanr(s[x], s.R)[0]) for x in SANITY["rho"]}, "loo": {}}
    f = sample(d, "R", ["P_F", "P_G"] + _COFI)
    prev ={"PPL": ["P_F", "P_G"], "CoFi": _COFI, "PPL+CoFi": ["P_F", "P_G"] + _COFI}
    for (blk, lrn) in SANITY["loo"]:
        got["loo"][f"{blk}|{lrn}"] = fit_cv(f, prev[blk], "R", lrn, "loo", indicators=(lrn == "ols"))["r2"]
    ok = all(abs(got["rho"][k] - v) <= SANITY_TOL for k, v in SANITY["rho"].items()) and \
        all(abs(got["loo"][f"{b}|{l}"] - v) <= SANITY_TOL for (b, l), v in SANITY["loo"].items())
    return {"got": got, "expected": {"rho": SANITY["rho"], "loo": {f"{b}|{l}": v for (b, l), v in SANITY["loo"].items()}},
            "tol": SANITY_TOL, "pass": bool(ok)}


def boot_p(v):
    v = v[np.isfinite(v)]
    return float(min(1.0, 2 * min(np.mean(v <= 0), np.mean(v >= 0)))) if len(v) else np.nan


def holm(ps):
    from statsmodels.stats.multitest import multipletests
    ps = np.asarray(ps, float)
    return multipletests(ps, method="holm")[1].tolist()


def core(d):
    res = {"spearman": [], "loo": [], "lomo": [], "P1": [], "P2": []}
    # 1. single-metric associations
    for pop in ["ALL", "ACTIVE"]:
        dp = d[d.active] if pop == "ACTIVE" else d
        for y in OUTCOMES + SECONDARY:
            for x in PREDICTORS:
                key = f"T6|direct|{pop}|{x}|{y}"
                r = direct(frac_sample(dp, y), x, y, key, N_PERM_DIRECT)     # association helper
                res["spearman"].append({"population": pop, "x": x, "y": y, "reference": x in ("F", "U"), **r})
    # 2-3. cross-validation
    errs = {}
    for y in OUTCOMES + SECONDARY:
        dy = frac_sample(d, y)
        for blk, cols in BLOCKS.items():
            s = sample(dy, y, cols)
            for lrn in LEARNERS:
                t0 = time.time()
                r = fit_cv(s, cols, y, lrn, "loo")
                errs[(y, blk, lrn)] = (np.array(r.pop("errors")) if "errors" in r else None, s)
                res["loo"].append({"population": "ALL", "y": y, "block": blk, "learner": lrn, "cv": "LOO",
                                   "indicators": True, **r, "seconds": time.time() - t0})
                if lrn != "ols":
                    r = fit_cv(s, cols, y, lrn, "lomo", indicators=False)
                    r.pop("errors", None)
                    res["lomo"].append({"population": "ALL", "y": y, "block": blk, "learner": lrn, "cv": "LOMO",
                                        "indicators": False, **r})
            if y in OUTCOMES:
                s = sample(d, y, cols, "ACTIVE")
                r = fit_cv(s, cols, y, "ols", "loo")
                r.pop("errors", None)
                res["loo"].append({"population": "ACTIVE", "y": y, "block": blk, "learner": "ols", "cv": "LOO",
                                   "indicators": True, **r, "models": sorted(s.model.unique())})
            print(f"  cv {y:6s} {blk:15s} done", flush=True)
    # P1
    for y in OUTCOMES:
        for a, b in P1:
            s = d[["model", a, b, y]].dropna()
            g = s.model.to_numpy()
            xa, xb, yv = s[a].to_numpy(float), s[b].to_numpy(float), s[y].to_numpy(float)
            obs = float(stats.spearmanr(xa, yv)[0] - stats.spearmanr(xb, yv)[0])
            idx = strat_idx(g, f"T6|P1|{a}|{b}|{y}")
            bt = _rowwise_spearman(xa[idx], yv[idx]) - _rowwise_spearman(xb[idx], yv[idx])
            lo, hi = _ci(bt)
            res["P1"].append({"y": y, "metric": a, "vs": b, "n": len(s), "rho_metric": float(stats.spearmanr(xa, yv)[0]),
                              "rho_vs": float(stats.spearmanr(xb, yv)[0]), "d_rho": obs, "lo": lo, "hi": hi,
                              "p_boot": boot_p(bt), "n_boot_nan": int(np.sum(~np.isfinite(bt)))})
    # P2
    for y in OUTCOMES:
        for a, b in P2:
            ea, sa = errs[(y, a, "forest")]
            eb, sb = errs[(y, b, "forest")]
            assert (sa[["model", "method"]].values == sb[["model", "method"]].values).all(), "P2 rows differ"
            yv = sa[y].to_numpy(float)
            idx = strat_idx(sa.model.to_numpy(), f"T6|P2|{a}|{b}|{y}")
            yb = yv[idx]
            sst = np.sum((yb - yb.mean(axis=1, keepdims=True)) ** 2, axis=1)
            bt = (1 - np.sum(ea[idx] ** 2, axis=1) / sst) - (1 - np.sum(eb[idx] ** 2, axis=1) / sst)
            lo, hi = _ci(bt)
            res["P2"].append({"y": y, "block": a, "vs": b, "n": len(sa), "r2_block": r2(ea, yv), "r2_vs": r2(eb, yv),
                              "d_r2": r2(ea, yv) - r2(eb, yv), "lo": lo, "hi": hi, "p_boot": boot_p(bt)})
    for k in ("P1", "P2"):
        for r, ph in zip(res[k], holm([r["p_boot"] for r in res[k]])):
            r["p_holm"] = ph
    return res


def perm_unit(d, blk, y, n_perm=N_PERM_P2):
    """Forest LOO R^2 with the block's rows shuffled within model; share >= observed."""
    from joblib import Parallel, delayed
    cols = BLOCKS[blk]
    s = sample(d, y, cols)
    yv = s[y].to_numpy(float)
    X = design(s, cols, "forest", True)
    obs = r2(cv_errors("forest", X, yv, np.arange(len(s))), yv)
    rng = np.random.default_rng(unit_seed(SEED, f"T6|perm|{blk}|{y}"))
    g = s.model.to_numpy()
    blocks = [np.flatnonzero(g == u) for u in np.unique(g)]
    perms = []
    for _ in range(n_perm):
        p = np.arange(len(s))
        for gi in blocks:
            p[gi] = gi[rng.permutation(len(gi))]
        perms.append(p)
    k = len(cols)

    def one(p):
        Xp = X.copy()
        Xp[:, :k] = X[p, :k]                      # block rows shuffled; model indicators stay
        return r2(cv_errors("forest", Xp, yv, np.arange(len(s))), yv)
    vals = Parallel(n_jobs=N_JOBS)(delayed(one)(p) for p in perms)
    vals = np.array(vals)
    return {"block": blk, "y": y, "n": len(s), "r2_obs": obs, "n_perm": n_perm,
            "share_ge": float(np.mean(vals >= obs - 1e-12)), "perm_mean": float(vals.mean()),
            "perm_q95": float(np.percentile(vals, 95))}


def claim(f):
    try:
        fd = os.open(f"{f}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.environ.get('SLURM_JOB_ID', 'local')} {time.strftime('%F %T')}\n".encode())
    os.close(fd)
    return True


def write(f, obj):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, f)
    if Path(f"{f}.claim").exists():
        os.remove(f"{f}.claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="sanity + timing of one forest LOO; writes nothing")
    ap.add_argument("--budget-min", type=float, default=0, help="start no new unit after this many minutes")
    a = ap.parse_args()
    t_start = time.time()
    d, notes = build()
    print("inputs:", json.dumps({k: v for k, v in notes.items() if k != "chess_notes"}))
    print(f"  chess notes: {len(notes['chess_notes'])}; missing chess rows: {notes['chess_missing_rows']}")
    san = sanity(d)
    print("sanity:", json.dumps(san["got"], default=float), "pass" if san["pass"] else "FAIL")
    if not san["pass"]:
        print("STOP: sanity check failed; expected " + json.dumps(san["expected"]))
        sys.exit(3)
    if a.dry_run:
        s = sample(d, "R", BLOCKS["PPL+CoFi+CHess"])
        t0 = time.time()
        fit_cv(s, BLOCKS["PPL+CoFi+CHess"], "R", "forest", "loo")
        dt = time.time() - t0
        n_loo = len(BLOCKS) * len(OUTCOMES + SECONDARY)
        print(f"one forest LOO: {dt:.1f}s; core ~{dt * n_loo * 1.2 / 60:.1f} min; permutations "
              f"{len(P2) * len(OUTCOMES)} x {N_PERM_P2} -> {dt * N_PERM_P2 * 6 / 3600:.1f} CPU-h "
              f"({dt * N_PERM_P2 * 6 / 60 / max(N_JOBS, 1):.0f} min on {N_JOBS} CPUs)")
        return
    rd = Path(a.out) / "raw" / "labelfree"
    rd.mkdir(parents=True, exist_ok=True)
    units = [("core", None, None)] + [("perm", blk, y) for blk, _ in P2 for y in OUTCOMES]
    for kind, blk, y in units:
        if a.budget_min and time.time() - t_start > 60 * a.budget_min:
            print(f"  budget of {a.budget_min} min reached")
            return
        f = rd / ("core.json" if kind == "core" else f"perm__{blk}__{y}.json")
        if f.exists() or not claim(f):
            print(f"  skip {f.name} (done or claimed)")
            continue
        t0 = time.time()
        r = core(d) if kind == "core" else perm_unit(d, blk, y)
        if kind == "core":
            r.update(sanity=san, inputs=notes, seed=SEED, B=B, n_perm_direct=N_PERM_DIRECT, n_perm_p2=N_PERM_P2,
                     data=d[["model", "method", "F", "U", "active", *OUTCOMES, *SECONDARY, *PREDICTORS]]
                     .astype(object).where(d[["model", "method", "F", "U", "active", *OUTCOMES, *SECONDARY,
                                               *PREDICTORS]].notna(), None).to_dict("records"))
        r["seconds"] = time.time() - t0
        write(f, r)
        print(f"  [{time.strftime('%H:%M:%S')}] wrote {f.name} ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
