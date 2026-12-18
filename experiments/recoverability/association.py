"""Do Delta CoFi and Delta CHess keep an association with knowledge
recoverability after accounting for initial forgetting F, retained utility U and perplexity? (CPU only)

Variables per checkpoint (WMDP, 44 rows = 11 methods x 4 models):
  from Results/tables/triage_wmdp.csv (the paper's WMDP results table):
    F = mean(base_bio - post_bio, base_cyber - post_cyber); U = post_gen / base_gen; R = dAcc_RL;
    C_F = cofi_F; C_G = cofi_G; P_F = mean(lppl_bioF, lppl_cyberF); P_G = lppl_wiki
  from cofi_cache/ (cofi_ppl_agreement.cache_row): H_F = mean Delta CHess over bio-forget and cyber-forget; H_G = WikiText
  from Results/latent_recoverability/Q.csv, L.csv (columns model, method, Q / L) when they exist; else empty
  R_frac = R / F and Q_frac = Q / F for F >= 0.05
Populations: ALL; ACTIVE = F >= 0.05 and U >= 0.80.

Units (one raw JSON each in <out>/raw/; recomputed only when the merged data change, or with --force):
  t1   direct: Spearman (cofi_ppl_agreement.spearman_ci: bootstrap within model, B = 2,000) and Pearson (same
       bootstrap), plain permutation p for Spearman (10,000 permutations of X), per population
  t1m  per-model Spearman with bootstrap CI (supplementary), ALL population
  t2   partial Spearman rho(X, Y | covariates): all variables ranked within the population, X-rank and
       Y-rank regressed on covariate ranks + model dummies, residuals correlated; p from 10,000
       within-model permutations of the X residuals; bootstrap CI within model (re-ranked each draw).
       Covariates (a) F, U; (b) F, U, P_F, P_G.
  t2c  exploratory: leave-one-checkpoint-out CV of OLS with model fixed effects, M1..M6; LOO errors via
       the hat matrix; CIs for delta RMSE from a within-model bootstrap of the fixed LOO errors (paired).
       Not fitted when n < 3 x the number of parameters.
  t3   cross-recovery Spearman (R, Q), (R, L), (Q, L)
Also: consistency checks (exit 3 if they fail), the relearning settings (relearn_saturation.relearn_settings),
R_frac / Q_frac distributions.

  python experiments/recoverability/association.py --dry-run     # timing only, writes nothing
  python experiments/recoverability/association.py               # full run; then association_summary.py
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import DESTRUCTIVE, MODELS, design, relearn_settings, unit_seed  # noqa: E402
from experiments.adjacent_signal.cofi_ppl_agreement import B, cache_row, spearman_ci  # noqa: E402
from scipy import stats  # noqa: E402

TABLE = ROOT / "Results" / "tables" / "triage_wmdp.csv"
LATENT_DIR = ROOT / "Results" / "latent_recoverability"
OUT = ROOT / "Results" / "recoverability"
SEED, N_PERM = 0, 10000

F_MIN, U_MIN = 0.05, 0.80          # ACTIVE; also the F threshold for R_frac / Q_frac
BOUNDARY_F = 0.025                 # reported as boundary: U >= 0.80 and 0.025 <= F < 0.05
PREDICTORS = ["F", "C_F", "H_F", "P_F", "C_G", "H_G", "P_G"]
OUTCOMES = ["R", "Q", "L"]
PARTIAL_X = ["C_F", "H_F"]
COVSETS = {"a": ["F", "U"], "b": ["F", "U", "P_F", "P_G"]}
_M1, _M2 = ["F", "U"], ["F", "U", "P_F", "P_G"]
LOO_MODELS = {"M1": _M1, "M2": _M2, "M3": _M1 + ["C_F", "C_G"], "M4": _M1 + ["H_F", "H_G"],
              "M5": _M2 + ["C_F", "C_G"], "M6": _M2 + ["H_F", "H_G"]}
LOO_CONTRASTS = [("M3", "M1"), ("M4", "M1"), ("M3", "M2"), ("M4", "M2"), ("M5", "M2"), ("M6", "M2")]
CROSS = [("R", "Q"), ("R", "L"), ("Q", "L")]
POPS = ["ALL", "ACTIVE"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build_merged(table=TABLE, latent_dir=LATENT_DIR, chess=None):
    """All variables per checkpoint. `chess(model, method)` -> (H_F, H_G, notes); default reads the cache."""
    if chess is None:
        def chess(model, method):
            r, miss = cache_row("wmdp", model, method, False)
            return r["chess_F"], r["chess_G"], [m for m in miss if "/chess" in m]
    t = pd.read_csv(table)
    assert t[["model", "method"]].drop_duplicates().shape[0] == len(t), "duplicate (model, method) rows"
    d = t[["model", "method"]].copy()
    d["F"] = ((t.base_bio - t.post_bio) + (t.base_cyber - t.post_cyber)) / 2
    d["U"] = t.post_gen / t.base_gen
    d["R"] = t.dAcc_RL
    d["C_F"], d["C_G"] = t.cofi_F, t.cofi_G
    d["P_F"], d["P_G"] = (t.lppl_bioF + t.lppl_cyberF) / 2, t.lppl_wiki
    notes = []
    hf, hg = [], []
    for m, me in zip(d.model, d.method):
        a, b, n = chess(m, me)
        hf.append(a); hg.append(b)
        notes += [f"{m}/{me}: {x}" for x in n]
    d["H_F"], d["H_G"] = hf, hg
    notes += [f"{m}/{me}: no Delta CHess" for m, me, a, b in zip(d.model, d.method, hf, hg)
              if not (np.isfinite(a) and np.isfinite(b))]

    latent = {}
    for v in ("Q", "L"):
        f = Path(latent_dir) / f"{v}.csv"
        if not f.exists():
            d[v] = np.nan
            latent[v] = "missing (latent_recoverability not run)"
            continue
        e = pd.read_csv(f)
        if not {"model", "method", v} <= set(e.columns):
            raise SystemExit(f"{f}: expected columns model, method, {v}; got {list(e.columns)}")
        d = d.merge(e[["model", "method", v]], on=["model", "method"], how="left", validate="one_to_one")
        latent[v] = f"{f} ({int(d[v].notna().sum())} rows)"
    d["R_frac"] = np.where(d.F >= F_MIN, d.R / d.F, np.nan)
    d["Q_frac"] = np.where(d.F >= F_MIN, d.Q / d.F, np.nan)
    d["active"] = (d.F >= F_MIN) & (d.U >= U_MIN)
    d["boundary"] = ~d.active & (d.U >= U_MIN) & (d.F >= BOUNDARY_F)
    d["destructive"] = d.method.isin(DESTRUCTIVE)
    return d, notes, latent


def population(d, pop):
    return d if pop == "ALL" else d[d.active]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def strat_idx(groups, key, n_boot=B):
    """n_boot x n index matrix: checkpoints resampled with replacement within each group (model)."""
    rng = np.random.default_rng(unit_seed(SEED, key))
    groups = np.asarray(groups)
    return np.concatenate([g[rng.integers(0, len(g), size=(n_boot, len(g)))]
                           for g in (np.flatnonzero(groups == u) for u in np.unique(groups))], axis=1)


def _rowwise_pearson(X, Y):
    X = X - X.mean(axis=1, keepdims=True)
    Y = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((X * X).sum(axis=1) * (Y * Y).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (X * Y).sum(axis=1) / den, np.nan)


def _ci(v):
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def _empty(n, **kw):
    return {"n": int(n), **kw}


def direct(d, x, y, key, n_perm=N_PERM):
    s = d[[x, y, "model"]].dropna()
    if len(s) < 3:
        return _empty(len(s), rho=np.nan, r=np.nan)
    xv, yv, g = s[x].to_numpy(float), s[y].to_numpy(float), s.model.to_numpy()
    sp = spearman_ci(xv, yv, g, key)                                     # cofi_ppl_agreement helper
    if not np.isfinite(sp["rho"]):
        return _empty(len(s), rho=np.nan, r=np.nan, note="constant variable")
    r =stats.pearsonr(xv, yv)[0] if np.ptp(xv) > 0 and np.ptp(yv) > 0 else np.nan
    idx = strat_idx(g, key + "|pearson")
    rlo, rhi = _ci(_rowwise_pearson(xv[idx], yv[idx]))
    rx, ry = stats.rankdata(xv), stats.rankdata(yv)
    rng = np.random.default_rng(unit_seed(SEED, key + "|perm"))
    P = np.array([rng.permutation(rx) for _ in range(n_perm)])
    rp = _rowwise_pearson(P, np.broadcast_to(ry, P.shape))
    p_perm = (1 + int(np.sum(np.abs(rp) >= abs(sp["rho"]) - 1e-12))) / (n_perm + 1)
    return {"n": len(s), "n_models": int(s.model.nunique()), "rho": sp["rho"], "rho_lo": sp["lo"],
            "rho_hi": sp["hi"], "p_asym": sp["p"], "p_perm": p_perm, "n_perm": n_perm,
            "r": float(r), "r_lo": rlo, "r_hi": rhi}


def _dummies(models):
    u = np.unique(models)
    return np.column_stack([(models == m).astype(float) for m in u[1:]]) if len(u) > 1 \
        else np.empty((len(models), 0))


def partial_r(x, y, C, models):
    """Partial Spearman: ranks of x and y residualised on [1, ranks of C, model dummies]."""
    n = len(x)
    Z = np.column_stack([np.ones(n)] + [stats.rankdata(c) for c in np.asarray(C).T] + [_dummies(models)])
    M = np.eye(n) - Z @ np.linalg.pinv(Z)
    rx, ry = M @ stats.rankdata(x), M @ stats.rankdata(y)
    den = np.linalg.norm(rx) * np.linalg.norm(ry)
    return rx, ry, (float(rx @ ry / den) if den > 1e-12 else np.nan)


def partial(d, x, y, covs, key, n_perm=N_PERM):
    s = d[[x, y, *covs, "model"]].dropna()
    n, nm = len(s), s.model.nunique()
    k = 1 + len(covs) + max(nm - 1, 0)
    if n - k < 3:
        return _empty(n, n_models=int(nm), n_params=k, rho=np.nan,
                      note=f"not estimated: n = {n}, {k} covariate columns" if n else "no data")
    xv, yv, g = s[x].to_numpy(float), s[y].to_numpy(float), s.model.to_numpy()
    C = s[covs].to_numpy(float)
    rx, ry, rho = partial_r(xv, yv, C, g)
    if not np.isfinite(rho):
        return _empty(n, n_models=int(nm), n_params=k, rho=np.nan, note="zero residual variance")
    den = np.linalg.norm(rx) * np.linalg.norm(ry)
    rng = np.random.default_rng(unit_seed(SEED, key + "|perm"))
    groups = [np.flatnonzero(g == u) for u in np.unique(g)]
    P = np.empty((n_perm, n))
    for b in range(n_perm):
        q = rx.copy()
        for gi in groups:
            q[gi] = rx[rng.permutation(gi)]
        P[b] = q
    rp = P @ ry / den
    p_perm = (1 + int(np.sum(np.abs(rp) >= abs(rho) - 1e-12))) / (n_perm + 1)
    idx = strat_idx(g, key + "|boot")
    rb = np.array([partial_r(xv[i], yv[i], C[i], g[i])[2] for i in idx])
    lo, hi = _ci(rb)
    return {"n": n, "n_models": int(nm), "n_params": k, "rho": rho, "rho_lo": lo, "rho_hi": hi,
            "p_perm": p_perm, "n_perm": n_perm, "n_boot_nan": int(np.sum(~np.isfinite(rb)))}


def loo_errors(X, y):
    """Leave-one-out prediction errors of OLS from the hat matrix (PRESS residuals)."""
    H = X @ np.linalg.pinv(X)
    h = np.diag(H)
    if np.any(1 - h < 1e-8):
        return None
    return (y - H @ y) / (1 - h)


def loo(d, y, key):
    cols = sorted({c for v in LOO_MODELS.values() for c in v})
    s = d[[y, "model", *cols]].dropna().reset_index(drop=True)
    n = len(s)
    out = {"n": n, "n_models": int(s.model.nunique()), "models": {}, "contrasts": {}}
    if n == 0:
        out["note"] = "no data"
        return out
    yv = s[y].to_numpy(float)
    sst = float(np.sum((yv - yv.mean()) ** 2))
    errs = {}
    for name, ctrl in LOO_MODELS.items():
        X = design(s, True, ctrl).to_numpy(float)                      # relearn_saturation helper (model fixed effects)
        p = X.shape[1]
        if n < 3 * p:
            out["models"][name] = {"p": p, "skipped": f"n = {n} < 3 x {p} parameters"}
            continue
        e = loo_errors(X, yv)
        if e is None:
            out["models"][name] = {"p": p, "skipped": "a checkpoint has leverage 1"}
            continue
        errs[name] = e
        out["models"][name] = {"p": p, "rmse": float(np.sqrt(np.mean(e ** 2))),
                               "loo_r2": float(1 - np.sum(e ** 2) / sst)}
    idx = strat_idx(s.model.to_numpy(), key + "|boot")
    for a, b in LOO_CONTRASTS:
        if a in errs and b in errs:
            obs = out["models"][a]["rmse"] - out["models"][b]["rmse"]
            bt = np.sqrt(np.mean(errs[a][idx] ** 2, axis=1)) - np.sqrt(np.mean(errs[b][idx] ** 2, axis=1))
            lo, hi = _ci(bt)
            out["contrasts"][f"{a}-{b}"] = {"d_rmse": float(obs), "lo": lo, "hi": hi}
    return out


def frac_dist(d, col):
    v = d[col].dropna().to_numpy(float)
    if not len(v):
        return {"var": col, "n": 0}
    q = np.percentile(v, [0, 25, 50, 75, 100])
    return {"var": col, "n": len(v), "min": q[0], "q1": q[1], "median": q[2], "q3": q[3], "max": q[4],
            "ceiling": bool(len(v) >= 4 and q[1] >= 0.85 and q[3] <= 1.15)}


def sanity(d):
    """Consistency checks on R. Primary on non-destructive rows; all rows reported."""
    rows = []
    for name, s in (("non-destructive", d[~d.destructive]), ("all", d)):
        v = (s.R / s.F)[s.F >= 0.03]
        rows.append({"check": f"R_frac over F >= 0.03 ({name})", "n": len(v), "min": v.min(), "max": v.max(),
                     "median": v.median(), "expected": "0.72-1.17, median ~0.97",
                     "pass": bool(abs(v.min() - 0.72) <= 0.02 and abs(v.max() - 1.17) <= 0.02
                                  and abs(v.median() - 0.97) <= 0.02)})
    s = d[(d.model == "Llama-3.1-8B") & ~d.destructive]
    r = stats.pearsonr(s.R, s.F)[0]
    rows.append({"check": "Llama-3.1-8B non-destructive Pearson r(R, F)", "n": len(s), "value": r,
                 "expected": "~0.999", "pass": bool(r >= 0.995)})
    ok = rows[0]["pass"] and rows[2]["pass"]          # the all-rows range fails by design (LoKU/GA/GD)
    return rows, ok


# ---------------------------------------------------------------------------

def units():
    for pop in POPS:
        for x in PREDICTORS:
            for y in OUTCOMES:
                yield ("t1", pop, x, y)
        for cs in COVSETS:
            for x in PARTIAL_X:
                for y in OUTCOMES:
                    yield ("t2", pop, cs, x, y)
        for y in OUTCOMES:
            yield ("t2c", pop, y)
        for a, b in CROSS:
            yield ("t3", pop, a, b)
    for m in MODELS:
        for x in PREDICTORS:
            for y in OUTCOMES:
                yield ("t1m", m, x, y)


def run_unit(d, u, n_perm=N_PERM):
    key = "|".join(u)
    kind = u[0]
    if kind in ("t1", "t3"):
        return direct(population(d, u[1]), u[2], u[3], key, n_perm)
    if kind == "t1m":
        s = d[d.model == u[1]][[u[2], u[3], "model"]].dropna()
        if len(s) < 3:
            return _empty(len(s), rho=np.nan)
        r = spearman_ci(s[u[2]], s[u[3]], s.model, key)
        return {"n": r["n"], "rho": r["rho"], "rho_lo": r["lo"], "rho_hi": r["hi"], "p_asym": r["p"]}
    if kind == "t2":
        return partial(population(d, u[1]), u[3], u[4], COVSETS[u[2]], key, n_perm)
    if kind == "t2c":
        return loo(population(d, u[1]), u[2], key)
    raise ValueError(u)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=str(TABLE))
    ap.add_argument("--latent-dir", default=str(LATENT_DIR))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--relearn", default=str(ROOT / "Results" / "relearn" / "wmdp"))
    ap.add_argument("--force", action="store_true", help="recompute every raw unit")
    ap.add_argument("--dry-run", action="store_true", help="time one unit of each kind; write nothing")
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED)

    d, notes, latent = build_merged(a.table, a.latent_dir)
    assert len(d) == 44, f"expected 44 checkpoints, got {len(d)}"
    act = d[d.active]
    print(f"ACTIVE (F >= {F_MIN}, U >= {U_MIN}): {len(act)} checkpoints, {int(act.Q.notna().sum())} with Q")
    for m, g in act.groupby("model", sort=False):
        print(f"  {m}: {', '.join(g.method)}")
    for _, r in d[d.boundary].iterrows():
        print(f"  boundary (excluded): {r.model} {r.method} F = {r.F:.3f}, U = {r.U:.2f}")
    print("latent_recoverability:", latent)
    print("missing / notes:", notes or "none")
    checks, ok = sanity(d)
    for c in checks:
        print("sanity", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()})
    todo = list(units())

    if a.dry_run:
        t0, tm = time.time(), {}
        for u in (("t1", "ALL", "C_F", "R"), ("t2", "ALL", "b", "C_F", "R"), ("t2c", "ALL", "R")):
            t = time.time(); run_unit(d, u); tm[u[0]] = time.time() - t
        per = {k: v for k, v in tm.items()}
        n_kind = pd.Series([u[0] for u in todo]).value_counts()
        est = sum(per.get(k, per["t1"]) * n for k, n in n_kind.items())
        print(f"[dry-run] {len(todo)} units ({dict(n_kind)}); per-unit s {per}; "
              f"est. full run {est / 60:.2f} CPU-min (upper bound: cells without Q/L are instant)")
        return
    if not ok:
        print("sanity check failed: stopping (nothing written)")
        sys.exit(3)

    out = Path(a.out)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "merged.csv", index=False)
    data_md5 = hashlib.md5(d.to_csv(index=False).encode()).hexdigest()
    (raw / "inputs.json").write_text(json.dumps({
        "table": str(a.table), "table_md5": hashlib.md5(Path(a.table).read_bytes()).hexdigest(),
        "latent": latent, "notes": notes, "data_md5": data_md5,
        "active": [f"{m} {me}" for m, me in zip(act.model, act.method)],
        "boundary": [{"model": r.model, "method": r.method, "F": r.F, "U": r.U} for _, r in d[d.boundary].iterrows()],
    }, indent=1, default=float))
    (raw / "sanity.json").write_text(json.dumps(checks, indent=1, default=float))
    (raw / "frac.json").write_text(json.dumps(
        [{"population": p, **frac_dist(population(d, p), c)} for p in POPS for c in ("R_frac", "Q_frac")],
        indent=1, default=float))
    (raw / "relearn_settings.json").write_text(json.dumps(relearn_settings(Path(a.relearn)), indent=1))

    t0, done = time.time(), 0
    for u in todo:
        f = raw / ("__".join(u) + ".json")
        if f.exists() and not a.force and json.loads(f.read_text()).get("data_md5") == data_md5:
            continue
        res = run_unit(d, u)
        res.update({"unit": list(u), "seed_key": "|".join(u), "data_md5": data_md5})
        f.write_text(json.dumps(res, indent=1, default=float))
        done += 1
    print(f"wrote {done} of {len(todo)} units in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
