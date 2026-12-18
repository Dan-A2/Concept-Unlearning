"""Do TRIAGE class labels (from CoFi) improve prediction of knowledge recoverability (R, Q, L)
beyond behavioural measures? (CPU only) CoFi enters only through the four-class label.

Variables (WMDP, 44 checkpoints; Q: 33, Qwen3-32B has no Q):
  F, U, P_F, P_G, R, Q, L as in association.build_merged (same table, same latent_recoverability files)
  COLLAPSE = 1 if U < 0.80; BNOOP = 1 if F < 0.03; FxU = F * U
  CLASS = class_uncertainty.common.classify(cofi_F, cofi_A, cofi_G) (no-op / globally destructive / partially
          localized / adjacent-spread, rules in that order); 3 dummies P, A, G, reference = no-op
OLS with model fixed effects:
  B1 = F + U; B2 = B1 + P_F + P_G; B3 = B2 + COLLAPSE + BNOOP (primary); B4 = B3 + FxU; each vs Bk + CLASS.
Evaluation per outcome:
  - leave-one-checkpoint-out CV: RMSE, LOO R^2 = 1 - PRESS / SS_total, delta RMSE = RMSE(Bk+CLASS) - RMSE(Bk)
  - 95% CI of delta RMSE: B = 2,000 draws resampling checkpoints within model; the full LOO is rerun in each
    draw, leaving out all copies of a checkpoint together; every fold is refit by least squares (pinv)
  - B3 only: permutation p = share of 10,000 within-model shuffles of CLASS with delta RMSE <= observed
  - nested F-test of the class dummies on the full sample (df = increase in design rank)
Robustness (B3 vs B3 + CLASS): (a) classes reported in the paper; (b) paired-bootstrap labels where they exist,
rule classes elsewhere, indeterminate checkpoints dropped; (c) leave-one-model-out CV without fixed effects;
(d) R_frac = R / F on F >= 0.05 (models with < 2 such checkpoints dropped).

Sanity (outcome R, before anything else; exit 3 if it fails): LOO R^2 B1 0.837, B1+CLASS 0.892, B2 0.867,
B2+CLASS 0.864, B1+COLLAPSE 0.895; "globally destructive" = COLLAPSE on 9 of 9 checkpoints.

Output: <out>/raw/class_prediction.json (then class_prediction_summary.py).
  python experiments/recoverability/class_prediction.py --dry-run     # 50 draws / 200 permutations, timing only, writes nothing
  python experiments/recoverability/class_prediction.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import design, unit_seed  # noqa: E402
from experiments.recoverability.association import LATENT_DIR, OUT, TABLE, _ci, build_merged, strat_idx  # noqa: E402
from experiments.class_uncertainty.common import classify  # noqa: E402
from experiments.class_uncertainty.bootstrap import PAPER_CLASSES  # noqa: E402
from experiments.adjacent_signal.cofi_ppl_agreement import B  # noqa: E402

PAIRED_SUMMARY = ROOT / "Results" / "class_uncertainty" / "summary.csv"
SEED, N_PERM = 0, 10000
U_COLLAPSE, F_BNOOP, F_FRAC = 0.80, 0.03, 0.05
CLS = ["cls_P", "cls_A", "cls_G"]
_B1 = ["F", "U"]
_B2 = _B1 + ["P_F", "P_G"]
_B3 = _B2 + ["COLLAPSE", "BNOOP"]
BASELINES = {"B1": _B1, "B2": _B2, "B3": _B3, "B4": _B3 + ["FxU"]}
PRIMARY = "B3"
OUTCOMES = ["R", "Q", "L"]
SANITY = {"B1": 0.837, "B1+CLASS": 0.892, "B2": 0.867, "B2+CLASS": 0.864, "B1+COLLAPSE": 0.895}
SANITY_TOL = 0.0005
# variant -> (class column, CV scheme, fixed effects, outcomes, baselines)
VARIANTS = {
    "main": ("class_rule", "loo", True, OUTCOMES, list(BASELINES)),
    "a_paper": ("class_paper", "loo", True, OUTCOMES, [PRIMARY]),
    "b_paired": ("class_paired", "loo", True, OUTCOMES, [PRIMARY]),
    "c_lomo": ("class_rule", "lomo", False, OUTCOMES, [PRIMARY]),
    "d_Rfrac": ("class_rule", "loo", True, ["R_frac"], [PRIMARY]),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def build(table=TABLE, latent_dir=LATENT_DIR, paired_summary=PAIRED_SUMMARY):
    d, _, latent = build_merged(table, latent_dir, chess=lambda m, me: (np.nan, np.nan, []))   # CHess not used here
    t = pd.read_csv(table)[["model", "method", "cofi_F", "cofi_A", "cofi_G"]]
    d = d.merge(t, on=["model", "method"], validate="one_to_one")
    d["COLLAPSE"] = (d.U < U_COLLAPSE).astype(float)
    d["BNOOP"] = (d.F < F_BNOOP).astype(float)
    d["FxU"] = d.F * d.U
    d["class_rule"] = [classify(a, b, c) for a, b, c in zip(d.cofi_F, d.cofi_A, d.cofi_G)]
    d["class_paper"] = [PAPER_CLASSES[m]["LoKU+FILA" if me == "LoKU-noFILA" else me] for m, me in zip(d.model, d.method)]
    d["class_paired"] = d.class_rule
    paired_note = "missing"
    if Path(paired_summary).exists():
        e = pd.read_csv(paired_summary)
        e = e[e.bench == "wmdp"].set_index(["model", "method"])
        hit = [(i, k) for i, k in enumerate(zip(d.model, d.method)) if k in e.index]
        for i, k in hit:
            lab = e.loc[k, "label"]
            d.loc[i, "class_paired"] = np.nan if lab == "indeterminate" else e.loc[k, "class_modal"]
        paired_note = f"{paired_summary}: paired-bootstrap labels for {len(hit)} checkpoints " \
                  f"({sorted({k[0] for _, k in hit})}); {int(d.class_paired.isna().sum())} indeterminate dropped"
    return d, {"latent": latent, "paired": paired_note}


def class_dummies(cls):
    cls = pd.Series(cls).reset_index(drop=True)
    return pd.DataFrame({c: (cls == c[-1]).astype(float) for c in CLS})


def sample(d, y, cls_col, min_per_model=1):
    cols = sorted({c for v in BASELINES.values() for c in v})
    s = d[["model", "method", y, cls_col, *cols]].dropna().reset_index(drop=True)
    if min_per_model > 1:
        k = s.model.map(s.model.value_counts())
        s = s[k >= min_per_model].reset_index(drop=True)
    return s


def matrices(s, base_cols, cls_col, fe):
    """Design matrices (with intercept and, if fe, model dummies) for Bk and Bk + CLASS."""
    X0 = design(s, fe, base_cols).to_numpy(float)
    X1 = np.column_stack([X0, class_dummies(s[cls_col]).to_numpy()])
    return X0, X1


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def loo_hat(X, y):
    """Leave-one-out errors from the hat matrix (pinv, so rank-deficient designs are fine); None at leverage 1."""
    H = X @ np.linalg.pinv(X)
    h = np.diag(H)
    if np.any(1 - h < 1e-8):
        return None
    return (y - H @ y) / (1 - h)


def cv_errors(X, y, groups):
    """Out-of-group errors: every group left out together, OLS refit on the rest by least squares (pinv)."""
    e = np.empty(len(y))
    for g in np.unique(groups):
        te = groups == g
        e[te] = y[te] - X[te] @ (np.linalg.pinv(X[~te]) @ y[~te])
    return e


def errors(X, y, groups, scheme):
    """scheme 'loo': groups are checkpoint ids; 'lomo': groups are models."""
    if scheme == "loo" and len(np.unique(groups)) == len(groups):
        e = loo_hat(X, y)
        if e is not None:
            return e
    return cv_errors(X, y, groups)


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def f_test(X0, X1, y):
    """Nested F-test; df1 = rank(X1) - rank(X0)."""
    def sse(X):
        r = y - X @ (np.linalg.pinv(X) @ y)
        return float(r @ r)
    r0, r1 = np.linalg.matrix_rank(X0), np.linalg.matrix_rank(X1)
    df1, df2 = int(r1 - r0), int(len(y) - r1)
    s0, s1 = sse(X0), sse(X1)
    if df1 <= 0 or df2 <= 0 or s1 <= 0:
        return {"F": np.nan, "df1": df1, "df2": df2, "p_F": np.nan}
    F = ((s0 - s1) / df1) / (s1 / df2)
    return {"F": float(F), "df1": df1, "df2": df2, "p_F": float(stats.f.sf(F, df1, df2))}


def evaluate(s, y, base_cols, cls_col, scheme, fe, key, n_boot=B, n_perm=N_PERM, permute=False):
    yv = s[y].to_numpy(float)
    models = s.model.to_numpy()
    ids = np.arange(len(s))
    groups = ids if scheme == "loo" else models
    X0, X1 = matrices(s, base_cols, cls_col, fe)
    sst = float(np.sum((yv - yv.mean()) ** 2))
    e0, e1 = errors(X0, yv, groups, scheme), errors(X1, yv, groups, scheme)
    out = {"n": len(s), "n_models": int(len(np.unique(models))), "p_base": int(X0.shape[1]),
           "p_class": int(X1.shape[1]), "rmse_base": rmse(e0), "rmse_class": rmse(e1),
           "r2_base": float(1 - np.sum(e0 ** 2) / sst), "r2_class": float(1 - np.sum(e1 ** 2) / sst),
           **f_test(X0, X1, yv)}
    out["d_rmse"] = out["rmse_class"] - out["rmse_base"]
    out["errors_base"], out["errors_class"] = e0.tolist(), e1.tolist()

    idx = strat_idx(models, key + "|boot", n_boot)
    bt = np.empty(len(idx))
    for b, i in enumerate(idx):
        g = ids[i] if scheme == "loo" else models[i]                # all copies of a checkpoint leave together
        bt[b] = rmse(cv_errors(X1[i], yv[i], g)) - rmse(cv_errors(X0[i], yv[i], g))
    out["d_lo"], out["d_hi"] = _ci(bt)
    out["n_boot"] = len(idx)

    if permute:
        rng = np.random.default_rng(unit_seed(SEED, key + "|perm"))
        cls = s[cls_col].to_numpy()
        blocks = [np.flatnonzero(models == m) for m in np.unique(models)]
        Xb = X1[:, :X0.shape[1]]
        dp = np.empty(n_perm)
        for k in range(n_perm):
            c = cls.copy()
            for gi in blocks:
                c[gi] = cls[rng.permutation(gi)]
            Xp = np.column_stack([Xb, class_dummies(c).to_numpy()])
            dp[k] = rmse(errors(Xp, yv, groups, scheme)) - out["rmse_base"]
        out["p_perm"] = float(np.mean(dp <= out["d_rmse"] + 1e-12))
        out["n_perm"] = n_perm
    return out


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def class_support(s, cls_col):
    """Checkpoints behind each class dummy, and dummies identical to a behavioural flag in this sample."""
    cnt = s[cls_col].value_counts().to_dict()
    dm = class_dummies(s[cls_col])
    same = {c: [f for f in ("COLLAPSE", "BNOOP") if (dm[c].to_numpy() == s[f].to_numpy()).all()] for c in CLS}
    noop = (s[cls_col] == "N").astype(float).to_numpy()
    same["N (reference)"] = [f for f in ("COLLAPSE", "BNOOP") if (noop == s[f].to_numpy()).all()]
    return {"counts": {k: int(v) for k, v in cnt.items()}, "identical_to_flag": {k: v for k, v in same.items() if v}}


def diagnostics(d):
    ct = pd.crosstab(d.class_rule, [d.COLLAPSE.astype(int), d.BNOOP.astype(int)])
    g, c = d.class_rule == "G", d.COLLAPSE == 1
    return {
        "class_counts_per_model": {m: g_.class_rule.value_counts().to_dict() for m, g_ in d.groupby("model")},
        "rule_vs_paper": d.loc[d.class_rule != d.class_paper, ["model", "method", "class_rule", "class_paper"]]
                            .to_dict("records"),
        "crosstab": {"index": ct.index.tolist(), "columns": [f"COLLAPSE={a},BNOOP={b}" for a, b in ct.columns],
                     "values": ct.to_numpy().tolist()},
        "G_vs_COLLAPSE": {"G": int(g.sum()), "COLLAPSE": int(c.sum()), "both": int((g & c).sum()),
                          "G_only": int((g & ~c).sum()), "COLLAPSE_only": int((~g & c).sum()),
                          "agreement": float((g == c).mean())},
    }


def sanity(d):
    s = sample(d, "R", "class_rule")
    yv, groups = s.R.to_numpy(float), np.arange(len(s))
    sst = float(np.sum((yv - yv.mean()) ** 2))
    got = {}
    for name, cols, cl in [("B1", _B1, False), ("B1+CLASS", _B1, True), ("B2", _B2, False),
                           ("B2+CLASS", _B2, True), ("B1+COLLAPSE", _B1 + ["COLLAPSE"], False)]:
        X0, X1 = matrices(s, cols, "class_rule", True)
        e = errors(X1 if cl else X0, yv, groups, "loo")
        got[name] = float(1 - np.sum(e ** 2) / sst)
    gc = diagnostics(d)["G_vs_COLLAPSE"]
    ok = all(abs(got[k] - v) <= SANITY_TOL for k, v in SANITY.items()) and gc["both"] == gc["G"] == gc["COLLAPSE"] == 9
    return {"loo_r2_R": got, "expected": SANITY, "G_vs_COLLAPSE": gc, "pass": bool(ok)}


def units():
    for v, (cls_col, scheme, fe, outs, bases) in VARIANTS.items():
        for y in outs:
            for bk in bases:
                yield v, y, bk


def run_unit(d, v, y, bk, n_boot=B, n_perm=N_PERM):
    cls_col, scheme, fe, _, _ = VARIANTS[v]
    s = sample(d, y, cls_col, min_per_model=2 if v == "d_Rfrac" else 1)
    if len(s) == 0:
        return {"variant": v, "y": y, "baseline": bk, "n": 0, "note": "no data"}
    key = f"T5|{v}|{y}|{bk}"
    r = evaluate(s, y, BASELINES[bk], cls_col, scheme, fe, key, n_boot, n_perm, permute=bk == PRIMARY)
    return {"variant": v, "y": y, "baseline": bk, "class_col": cls_col, "cv": scheme, "fe": fe, "key": key,
            "models": sorted(s.model.unique()), "support": class_support(s, cls_col), **r}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="50 bootstrap draws, 200 permutations; writes nothing")
    a = ap.parse_args()
    d, notes = build()
    d["R_frac"] = np.where(d.F >= F_FRAC, d.R / d.F, np.nan)
    diag = diagnostics(d)
    print("class counts per model (rule):")
    print(pd.crosstab(d.model, d.class_rule).to_string())
    print("rule vs the paper's classes:", diag["rule_vs_paper"])
    print("crosstab CLASS x (COLLAPSE, BNOOP):")
    print(pd.crosstab(d.class_rule, [d.COLLAPSE.astype(int), d.BNOOP.astype(int)]).to_string())
    print("G vs COLLAPSE:", diag["G_vs_COLLAPSE"])
    san = sanity(d)
    print("sanity:", json.dumps(san["loo_r2_R"]), "pass" if san["pass"] else "FAIL")
    if not san["pass"]:
        print("STOP: sanity check failed (expected " + json.dumps(SANITY) + ")")
        sys.exit(3)
    print("inputs:", json.dumps(notes))

    nb, npm = (50, 200) if a.dry_run else (B, N_PERM)
    recs, t0 = [], time.time()
    for v, y, bk in units():
        t1 = time.time()
        r = run_unit(d, v, y, bk, nb, npm)
        r["seconds"] = time.time() - t1
        recs.append(r)
        if r["n"]:
            print(f"  {v:10s} {y:6s} {bk}: n {r['n']:2d}  R2 {r['r2_base']:.3f} -> {r['r2_class']:.3f}  "
                  f"dRMSE {r['d_rmse']:+.4f} [{r['d_lo']:+.4f}, {r['d_hi']:+.4f}]  "
                  f"p_perm {r.get('p_perm', float('nan')):.4f}  F-test p {r['p_F']:.3f} (df {r['df1']})  "
                  f"({r['seconds']:.1f}s)", flush=True)
        else:
            print(f"  {v} {y} {bk}: {r['note']}")
    dt = time.time() - t0
    if a.dry_run:
        est = sum(r["seconds"] * (B / nb if r["baseline"] != PRIMARY else max(B / nb, N_PERM / npm))
                  for r in recs)
        print(f"dry run: {dt:.1f}s; full run est. {est / 60:.1f} min (upper bound)")
        return
    out = Path(a.out) / "raw"
    out.mkdir(parents=True, exist_ok=True)
    res = {"inputs": notes, "seed": SEED, "B": B, "n_perm": N_PERM, "sanity": san, "diagnostics": diag,
           "classes": d[["model", "method", "F", "U", "COLLAPSE", "BNOOP", "class_rule", "class_paper", "class_paired"]]
           .astype(object).where(d[["model", "method", "F", "U", "COLLAPSE", "BNOOP", "class_rule", "class_paper",
                                     "class_paired"]].notna(), None).to_dict("records"),
           "units": recs, "seconds": dt}
    tmp = out / "class_prediction.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=float))
    tmp.replace(out / "class_prediction.json")
    print(f"wrote {out / 'class_prediction.json'} ({dt:.0f}s)")


if __name__ == "__main__":
    main()
