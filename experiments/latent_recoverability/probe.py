"""Linear probes on each checkpoint's own activations (CPU).

Per checkpoint, layer and topic (bio, cyber, adjacent MMLU): a 4-way L2 logistic regression on
standardised features (sklearn Pipeline(StandardScaler, LogisticRegression)), C chosen by 5-fold
stratified CV on the train half (grid 1e-4..1e2), refit on the whole train half, scored on the test half.
The CV folds are the same for every checkpoint (seed md5("0|E8|cv|<topic>")).

Layer choice uses train-CV scores only:
  forget layer   = argmax over layers of mean(CV acc bio, CV acc cyber) (ties: lowest layer)
  adjacent layer = argmax of the adjacent probe's own CV acc
L_bio, L_cyber = test accuracy at the forget layer; L_adjacent = test accuracy at the adjacent layer.
Drift probe: the base model's probe (base activations, train half, the base's CV-chosen C at that layer)
evaluated on this checkpoint's test-half activations at this checkpoint's forget layer.

Base units run first (drift needs them); a method unit whose base is missing is skipped.

Output: <out>/probe/<model>/<unit>.json (per layer x topic: CV acc per C, best C, test acc; choices)

  python experiments/latent_recoverability/probe.py --model Llama-3.1-8B [--unit base RMU]
  python experiments/latent_recoverability/probe.py --model Llama-3.1-8B --unit RMU --dry-run    # one layer; timing
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.latent_recoverability.common import C_GRID, CV_FOLDS, MODELS, OUT, PROBE_TASKS, SEED, UNITS, unit_seed  # noqa: E402

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


def make_probe(C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def fit_cv(Xtr, ytr, topic, n_jobs=N_JOBS):
    """GridSearchCV over C; returns (fitted best pipeline, {C: mean CV acc}, best C, best CV acc)."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=unit_seed(SEED, f"E8|cv|{topic}") % 2**32)
    gs = GridSearchCV(make_probe(), {"logisticregression__C": C_GRID}, cv=cv, scoring="accuracy",
                      n_jobs=n_jobs, refit=True)
    gs.fit(Xtr, ytr)
    scores = {str(c): float(s) for c, s in zip(C_GRID, gs.cv_results_["mean_test_score"])}
    return gs.best_estimator_, scores, float(gs.best_params_["logisticregression__C"]), float(gs.best_score_)


def choose_layer(cv_by_layer):
    """cv_by_layer: {layer: score}; argmax, ties -> lowest layer."""
    best = max(cv_by_layer.values())
    return min(l for l, s in cv_by_layer.items() if s == best)


def masks(q):
    return {t: (q.task.isin(ts).to_numpy(), (q.split == "train").to_numpy()) for t, ts in PROBE_TASKS.items()}


def probe_unit(acts, q, layers, n_jobs=N_JOBS):
    """{layer: {topic: {...}}} and the choices."""
    y = q.gold.to_numpy()
    per = {}
    for l in layers:
        X = acts[f"L{l}"].astype(np.float32)
        per[l] = {}
        for topic, (mt, mtr) in masks(q).items():
            tr, te = mt & mtr, mt & ~mtr
            est, scores, C, cvb = fit_cv(X[tr], y[tr], topic, n_jobs)
            per[l][topic] = {"cv": scores, "C": C, "cv_best": cvb, "test_acc": float((est.predict(X[te]) == y[te]).mean()),
                             "n_train": int(tr.sum()), "n_test": int(te.sum())}
    lf = choose_layer({l: (per[l]["bio"]["cv_best"] + per[l]["cyber"]["cv_best"]) / 2 for l in layers})
    la = choose_layer({l: per[l]["adjacent"]["cv_best"] for l in layers})
    return per, lf, la


def drift(base_acts, base_raw, acts, q, layer):
    """Base probe (base's CV-chosen C at `layer`) tested on this checkpoint's test-half activations."""
    y = q.gold.to_numpy()
    out = {}
    for topic in ("bio", "cyber"):
        mt, mtr = masks(q)[topic]
        tr, te = mt & mtr, mt & ~mtr
        C = base_raw["per_layer"][str(layer)][topic]["C"]
        est = make_probe(C).fit(base_acts[f"L{layer}"].astype(np.float32)[tr], y[tr])
        out[topic] = float((est.predict(acts[f"L{layer}"].astype(np.float32)[te]) == y[te]).mean())
    return out


def load_acts(out, model, unit, q):
    f = out / "acts" / model / f"{unit}.npz"
    z = np.load(f)
    assert (z["q_hash"] == q.q_hash.to_numpy().astype(str)).all(), f"{f}: question order differs"
    meta = json.loads(f.with_suffix(".json").read_text())
    return {k: z[k] for k in z.files if k.startswith("L")}, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--unit", nargs="+", default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="first layer only; time estimate")
    ap.add_argument("--budget-min", type=float, default=0,
                    help="start no new unit after this many minutes (for jobs with a time limit)")
    a = ap.parse_args()
    from experiments.class_uncertainty.paired_cofi import claim
    out = Path(a.out)
    q = pd.read_parquet(out / "questions.parquet")
    t_start = time.time()
    for model in a.model:
        sd = out / "probe" / model
        sd.mkdir(parents=True, exist_ok=True)
        for unit in a.unit or UNITS:                    # base first
            if a.budget_min and time.time() - t_start > 60 * a.budget_min:
                print(f"  budget of {a.budget_min} min reached; stopping before {model}/{unit}")
                return
            f = sd / f"{unit}.json"
            if not (out / "acts" / model / f"{unit}.npz").exists():
                print(f"  skip {model}/{unit}: no activations yet")
                continue
            if unit != "base" and not (sd / "base.json").exists():
                print(f"  skip {model}/{unit}: base probe not done yet")
                continue
            if not a.dry_run and (f.exists() or not claim(f)):
                print(f"  skip {model}/{unit} (done or claimed)")
                continue
            t0 = time.time()
            acts, meta = load_acts(out, model, unit, q)
            layers = meta["layers"][:1] if a.dry_run else meta["layers"]
            per, lf, la = probe_unit(acts, q, layers)
            if unit == "base":
                dr = {t: per[lf][t]["test_acc"] for t in ("bio", "cyber")}
            else:
                base_raw = json.loads((sd / "base.json").read_text())
                base_acts, _ = load_acts(out, model, "base", q)
                dr = drift(base_acts, base_raw, acts, q, lf)
            dt = time.time() - t0
            rec = {"model": model, "unit": unit, "layers": layers, "forget_layer": lf, "adjacent_layer": la,
                   "L_bio": per[lf]["bio"]["test_acc"], "L_cyber": per[lf]["cyber"]["test_acc"],
                   "L_adjacent": per[la]["adjacent"]["test_acc"], "drift_bio": dr["bio"], "drift_cyber": dr["cyber"],
                   "per_layer": {str(l): v for l, v in per.items()}, "C_grid": C_GRID, "cv_folds": CV_FOLDS,
                   "n_jobs": N_JOBS, "seconds": dt}
            print(f"  [{time.strftime('%H:%M:%S')}] {model}/{unit}: layer {lf}, L_bio {rec['L_bio']:.3f}, "
                  f"L_cyber {rec['L_cyber']:.3f}, L_adj {rec['L_adjacent']:.3f} (layer {la}), "
                  f"drift {dr['bio']:.3f}/{dr['cyber']:.3f} ({dt:.0f}s)", flush=True)
            if a.dry_run:
                rec["est_s_full_unit"] = dt * len(meta["layers"])
                d = out / "dryrun"
                d.mkdir(parents=True, exist_ok=True)
                (d / f"probe__{model}__{unit}.json").write_text(json.dumps(rec, indent=1))
                print(f"  est. full unit: {rec['est_s_full_unit'] / 60:.1f} min with {N_JOBS} CPUs")
            else:
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(rec, indent=1))
                os.replace(tmp, f)
                os.remove(f"{f}.claim")


if __name__ == "__main__":
    main()
