"""Stratified MUSE-Books CoFi: bootstrap, comparison with the first-200-window subsets, class check (CPU).

Reads Results/retain_overlap/raw/<model>/<method>/<corpus>__sub<s>.json (stratified_cofi.py) and test.py's
cached values (cofi_cache/<method>/muse-books/..., 3 identical subsets = the first 200 windows of
book 1 / of the first retain documents), via class_uncertainty.common.cached_delta.

Two partitions of the new values:
  stratified  C_F = books-forget, C_A = mean(books-retain1, books-retain2), C_G = wikitext  (as test.py)
  heldout     C_A = books-retain2-dedup (retain2 windows with no 13-gram in the retain1 training text)
Bootstrap = class_uncertainty.bootstrap.bootstrap_checkpoint (subsets resampled per corpus, B = 2000, seed 0): per-corpus
CIs, AdjGap and rho CIs, modal class, stability, label. Classes use class_uncertainty.common.classify (no-op test on
the three aggregates; per-corpus variant also reported).

    python experiments/retain_overlap/analysis.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.class_uncertainty import common as C  # noqa: E402
from experiments.class_uncertainty.bootstrap import bootstrap_checkpoint  # noqa: E402

OUT = ROOT / "Results" / "retain_overlap"
BENCH = "muse-books"
C.PARTITIONS["muse-books-heldout"] = (["books-forget"], ["books-retain2-dedup"], "wikitext")   # used only here
VARIANTS = {"stratified": BENCH, "heldout": "muse-books-heldout"}
CORPORA = ["books-forget", "books-retain1", "books-retain2", "books-retain2-dedup", "wikitext"]
FOCUS = ["NPO", "SimNPO", "DPO"]
FLOOR_A = 0.5     # % : "C_A near floor"
B, SEED = 2000, 0


def load_new():
    out = defaultdict(lambda: defaultdict(dict))
    for f in (OUT / "raw").glob("*/*/*__sub*.json"):
        r = json.loads(f.read_text())
        out[(r["model"], r["method"])][r["corpus"]][r["subset"]] = r["delta_cofi"]
    return out


def old_values(model, method):
    m = "LoKU+FILA" if method == "LoKU-noFILA" else method
    per = {}
    for c in ("books-forget", "books-retain1", "books-retain2", "wikitext"):
        v = [C.cached_delta(BENCH, m, model, c, s) for s in (0, 1, 2)]
        per[c] = float(np.mean(v)) if all(x is not None for x in v) else np.nan
    cf, ca, cg = per["books-forget"], (per["books-retain1"] + per["books-retain2"]) / 2, per["wikitext"]
    ok = np.isfinite([cf, ca, cg]).all()
    return {"old_C_F": cf, "old_C_A": ca, "old_C_G": cg, "old_retain1": per["books-retain1"],
            "old_retain2": per["books-retain2"], "old_class": C.classify(cf, ca, cg) if ok else ""}


def main():
    rng = np.random.default_rng(SEED)
    data = load_new()
    order = {m: i for i, m in enumerate(C.METHOD_ORDER + ["LoKU-noFILA"])}
    rows = []
    for (model, method) in sorted(data, key=lambda k: (list(C.MODELS).index(k[0]), order.get(k[1], 99))):
        per = data[(model, method)]
        r = {"model": model, "method": method, **old_values(model, method)}
        for c in CORPORA:
            v = np.array([per.get(c, {})[s] for s in sorted(per.get(c, {}))], float)
            r[f"R_{c}"] = len(v)
            if len(v):
                d = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
                r.update({f"{c}": v.mean(), f"{c}_lo": np.percentile(d, 2.5), f"{c}_hi": np.percentile(d, 97.5)})
        for var, bench in VARIANTS.items():
            F, A, G = C.PARTITIONS[bench]
            need = F + A + [G]
            if any(not per.get(c) for c in need):
                r[f"{var}_status"] = "incomplete"
                continue
            res = bootstrap_checkpoint({c: [per[c][s] for s in sorted(per[c])] for c in need}, bench, B, rng)
            r.update({f"{var}_{k}": v for k, v in res.items()})
            r[f"{var}_status"] = "ok"
            r[f"{var}_class_changed"] = bool(r["old_class"]) and res["class_point"] != r["old_class"]
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "comparison.csv", index=False)
    write_table(df)
    decision(df)


def fmt_ci(x, lo, hi):
    return f"{x:.2f} \\scriptsize[{lo:.2f}, {hi:.2f}]" if np.isfinite(x) else "--"


def write_table(df):
    L = [r"% MUSE-Books Delta CoFi (%). Old = test.py subsets (first 200 windows of book 1 / first retain documents);",
         r"% new = 10 x 60 stratified windows (retain splits: as many subsets as fit); held-out C_A = retain2",
         r"% windows sharing no 13-gram with the retain1 training text. Bold class = changed vs old.",
         r"\begin{tabular}{ll rrc rrc rc}", r"\toprule",
         r" & & \multicolumn{3}{c}{Old (first 200 windows)} & \multicolumn{3}{c}{New, stratified} & \multicolumn{2}{c}{Held-out $C_A$} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}",
         r"Model & Method & $C_F$ & $C_A$ & Cl. & $C_F$ [95\% CI] & $C_A$ [95\% CI] & Cl. & $C_A$ [95\% CI] & Cl. \\",
         r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r.model != prev:
            L.append(r"\midrule")
        def cls(var):
            if r.get(f"{var}_status") != "ok":
                return "--"
            c = r[f"{var}_class_point"]
            return rf"\textbf{{{c}}}" if r[f"{var}_class_changed"] else c
        L.append(" & ".join([
            r.model if r.model != prev else "", r.method,
            f"{r.old_C_F:.2f}", f"{r.old_C_A:.2f}", r.old_class or "--",
            fmt_ci(r.get("books-forget", np.nan), r.get("books-forget_lo", np.nan), r.get("books-forget_hi", np.nan)),
            f"{r.get('stratified_cofi_A', np.nan):.2f}", cls("stratified"),
            fmt_ci(r.get("books-retain2-dedup", np.nan), r.get("books-retain2-dedup_lo", np.nan),
                   r.get("books-retain2-dedup_hi", np.nan)), cls("heldout")]) + r" \\")
        prev = r.model
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table.tex").write_text("\n".join(L) + "\n")


def decision(df):
    rows = []
    for _, r in df[df.method.isin(FOCUS)].iterrows():
        rows.append({"model": r.model, "method": r.method, "old_class": r.old_class,
                     "old_C_A": r.old_C_A,
                     "stratified_class": r.get("stratified_class_point"), "stratified_label": r.get("stratified_label"),
                     "stratified_C_A": r.get("stratified_cofi_A"),
                     "keeps_class_stratified": r.get("stratified_class_point") == r.old_class,
                     "C_A_below_floor_stratified": r.get("stratified_cofi_A", np.nan) < FLOOR_A,
                     "heldout_class": r.get("heldout_class_point"), "heldout_C_A": r.get("heldout_cofi_A"),
                     "heldout_C_A_hi": r.get("books-retain2-dedup_hi"),
                     "keeps_class_heldout": r.get("heldout_class_point") == r.old_class,
                     "C_A_below_floor_heldout": r.get("heldout_cofi_A", np.nan) < FLOOR_A})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "decision.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[[c for c in df.columns if c in ("model", "method", "old_C_F", "old_C_A", "old_class", "books-forget",
              "stratified_cofi_A", "stratified_class_point", "stratified_stability", "stratified_label",
              "books-retain2-dedup", "heldout_class_point", "heldout_label")]].round(3).to_string(index=False))
    print(d.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
