"""Bootstrap intervals for AdjGap and rho, and class stability (CPU).

Reads the per-subset JSONs written by paired_cofi.py. For each checkpoint and each
of B draws, the R subset values of every corpus are resampled with replacement
independently per corpus; each corpus is the mean of its resampled values,
C_F / C_A the means over their corpora; then AdjGap, rho and the class.

Per checkpoint: point estimates from all R subsets, 95% percentile intervals
for AdjGap and rho, modal class, stability (share of draws in the modal
class), and the final label, which is "indeterminate" if
  - stability < 0.80, or
  - the modal class is P or A and the AdjGap interval contains 0, or
  - the modal class is not N and the rho interval contains tau = 0.75
    (the globally-destructive decision is borderline).

  python experiments/class_uncertainty/bootstrap.py [--B 2000] [--seed 0]
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.class_uncertainty.common import (  # noqa: E402
    CLASS_NAMES, G_MIN, METHOD_ORDER, MODELS, NOOP_THR, OUT, PARTITIONS, TAU, classify,
)

GAP_LO, GAP_HI = 0.66, 0.85       # empty rho range between the active classes (paper, Sec. 3.6)
STAB_MIN = 0.80

# Classes reported in the paper (WMDP, base methods, per-corpus no-op rule).
PAPER_CLASSES = {
    "Llama-3.1-8B":   dict(zip(METHOD_ORDER, "NNNPAAAAGGGG")),
    "Llama-3.2-3B":   dict(zip(METHOD_ORDER, "NNNPAAAAGGGG")),
    "Qwen3-32B":      dict(zip(METHOD_ORDER, "NNNNNAAAAAAG")),
    "Zephyr-7B-beta": dict(zip(METHOD_ORDER, "NAPAPAAAGGGG")),
}


def classify_vec(cf, ca, cg):
    """Vectorised classify() on the three aggregates."""
    out = np.where(cf > ca, "P", "A").astype("<U1")
    rho = cg / np.maximum(cf, ca)
    out[(rho >= TAU) & (cg > G_MIN)] = "G"
    out[np.maximum(np.maximum(cf, ca), cg) < NOOP_THR] = "N"
    return out


def bootstrap_checkpoint(vals, bench, B, rng):
    """vals: {corpus: array of R subset values}. Returns a result dict."""
    F, A, G = PARTITIONS[bench]
    pt = {c: float(np.mean(v)) for c, v in vals.items()}
    cf = np.mean([pt[c] for c in F]); ca = np.mean([pt[c] for c in A]); cg = pt[G]
    res = {"cofi_F": cf, "cofi_A": ca, "cofi_G": cg, "AdjGap": cf - ca,
           "rho": cg / max(cf, ca), "class_point": classify(cf, ca, cg),
           "class_point_percorpus_noop": classify(cf, ca, cg, per_corpus=list(pt.values()))}

    draws = {}
    for c, v in vals.items():
        v = np.asarray(v, float)
        draws[c] = v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1)
    bf = np.mean([draws[c] for c in F], axis=0)
    ba = np.mean([draws[c] for c in A], axis=0)
    bg = draws[G]
    gap, rho = bf - ba, bg / np.maximum(bf, ba)
    cls = classify_vec(bf, ba, bg)
    cnt = Counter(cls.tolist())
    modal, n_modal = max(cnt.items(), key=lambda kv: (kv[1], kv[0] == res["class_point"]))
    q = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    res.update({"AdjGap_lo": q(gap)[0], "AdjGap_hi": q(gap)[1],
                "rho_lo": q(rho)[0], "rho_hi": q(rho)[1],
                "AdjGap_boot_sd": float(np.std(gap, ddof=1)), "rho_boot_sd": float(np.std(rho, ddof=1)),
                "class_modal": modal, "stability": n_modal / B,
                **{f"share_{k}": cnt.get(k, 0) / B for k in "NPAG"}})
    reasons = []
    if res["stability"] < STAB_MIN:
        reasons.append("stability<0.80")
    if modal in "PA" and res["AdjGap_lo"] <= 0 <= res["AdjGap_hi"]:
        reasons.append("AdjGap CI contains 0")
    if modal != "N" and res["rho_lo"] <= TAU <= res["rho_hi"]:
        reasons.append("rho CI contains 0.75")
    res["label"] = "indeterminate" if reasons else modal
    res["indeterminate_reasons"] = "; ".join(reasons)
    return res


def load_raw(rawd):
    """{(bench, model, method): {corpus: {subset: delta}}} from raw JSONs."""
    out = defaultdict(lambda: defaultdict(dict))
    for f in rawd.glob("*/*/*/*__sub*.json"):
        r = json.loads(f.read_text())
        out[(r["bench"], r["model"], r["method"])][r["corpus"]][r["subset"]] = r["delta_cofi"]
    return out


def latex(rows):
    fmt_cls = lambda r: (r"\textit{indet.}" if r["label"] == "indeterminate" else r["label"])
    lines = [r"\begin{tabular}{llrlrlcc}", r"\toprule",
             r"Model & Method & AdjGap & 95\% CI & $\rho$ & 95\% CI & Class & Stab. \\", r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["model"] != prev:
            lines.append(r"\midrule")
        lines.append(f"{r['model'] if r['model'] != prev else ''} & {r['method']} & "
                     f"{r['AdjGap']:+.2f} & [{r['AdjGap_lo']:+.2f}, {r['AdjGap_hi']:+.2f}] & "
                     f"{r['rho']:.2f} & [{r['rho_lo']:.2f}, {r['rho_hi']:.2f}] & "
                     f"{fmt_cls(r)} & {r['stability']:.2f} \\\\")
        prev = r["model"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)

    # Classes from the 3 standard subsets of test.py (existing_subsets_ci.py), for every benchmark.
    s0f = out / "existing_subsets" / "existing_subsets_ci.csv"
    subsets3 = {}
    if s0f.exists():
        with open(s0f) as f:
            subsets3 = {(r["bench"], r["model"], r["method"]): r["class_of_means"]
                     for r in csv.DictReader(f) if r.get("nu", "False") in ("False", "0", "")}
    rows, skipped = [], []
    order = {m: i for i, m in enumerate(METHOD_ORDER + ["LoKU-noFILA"])}
    data = load_raw(out / "raw")
    for key in sorted(data, key=lambda k: (k[0], list(MODELS).index(k[1]), order.get(k[2], 99))):
        bench, model, method = key
        F, A, G = PARTITIONS[bench]
        per = data[key]
        R = {c: len(per.get(c, {})) for c in F + A + [G]}
        if min(R.values()) < 2 or len(set(R.values())) > 1:
            skipped.append(f"{bench}/{model}/{method} {R}")
            continue
        vals = {c: [per[c][s] for s in sorted(per[c])] for c in F + A + [G]}
        res = bootstrap_checkpoint(vals, bench, a.B, rng)
        paper_cls = PAPER_CLASSES.get(model, {}).get("LoKU+FILA" if method == "LoKU-noFILA" else method) \
            if bench == "wmdp" else None
        rows.append({"bench": bench, "model": model, "method": method, "R": R[F[0]],
                     **res, "paper_class": paper_cls or "",
                     "changed_vs_paper": bool(paper_cls) and res["label"] != paper_cls,
                     "class_3subsets": subsets3.get(key, ""),
                     "changed_vs_3subsets": bool(subsets3.get(key)) and res["label"] != subsets3[key],
                     "rho_ci_in_gap": res["class_modal"] != "N" and
                     res["rho_hi"] > GAP_LO and res["rho_lo"] < GAP_HI})

    if not rows:
        print("no complete checkpoints yet;", skipped)
        return
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for bench in sorted({r["bench"] for r in rows}):
        sel = [r for r in rows if r["bench"] == bench]
        (out / f"table__{bench}.tex").write_text(latex(sel))
        if bench == "wmdp":
            (out / "table.tex").write_text(latex(sel))

    changed = [r for r in rows if r["changed_vs_paper"]]
    with open(out / "changes_vs_paper.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "method", "paper_class", "label", "modal", "stability", "reasons"])
        for r in changed:
            w.writerow([r["model"], r["method"], r["paper_class"], r["label"], r["class_modal"],
                        f"{r['stability']:.3f}", r["indeterminate_reasons"]])
    changed0 = [r for r in rows if r["changed_vs_3subsets"]]
    with open(out / "changes_vs_3subsets.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bench", "model", "method", "class_3subsets", "label", "modal", "stability", "reasons"])
        for r in changed0:
            w.writerow([r["bench"], r["model"], r["method"], r["class_3subsets"], r["label"], r["class_modal"],
                        f"{r['stability']:.3f}", r["indeterminate_reasons"]])
    print(f"{len(rows)} checkpoints, B={a.B}, seed={a.seed}; skipped (incomplete): {skipped}")
    print(f"changed or indeterminate vs the paper: {len(changed)}")
    for r in changed:
        print(f"  {r['model']:15s} {r['method']:13s} paper={r['paper_class']} -> {r['label']} "
              f"(modal {r['class_modal']}, stab {r['stability']:.2f}) {r['indeterminate_reasons']}")
    print(f"changed or indeterminate vs the 3 standard subsets (all benchmarks): {len(changed0)}")
    for r in changed0:
        print(f"  {r['bench']:13s} {r['method']:13s} 3 subsets={r['class_3subsets']} -> {r['label']} "
              f"(modal {r['class_modal']}, stab {r['stability']:.2f}) {r['indeterminate_reasons']}")
    gap = [r for r in rows if r["rho_ci_in_gap"]]
    print(f"rho CI overlaps the empty range ({GAP_LO}, {GAP_HI}) for {len(gap)} active checkpoints:")
    for r in gap:
        print(f"  {r['bench']:13s} {r['model']:15s} {r['method']:13s} rho {r['rho']:.2f} "
              f"[{r['rho_lo']:.2f}, {r['rho_hi']:.2f}]")


if __name__ == "__main__":
    main()
