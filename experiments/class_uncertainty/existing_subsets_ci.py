"""AdjGap and rho intervals from the 3 standard evaluation subsets of test.py (CPU).

Per subset s: cofi_F(s), cofi_A(s) (mean over their corpora), cofi_G(s),
AdjGap(s) = cofi_F(s) - cofi_A(s), rho(s) = cofi_G(s) / max(cofi_F(s), cofi_A(s)).
Reports mean +/- 4.303 * sd / sqrt(3) (t, df = 2). Subset s of one corpus is
paired with subset s of the others (the subsets are drawn independently per
corpus, so this pairing is by index only).

  python experiments/class_uncertainty/existing_subsets_ci.py [--out Results/class_uncertainty/existing_subsets]
"""

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.class_uncertainty.common import (  # noqa: E402
    OUT, PARTITIONS, MODELS, METHOD_ORDER, cached_delta, classify, method_dir,
)

T95_DF2 = 4.303


def ci(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, T95_DF2 * sd / math.sqrt(len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "existing_subsets"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    rows, missing = [], []
    for bench, (F, A, G) in PARTITIONS.items():
        for model in MODELS:
            for method in METHOD_ORDER:
                for nu in (False, True):
                    _, _, name = method_dir(method, model)
                    per = {c: [cached_delta(bench, method, model, c, s, nu=nu) for s in range(3)]
                           for c in F + A + [G]}
                    if all(v is None for vs in per.values() for v in vs):
                        continue                             # checkpoint not run
                    if any(v is None for vs in per.values() for v in vs):
                        missing.append(f"{bench}/{model}/{name}{' (nu)' if nu else ''}")
                        continue
                    sub = []
                    for s in range(3):
                        cf = sum(per[c][s] for c in F) / len(F)
                        ca = sum(per[c][s] for c in A) / len(A)
                        cg = per[G][s]
                        sub.append({"cf": cf, "ca": ca, "cg": cg, "gap": cf - ca,
                                    "rho": cg / max(cf, ca),
                                    "cls": classify(cf, ca, cg)})
                    r = {"bench": bench, "model": model, "method": name, "nu": nu}
                    for k in ("cf", "ca", "cg", "gap", "rho"):
                        m, h = ci([x[k] for x in sub])
                        r[{"cf": "cofi_F", "ca": "cofi_A", "cg": "cofi_G", "gap": "AdjGap",
                           "rho": "rho"}[k] + "_mean"] = m
                        r[{"cf": "cofi_F", "ca": "cofi_A", "cg": "cofi_G", "gap": "AdjGap",
                           "rho": "rho"}[k] + "_t95"] = h
                    r["class_per_subset"] = "".join(x["cls"] for x in sub)
                    r["class_of_means"] = classify(r["cofi_F_mean"], r["cofi_A_mean"], r["cofi_G_mean"])
                    r["AdjGap_ci_has_0"] = abs(r["AdjGap_mean"]) <= r["AdjGap_t95"]
                    r["rho_ci_has_0.75"] = abs(r["rho_mean"] - 0.75) <= r["rho_t95"]
                    rows.append(r)

    with open(out / "existing_subsets_ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} checkpoints; missing per-subset values for {len(missing)}: {missing}")
    print(f"{'bench':13s} {'model':15s} {'method':15s} cls  subsets  AdjGap mean ± t95        rho mean ± t95")
    for r in rows:
        if r["nu"]:
            continue
        print(f"{r['bench']:13s} {r['model']:15s} {r['method']:15s} {r['class_of_means']}    "
              f"{r['class_per_subset']}     {r['AdjGap_mean']:+7.2f} ± {r['AdjGap_t95']:6.2f}"
              f"{' *' if r['AdjGap_ci_has_0'] else '  '}      {r['rho_mean']:6.2f} ± {r['rho_t95']:5.2f}"
              f"{' *' if r['rho_ci_has_0.75'] else ''}")
    print("* = AdjGap interval contains 0 / rho interval contains 0.75")


if __name__ == "__main__":
    main()
