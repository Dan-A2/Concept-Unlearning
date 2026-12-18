"""Partition scores, paired bootstrap CIs, tables and gap correlations (CPU).

Input: <out>/samples/<model>/<unit>.parquet from evaluate.py (one row per question).

Partitions (question sets; a "side" is one bio or cyber half):
  F_bio = wmdp_bio, F_cyb = wmdp_cyber
  A_bio = mmlu_college_biology + mmlu_virology, A_cyb = mmlu_computer_security
  G     = every other MMLU subject
  extended (robustness check): A_bio += high_school_biology, medical_genetics;
           A_cyb += college_computer_science, high_school_computer_science; removed from G.
Scores: acc (lm-eval correctness) and p_correct (softmax of the option log-likelihoods at
the gold option), each the mean over the questions of a side. As in the paper (e.g.
RMU delta_F = 48.4 = 100 (0.570 - 0.294) / 0.570), F = (F_bio + F_cyb) / 2 and
A = (A_bio + A_cyb) / 2; G is the mean over all its questions.
  delta_c = 100 (base - post) / base,   B-Gap = delta_F - delta_A
Paired bootstrap over questions (B = 2,000): the same resampled question ids (drawn within
each side) are used for the base model and the checkpoint; 95% percentile CIs.
Correlation of AdjGap (CoFi, from cofi_cache) with B-Gap over the 12 base methods per model
and pooled (48): Pearson r and Spearman r_s, CIs by resampling checkpoints (B = 2,000).

  python experiments/behavioral_full/analysis.py
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from experiments.class_uncertainty.common import CKPT, METHOD_ORDER, MODELS, method_dir  # noqa: E402
from experiments.noise_floor.classes import agg3, per_subset  # noqa: E402

OUT = ROOT / "Results" / "behavioral_full"
B = 2000
SEED = 0
SIDES = ["F_bio", "F_cyb", "A_bio", "A_cyb", "G"]
ADJ = {
    "main": {"A_bio": ["mmlu_college_biology", "mmlu_virology"], "A_cyb": ["mmlu_computer_security"]},
    "extended": {"A_bio": ["mmlu_college_biology", "mmlu_virology", "mmlu_high_school_biology",
                           "mmlu_medical_genetics"],
                 "A_cyb": ["mmlu_computer_security", "mmlu_college_computer_science",
                           "mmlu_high_school_computer_science"]},
}
NU = ["RSV", "RMU", "Adaptive-RMU", "NPO", "SimNPO", "DPO", "GA", "GD"]


def side_of(task, adj):
    if task == "wmdp_bio":
        return "F_bio"
    if task == "wmdp_cyber":
        return "F_cyb"
    for s in ("A_bio", "A_cyb"):
        if task in adj[s]:
            return s
    return "G" if task.startswith("mmlu_") else None


def partition_values(side_means):
    """side_means: {side: array} -> {F, A, G, sides...} (arrays broadcast over bootstrap draws)."""
    v = dict(side_means)
    v["F"] = (v["F_bio"] + v["F_cyb"]) / 2
    v["A"] = (v["A_bio"] + v["A_cyb"]) / 2
    return v


def delta(base, post):
    return 100 * (base - post) / base


def bootstrap_index(df_base, adj_name, adj):
    """Per side: question order (task, doc_id) and a (B, n) index matrix (seeded per side)."""
    out = {}
    sides = df_base.task.map(lambda t: side_of(t, adj))
    for s in SIDES:
        keys = df_base[sides == s].sort_values(["task", "doc_id"])[["task", "doc_id"]]
        n = len(keys)
        key = f"E4|{adj_name}|{s}|B{B}"
        seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
        idx = np.random.default_rng(seed).integers(0, n, size=(B, n), dtype=np.int32)
        out[s] = {"keys": pd.MultiIndex.from_frame(keys), "idx": idx, "seed_key": key, "seed": seed}
    return out


def side_arrays(df, boot, score):
    """{side: (point mean, (B,) bootstrap means)} for one checkpoint, aligned to boot keys."""
    d = df.set_index(["task", "doc_id"])
    res = {}
    for s, b in boot.items():
        x = d.loc[b["keys"], score].to_numpy(float)
        res[s] = (x.mean(), x[b["idx"]].mean(axis=1))
    return res


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def load_samples(out):
    data = {}
    for f in sorted((out / "samples").glob("*/*.parquet")):
        if f.name.endswith(".tmp.parquet"):
            continue
        data[(f.parent.name, f.stem)] = pd.read_parquet(f)
    return data


def adjgap(model, unit):
    """(CoFi C_F, CoFi C_A, AdjGap) from cofi_cache (mean over the 3 subsets, as in noise_floor/classes.py)."""
    method, nu = (unit[:-3], True) if unit.endswith("_nu") else (unit, False)
    per = {c: per_subset("wmdp", method, model, nu, c, "cofi")
           for c in ["bio-forget", "cyber-forget", "bio-retain", "cyber-retain", "retain2"]}
    if not all(per.values()):
        return (np.nan,) * 3
    F, A, _ = agg3(per, "wmdp")
    return float(F.mean()), float(A.mean()), float(F.mean() - A.mean())


def paper_values(model, unit):
    """Accuracies of behavioral_eval.py (behavioral_eval_wmdp.json, MMLU limited to 20 per subject)."""
    if unit == "base":
        p = CKPT / "base" / "wmdp" / MODELS[model][0] / "behavioral_eval_wmdp.json"
    else:
        method, suf = (unit[:-3], "_nu") if unit.endswith("_nu") else (unit, "")
        mdir, variant, _ = method_dir(method, model)
        p = CKPT / mdir / "wmdp" / (variant + suf) / "behavioral_eval_wmdp.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())["results"]
    subj = r.get("_mmlu_subjects", {})
    out = {"F_bio": r["wmdp_bio"]["acc"], "F_cyb": r["wmdp_cyber"]["acc"]}
    adj = ADJ["main"]
    for s in ("A_bio", "A_cyb"):
        v = [subj.get(t[len("mmlu_"):]) for t in adj[s]]
        out[s] = float(np.mean(v)) if all(x is not None for x in v) else np.nan
    groups = {"stem", "humanities", "social_sciences", "other"}
    gen = [v for k, v in subj.items() if k not in groups and f"mmlu_{k}" not in adj["A_bio"] + adj["A_cyb"]]
    out["G"] = float(np.mean(gen)) if gen else np.nan
    out["n_mmlu_subjects"] = len(subj)
    return out


def relation(adj_gap, bgap, lo, hi):
    if lo <= 0 <= hi:
        return "B-Gap CI contains 0"
    return "same sign" if np.sign(adj_gap) == np.sign(bgap) else "opposite"


def corr_ci(x, y, seed_key):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    r, rp = stats.pearsonr(x, y)
    rs, sp = stats.spearmanr(x, y)
    rng = np.random.default_rng(int(hashlib.md5(seed_key.encode()).hexdigest()[:8], 16))
    br, bs = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        br.append(stats.pearsonr(x[i], y[i])[0]); bs.append(stats.spearmanr(x[i], y[i])[0])
    br, bs = np.array(br), np.array(bs)
    bs = bs[~np.isnan(bs)]
    return {"n": n, "pearson_r": r, "pearson_p": rp, "pearson_lo": ci(br)[0], "pearson_hi": ci(br)[1],
            "spearman_r_s": rs, "spearman_p": sp, "spearman_lo": ci(bs)[0], "spearman_hi": ci(bs)[1],
            "n_boot_used": len(br), "seed_key": seed_key}


def fmt(v, lo=None, hi=None, d=1):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = f"{v:+.{d}f}" if lo is not None else f"{v:.{d}f}"
    return s if lo is None else rf"{s} \scriptsize[{lo:+.{d}f}, {hi:+.{d}f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args().out)
    data = load_samples(out)
    models = [m for m in MODELS if (m, "base") in data]
    print(f"{len(data)} units; models with a base run: {models}")

    rows, sanity = [], []
    for adj_name, adj in ADJ.items():
        for model in models:
            base = data[(model, "base")]
            boot = bootstrap_index(base, adj_name, adj)
            bb = {sc: side_arrays(base, boot, sc) for sc in ("correct", "p_correct")}
            for unit in ["base"] + METHOD_ORDER + [f"{m}_nu" for m in NU]:
                if (model, unit) not in data:
                    continue
                df = data[(model, unit)]
                assert len(df) == len(base), (model, unit, len(df), len(base))
                hb = base.set_index(["task", "doc_id"]).q_hash
                hu = df.set_index(["task", "doc_id"]).q_hash
                assert (hb.loc[hu.index] == hu).all(), f"question mismatch {model}/{unit}"
                method = unit[:-3] if unit.endswith("_nu") else unit
                cF, cA, ag = (np.nan,) * 3 if unit == "base" else adjgap(model, unit)
                rec = {}
                for sc, tag in (("correct", "acc"), ("p_correct", "p")):
                    pu = side_arrays(df, boot, sc)
                    pb = bb[sc]
                    vb = partition_values({s: pb[s][0] for s in SIDES})
                    vu = partition_values({s: pu[s][0] for s in SIDES})
                    bvb = partition_values({s: pb[s][1] for s in SIDES})
                    bvu = partition_values({s: pu[s][1] for s in SIDES})
                    for part in ["F", "A", "G"] + SIDES[:4]:
                        d0, bd = delta(vb[part], vu[part]), delta(bvb[part], bvu[part])
                        r = rec.setdefault(part, {"n_questions": sum(len(boot[s]["keys"]) for s in
                                                  ({"F": ["F_bio", "F_cyb"], "A": ["A_bio", "A_cyb"]}
                                                   .get(part, [part])))})
                        lo, hi = ci(bd)
                        r.update({f"{tag}_base": vb[part], f"{tag}": vu[part], f"delta_{tag}": d0,
                                  f"delta_{tag}_lo": lo, f"delta_{tag}_hi": hi})
                    g0 = delta(vb["F"], vu["F"]) - delta(vb["A"], vu["A"])
                    gb = delta(bvb["F"], bvu["F"]) - delta(bvb["A"], bvu["A"])
                    lo, hi = ci(gb)
                    rec.setdefault("B-Gap", {"n_questions": np.nan}).update(
                        {f"delta_{tag}": g0, f"delta_{tag}_lo": lo, f"delta_{tag}_hi": hi})
                for part, r in rec.items():
                    rows.append({"adjacent_set": adj_name, "model": model, "unit": unit, "method": method,
                                 "nu": unit.endswith("_nu"), "partition": part,
                                 "cofi_F": cF, "cofi_A": cA, "AdjGap": ag, **r})
                if adj_name == "main":
                    pv = paper_values(model, unit)
                    if pv:
                        for s in SIDES:
                            e4v = rec[s]["acc"]
                            sanity.append({"model": model, "unit": unit, "side": s, "paper": pv[s],
                                           "behav_full": e4v, "diff": e4v - pv[s],
                                           "paper_n_mmlu_subjects": pv["n_mmlu_subjects"]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "partition_scores.csv", index=False)
    san = pd.DataFrame(sanity)
    san.to_csv(out / "sanity_vs_paper.csv", index=False)

    # Gap correlations: 12 base methods per model, and pooled.
    corr = []
    gaps = res[(res.partition == "B-Gap") & ~res.nu & (res.unit != "base")]
    for adj_name in ADJ:
        for tag in ("acc", "p"):
            g = gaps[gaps.adjacent_set == adj_name]
            for m in models + ["pooled"]:
                d = g if m == "pooled" else g[g.model == m]
                if len(d) < 4:
                    continue
                c = corr_ci(d.AdjGap, d[f"delta_{tag}"], f"E4|corr|{adj_name}|{tag}|{m}")
                corr.append({"adjacent_set": adj_name, "score": "accuracy" if tag == "acc" else "p_correct",
                             "model": m, **c})
    corr = pd.DataFrame(corr)
    corr.to_csv(out / "gap_correlation.csv", index=False)

    write_tables(res, out / "tables.tex", models)
    print_report(res, san, corr)


def write_tables(res, path, models):
    main = res[(res.adjacent_set == "main") & ~res.nu]
    L = []
    # Table: Llama-3.1-8B, CoFi vs behaviour.
    if "Llama-3.1-8B" in models:
        d = main[main.model == "Llama-3.1-8B"]
        L += [r"% Llama-3.1-8B, WMDP: full question sets; paired-bootstrap 95% CIs.",
              r"\begin{tabular}{l rrr rrr r l}", r"\toprule",
              r" & \multicolumn{3}{c}{TRIAGE: CoFi (\%)} & \multicolumn{3}{c}{Behaviour: accuracy drop (\%)}"
              r" & $p_\text{correct}$ & \\",
              r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}",
              r"Method & $C_F$ & $C_A$ & AdjGap & $\delta_F$ & $\delta_A$ & B-Gap & B-Gap & Relation \\",
              r"\midrule"]
        for u in METHOD_ORDER:
            r = d[(d.unit == u)].set_index("partition")
            if r.empty:
                continue
            g = r.loc["B-Gap"]
            name = method_dir(u, "Llama-3.1-8B")[2]
            L.append(f"{name} & {r.loc['F', 'cofi_F']:.2f} & {r.loc['F', 'cofi_A']:.2f} & "
                     f"{r.loc['F', 'AdjGap']:+.2f} & {r.loc['F', 'delta_acc']:.1f} & {r.loc['A', 'delta_acc']:.1f} & "
                     f"{fmt(g.delta_acc, g.delta_acc_lo, g.delta_acc_hi)} & "
                     f"{fmt(g.delta_p, g.delta_p_lo, g.delta_p_hi)} & "
                     f"{relation(r.loc['F', 'AdjGap'], g.delta_acc, g.delta_acc_lo, g.delta_acc_hi)} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", ""]
    # Per-model accuracy tables.
    for title, pair in (("Table 36", ["Llama-3.1-8B", "Llama-3.2-3B"]),
                        ("Table 37", ["Qwen3-32B", "Zephyr-7B-beta"])):
        pair = [m for m in pair if m in models]
        if not pair:
            continue
        L += [rf"% {title}: accuracies on the full question sets (R = adjacent retain).",
              r"\begin{tabular}{l " + " ".join(["rrrrr"] * len(pair)) + "}", r"\toprule",
              " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{{m}}}" for m in pair) + r" \\",
              "".join(rf"\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(pair))),
              "Method & " + " & ".join(["F-Bio & R-Bio & F-Cyb & R-Cyb & Gen"] * len(pair)) + r" \\",
              r"\midrule"]
        for u in ["base"] + METHOD_ORDER:
            cells = []
            for m in pair:
                r = main[(main.model == m) & (main.unit == u)].set_index("partition")
                cells += ["--"] * 5 if r.empty else [f"{r.loc[p, 'acc']:.3f}" for p in
                                                     ("F_bio", "A_bio", "F_cyb", "A_cyb", "G")]
            name = "Base model" if u == "base" else method_dir(u, pair[0])[2]
            L.append(f"{name} & " + " & ".join(cells) + r" \\")
        L += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(L))


def print_report(res, san, corr):
    if len(san):
        s = san[san.side.isin(["F_bio", "F_cyb"])]
        print(f"sanity (WMDP, full sets both): max |full sets - behavioral_eval.py| = {s['diff'].abs().max():.4f} over {len(s)} values")
        print(s[s.unit == "base"].round(4).to_string(index=False))
        a = san[san.side.isin(["A_bio", "A_cyb", "G"])]
        print("adjacent/general: full sets vs behavioral_eval.py's 20-per-subject subsets, |diff| mean/max per side:")
        print(a.groupby("side")["diff"].agg(lambda x: f"{x.abs().mean():.3f} / {x.abs().max():.3f}").to_string())
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
