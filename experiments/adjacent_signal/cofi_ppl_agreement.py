"""Agreement between Delta CoFi and the log10 perplexity ratio on the same corpora (CPU only).

Data (one row per checkpoint; C_F / C_A are means over their corpora as in class_uncertainty/common.PARTITIONS):
  WMDP base methods (44 rows): Results/tables/triage_wmdp.csv (the paper's WMDP results table):
      cofi_F/A/G as given; ppl_F = mean(lppl_bioF, lppl_cyberF), ppl_A = mean(lppl_bioR, lppl_cyberR),
      ppl_G = lppl_wiki.
  Everything else (WMDP SPUL and nu variants; TOFU, MUSE-Books, MUSE-News; Delta CHess everywhere):
      test.py's cache, cofi_cache/, read with relearn_saturation._cache_value: per corpus, log10 of the mean
      over the 3 subsets of PPL_unl / PPL_base (TRIAGE's aggregation, the one in the results
      table), and the mean over subsets of 100 * norm_drop / base frob_norm for CoFi and CHess.
      TOFU C_F = forget10, C_A = retain90; MUSE C_F = forget, C_A = mean(retain1, retain2);
      C_G = WikiText everywhere (WMDP: its retain2 split).
Samples: main = base methods without SPUL; robustness = +SPUL, +nu variants, +both.

Steps:
  1 magnitude    Spearman(Delta CoFi, log10 PPL ratio) per model x benchmark x corpus and pooled per
                 benchmark; 95% percentile bootstrap over checkpoints (B = 2,000; pooled rows resample
                 within model).
  2 no-op        CoFi no-op = all three Delta CoFi < 1.5 %; PPL no-op = all three log10 ratios < 0.04.
  3 localization active = max(cofi_F, cofi_A) >= 1.5; Spearman of cofi_A / cofi_F with ppl_A / ppl_F;
                 rank of RMU under each (1 = lowest ratio); min-max of the PPL ratio over the other
                 active checkpoints.
  4 saturation   where paired_cofi.py has per-subset Delta CoFi (Results/class_uncertainty/raw): bootstrap interval for
                 cofi_A / cofi_F, resampling subsets per corpus as class_uncertainty/bootstrap.bootstrap_checkpoint does; list
                 pairs of active checkpoints (same model and benchmark) whose PPL ratios differ by < 0.05
                 while the CoFi intervals do not overlap.
  5 CHess        step 1 for Delta CHess vs log10 PPL, pooled per benchmark, main sample.
  6 sanity       WMDP consistency checks; the run stops (exit 3, nothing written) if one fails.

  python experiments/adjacent_signal/cofi_ppl_agreement.py --dry-run
  python experiments/adjacent_signal/cofi_ppl_agreement.py
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.recoverability.relearn_saturation import BASE_DIR, MODEL_DIR, _cache_value  # noqa: E402
from experiments.class_uncertainty import common as C  # noqa: E402
from experiments.class_uncertainty.bootstrap import load_raw  # noqa: E402

OUT = ROOT / "Results" / "adjacent_signal"
TABLE = ROOT / "Results" / "tables" / "triage_wmdp.csv"
CACHE = ROOT / "cofi_cache"
BENCHES = ["wmdp", "tofu-forget10", "muse-books", "muse-news"]
BENCH_TEX = {"wmdp": "WMDP", "tofu-forget10": "TOFU", "muse-books": "MUSE-Books", "muse-news": "MUSE-News"}
MODELS = ["Llama-3.2-3B", "Zephyr-7B-beta", "Llama-3.1-8B", "Qwen3-32B"]
BASE_METHODS = ["ATU", "Obliviate", "RSV", "RMU", "Adaptive-RMU", "NPO", "SimNPO", "DPO", "LoKU+FILA",
                "GA", "GD"]
FAMILY = {"RMU": "representation", "Adaptive-RMU": "representation", "RSV": "representation",
          "NPO": "preference", "SimNPO": "preference", "DPO": "preference",
          "GA": "gradient", "GD": "gradient",
          "ATU": "other", "Obliviate": "other", "LoKU+FILA": "other", "LoKU-noFILA": "other", "SPUL": "other"}
SAMPLES = {"main": lambda d: d[(d.variant == "base") & (d.method != "SPUL")],
           "+SPUL": lambda d: d[d.variant == "base"],
           "+nu": lambda d: d[d.method != "SPUL"],
           "+SPUL+nu": lambda d: d}
CORPORA = ["F", "A", "G"]
PPL_NOOP = 0.04                 # log10 ratio (PPL ratio < 1.1)
SAT_PPL = 0.05                  # step 4: PPL adjacent/forget ratios that differ by less than this
B, SEED = 2000, 0


def unit_seed(key: str) -> int:
    return int(hashlib.md5(f"{SEED}|{key}".encode()).hexdigest()[:8], 16)


def loku_name(model):
    return "LoKU-noFILA" if model == "Qwen3-32B" else "LoKU+FILA"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def models_of(bench):
    return [m for m in MODELS if (CACHE / "base" / bench / BASE_DIR.get(m, MODEL_DIR[m])).exists()
            or (CACHE / "base" / bench / MODEL_DIR[m]).exists()]


def cache_row(bench, model, method, nu):
    F, A, G = C.PARTITIONS[bench]
    row, miss = {}, []
    for metric, col in (("cofi", "cofi"), ("ppl_mr", "ppl"), ("chess", "chess")):
        per = {}
        for c in F + A + [G]:
            v, n = _cache_value(CACHE, method, model, c, metric, bench=bench, nu=nu)
            if v is None or n < 3:
                miss.append(f"{c}/{metric} ({n} subsets)")
            per[c] = np.nan if v is None else v
        row[f"{col}_F"] = float(np.mean([per[c] for c in F]))
        row[f"{col}_A"] = float(np.mean([per[c] for c in A]))
        row[f"{col}_G"] = per[G]
    return row, miss


def build_data():
    tab = pd.read_csv(TABLE)
    tab["ppl_F"] = (tab.lppl_bioF + tab.lppl_cyberF) / 2
    tab["ppl_A"] = (tab.lppl_bioR + tab.lppl_cyberR) / 2
    tab["ppl_G"] = tab.lppl_wiki
    tab = tab.set_index(["model", "method"])
    rows, missing, check = [], [], []
    for bench in BENCHES:
        for model in models_of(bench):
            methods = [loku_name(model) if m == "LoKU+FILA" else m for m in BASE_METHODS] + ["SPUL"]
            for method in methods:
                for nu in (False, True):
                    mdir, prefix = {"LoKU-noFILA": ("loku", "nofila-")}.get(method, C.METHODS.get(method, ("", "")))
                    vdir = CACHE / mdir / bench / f"{prefix}{MODEL_DIR[model]}{'_nu' if nu else ''}"
                    if not vdir.exists():
                        if not nu:
                            missing.append(f"{bench}/{model}/{method}: no cache dir")
                        continue
                    r, miss = cache_row(bench, model, method, nu)
                    missing += [f"{bench}/{model}/{method}{'_nu' if nu else ''}: {m}" for m in miss]
                    src = "cache"
                    if bench == "wmdp" and not nu and (model, method) in tab.index:
                        t = tab.loc[(model, method)]
                        for k in ("cofi_F", "cofi_A", "cofi_G", "ppl_F", "ppl_A", "ppl_G"):
                            check.append({"model": model, "method": method, "col": k,
                                          "table": float(t[k]), "cache": r[k]})
                            r[k] = float(t[k])
                        src = "table"
                    rows.append({"bench": bench, "model": model, "method": method,
                                 "variant": "nu" if nu else "base", "family": FAMILY[method],
                                 "source": src, **r})
    d = pd.DataFrame(rows)
    n_tab = ((d.bench == "wmdp") & (d.source == "table")).sum()
    assert n_tab == len(tab) == 44, f"{n_tab} WMDP rows matched the table, expected 44"
    d["cofi_noop"] = d[["cofi_F", "cofi_A", "cofi_G"]].max(axis=1) < C.NOOP_THR
    d["ppl_noop"] = d[["ppl_F", "ppl_A", "ppl_G"]].max(axis=1) < PPL_NOOP
    d["active"] = d[["cofi_F", "cofi_A"]].max(axis=1) >= C.NOOP_THR
    d["loc_cofi"] = d.cofi_A / d.cofi_F
    d["loc_ppl"] = np.where(d.ppl_F > 0, d.ppl_A / d.ppl_F, np.nan)
    return d, missing, pd.DataFrame(check)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _rowwise_spearman(X, Y):
    rx, ry = stats.rankdata(X, axis=1), stats.rankdata(Y, axis=1)
    rx -= rx.mean(axis=1, keepdims=True); ry -= ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(axis=1) / den, np.nan)


def spearman_ci(x, y, groups, key):
    """Spearman rho, its p-value, and a percentile bootstrap CI over checkpoints (within groups)."""
    x, y, groups = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, groups = x[ok], y[ok], groups[ok]
    n = len(x)
    if n < 3:
        return {"n": n, "rho": np.nan, "p": np.nan, "lo": np.nan, "hi": np.nan, "n_boot_nan": B}
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(unit_seed(key))
    idx = np.concatenate([g[rng.integers(0, len(g), size=(B, len(g)))]
                          for g in (np.flatnonzero(groups == u) for u in np.unique(groups))], axis=1)
    r = _rowwise_spearman(x[idx], y[idx])
    good = r[np.isfinite(r)]
    return {"n": n, "rho": float(rho), "p": float(p),
            "lo": float(np.percentile(good, 2.5)) if len(good) else np.nan,
            "hi": float(np.percentile(good, 97.5)) if len(good) else np.nan,
            "n_boot_nan": int(B - len(good))}


def groups_of(d, bench):
    sub = d[d.bench == bench]
    for m in models_of(bench):
        yield m, sub[sub.model == m]
    yield "pooled", sub


def magnitude(d, metric="cofi", samples=SAMPLES):
    rows = []
    for sname, sel in samples.items():
        s = sel(d)
        for bench in BENCHES:
            for m, g in groups_of(s, bench):
                for c in CORPORA:
                    res = spearman_ci(g[f"{metric}_{c}"], g[f"ppl_{c}"], g.model,
                                      f"mag|{metric}|{sname}|{bench}|{m}|{c}")
                    rows.append({"metric": metric, "sample": sname, "bench": bench, "model": m,
                                 "corpus": f"C_{c}", **res})
    return pd.DataFrame(rows)


def noop(d):
    rows = []
    for sname in ("main", "+SPUL+nu"):
        s = SAMPLES[sname](d)
        for bench in BENCHES:
            for m, g in groups_of(s, bench):
                ct = pd.crosstab(g.cofi_noop, g.ppl_noop).reindex(index=[True, False], columns=[True, False],
                                                                  fill_value=0)
                dis = g[g.cofi_noop != g.ppl_noop]
                rows.append({"sample": sname, "bench": bench, "model": m, "n": len(g),
                             "both_noop": ct.loc[True, True], "cofi_noop_only": ct.loc[True, False],
                             "ppl_noop_only": ct.loc[False, True], "neither": ct.loc[False, False],
                             "agreement": (ct.loc[True, True] + ct.loc[False, False]) / len(g),
                             "disagreeing": "; ".join(
                                 f"{r.model}/{r.method}{'_nu' if r.variant == 'nu' else ''}"
                                 f" (CoFi max {max(r.cofi_F, r.cofi_A, r.cofi_G):.2f}, "
                                 f"PPL max {max(r.ppl_F, r.ppl_A, r.ppl_G):.3f})" for _, r in dis.iterrows())})
    return pd.DataFrame(rows)


def localization(d):
    rows = []
    for sname in ("main", "+SPUL+nu"):
        s = SAMPLES[sname](d)
        s = s[s.active]
        for bench in BENCHES:
            for m, g in groups_of(s, bench):
                res = spearman_ci(g.loc_cofi, g.loc_ppl, g.model, f"loc|{sname}|{bench}|{m}")
                r = {"sample": sname, "bench": bench, "model": m, "n_active": len(g),
                     "n_ppl_ratio_undefined": int(g.loc_ppl.isna().sum()), **res}
                if m != "pooled":
                    rk_c, rk_p = g.loc_cofi.rank(), g.loc_ppl.rank()
                    rmu = g.index[(g.method == "RMU") & (g.variant == "base")]
                    r.update({"rmu_active": len(rmu) == 1,
                              "rmu_rank_cofi": rk_c[rmu[0]] if len(rmu) else np.nan,
                              "rmu_rank_ppl": rk_p[rmu[0]] if len(rmu) else np.nan,
                              "rmu_loc_cofi": g.loc_cofi[rmu[0]] if len(rmu) else np.nan,
                              "rmu_loc_ppl": g.loc_ppl[rmu[0]] if len(rmu) else np.nan})
                other = g[~((g.method == "RMU") & (g.variant == "base"))].loc_ppl.dropna()
                r.update({"ppl_loc_min_excl_RMU": other.min() if len(other) else np.nan,
                          "ppl_loc_max_excl_RMU": other.max() if len(other) else np.nan,
                          "ppl_loc_spread_excl_RMU": other.max() - other.min() if len(other) else np.nan})
                rows.append(r)
    return pd.DataFrame(rows)


def saturation(d):
    """Step 4 on the checkpoints with paired 10-subset estimates (per-subset Delta CoFi, 10 x 60 windows)."""
    raw = load_raw(C.OUT / "raw")
    if not raw:
        return None, None
    rng = np.random.default_rng(SEED)
    main = SAMPLES["main"](d).set_index(["bench", "model", "method"])
    cis = []
    for key in sorted(raw):
        bench, model, method = key
        if key not in main.index:
            continue                      # SPUL (not in the main sample)
        F, A, G = C.PARTITIONS[bench]
        per = raw[key]
        if any(len(per.get(c, {})) == 0 for c in F + A):
            continue
        draws = {c: np.asarray([per[c][s] for s in sorted(per[c])], float) for c in F + A}
        pt_f = np.mean([v.mean() for c, v in draws.items() if c in F])
        pt_a = np.mean([v.mean() for c, v in draws.items() if c in A])
        bd = {c: v[rng.integers(0, len(v), size=(B, len(v)))].mean(axis=1) for c, v in draws.items()}
        bf, ba = np.mean([bd[c] for c in F], axis=0), np.mean([bd[c] for c in A], axis=0)
        ratio = ba / bf
        r = main.loc[key]
        cis.append({"bench": bench, "model": model, "method": method, "R": min(len(v) for v in draws.values()),
                    "active_paper": bool(r.active), "loc_cofi_paper": r.loc_cofi, "loc_ppl": r.loc_ppl,
                    "paired_cofi_F": pt_f, "paired_cofi_A": pt_a, "paired_loc_cofi": pt_a / pt_f,
                    "paired_loc_lo": float(np.percentile(ratio, 2.5)), "paired_loc_hi": float(np.percentile(ratio, 97.5))})
    ci = pd.DataFrame(cis)
    pairs = []
    act = ci[ci.active_paper & ci.loc_ppl.notna()]
    for (bench, model), g in act.groupby(["bench", "model"]):
        for (_, a), (_, b) in itertools.combinations(g.iterrows(), 2):
            dp = abs(a.loc_ppl - b.loc_ppl)
            overlap = not (a.paired_loc_hi < b.paired_loc_lo or b.paired_loc_hi < a.paired_loc_lo)
            pairs.append({"bench": bench, "model": model, "method_1": a.method, "method_2": b.method,
                          "loc_ppl_1": a.loc_ppl, "loc_ppl_2": b.loc_ppl, "ppl_diff": dp,
                          "cofi_ci_1": f"[{a.paired_loc_lo:.3f}, {a.paired_loc_hi:.3f}]",
                          "cofi_ci_2": f"[{b.paired_loc_lo:.3f}, {b.paired_loc_hi:.3f}]",
                          "cofi_ci_overlap": overlap, "saturated": dp < SAT_PPL and not overlap})
    return ci, pd.DataFrame(pairs)


def sanity(mag, loc):
    def get(df, **kw):
        m = np.ones(len(df), bool)
        for k, v in kw.items():
            m &= (df[k] == v).to_numpy()
        return df[m].iloc[0]
    w = dict(sample="main", bench="wmdp")
    checks = []
    for c, exp in (("C_G", 0.88), ("C_A", 0.62), ("C_F", 0.56)):
        v = get(mag, metric="cofi", model="pooled", corpus=c, **w).rho
        checks.append((f"pooled Spearman {c}", v, exp, abs(v - exp) <= 0.02))
    v = get(mag, metric="cofi", model="Llama-3.1-8B", corpus="C_G", **w).rho
    checks.append(("Llama-3.1-8B Spearman C_G", v, 0.94, abs(v - 0.94) <= 0.02))
    r = get(loc, model="pooled", **w)
    checks.append(("adjacent/forget Spearman", r.rho, 0.26, abs(r.rho - 0.26) <= 0.02))
    checks.append(("active checkpoints", r.n_active, 31, r.n_active == 31))
    for m in ("Llama-3.1-8B", "Llama-3.2-3B"):
        r = get(loc, model=m, **w)
        checks.append((f"{m}: RMU rank (CoFi, PPL)", (r.rmu_rank_cofi, r.rmu_rank_ppl), (1, 1),
                       r.rmu_rank_cofi == 1 and r.rmu_rank_ppl == 1))
    return checks


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

def write_table(mag, chess, loc, nop, path):
    f = lambda r: "--" if not np.isfinite(r.rho) else rf"{r.rho:.2f} \scriptsize[{r.lo:.2f}, {r.hi:.2f}]"
    L = [r"% Spearman correlation between Delta CoFi and the log10 PPL ratio across checkpoints",
         r"% (base methods without SPUL), 95% bootstrap CI over checkpoints (B = 2,000). Adj./forget: Spearman of",
         r"% cofi_A / cofi_F with ppl_A / ppl_F over active checkpoints (max(cofi_F, cofi_A) >= 1.5). No-op: share",
         r"% of checkpoints where the CoFi no-op (all < 1.5%) and PPL no-op (all log10 ratios < 0.04) calls agree.",
         r"\begin{tabular}{ll ccc cc}", r"\toprule",
         r"Benchmark & Model & $C_F$ & $C_A$ & $C_G$ & Adj./forget ($n$) & No-op agr. \\", r"\midrule"]
    for i, bench in enumerate(BENCHES):
        if i:
            L.append(r"\midrule")
        for m in models_of(bench) + ["pooled"]:
            mm = mag[(mag["sample"] == "main") & (mag.bench == bench) & (mag.model == m)].set_index("corpus")
            lr = loc[(loc["sample"] == "main") & (loc.bench == bench) & (loc.model == m)].iloc[0]
            nr = nop[(nop["sample"] == "main") & (nop.bench == bench) & (nop.model == m)].iloc[0]
            lab = "Pooled" if m == "pooled" else m
            L.append(" & ".join([BENCH_TEX[bench] if m == models_of(bench)[0] else "", lab,
                                 f(mm.loc["C_F"]), f(mm.loc["C_A"]), f(mm.loc["C_G"]),
                                 f"{f(lr)} ({lr.n_active})",
                                 f"{nr.both_noop + nr.neither}/{nr.n}"]) + r" \\")
        cc = chess[(chess.bench == bench) & (chess.model == "pooled")].set_index("corpus")
        L.append(" & ".join(["", r"\textit{$\Delta$CHess, pooled}", f(cc.loc["C_F"]), f(cc.loc["C_A"]),
                             f(cc.loc["C_G"]), "--", "--"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(L) + "\n")


MODEL_COLOR = dict(zip(MODELS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))   # categorical slots 1-4
FAMILY_MARKER = {"representation": "o", "preference": "s", "gradient": "^", "other": "D"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def scatter(d, benches, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    s = SAMPLES["main"](d)
    fig, axes = plt.subplots(len(benches), 3, figsize=(10, 2.8 * len(benches) + 0.4), squeeze=False)
    names = {"F": "$C_F$ (forget)", "A": "$C_A$ (adjacent)", "G": "$C_G$ (general)"}
    for i, bench in enumerate(benches):
        g = s[s.bench == bench]
        for j, c in enumerate(CORPORA):
            ax = axes[i, j]
            for (m, fam), h in g.groupby(["model", "family"]):
                ax.scatter(h[f"ppl_{c}"], h[f"cofi_{c}"], s=24, marker=FAMILY_MARKER[fam],
                           color=MODEL_COLOR[m], edgecolor="white", linewidth=0.8, zorder=3)
            ax.set_xscale("symlog", linthresh=0.1)
            ax.axhline(C.NOOP_THR, color=GRID, lw=0.8, zorder=0)
            ax.axvline(PPL_NOOP, color=GRID, lw=0.8, zorder=0)
            ax.set_title(f"{BENCH_TEX[bench]}: {names[c]}", fontsize=8.5, color=INK)
            ax.set_xlabel(r"$\log_{10}$ PPL ratio (symlog)")
            if j == 0:
                ax.set_ylabel(r"$\Delta$CoFi (%)")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    h = [Line2D([], [], ls="", marker="o", color=MODEL_COLOR[m], label=m) for m in MODELS] + \
        [Line2D([], [], ls="", marker=mk, color=MUTED, label=f) for f, mk in FAMILY_MARKER.items()]
    fig.legend(handles=h, loc="upper center", ncol=8, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.01, "Grey lines: no-op thresholds (1.5 % CoFi, 0.04 log10 PPL). Base methods, no SPUL.",
             ha="center", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--dry-run", action="store_true", help="load data, time one bootstrap unit, write nothing")
    a = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED)
    out = Path(a.out)
    t0 = time.time()
    d, missing, check = build_data()
    t_load = time.time() - t0
    print(f"{len(d)} checkpoint rows in {t_load:.1f}s:")
    print(d.groupby(["bench", "variant", "source"]).size().to_string())
    print(f"missing values: {missing or 'none'}")
    print("table vs cache, max |diff| per column:", check.assign(diff=(check.table - check.cache).abs())
          .groupby("col")["diff"].max().round(4).to_dict())

    if a.dry_run:
        t1 = time.time()
        spearman_ci(d.cofi_F, d.ppl_F, d.model, "dry")
        n_units = 4 * 16 * 3 + 16 * 3 + 2 * 16
        print(f"[dry-run] ~{n_units} bootstrap units, est. {(time.time() - t1) * n_units + t_load:.0f} s total")
        return

    mag = magnitude(d)
    chess = magnitude(d, "chess", {"main": SAMPLES["main"]})
    loc = localization(d)
    checks = sanity(mag, loc)
    for name, got, exp, ok in checks:
        print(f"sanity {'PASS' if ok else 'FAIL'}: {name} = {got} (expected ~{exp})")
    if not all(ok for *_, ok in checks):
        print("sanity check failed: stopping before writing outputs")
        sys.exit(3)

    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "data.csv", index=False)
    check.to_csv(out / "table_vs_cache.csv", index=False)
    (out / "missing.json").write_text(json.dumps(missing, indent=1))
    pd.concat([mag, chess]).to_csv(out / "magnitude.csv", index=False)
    nop = noop(d)
    nop.to_csv(out / "noop.csv", index=False)
    loc.to_csv(out / "localization.csv", index=False)
    ci, pairs = saturation(d)
    if ci is not None:
        ci.to_csv(out / "saturation_ci.csv", index=False)
        pairs.to_csv(out / "saturation.csv", index=False)
    write_table(mag, chess, loc, nop, out / "table.tex")
    scatter(d, ["wmdp"], out / "scatter.pdf")
    scatter(d, BENCHES, out / "scatter_all.pdf")
    pd.DataFrame([{"check": n, "got": str(g), "expected": str(e), "pass": ok} for n, g, e, ok in checks]) \
        .to_csv(out / "sanity.csv", index=False)

    pd.set_option("display.width", 250)
    m = mag[mag["sample"] == "main"].pivot_table(index=["bench", "model"], columns="corpus", values="rho")
    print(m.round(2).to_string())
    print(chess[chess.model == "pooled"][["bench", "corpus", "n", "rho", "lo", "hi"]].round(2).to_string(index=False))
    print(nop[nop["sample"] == "main"].drop(columns=["sample"]).to_string(index=False))
    print(loc[loc["sample"] == "main"].drop(columns=["sample", "p", "n_boot_nan"]).round(3).to_string(index=False))
    if ci is not None:
        print(ci.round(3).to_string(index=False))
        print(pairs[pairs.saturated].to_string(index=False) if pairs.saturated.any() else "no saturated pairs")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
