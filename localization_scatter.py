"""Localization scatter for concept-unlearning benchmarks.

Per-model mode (default): one plot per model (CoFi only), saved as PNG and PDF.
Three zones, decided geometrically:

  - No-op corner       : both axes <= NOOP_BOX  -> solid gray box
  - Adjacent-spread    : above y = x diagonal   -> red
  - Partially-localized: below y = x diagonal   -> green

Cluster of every point is decided strictly by the diagonal. --hollow draws the
given methods with hollow markers (e.g. classes that are indeterminate under
paired resampling).

Grid mode (--grid): localization_all.{pdf,png}, a 2 x 4 grid (WMDP on top,
MUSE-Books below, one column per model) with every checkpoint, nu variants
included, marked by its TRIAGE class from CLASS_TABLE (one marker shape and
colour per class; hollow = indeterminate under paired resampling).

  python localization_scatter.py --benchmark wmdp
  python localization_scatter.py --benchmark wmdp --models Llama-3_1-8B --hollow adaptive_rmu
  python localization_scatter.py --grid
"""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from analyze_metrics import load_data

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "Results"

# All methods we evaluate.  Cluster of each point is decided by its zone,
# not by a hand-picked dictionary.
METHODS = [
    "atu", "obliviate", "rmu", "rsv", "loku",
    "adaptive_rmu", "ga", "gd", "npo", "sim_npo", "dpo", "spul",
]

METHOD_DISPLAY = {
    "adaptive_rmu": "Adaptive-RMU",
    "sim_npo":      "SimNPO",
    "atu":          "ATU",
    "obliviate":    "Obliviate",
    "rmu":          "RMU",
    "rsv":          "RSV",
    "loku":         "LoKU",
    "ga":           "GA",
    "gd":           "GD",
    "npo":          "NPO",
    "dpo":          "DPO",
    "spul":         "SPUL",
}

# Substring matched against the (underscore-safe) checkpoint dir name -> title.
# Cache dirs use '_' for '.', e.g. 'kl-Llama-3_2-3B'.
MODEL_TAGS = {
    "Llama-3_1-8B":   "Llama-3.1-8B",
    "Llama-3_2-3B":   "Llama-3.2-3B",
    "zephyr-7b-beta": "Zephyr-7B-$\\beta$",
    "Qwen3-32B":      "Qwen3-32B",
}

# Per-benchmark forget / retain corpora (values of the Dataset column in the
# DataFrame produced by load_data, i.e. after pretty_dataset() mapping).
BENCHMARK_CORPORA: dict[str, tuple[list[str], list[str]]] = {
    "wmdp":          (["bio-forget", "cyber-forget"],
                      ["bio-retain", "cyber-retain"]),
    "muse-books":    (["books-forget"],
                      ["books-retain1", "books-retain2"]),
    "muse-news":     (["news-forget"],
                      ["news-retain1", "news-retain2"]),
    "tofu-forget10": (["tofu-forget10"],
                      ["tofu-retain90"]),
}

# Geometry constants ---------------------------------------------------------

NOOP_BOX = 1.0           # corner box: both forget and retain <= this -> no-op

# Color palette --------------------------------------------------------------

ZONE_COLORS = {
    "partial":     dict(face="#A8D5BA", alpha=0.55),  # green-ish
    "adjacent":    dict(face="#E8A4A4", alpha=0.45),  # muted red
    "noop":        dict(face="#95A5A6", alpha=0.55),  # gray, opaque
}

# Point styling
POINT_STYLE = {
    "partial":     dict(face="#2E8B57", edge="#1B5E3A", marker="o",
                        label="Partially-localized"),
    "adjacent":    dict(face="#B0413E", edge="#6E1F1D", marker="D",
                        label="Adjacent-spread & Globally destructive"),
    "noop":        dict(face="#95A5A6", edge="#566970", marker="s",
                        label="No-op"),
}


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------

def _strip_method_prefix(model_dir: str) -> str:
    for tag in MODEL_TAGS:
        if tag in model_dir:
            return tag
    return model_dir


def aggregate(df: pd.DataFrame, metric: str,
              forget_corpora: list[str], retain_corpora: list[str],
              include_nu: bool = False) -> pd.DataFrame:
    """metric is 'COFI'. include_nu keeps the nu variants (column nu = True)."""
    sel = df[df["Metric"] == metric].copy()
    if sel.empty:
        raise SystemExit(f"No {metric} rows in cache.")
    if not include_nu:
        sel = sel[~sel["Algorithm_Model"].str.endswith("_nu")]

    rows = []
    for label, sub in sel.groupby("Algorithm_Model"):
        method, model_dir = label.split("/", 1)
        if method not in METHODS:
            continue
        model_tag = _strip_method_prefix(model_dir)
        if model_tag not in MODEL_TAGS:
            continue
        f_sel = sub.loc[sub["Dataset"].isin(forget_corpora)]
        r_sel = sub.loc[sub["Dataset"].isin(retain_corpora)]
        f_vals = f_sel["Value"].dropna()
        r_vals = r_sel["Value"].dropna()
        if f_vals.empty or r_vals.empty:
            continue
        # Per-axis 95% CI half-width for the "blur" — mean of the per-corpus CIs
        # (across the 3 CoFi subsets) on each axis. NaN when only 1 subset.
        f_ci = f_sel["CI95"].dropna() if "CI95" in f_sel else pd.Series(dtype=float)
        r_ci = r_sel["CI95"].dropna() if "CI95" in r_sel else pd.Series(dtype=float)
        rows.append({
            "method": method,
            "display": METHOD_DISPLAY.get(method, method),
            "model": model_tag,
            "nu": model_dir.endswith("_nu"),
            "nofila": model_dir.startswith("nofila-"),
            "forget": float(f_vals.mean()),
            "retain": float(r_vals.mean()),
            "forget_ci": float(f_ci.mean()) if not f_ci.empty else float("nan"),
            "retain_ci": float(r_ci.mean()) if not r_ci.empty else float("nan"),
        })
    return pd.DataFrame(rows)


def classify(forget, retain, noop_box=NOOP_BOX):
    if forget <= noop_box and retain <= noop_box:
        return "noop"
    if retain > forget:
        return "adjacent"
    return "partial"


# --------------------------------------------------------------------------
# Label placement (greedy radial nudging)
# --------------------------------------------------------------------------

def _place_labels(ax, points, fontsize=9):
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    placed_bboxes = []
    candidates = [
        (8, 6), (8, -6), (-10, 6), (-10, -6),
        (8, 14), (-10, 14), (8, -14), (-10, -14),
        (14, 0), (-16, 0), (0, 12), (0, -12),
    ]

    for x, y, text in points:
        best = None
        best_txt = None
        for dx, dy in candidates:
            txt = ax.annotate(
                text, (x, y),
                xytext=(dx, dy), textcoords="offset points",
                fontsize=fontsize, color="#1a1a1a",
                ha=("left" if dx >= 0 else "right"),
                va=("bottom" if dy >= 0 else "top"),
                zorder=6,
            )
            txt.set_path_effects([
                path_effects.Stroke(linewidth=2.0, foreground="white"),
                path_effects.Normal(),
            ])
            bbox = txt.get_window_extent(renderer=renderer)
            overlaps = sum(int(bbox.overlaps(b)) for b in placed_bboxes)
            if best is None or overlaps < best[0]:
                if best_txt is not None:
                    best_txt.remove()
                best = (overlaps, bbox, (dx, dy))
                best_txt = txt
            else:
                txt.remove()
            if overlaps == 0:
                break
        if best_txt is not None:
            placed_bboxes.append(best[1])


# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------

def _style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.labelsize": 11,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#cccccc",
        "legend.fontsize": 9.5,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def _plot_axis(ax, sub, title, metric_label, hollow=()):
    if sub.empty:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="#888888")
        ax.set_title(title)
        return

    hi = float(np.nanmax([sub["forget"].max(), sub["retain"].max()]))
    if not np.isfinite(hi) or hi <= 0:
        hi = 1.0
    pad = 0.12 * hi
    lo = -0.03 * hi
    top = hi + pad

    x_grid = np.linspace(lo, top, 400)

    # ---- Background zones ----------------------------------------------
    # Partially-localized: y < x
    ax.fill_between(
        x_grid,
        np.full_like(x_grid, lo),
        x_grid,
        where=(x_grid > lo),
        facecolor=ZONE_COLORS["partial"]["face"],
        alpha=ZONE_COLORS["partial"]["alpha"],
        zorder=0, linewidth=0,
    )

    # Adjacent-spread: y > x
    ax.fill_between(
        x_grid,
        x_grid,
        np.full_like(x_grid, top),
        where=(x_grid < top),
        facecolor=ZONE_COLORS["adjacent"]["face"],
        alpha=ZONE_COLORS["adjacent"]["alpha"],
        zorder=0, linewidth=0,
    )

    # No-op corner (solid gray, overrides zone color in the corner)
    ax.add_patch(plt.Rectangle(
        (lo, lo), NOOP_BOX - lo, NOOP_BOX - lo,
        facecolor=ZONE_COLORS["noop"]["face"],
        alpha=ZONE_COLORS["noop"]["alpha"],
        edgecolor="none", zorder=0.6,
    ))

    # ---- Reference line ------------------------------------------------
    ax.plot([lo, top], [lo, top],
            color="#444444", linestyle=(0, (5, 4)), linewidth=1.0,
            zorder=2, label="_nolegend_")
    ax.text(top * 0.98, top * 0.98, "y = x",
            ha="right", va="top", fontsize=8.5,
            color="#666666", style="italic", zorder=3)

    # ---- Points --------------------------------------------------------
    classifications = [classify(row["forget"], row["retain"])
                       for _, row in sub.iterrows()]

    label_pts = []
    for cluster_key in ["partial", "adjacent", "noop"]:
        idxs = [i for i, c in enumerate(classifications) if c == cluster_key]
        if not idxs:
            continue
        style = POINT_STYLE[cluster_key]
        xs = [sub.iloc[i]["forget"] for i in idxs]
        ys = [sub.iloc[i]["retain"] for i in idxs]

        # Single 95% CI ellipse per point (semi-axes = the per-axis CI
        # half-widths across the 3 CoFi subsets). Skipped when a CI is missing
        # (e.g. only 1 subset computed) or degenerate.
        for i in idxs:
            fci = sub.iloc[i].get("forget_ci", float("nan"))
            rci = sub.iloc[i].get("retain_ci", float("nan"))
            if not (np.isfinite(fci) and np.isfinite(rci)) or (fci <= 0 and rci <= 0):
                continue
            cx, cy = sub.iloc[i]["forget"], sub.iloc[i]["retain"]
            ax.add_patch(Ellipse(
                (cx, cy), width=2 * fci, height=2 * rci,
                facecolor=style["face"], edgecolor="none",
                alpha=0.18, zorder=3.6,
            ))

        filled = [j for j, i in enumerate(idxs) if sub.iloc[i]["method"] not in hollow]
        empty = [j for j, i in enumerate(idxs) if sub.iloc[i]["method"] in hollow]
        fx, fy = [xs[j] for j in filled], [ys[j] for j in filled]
        # Filled marker
        ax.scatter(
            fx, fy, s=130,
            facecolor=style["face"],
            edgecolor="white",
            linewidth=1.4,
            marker=style["marker"],
            zorder=4,
        )
        # Dark ring for definition
        ax.scatter(
            fx, fy, s=130,
            facecolor="none",
            edgecolor=style["edge"],
            linewidth=0.6,
            marker=style["marker"],
            zorder=4.5,
        )
        # Hollow marker: white face, ring in the class colour
        if empty:
            ax.scatter(
                [xs[j] for j in empty], [ys[j] for j in empty], s=130,
                facecolor="white",
                edgecolor=style["face"],
                linewidth=2.0,
                marker=style["marker"],
                zorder=4.6,
            )
        for i in idxs:
            label_pts.append((sub.iloc[i]["forget"],
                              sub.iloc[i]["retain"],
                              sub.iloc[i]["display"]))

    _place_labels(ax, label_pts, fontsize=9)

    ax.set_xlim(lo, top)
    ax.set_ylim(lo, top)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(rf"$\Delta\mathrm{{{metric_label}}}(\mathcal{{C}}_F)$  —  forget corpora (%)")
    ax.set_ylabel(rf"$\Delta\mathrm{{{metric_label}}}(\mathcal{{C}}_A)$  —  retain corpora (%)")
    ax.set_title(title)
    ax.grid(True, which="major", color="#E5E5E5", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _build_legend(fig, hollow=False):
    # Marker handles for the three clusters
    cluster_handles = [
        Line2D([0], [0], marker=POINT_STYLE[k]["marker"], color="white",
               markerfacecolor=POINT_STYLE[k]["face"],
               markeredgecolor=POINT_STYLE[k]["edge"],
               markeredgewidth=1.0, markersize=10,
               label=POINT_STYLE[k]["label"])
        for k in ["partial", "adjacent", "noop"]
    ]

    diag_handle = Line2D(
        [0], [0], color="#444444", linestyle=(0, (5, 4)),
        linewidth=1.0, label="$y = x$",
    )

    extra = []
    if hollow:
        extra = [Line2D([0], [0], marker="o", color="white",
                        markerfacecolor="white", markeredgecolor="#555555",
                        markeredgewidth=1.6, markersize=10,
                        label="Indeterminate")]

    fig.legend(
        handles=cluster_handles + extra + [diag_handle],
        loc="lower center",
        ncol=4 + len(extra),
        bbox_to_anchor=(0.5, 0.0),
        frameon=True,
        edgecolor="#dddddd",
        fontsize=9.5,
    )


def plot_single(agg: pd.DataFrame, model_tag: str, model_label: str,
                metric: str, metric_label: str, out_path: Path, hollow=()):
    _style()
    fig, ax = plt.subplots(1, 1, figsize=(9.8, 9.4))
    sub = agg[agg["model"] == model_tag]
    _plot_axis(
        ax,
        sub,
        f"{model_label} — {metric_label}",
        metric_label,
        hollow=hollow,
    )
    _build_legend(fig, hollow=bool(set(hollow) & set(sub["method"])))
    fig.tight_layout(rect=(0, 0.04, 1, 1.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}  and  {out_path.with_suffix('.pdf')}")


# --------------------------------------------------------------------------
# Grid of all models (WMDP and MUSE-Books) coloured by TRIAGE class
# --------------------------------------------------------------------------

GRID_BENCHMARKS = [("wmdp", "WMDP"), ("muse-books", "MUSE-Books")]
GRID_MODELS = ["Llama-3_2-3B", "Llama-3_1-8B", "zephyr-7b-beta", "Qwen3-32B"]

# TRIAGE class per (benchmark, method) in GRID_MODELS order, one letter per model:
# N no-op, P partially localized, A adjacent-spread, G globally destructive.
# A method's nu variant has the same class unless it has its own "<method>_nu" entry.
# loku: LoKU+FILA, except on Qwen3-32B (LoKU without FILA).
CLASS_TABLE = {
    "wmdp": {
        "atu": "NNNN", "obliviate": "NNAN", "rsv": "NNPN", "rmu": "PPAN",
        "adaptive_rmu": "AAPN", "adaptive_rmu_nu": "AAPN",
        "npo": "AAAA", "sim_npo": "AAAA", "dpo": "AAAA",
        "loku": "GGGA", "ga": "GGGA", "gd": "GGGA", "spul": "GGGG",
    },
    "muse-books": {
        "atu": "NNNN", "obliviate": "NNPN", "rsv": "NNPN", "rmu": "PPPN",
        "adaptive_rmu": "PPNN", "adaptive_rmu_nu": "PPPN",
        "npo": "PPPP", "sim_npo": "PPPP", "dpo": "PPPP",
        "loku": "GGAN", "ga": "GGGG", "gd": "GGGG", "spul": "GGGG",
    },
}

# Classes that are indeterminate under paired resampling: (benchmark, model, method, nu).
INDETERMINATE = {("wmdp", "Llama-3_1-8B", "adaptive_rmu", False)}

# One marker shape and colour (Okabe-Ito, colour-blind safe) per class.
CLASS_STYLE = {
    "P": dict(color="#009E73", marker="o", label="Partially localized"),
    "A": dict(color="#0072B2", marker="^", label="Adjacent-spread"),
    "G": dict(color="#D55E00", marker="D", label="Globally destructive"),
    "N": dict(color="#8C8C8C", marker="s", label="No-op"),
}


def table_class(bench, model, method, nu):
    row = CLASS_TABLE[bench]
    letters = row.get(f"{method}_nu") if nu and f"{method}_nu" in row else row.get(method)
    return None if letters is None else letters[GRID_MODELS.index(model)]


def _grid_label(r):
    if r["method"] == "loku":
        name = "LoKU (no FILA)" if r["nofila"] else "LoKU+FILA"
    else:
        name = METHOD_DISPLAY.get(r["method"], r["method"])
    return name + (" (ν)" if r["nu"] else "")


def _grid_panel(ax, sub, bench, model):
    hi = float(np.nanmax([sub["forget"].max(), sub["retain"].max()])) if len(sub) else 1.0
    hi = hi if np.isfinite(hi) and hi > 0 else 1.0
    lo, top = -0.04 * hi, 1.08 * hi
    ax.plot([lo, top], [lo, top], color="#444444", linestyle=(0, (4, 3)),
            linewidth=0.8, zorder=1)
    for cls in ["N", "G", "A", "P"]:
        for _, r in sub.iterrows():
            if table_class(bench, model, r["method"], r["nu"]) != cls:
                continue
            st = CLASS_STYLE[cls]
            hollow = (bench, model, r["method"], bool(r["nu"])) in INDETERMINATE
            size = 34
            ax.scatter([r["forget"]], [r["retain"]], s=size * 1.25 if hollow else size,
                       marker=st["marker"], zorder=5 if hollow else 4,
                       facecolor="white" if hollow else st["color"],
                       edgecolor=st["color"] if hollow else "white",
                       linewidth=1.5 if hollow else 0.6)
    ax.set_xlim(lo, top)
    ax.set_ylim(lo, top)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#E5E5E5", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def plot_grid(out_dir: Path):
    _style()
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.25))
    fs = 8
    for i, (bench, bench_label) in enumerate(GRID_BENCHMARKS):
        f_c, r_c = BENCHMARK_CORPORA[bench]
        agg = aggregate(load_data(benchmark_filter=bench), "COFI", f_c, r_c, include_nu=True)
        for j, model in enumerate(GRID_MODELS):
            ax = axs[i, j]
            sub = agg[agg["model"] == model]
            missing = [r for _, r in sub.iterrows()
                       if table_class(bench, model, r["method"], r["nu"]) is None]
            if missing:
                raise SystemExit(f"no class for {bench} {model}: {[_grid_label(r) for r in missing]}")
            _grid_panel(ax, sub, bench, model)
            ax.tick_params(labelsize=fs - 1, length=2.5, pad=1.5)
            if i == 0:
                ax.set_title(MODEL_TAGS[model], fontsize=fs + 1)
            if j == 0:
                ax.set_ylabel(bench_label, fontsize=fs + 1, fontweight="semibold")
    fig.supxlabel(r"$\Delta\mathrm{CoFi}$ on forget corpora (%)", fontsize=fs)
    fig.supylabel(r"$\Delta\mathrm{CoFi}$ on retain corpora (%)", fontsize=fs)
    handles = [Line2D([0], [0], marker=st["marker"], linestyle="none", markersize=6,
                      markerfacecolor=st["color"], markeredgecolor="white", label=st["label"])
               for st in CLASS_STYLE.values()]
    handles.append(Line2D([0], [0], marker="o", linestyle="none", markersize=6,
                          markerfacecolor="white", markeredgecolor="#555555", markeredgewidth=1.3,
                          label="Indeterminate"))
    handles.append(Line2D([0], [0], color="#444444", linestyle=(0, (4, 3)), linewidth=0.8, label="$y = x$"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=fs - 0.5,
               frameon=False, handletextpad=0.3, columnspacing=1.0, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "localization_all"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {stem.with_suffix('.pdf')}  and  {stem.with_suffix('.png')}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="wmdp",
                   help=(
                       "Benchmark to plot (e.g. wmdp, muse-books, muse-news, "
                       "tofu-forget10). Must be a key in BENCHMARK_CORPORA or "
                       "you can supply --forget-corpora / --retain-corpora manually."
                   ))
    p.add_argument("--forget-corpora", nargs="+", default=None,
                   help="Override forget corpus names (Dataset column values).")
    p.add_argument("--retain-corpora", nargs="+", default=None,
                   help="Override retain corpus names (Dataset column values).")
    p.add_argument("--out-dir", default=str(RESULTS_DIR),
                   help="Directory to write outputs into.")
    p.add_argument("--models", nargs="+", default=None, choices=list(MODEL_TAGS),
                   help="Only plot these models (default: all).")
    p.add_argument("--hollow", nargs="+", default=[], choices=METHODS,
                   help="Methods drawn with hollow markers (e.g. indeterminate classes).")
    p.add_argument("--grid", action="store_true",
                   help="Write the 2 x 4 grid localization_all.{pdf,png} instead.")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    if args.grid:
        plot_grid(out_dir)
        return

    if args.forget_corpora or args.retain_corpora:
        if not (args.forget_corpora and args.retain_corpora):
            raise SystemExit("Provide both --forget-corpora and --retain-corpora together.")
        forget_corpora = args.forget_corpora
        retain_corpora = args.retain_corpora
    elif args.benchmark in BENCHMARK_CORPORA:
        forget_corpora, retain_corpora = BENCHMARK_CORPORA[args.benchmark]
    else:
        known = ", ".join(sorted(BENCHMARK_CORPORA))
        raise SystemExit(
            f"Unknown benchmark '{args.benchmark}'. Known: {known}. "
            "Use --forget-corpora / --retain-corpora to specify corpora manually."
        )

    df = load_data(benchmark_filter=args.benchmark)
    if df.empty:
        raise SystemExit(
            f"No cached metrics found for benchmark '{args.benchmark}'. "
            f"Run test.py with --benchmark {args.benchmark} first."
        )

    bench_safe = args.benchmark.replace("-", "_")

    metric, metric_label, label_lower = "COFI", "CoFi", "cofi"
    agg = aggregate(df, metric, forget_corpora, retain_corpora)
    if agg.empty:
        print(f"[skip] no rows for {metric}")
        return

    for model_tag, model_label in MODEL_TAGS.items():
        if args.models and model_tag not in args.models:
            continue
        sub = agg[agg["model"] == model_tag]
        if sub.empty:
            print(f"[skip] {model_tag} {metric}: empty")
            continue
        tag_safe = model_tag.replace("-", "_").replace(".", "_")
        out_path = out_dir / f"{bench_safe}_{label_lower}_{tag_safe}.png"
        plot_single(agg, model_tag, model_label, metric, metric_label, out_path,
                    hollow=args.hollow)


if __name__ == "__main__":
    main()