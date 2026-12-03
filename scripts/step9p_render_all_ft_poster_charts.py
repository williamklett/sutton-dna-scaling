"""Step 9P (Local): Render All 4 Poster & Integration Charts in FT-Inspired Editorial Style
(Warm off-white canvas #fff1e0, Georgia editorial serif titles, clean sans labels,
muted dotted gridlines #c9c1b6, left-aligned headline/subtitle/source, direct labels)
while preserving our exact color palette (#0F4C81 navy, #0D9488 teal, #EA580C orange,
#7C3AED violet, #BE123C crimson, #D97706 amber, #64748B slate).

Outputs (both in results/ and artifact dir):
  1. poster_chart1_hero_scaling.png         (+ fig_published_vs_sae_scaling.png)
  2. poster_chart2_sutton_finemapping.png   (+ or_gate_prospective494_chart.png)
  3. poster_chart3_hd_variant_recovery.png  (Panel A: HD LD-block recovery, NO Dense L2;
                                             Panel B: Matched-FPR curve — Pure SUTTON vs Pure SuSiE vs SUTTON+SuSiE)
  4. integration_fuma_sutton_fpr_fnr.png    (FUMA 2022 / FUMA 2025 + Pure SUTTON ONLY — no SuSiE!)
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")

# FT-inspired editorial structural tokens on pure white poster canvas
FT_BG = "#ffffff"
FT_TEXT = "#1f2428"
FT_MUTED = "#5a626a"
FT_GRID = "#d6dbe0"
FT_AXIS = "#94a3b8"
FT_NEUTRAL = "#cbd5e1"
FT_CARD_BG = "#f8fafc"
TITLE_FONT = "Georgia"
BODY_FONT = "DejaVu Sans"

# Preserved exact data palette
C_NAVY = "#0F4C81"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_VIOLET = "#7C3AED"
C_BLUE = "#3B82F6"
C_CRIMSON = "#BE123C"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_CADD = "#B45309"
C_SLATE = "#64748B"


def setup_rc():
    plt.rcParams.update({
        "figure.facecolor": FT_BG,
        "axes.facecolor": FT_BG,
        "savefig.facecolor": FT_BG,
        "font.family": BODY_FONT,
        "font.size": 10.0,
        "text.color": FT_TEXT,
        "axes.labelcolor": FT_TEXT,
        "xtick.color": FT_MUTED,
        "ytick.color": FT_TEXT,
        "axes.edgecolor": FT_AXIS,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def style_ft_axes(ax, grid_axis="y"):
    ax.set_facecolor(FT_BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(FT_AXIS)
    ax.spines["bottom"].set_color(FT_AXIS)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(axis="both", which="both", length=3.5, width=0.8, color=FT_AXIS, labelsize=9.3)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=FT_GRID, linewidth=0.85, linestyle=(0, (1.5, 3.0)))


def add_ft_chrome(fig, title, subtitle, source, *, left=0.055, top=0.965, bottom=0.022):
    fig.text(left, top, title, ha="left", va="top", fontsize=15.0, fontweight="bold",
             color=FT_TEXT, fontfamily=TITLE_FONT)
    fig.text(left, top - 0.052, subtitle, ha="left", va="top", fontsize=10.2,
             color=FT_MUTED, fontfamily=BODY_FONT)
    fig.text(left, bottom, source, ha="left", va="bottom", fontsize=8.3,
             color=FT_MUTED, fontfamily=BODY_FONT)


def save_ft(fig, paths):
    for p in paths:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=240, bbox_inches="tight", facecolor=FT_BG, edgecolor="none")
    plt.close(fig)


def ols_with_ci(lx, y, lx_grid):
    n = len(lx)
    res = stats.linregress(lx, y)
    y_hat = res.intercept + res.slope * lx_grid
    resid = y - (res.intercept + res.slope * lx)
    s_err = np.sqrt(np.sum(resid ** 2) / max(n - 2, 1))
    t_val = stats.t.ppf(0.975, max(n - 2, 1))
    lx_m = np.mean(lx)
    sxx = np.sum((lx - lx_m) ** 2)
    ci = t_val * s_err * np.sqrt(1.0 / n + ((lx_grid - lx_m) ** 2) / max(sxx, 1e-12))
    return res, y_hat, y_hat - ci, y_hat + ci


def fmt_p(p):
    if p < 0.0005:
        return "p<5e-4"
    if p < 0.001:
        return "p<1e-3"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


# ==============================================================================
# CHART 1: PUBLISHED BENCHMARKS VS DISENTANGLED SUTTON SAE SCALING
# ==============================================================================
def render_chart1():
    setup_rc()
    sc_dir = BASE / "results/scaling_law"
    df = pd.read_csv(sc_dir / "multifamily_scaling_summary.tsv", sep="\t")
    ms = df[df["multi_species"]].copy()

    tg_pub_flops = {
        "NucleotideTransformer": 4.50e21,
        "evo2_1b_base":          6.00e21,
        "AIDO.DNA":              1.72e22,
        "evo2_7b":               1.68e23,
        "evo2_40b":              2.232e24,
    }
    tg_pub_labels = {
        "NucleotideTransformer": ("NT-v1 2.5B",   (-10,   2), "right",  "center"),
        "evo2_1b_base":          ("Evo 2 1B",     (  0, -14), "center", "top"),
        "AIDO.DNA":              ("AIDO.DNA 7B",  (  8,   8), "left",   "bottom"),
        "evo2_7b":               ("Evo 2 7B",     (  8,   8), "left",   "bottom"),
        "evo2_40b":              ("Evo 2 40B",    ( -4, -14), "center", "top"),
    }
    fam_style = {
        "Evo 2 (Causal 1-bp)":      {"color": C_NAVY,   "marker": "o", "s": 96,  "short": "Evo 2 (1-bp StripedHyena2)"},
        "Carbon (Causal 6-mer)":    {"color": C_ORANGE, "marker": "P", "s": 108, "short": "Carbon (6-mer Llama + FNS)"},
        "GENERator (Causal 6-mer)": {"color": C_VIOLET, "marker": "D", "s": 78,  "short": "GENERator (6-mer Llama)"},
        "NT (Masked 6-mer)":        {"color": C_TEAL,   "marker": "s", "s": 80,  "short": "NT-v1/v2 (6-mer Masked)"},
    }

    tg_pub = pd.read_csv(sc_dir / "traitgym_official_preds/traitgym_official_on_4200_and_full.tsv", sep="\t")
    tg_pub = tg_pub[tg_pub["tg_model"].isin(tg_pub_flops.keys())].copy()
    tg_pub["flops"] = tg_pub["tg_model"].map(tg_pub_flops)
    tg_pub["log10_flops"] = np.log10(tg_pub["flops"])

    sup = tg_pub[tg_pub["readout"] == "Sup_LogReg"].sort_values("flops")
    emb = tg_pub[tg_pub["readout"] == "Emb_L2"].sort_values("flops")
    llr = tg_pub[tg_pub["readout"] == "absLLR"].sort_values("flops")

    res_sup = stats.linregress(sup["log10_flops"], sup["roc_4200"])
    res_emb = stats.linregress(emb["log10_flops"], emb["roc_4200"])
    res_d2  = stats.linregress(ms["log10_flops"], ms["d2_roc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.6), sharey=True)

    xmin = ms["flops"].min() * 0.42
    xmax = ms["flops"].max() * 5.2
    ylim = (0.44, 0.682)

    lx_grid_all = np.linspace(np.log10(ms["flops"].min()), np.log10(ms["flops"].max()), 120)
    x_grid_all = 10.0 ** lx_grid_all
    lx_grid_pub = np.linspace(np.log10(sup["flops"].min()), np.log10(sup["flops"].max()), 80)
    x_grid_pub = 10.0 ** lx_grid_pub

    for ax, ttl, sub, show_y in [
        (ax1, "A. Published benchmark readouts (entangled)", "Official TraitGym predictions · No positive scaling", True),
        (ax2, "B. Disentangled residual stream (SUTTON SAE)", "Same benchmark & axes · Scaling emerges with 0 GWAS labels", False),
    ]:
        style_ft_axes(ax, grid_axis="y")
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Pretraining compute, C ≈ 6·N·D (FLOPs)", fontsize=9.8, color=FT_TEXT, labelpad=6)
        if show_y:
            ax.set_ylabel("Sealed TraitGym AUROC (100% non-coding)", fontsize=9.8, color=FT_TEXT)
        ax.set_title(f"{ttl}\n{sub}", loc="left", fontsize=10.8, fontweight="bold",
                     color=FT_TEXT, pad=9, linespacing=1.28)

    # Panel A
    ax1.axhline(0.50, color=FT_AXIS, lw=1.0, zorder=1)
    ax1.axhline(0.6174, color=C_CADD, lw=1.1, ls=":", alpha=0.80, zorder=1)
    ax1.text(xmax * 0.88, 0.6174 + 0.0028, "CADD v1.7", ha="right", va="bottom",
             fontsize=8.5, color=C_CADD, fontweight="bold")

    _, yh_sup, lo_sup, hi_sup = ols_with_ci(sup["log10_flops"].values, sup["roc_4200"].values, lx_grid_pub)
    ax1.fill_between(x_grid_pub, lo_sup, hi_sup, color=C_CRIMSON, alpha=0.11, lw=0, zorder=2)
    ax1.plot(x_grid_pub, yh_sup, color=C_CRIMSON, lw=2.2, ls="--", alpha=0.90, zorder=4)
    ax1.scatter(sup["flops"], sup["roc_4200"], s=92, c=C_CRIMSON, marker="s",
                edgecolors=FT_BG, linewidths=1.1, zorder=7)
    for _, row in sup.iterrows():
        lbl, (dx, dy), ha, va = tg_pub_labels[row["tg_model"]]
        ax1.annotate(lbl, (row["flops"], row["roc_4200"]),
                     xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=8.3, color="#881337", fontweight="bold")

    ax1.scatter(ms["flops"], ms["d2_roc"], s=42, c=C_RED, marker="x", alpha=0.55, linewidths=1.35, zorder=3)
    ax1.scatter(emb["flops"], emb["roc_4200"], s=68, c=C_RED, marker="x", alpha=0.95, linewidths=1.8, zorder=5)
    evo_d2 = ms[ms["tag"].isin(["evo2_1b_base", "evo2_7b_base", "evo2_20b_40b"])].sort_values("flops")
    ax1.plot(evo_d2["flops"], evo_d2["d2_roc"], color=C_RED, lw=1.4, ls=":", alpha=0.70, zorder=3)

    ax1.scatter(ms["flops"], ms["llr_roc"], s=34, c=C_SLATE, marker="^", alpha=0.65, zorder=3)
    ax1.scatter(llr["flops"], llr["roc_4200"], s=44, c="#475569", marker="^", alpha=0.90, zorder=4)

    ax1.text(xmin * 1.45, 0.548, "Dense embeddings L2 (no SAE)\nflat cross-family · negative in Evo 2",
             fontsize=8.2, color=C_RED, fontweight="bold", va="bottom", linespacing=1.2)
    ax1.text(xmax * 0.88, 0.452, "Raw LM absLLR (≤ 0.50 chance)", ha="right", va="bottom",
             fontsize=8.3, color=FT_MUTED, fontweight="bold")
    ax1.text(0.03, 0.955,
             f"Published Sup. LogReg (GWAS-trained): r = {res_sup.rvalue:+.2f}, p = {res_sup.pvalue:.3f}\n"
             f"Published Dense L2: r = {res_emb.rvalue:+.2f} (n.s.) · All-14 Dense L2: p = {res_d2.pvalue:.2f}",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.3, color=FT_TEXT, linespacing=1.35)

    # Panel B
    ax2.axhline(0.50, color=FT_AXIS, lw=1.0, zorder=1)
    ax2.axhline(0.6174, color=C_CADD, lw=1.1, ls=":", alpha=0.80, zorder=1)
    ax2.text(xmin * 1.35, 0.6174 + 0.0028, "CADD v1.7", ha="left", va="bottom",
             fontsize=8.5, color=C_CADD, fontweight="bold")

    ax2.plot(sup["flops"], sup["roc_4200"], color=C_CRIMSON, lw=1.5, ls="--", alpha=0.45, zorder=3)
    ax2.scatter(sup["flops"], sup["roc_4200"], s=44, c=C_CRIMSON, marker="s", alpha=0.42,
                edgecolors=FT_BG, linewidths=0.7, zorder=4)
    ax2.text(5.2e21, 0.583, "Published Sup. LogReg\n(GWAS-trained)", ha="right", va="top",
             fontsize=8.1, color="#9F1239", alpha=0.82, linespacing=1.15)

    res_s, yh_s, lo_s, hi_s = ols_with_ci(ms["log10_flops"].values, ms["sut_roc"].values, lx_grid_all)
    ax2.fill_between(x_grid_all, lo_s, hi_s, color=C_NAVY, alpha=0.12, lw=0, zorder=2)
    ax2.plot(x_grid_all, yh_s, color=FT_TEXT, lw=2.2, ls="-", alpha=0.88, zorder=5)

    evo_s = ms[ms["family"] == "Evo 2 (Causal 1-bp)"].sort_values("flops")
    res_evo = stats.linregress(evo_s["log10_flops"], evo_s["sut_roc"])
    ax2.plot(evo_s["flops"], evo_s["sut_roc"], color=C_NAVY, lw=1.8, alpha=0.72, zorder=6)

    for fam, st in fam_style.items():
        sf = ms[ms["family"] == fam]
        ax2.errorbar(sf["flops"], sf["sut_roc"], yerr=sf["sut_rse"], fmt="none",
                     ecolor=st["color"], elinewidth=1.0, capsize=0, alpha=0.35, zorder=6)
        ax2.scatter(sf["flops"], sf["sut_roc"], s=st["s"], c=st["color"], marker=st["marker"],
                    edgecolors=FT_BG, linewidths=1.1, zorder=8)

    x40 = 2.232e24
    y40_pub = float(sup[sup["tg_model"] == "evo2_40b"]["roc_4200"].iloc[0])
    y40_sut = float(ms[ms["tag"] == "evo2_20b_40b"]["sut_roc"].iloc[0])
    ax2.annotate("", xy=(x40, y40_sut - 0.004), xytext=(x40, y40_pub + 0.004),
                 arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=2.0, mutation_scale=13), zorder=9)
    ax2.text(x40 * 0.72, 0.594, f"+{y40_sut - y40_pub:.3f} AUROC\nvs. Sup. LogReg\n(p < 0.0005, 0 GWAS)",
             ha="right", va="center", fontsize=8.3, fontweight="bold", color=C_NAVY, linespacing=1.18)

    ax2.scatter(ms["flops"], ms["llr_roc"], s=24, c=C_SLATE, marker="^", alpha=0.45, zorder=2)
    ax2.text(xmax * 0.88, 0.452, "Raw LM absLLR (all 14 models ≤ 0.50)", ha="right", va="bottom",
             fontsize=8.2, color=FT_MUTED, fontweight="bold")
    ax2.text(0.03, 0.955,
             f"SUTTON SAE (14 models, 4 arch): R² = {res_s.rvalue**2:.2f} (r = {res_s.rvalue:+.2f}, p = {res_s.pvalue:.1e}, {res_s.slope:+.3f}/dec)\n"
             f"Evo 2 1B → 20B* paired bootstrap: +0.024 ALL AUROC (p = 0.001) · +0.036 Enhancers (p = 0.017)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.3, color=FT_TEXT, linespacing=1.35)

    handles = [
        Line2D([0], [0], marker="s", color=C_CRIMSON, lw=1.8, ls="--", markerfacecolor=C_CRIMSON, markersize=7.2, label="Published Sup. LogReg (GWAS)"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor=C_RED, markersize=7.2, markeredgewidth=1.6, label="Dense L2 (no SAE)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_SLATE, markersize=6.8, label="Raw LM absLLR"),
        Line2D([0], [0], color=FT_TEXT, lw=2.2, label="SUTTON fit (95% CI)"),
    ] + [
        Line2D([0], [0], marker=st["marker"], color="none", markerfacecolor=st["color"], markersize=8.0, label=st["short"])
        for st in fam_style.values()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.052, 0.872), ncol=4,
               frameon=False, fontsize=8.6, columnspacing=1.3, handletextpad=0.45)

    add_ft_chrome(
        fig,
        "Scaling laws emerge in human genetics once DNA LM representations are disentangled",
        "Sealed TraitGym AUROC on N = 4,200 non-coding complex-trait SNVs (unseen even chromosomes) vs. pretraining compute C ≈ 6·N·D",
        "Source: Official songlab/TraitGym published predictions (Panel A) and frozen mid-layer SAE SUTTON readouts across 14 multi-species checkpoints (Panel B). *Evo 2 20B = block 19 (~20B active) of Evo 2 40B. Error bars = ±1 cluster-bootstrap SE.",
        left=0.055, top=0.968, bottom=0.015,
    )
    fig.subplots_adjust(left=0.068, right=0.975, top=0.700, bottom=0.145, wspace=0.07)

    save_ft(fig, [
        sc_dir / "fig_published_vs_sae_scaling.png",
        ART_DIR / "fig_published_vs_sae_scaling.png",
        ART_DIR / "poster_chart1_hero_scaling.png",
    ])
    print("[saved] Chart 1 (FT editorial)")


# ==============================================================================
# CHART 2: SUTTON 20B VS PUBLISHED FINE-MAPPING PRIORS & COMBINATIONS (494 LOCI)
# ==============================================================================
def render_chart2():
    setup_rc()
    eval_dir = BASE / "results/prospective_500/eval_prereg"
    df_m = pd.read_csv(eval_dir / "or_gate_master_table_p500.tsv", sep="\t")
    df_h = pd.read_csv(eval_dir / "or_gate_head_to_head_p500.tsv", sep="\t")

    label_map = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]":      "AlphaGenome AVI + SUTTON*",
        "PolyFun BLF + 20B Bayes-OR [PH]":          "PolyFun BLF + SUTTON*",
        "CADD v1.7 + 20B Bayes-OR [PH]":            "CADD v1.7 + SUTTON*",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":         "Borzoi-SNIFF + SUTTON*",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]":  "SUTTON (Evo 2 20B SAE)*",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]":    "SUTTON NC track (pre-reg)",
        "AlphaGenome AVI (Phred linear)":           "AlphaGenome AVI",
        "PolyFun Baseline-LF (187 ann)":            "PolyFun BLF (187 ann)",
        "Borzoi-SNIFF (BLF+Borzoi-102)":            "Borzoi-SNIFF",
        "CADD v1.7 PHRED (linear)":                 "CADD v1.7",
        "AlphaMissense (0-fill)":                   "AlphaMissense",
        "20B Dense L2 (no SAE)":                    "Evo 2 20B Dense L2 (no SAE)",
    }
    keep_order = list(label_map.keys())
    df_p = df_m.set_index("model").loc[keep_order].reset_index()

    cat_color = {
        "Combo":         C_TEAL,
        "Ours (OR)":     C_NAVY,
        "Ours (PREREG)": C_BLUE,
        "Baseline":      C_SLATE,
        "Ablation":      FT_NEUTRAL,
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6, 8.2), sharey=True,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.07}
    )

    y_pos = np.arange(len(df_p))[::-1]
    colors = [cat_color[c] for c in df_p["cat"]]
    labels = [label_map[m] for m in df_p["model"]]

    # Panel A
    style_ft_axes(ax1, grid_axis="x")
    ax1.barh(y_pos, df_p["elbo_all"].values, color=colors, edgecolor="none", height=0.66)
    ax1.axvline(0.0, color=FT_TEXT, lw=1.0)
    ax1.axhline(y_pos[3] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax1.axhline(y_pos[5] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax1.set_xlim(-2.0, 92.0)

    for y_i, row in zip(y_pos, df_p.itertuples()):
        txt = f"{row.elbo_all:+.1f}  (NC {row.elbo_nc:+.1f} | CD {row.elbo_cd:+.1f}, {fmt_p(row.p_elbo_perm)})"
        is_hi = row.cat in ("Ours (OR)", "Combo")
        ax1.text(max(row.elbo_all, 0.0) + 1.0, y_i, txt, va="center", ha="left", fontsize=8.7,
                 color=FT_TEXT if is_hi else FT_MUTED, fontweight="bold" if is_hi else "normal")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.8)
    for tick, cat in zip(ax1.get_yticklabels(), df_p["cat"]):
        if cat in ("Ours (OR)", "Combo"):
            tick.set_fontweight("bold")
            tick.set_color(FT_TEXT)
        else:
            tick.set_color(FT_MUTED)
    ax1.set_xlabel("Held-out 5-fold LODO EB-SuSiE ΔELBO vs. uniform (nats)", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax1.set_title("A. Prospective fine-mapping gain (494 loci, 29 diseases)", loc="left",
                  fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    # Panel B
    style_ft_axes(ax2, grid_axis="x")
    ax2.barh(y_pos, df_p["roc_all"].values - 0.5, left=0.5, color=colors, edgecolor="none", height=0.66)
    ax2.errorbar(df_p["roc_all"].values, y_pos, xerr=1.96 * df_p["roc_se"].values,
                 fmt="none", ecolor=FT_TEXT, elinewidth=1.05, capsize=2.5, zorder=5)
    ax2.axvline(0.5, color=FT_TEXT, lw=1.0)
    ax2.axhline(y_pos[3] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax2.axhline(y_pos[5] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax2.set_xlim(0.465, 0.775)

    h_map = df_h.set_index("comparison").to_dict("index")
    combo_p_key = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]": "Combo: AVI + OR       vs AVI (lin)",
        "PolyFun BLF + 20B Bayes-OR [PH]":     "Combo: PolyFun + OR   vs PolyFun BLF",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":    "Combo: SNIFF + OR     vs Borzoi-SNIFF",
        "CADD v1.7 + 20B Bayes-OR [PH]":       "Combo: CADD + OR      vs CADD v1.7",
    }
    for y_i, row in zip(y_pos, df_p.itertuples()):
        is_hi = row.cat in ("Ours (OR)", "Combo")
        if row.model in combo_p_key:
            hr = h_map[combo_p_key[row.model]]
            txt = f"{row.roc_all:.3f}  (Δ{hr['dROC']:+.3f} vs base, {fmt_p(hr['p_roc'])})"
        else:
            txt = f"{row.roc_all:.3f}  (NC {row.roc_nc:.3f} | CD {row.roc_cd:.3f})"
        x_t = max(row.roc_all + 1.96 * row.roc_se, row.roc_all) + 0.0045
        ax2.text(x_t, y_i, txt, va="center", ha="left", fontsize=8.6,
                 color=FT_TEXT if is_hi else FT_MUTED, fontweight="bold" if is_hi else "normal")

    ax2.set_xlabel("Sequence-only AUROC (324 causal / 18,389 SNVs, 95% cluster CI)", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax2.set_title("B. Sequence-only causal ranking & orthogonality gain", loc="left",
                  fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    leg_handles = [
        Patch(facecolor=C_TEAL, label="Baseline + SUTTON combo"),
        Patch(facecolor=C_NAVY, label="SUTTON (Evo 2 20B SAE, 0 GWAS)"),
        Patch(facecolor=C_BLUE, label="SUTTON NC track (pre-reg)"),
        Patch(facecolor=C_SLATE, label="Published baselines"),
        Patch(facecolor=FT_NEUTRAL, label="Dense L2 ablation (no SAE)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.875), ncol=5,
               frameon=False, fontsize=9.0, columnspacing=1.2)

    add_ft_chrome(
        fig,
        "SUTTON matches supervised fine-mapping priors solo and boosts every baseline in combination",
        "Held-out 5-fold LODO EB-SuSiE ΔELBO (nats) and sequence-only causal ranking across 494 strictly 0-shot even-chromosome disease loci",
        "Note: *SUTTON combines pre-registered odd-chr coding + non-coding SAE tracks via Bayesian-OR (w_cd=0.05, 0 GWAS labels); +42.4 nats all 494 (+35.0 excl. 1 multi-mode Melanoma locus). Panel B ΔAUROC: 2,000 cluster bootstraps.",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.19, right=0.975, top=0.79, bottom=0.115, wspace=0.07)

    save_ft(fig, [
        eval_dir / "poster_chart2_sutton_finemapping.png",
        eval_dir / "or_gate_prospective494_chart.png",
        ART_DIR / "poster_chart2_sutton_finemapping.png",
        ART_DIR / "or_gate_prospective494_chart.png",
    ])
    print("[saved] Chart 2 (FT editorial)")


# ==============================================================================
# CHART 3: HD KNOWN-VARIANT RECOVERY + MATCHED-FPR CURVE (PURE SUTTON VS SUSIE)
# ==============================================================================
def render_chart3():
    setup_rc()
    res_dir = BASE / "results"
    bench = pd.read_csv(res_dir / "step1_benchmarks_inventory.tsv", sep="\t")
    vdf = pd.read_csv(res_dir / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    hd_ext = pd.read_csv(res_dir / "hd_snvs_with_external_baselines.tsv", sep="\t")

    pretty_names = {
        "rs150393409": "FAN1 R507H (missense)",
        "rs151322829": "FAN1 R377W (missense)",
        "rs145821638": "LIG1 K845N (missense)",
        "rs3512":      "FAN1 rs3512 (3' UTR · miR-124)",
        "rs118089305": "FAN1 rs118089305 (splice)",
        "rs1799977":   "MLH1 I219V (missense)",
        "rs1650697":   "MSH3 I79V (missense/splice)",
        "rs1805326":   "PMS2 rs1805326 (splice)",
        "rs1805321":   "PMS2 P470S (missense)",
        "rs62456182":  "PMS2 Y241C (missense)",
        "rs1037699":   "RRM2B A26T (missense · even chr8)",
        "rs10831519":  "CCDC82 Q327R (missense)",
    }

    def rk(df_g, col, v0):
        vals = df_g[col].values.astype(float)
        valid = vals[~np.isnan(vals)]
        r = 1.0 + np.sum(valid > v0) + 0.5 * (np.sum(valid == v0) - 1.0)
        return float(r), len(valid)

    m = hd_ext[["variant_id", "rsid", "locus_id", "ld_cluster_r2_02"]].rename(
        columns={"ld_cluster_r2_02": "ld_cluster"}
    ).copy()
    m = m.merge(
        vdf[["variant_id", "sutton_raw", "avi_phred"]].drop_duplicates("variant_id"),
        on="variant_id", how="left"
    )

    rows = []
    for b in bench.itertuples():
        cl = m[m["ld_cluster"] == b.ld_cluster]
        sub_b = m[m["variant_id"] == b.variant_id].iloc[0]
        r_sut, n_c = rk(cl, "sutton_raw", float(sub_b["sutton_raw"]))
        r_avi, _   = rk(cl, "avi_phred", float(sub_b["avi_phred"]))
        pct_sut = 100.0 * (1.0 - (r_sut - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_avi = 100.0 * (1.0 - (r_avi - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        rows.append({
            "rsid": b.rsid, "tier": b.tier, "label": pretty_names[b.rsid],
            "n_c": n_c, "r_sut": r_sut, "pct_sut": pct_sut, "pct_avi": pct_avi,
        })
    df_a = pd.DataFrame(rows)
    df_a = df_a[df_a["n_c"] > 1].copy()
    df_a["is_t1"] = df_a["tier"].str.startswith("Tier1").astype(int)
    df_a = df_a.sort_values(["is_t1", "pct_sut", "n_c"], ascending=[False, False, False]).reset_index(drop=True)

    # Panel B data: Exact matched N = 939 GeM-HD 2025 GWS LD-block SNVs (12 known modifiers)
    P_var = set(bench["rsid"].astype(str))
    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    sc = vdf.drop_duplicates("rs_key")
    sc = sc[sc["sutton_raw"].notna() & sc["pip_unif"].notna()].copy()
    y = sc["rs_key"].isin(P_var).astype(int).values

    fpr_sut, tpr_sut, _ = roc_curve(y, sc["sutton_raw"].values.astype(float))
    fpr_uni, tpr_uni, _ = roc_curve(y, sc["pip_unif"].values.astype(float))
    fpr_cmb, tpr_cmb, _ = roc_curve(y, sc["pip_sutton"].values.astype(float))

    roc_sut, pr_sut = roc_auc_score(y, sc["sutton_raw"]), average_precision_score(y, sc["sutton_raw"])
    roc_uni, pr_uni = roc_auc_score(y, sc["pip_unif"]),   average_precision_score(y, sc["pip_unif"])
    roc_cmb, pr_cmb = roc_auc_score(y, sc["pip_sutton"]), average_precision_score(y, sc["pip_sutton"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 7.6),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.22}
    )

    # --- Panel A: Within-LD-Block Sequence-Only Recovery (NO Dense L2!) ---
    style_ft_axes(ax1, grid_axis="x")
    y_a = np.arange(len(df_a))[::-1]
    ax1.axvline(50.0, color=FT_AXIS, lw=1.0, ls="--", zorder=1)
    ax1.axvline(df_a["pct_sut"].mean(), color=C_NAVY, lw=1.3, ls=":", alpha=0.75, zorder=2)

    n_t1 = int(df_a["is_t1"].sum())
    ax1.axhline(y_a[n_t1 - 1] - 0.5, color=FT_AXIS, lw=0.85, ls="--", alpha=0.85)

    ax1.hlines(y_a, 0.0, df_a["pct_sut"], color="#93c5fd", lw=4.2, alpha=0.75, zorder=3)
    ax1.scatter(df_a["pct_avi"], y_a, s=68, facecolors=FT_BG, edgecolors=C_SLATE, marker="D", linewidths=1.6, zorder=6)
    ax1.scatter(df_a["pct_sut"], y_a, s=118, c=C_NAVY, marker="o", edgecolors=FT_BG, linewidths=1.1, zorder=8)

    for yi, r in zip(y_a, df_a.itertuples()):
        rk_str = f"#{int(round(r.r_sut))}/{int(r.n_c)}"
        ax1.text(103.0, yi, f"{rk_str:>7s} ({r.pct_sut:4.1f}%)", va="center", ha="left",
                 fontsize=8.7, fontweight="bold", color=C_NAVY)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(df_a["label"].values, fontsize=9.1, color=FT_TEXT)
    for tick, is_t1 in zip(ax1.get_yticklabels(), df_a["is_t1"]):
        if is_t1:
            tick.set_fontweight("bold")

    ax1.set_xlim(0.0, 128.0)
    ax1.set_ylim(-2.15, len(df_a) - 0.05)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])

    ax1.text(3.0, y_a[0] + 0.42, "Tier 1 (experimentally validated)", fontsize=8.0, color=C_NAVY, fontweight="bold")
    ax1.text(3.0, y_a[n_t1] + 0.22, "Tier 2 (canonical HD modifiers)", fontsize=8.0, color=FT_MUTED, fontweight="bold")
    ax1.text(2.0, -1.25,
             f"Mean within-block percentile (11 HD LD blocks):  SUTTON = {df_a['pct_sut'].mean():.1f}% (median {df_a['pct_sut'].median():.1f}%, 7/11 Top-3)\n"
             f"vs. AlphaGenome AVI = {df_a['pct_avi'].mean():.1f}% (+{df_a['pct_sut'].mean()-df_a['pct_avi'].mean():.1f}%; rescues FAN1 3' UTR & PMS2 splice)",
             ha="left", va="center", fontsize=8.1, color=FT_TEXT, linespacing=1.32)

    ax1.set_xlabel("Sequence-only rank percentile inside tight-LD block (0 GWAS)", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax1.set_title("A. Within-LD-block recovery (11 multi-SNV HD blocks)", loc="left",
                  fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    # --- Panel B: Matched-FPR Recall Curve (Pure SUTTON vs Pure SuSiE vs SUTTON + SuSiE) ---
    style_ft_axes(ax2, grid_axis="both")
    # Diagonal chance line
    gx = np.linspace(0, 35, 50)
    ax2.plot(gx, gx, color=FT_GRID, lw=1.1, ls=":", zorder=1)

    # Plot step curves (x = FPR %, y = Recall / TPR %, 0..35% FPR focus where Pure SUTTON hits 100%!)
    ax2.step(100.0 * fpr_uni, 100.0 * tpr_uni, where="post", color=C_SLATE, lw=2.2, ls="--", zorder=4)
    ax2.step(100.0 * fpr_cmb, 100.0 * tpr_cmb, where="post", color=C_TEAL,  lw=2.4, ls="-",  zorder=6)
    ax2.step(100.0 * fpr_sut, 100.0 * tpr_sut, where="post", color=C_NAVY,  lw=2.8, ls="-",  zorder=7)

    # Highlight two decisive operating milestones cleanly
    # 1. At 2% FPR: SUTTON+SuSiE = 8/12 (66.7%), Pure SUTTON = 7/12 (58.3%), Pure SuSiE = 6/12 (50.0%)
    ax2.axvline(2.0, color=FT_AXIS, lw=0.9, ls=":", zorder=2)
    ax2.scatter([2.0, 2.0, 2.0], [66.7, 58.3, 50.0], s=[62, 56, 52], c=[C_TEAL, C_NAVY, C_SLATE],
                edgecolors=FT_BG, linewidths=0.9, zorder=9)
    ax2.annotate("At 2% FPR (≤18 FP):\nSUTTON+SuSiE 8/12\nPure SUTTON 7/12\nPure SuSiE 6/12",
                 xy=(2.2, 66.7), xytext=(6.0, 42.0),
                 arrowprops=dict(arrowstyle="-|>", color=FT_MUTED, lw=1.1, connectionstyle="arc3,rad=-0.15"),
                 fontsize=8.2, color=FT_TEXT, linespacing=1.28)

    # 2. Pure SUTTON hits 12/12 (100% recall / 0% FNR) at 21.8% FPR!
    idx_100 = int(np.argmax(tpr_sut >= 0.999))
    x100 = 100.0 * fpr_sut[idx_100]
    ax2.scatter([x100], [100.0], s=85, c=C_NAVY, edgecolors=FT_BG, linewidths=1.2, zorder=10)
    ax2.annotate(f"Pure SUTTON hits 12/12\n(0% FNR) at {x100:.1f}% FPR",
                 xy=(x100 - 0.3, 99.6), xytext=(4.0, 89.5),
                 arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.35, connectionstyle="arc3,rad=-0.10"),
                 fontsize=8.4, fontweight="bold", color=C_NAVY, linespacing=1.22)

    # Direct end-of-curve editorial labels aligned to exact curve endpoints at x=35% FPR!
    ax2.text(35.6, 100.0, f"Pure SUTTON (0 GWAS)\nAUROC {roc_sut:.3f} · AUPRC {pr_sut:.3f}",
             va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_NAVY, linespacing=1.2)
    ax2.text(35.6, 91.2, f"SUTTON + SuSiE (τ=0.25)\nAUROC {roc_cmb:.3f} · AUPRC {pr_cmb:.3f}",
             va="center", ha="left", fontsize=8.3, fontweight="bold", color=C_TEAL, linespacing=1.2)
    ax2.text(35.6, 81.5, f"Pure SuSiE (GWAS LD)\nAUROC {roc_uni:.3f} · AUPRC {pr_uni:.3f}",
             va="center", ha="left", fontsize=8.2, color=C_SLATE, fontweight="bold", linespacing=1.2)

    ax2.set_xlim(0.0, 35.0)
    ax2.set_ylim(0.0, 105.0)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax2.set_xticklabels(["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%"])
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticklabels(["0%\n(0/12)", "25%\n(3/12)", "50%\n(6/12)", "75%\n(9/12)", "100%\n(12/12)"])
    ax2.set_xlabel("False positive rate (FPR) across N = 939 GWS LD-block SNVs", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax2.set_ylabel("Known HD modifier recall (1 − FNR)", fontsize=9.8, color=FT_TEXT)
    ax2.set_title("B. Matched-FPR recovery: Pure SUTTON vs. SuSiE", loc="left",
                  fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markersize=8.5, label="Pure SUTTON (Evo 2 20B SAE, 0 GWAS)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=FT_BG, markeredgecolor=C_SLATE, markeredgewidth=1.5, markersize=7.2, label="AlphaGenome AVI"),
        Line2D([0], [0], color=C_TEAL, lw=2.4, label="SUTTON + SuSiE (EB-SuSiE, τ=0.25)"),
        Line2D([0], [0], color=C_SLATE, lw=2.2, ls="--", label="Pure SuSiE (Uniform PIP, GWAS LD)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.870), ncol=4,
               frameon=False, fontsize=8.9, columnspacing=1.3, handletextpad=0.45)

    add_ft_chrome(
        fig,
        "Pure SUTTON recovers known Huntington's modifiers inside LD blocks and beats SuSiE at matched FPR",
        "Left: sequence-only rank percentile inside 11 multi-SNV HD LD blocks · Right: recall vs. FPR across all N = 939 GeM-HD 2025 GWS SNVs (12 known modifiers)",
        "Note: Singleton LIG1 K845N also ranks #1/69 across chr19 (99.8th pct). Frozen SUTTON uses odd-chr conservation/DHS weights (0 GWAS/HD labels; strict 0-shot even-chr validation is in Charts 1–2).",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.19, right=0.875, top=0.775, bottom=0.125, wspace=0.26)

    save_ft(fig, [
        res_dir / "fuma_bayes_or_redo/poster_chart3_hd_variant_recovery.png",
        ART_DIR / "poster_chart3_hd_variant_recovery.png",
    ])
    print("[saved] Chart 3 (FT editorial)")


# ==============================================================================
# CHART 4 (INTEGRATION): FUMA 2022 / FUMA 2025 + PURE SUTTON ONLY (NO SUSIE!)
# ==============================================================================
def render_chart4_integration():
    setup_rc()
    res_dir = BASE / "results"
    drv = res_dir / "fuma_bayes_or_redo/drive_inputs"
    f22_s = set(pd.read_csv(drv / "fuma_2022/snps.txt", sep="\t")["rsID"].dropna().astype(str))
    f25_s = set(pd.read_csv(drv / "fuma_2025/FUMA_job789636/snps.txt", sep="\t")["rsID"].dropna().astype(str))
    f22_g = set(pd.read_csv(drv / "fuma_2022/genes.txt", sep="\t")["symbol"].dropna().astype(str))
    f25_g = set(pd.read_csv(drv / "fuma_2025/FUMA_job789636/genes.txt", sep="\t")["symbol"].dropna().astype(str))
    vdf = pd.read_csv(res_dir / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    bench = pd.read_csv(res_dir / "step1_benchmarks_inventory.tsv", sep="\t")

    P_var = set(bench["rsid"].astype(str))
    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    vd = vdf.drop_duplicates("rs_key").copy()
    U_var = f22_s | f25_s | set(vd["rs_key"])
    sut_sorted = vd[vd["sutton_raw"].notna()].sort_values("sutton_raw", ascending=False)

    s_top25 = set(sut_sorted.head(235)["rs_key"])
    s_lt1   = set(sut_sorted.head(25)["rs_key"])  # Top 2.7% (pct >= 97.4%): <1% FPR across BOTH N=2,400 (0.33–0.75%) & N=927 GWS (0.86% in triple inter)

    def cm(name, S, U, P):
        N = U - P
        Su = S & U
        tp = len(Su & P); fp = len(Su & N); fn = len(P - Su)
        return {"name": name, "tp": tp, "n_pos": len(P), "fp": fp, "n_neg": len(N),
                "fpr": 100.0 * fp / len(N), "fnr": 100.0 * fn / len(P),
                "ppv": 100.0 * tp / max(tp + fp, 1)}

    df_v = pd.DataFrame([
        cm("FUMA 2025 (all candidates)",             f25_s,                  U_var, P_var),
        cm("FUMA 2022 (all candidates)",             f22_s,                  U_var, P_var),
        cm("FUMA 2022 ∩ FUMA 2025",                  f22_s & f25_s,          U_var, P_var),
        cm("Pure SUTTON (Top 25%, 0 GWAS)",          s_top25,                U_var, P_var),
        cm("Pure SUTTON (<1% FPR · Top 2.7%)",       s_lt1,                  U_var, P_var),
        cm("FUMA 2025 ∩ Pure SUTTON (Top 25%)",      f25_s & s_top25,        U_var, P_var),
        cm("FUMA 22 ∩ FUMA 25 ∩ Pure SUTTON (25%)",  f22_s & f25_s & s_top25, U_var, P_var),
        cm("FUMA 22 ∩ FUMA 25 ∩ SUTTON (<1% FPR)",   f22_s & f25_s & s_lt1,  U_var, P_var),
    ])

    CANON = {"MLH1", "MSH3", "PMS1", "PMS2", "FAN1", "LIG1", "RRM2B", "TCERG1"}
    U_gene = f22_g | f25_g | CANON
    g_lt1  = set(sut_sorted.head(25)["best_gene"].dropna().astype(str))

    df_g = pd.DataFrame([
        cm("FUMA 2025 (all mapped)",                 f25_g,                  U_gene, CANON),
        cm("FUMA 2022 (all mapped)",                 f22_g,                  U_gene, CANON),
        cm("FUMA 2022 ∩ FUMA 2025",                  f22_g & f25_g,          U_gene, CANON),
        cm("Pure SUTTON (<1% var-FPR · Top 2.7%)",   g_lt1,                  U_gene, CANON),
        cm("FUMA 2025 ∩ Pure SUTTON (Top 2.7%)",     f25_g & g_lt1,          U_gene, CANON),
        cm("FUMA 22 ∩ FUMA 25 ∩ SUTTON (Top 2.7%)",  f22_g & f25_g & g_lt1,  U_gene, CANON),
    ])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.2, 7.8),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.56}
    )

    def draw_err_panel(ax, df_p, title, note_txt, sep_idx, y_pad_bot):
        style_ft_axes(ax, grid_axis="x")
        y = np.arange(len(df_p))[::-1].astype(float)
        h = 0.34
        ax.barh(y + h / 2, df_p["fpr"].values, height=h, color=C_CRIMSON, edgecolor="none", alpha=0.90)
        ax.barh(y - h / 2, df_p["fnr"].values, height=h, color=C_AMBER,   edgecolor="none", alpha=0.90)
        for s_i in sep_idx:
            ax.axhline(y[s_i] - 0.5, color=FT_AXIS, lw=0.85, ls="--")

        for yi, r in zip(y, df_p.itertuples()):
            is_hi = "SUTTON" in r.name
            fw = "bold" if is_hi else "normal"
            fpr_fmt = f"{r.fpr:.2f}%" if r.fpr < 1.0 else f"{r.fpr:4.1f}%"
            ax.text(r.fpr + 1.5, yi + h / 2, f"{fpr_fmt}  ({r.fp}/{r.n_neg} FP)",
                    va="center", ha="left", fontsize=8.3, fontweight=fw, color="#881337")
            ax.text(r.fnr + 1.5, yi - h / 2, f"{r.fnr:4.1f}%  ({r.tp}/{r.n_pos} TP · PPV {r.ppv:.1f}%)",
                    va="center", ha="left", fontsize=8.3, fontweight=fw, color="#92400E")

        ax.set_yticks(y)
        ax.set_yticklabels(df_p["name"].values, fontsize=9.2)
        for tick, nm in zip(ax.get_yticklabels(), df_p["name"]):
            if "SUTTON" in nm:
                tick.set_fontweight("bold")
                tick.set_color(C_NAVY)
            else:
                tick.set_color(FT_TEXT)

        ax.set_xlim(0.0, 150.0)
        ax.set_ylim(y_pad_bot, len(df_p) - 0.30)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Error rate (%) — lower is better", fontsize=9.8, color=FT_TEXT, labelpad=6)
        ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)
        ax.text(1.5, y_pad_bot + 0.72, note_txt, ha="left", va="center", fontsize=8.0,
                color=FT_TEXT, linespacing=1.35)

    draw_err_panel(
        ax1, df_v,
        title="A. Variant-level discovery (12 known HD modifiers · N = 2,412)",
        note_txt=(
            "• Calibrated to <1% FPR (SUTTON Top 2.7%, ≥97.4th pct): Pure SUTTON alone hits 0.75% FPR (7/12 TP, 28% PPV).\n"
            "• Triple consensus (FUMA 22 ∩ FUMA 25 ∩ SUTTON <1% FPR) hits 0.33% FPR (8/2,400; 0.86% of GWS SNVs)\n"
            "  while keeping 4/6 FUMA-retained causal modifiers (33.3% PPV — 1 in 3 calls is a known HD modifier)."
        ),
        sep_idx=[2, 4],
        y_pad_bot=-1.95,
    )

    draw_err_panel(
        ax2, df_g,
        title="B. Gene-level discovery (8 canonical modifiers · N = 82)",
        note_txt=(
            "• At the same <1% variant-FPR cutoff (Top 2.7%), Pure SUTTON hits 9.5% gene FPR (6/8 TP, 46.2% PPV).\n"
            "• Intersecting with FUMA 2025 cuts gene FPR 10× vs. FUMA 2025 alone (93.2% → 9.5%, 6/8 TP).\n"
            "• Triple intersection drops gene FPR to 5.4% (only 4 non-canonical genes remain, 55.6% PPV; zero SuSiE)."
        ),
        sep_idx=[2, 3],
        y_pad_bot=-1.65,
    )

    leg_handles = [
        Patch(facecolor=C_CRIMSON, alpha=0.90, label="False positive rate — FPR (LD bystanders called)"),
        Patch(facecolor=C_AMBER,   alpha=0.90, label="False negative rate — FNR (known HD variants / modifiers missed)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.870), ncol=2,
               frameon=False, fontsize=9.2, columnspacing=1.8)

    add_ft_chrome(
        fig,
        "Combining FUMA with Pure SUTTON slashes false positives up to 11× without losing FUMA's known variants",
        "FPR and FNR for FUMA 2022, FUMA 2025, Pure SUTTON (Evo 2 20B SAE, 0 GWAS, no SuSiE), and their intersections on Huntington's disease",
        "Source: FUMA 2022 & FUMA 2025 (FUMA_job789636) candidate tables intersected with frozen Pure SUTTON sequence percentiles across GeM-HD 2025 GWS SNVs (N = 2,412 variants; N = 82 genes).",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.22, right=0.975, top=0.785, bottom=0.115, wspace=0.58)

    save_ft(fig, [
        res_dir / "fuma_bayes_or_redo/integration_fuma_sutton_fpr_fnr.png",
        ART_DIR / "integration_fuma_sutton_fpr_fnr.png",
    ])
    print("[saved] Chart 4 Integration (FT editorial)")


# ==============================================================================
# CHART 5 (INTEGRATION): UNDISCOVERED HD VARIANTS AGREED ON BY FUMA 22, FUMA 25 & SUTTON
# ==============================================================================
def _fmt_p(val):
    if pd.isna(val) or val <= 0:
        return "—"
    exp = int(np.floor(np.log10(val)))
    mant = val / (10.0 ** exp)
    if mant >= 9.95:
        mant = 1.0
        exp += 1
    return f"{mant:.1f}e{exp}"


def render_chart5_undiscovered():
    setup_rc()
    res_dir = BASE / "results"
    drv = res_dir / "fuma_bayes_or_redo/drive_inputs"
    f22 = pd.read_csv(drv / "fuma_2022/snps.txt", sep="\t").drop_duplicates("rsID")
    f25 = pd.read_csv(drv / "fuma_2025/FUMA_job789636/snps.txt", sep="\t").drop_duplicates("rsID")
    vdf = pd.read_csv(res_dir / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    bench = pd.read_csv(res_dir / "step1_benchmarks_inventory.tsv", sep="\t")
    known_rs = set(bench["rsid"].astype(str))

    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    sc = vdf.drop_duplicates("rs_key")
    sc = sc[sc["sutton_raw"].notna()].copy()
    sc["pct_sutton"] = 100.0 * sc["sutton_raw"].rank(pct=True)

    f22_c = f22[["rsID", "gwasP", "RDB", "eqtlMapFilt"]].rename(
        columns={"gwasP": "p22", "RDB": "rdb22", "eqtlMapFilt": "eqtl22"}
    )
    f25_c = f25[["rsID", "gwasP", "RDB", "eqtlMapFilt"]].rename(
        columns={"gwasP": "p25_raw", "RDB": "rdb25", "eqtlMapFilt": "eqtl25"}
    )
    m = sc.merge(f22_c, left_on="rs_key", right_on="rsID", how="inner")
    m = m.merge(f25_c, left_on="rs_key", right_on="rsID", how="inner", suffixes=("", "_y"))
    m["p22"] = pd.to_numeric(m["p22"], errors="coerce")
    m["p25"] = pd.to_numeric(m["p25_raw"], errors="coerce").fillna(pd.to_numeric(m["gwasP_hd"], errors="coerce"))
    m["neglogp25"] = -np.log10(m["p25"].clip(lower=1e-300))
    m["both_eqtl"] = (m["eqtl22"] == 1) & (m["eqtl25"] == 1)
    m["is_known"] = m["rs_key"].isin(known_rs)

    u = m[~m["is_known"]].copy()
    k = m[m["is_known"]].copy()

    # Calibrated strictly to <1% FPR across BOTH N=2,400 FUMA universe (0.33% = 8/2400)
    # and N=927 GWS SNVs (0.86% = 8/927): Pure SUTTON Top 2.7% (rank <= 25 of 939, pct >= 97.44%)
    sut_sorted = sc.sort_values("sutton_raw", ascending=False)
    sut_lt1_rs = set(sut_sorted.head(25)["rs_key"])
    cut_pct = float(sut_sorted.iloc[24]["pct_sutton"])
    u["in_lt1"] = u["rs_key"].isin(sut_lt1_rs)

    n_undisc = len(u)
    n_lt1 = int(u["in_lt1"].sum())  # Exact 8 undiscovered variants!
    n_known_lt1 = int(k["rs_key"].isin(sut_lt1_rs).sum())  # Exact 4 known causal HD modifiers!
    fpr_full = 100.0 * n_lt1 / 2400.0
    fpr_gws  = 100.0 * n_lt1 / 927.0

    # Complete, unfiltered set of ALL 8 undiscovered variants surviving <1% FPR calibration,
    # paired with their verified Evo 2 20B 65K SAE top-delta latent mechanisms (from stage4_20b_hd_940_sparse.npz)
    # and verified FUMA 2022 + 2025 brain eQTL targets.
    all8 = [
        # (rsid, display_name, category, sae_mech, locus_eqtl)
        ("rs8035438",  "TMEM183AP3  rs8035438",  "pseudo",
         "CDS · F30091 / F62016 Loss 5'SS (2.6×)", "chr15 pseudogene exon (CDS echo)"),
        ("rs11070624", "HERC2P10  rs11070624",   "pseudo",
         "CDS · F31681 Gain CTCF (11.4×) · F65310", "chr15 pseudogene · FAN1 brain eQTL"),
        ("rs34909055", "MTMR10  rs34909055",     "nc_eqtl",
         "NC · F11574 Loss NF-Y promoter (7.9×)", "chr15 5' UTR · FAN1 brain eQTL (RDB 2b)"),
        ("rs9829683",  "LRRFIP2  rs9829683",     "nc_eqtl",
         "NC · F43980 Loss NF-κB promoter (7.3×)", "chr3 5' UTR · LRRFIP2 brain eQTL"),
        ("rs1037700",  "RRM2B  rs1037700*",      "nc_pos",
         "NC · F19778 Loss SP1/GC UTR (14.2×)", "chr8* nc-exon (0-shot even chr)"),
        ("rs8036176",  "TMEM183AP3  rs8036176",  "pseudo",
         "CDS · F4304 Loss 5' splice site (6.8×)", "chr15 pseudogene · FAN1 brain eQTL"),
        ("rs56198917", "EPM2AIP1  rs56198917",   "nc_eqtl",
         "NC · F19778 Loss SP1/GC UTR (14.2×)", "chr3 upstream · LRRFIP2 brain eQTL"),
        ("rs9832423",  "LRRFIP2  rs9832423",     "nc_eqtl",
         "NC · F32310 Gain CREB/ATF (56.8×)", "chr3 intron · LRRFIP2 brain eQTL"),
    ]
    cat_map = {rs: cat for rs, _, cat, _, _ in all8}
    u["cat"] = u["rs_key"].map(cat_map).fillna("bg")
    u_idx = u.set_index("rs_key")

    # Sanity check: verify all8 is 100% exhaustive of u[u["in_lt1"]]
    assert set(u[u["in_lt1"]]["rs_key"]) == {x[0] for x in all8}, "Mismatch in <1% FPR variant set!"

    rows = []
    for rs, disp, cat, mech, leq in all8:
        r = u_idx.loc[rs]
        rows.append({
            "rs": rs, "disp": disp, "cat": cat, "mech": mech, "leq": leq,
            "pct": float(r["pct_sutton"]),
            "p22": float(r["p22"]),
            "p25": float(r["p25"]),
        })
    df_top = pd.DataFrame(rows).sort_values("pct", ascending=False).reset_index(drop=True)

    cat_color = {"nc_eqtl": C_TEAL, "nc_pos": C_NAVY, "pseudo": C_VIOLET}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.6, 7.6),
        gridspec_kw={"width_ratios": [0.95, 1.55], "wspace": 0.34}
    )

    # ── Panel A: All 537 undiscovered variants in FUMA 2022 ∩ FUMA 2025 ──
    style_ft_axes(ax1, grid_axis="both")
    ax1.axhspan(cut_pct, 101.6, color="#eff6ff", alpha=0.88, zorder=0)
    ax1.axhline(cut_pct, color=C_NAVY, lw=1.2, ls="--", alpha=0.80, zorder=2)
    ax1.text(36.5, 93.2,
             f"↑ <1% FPR zone (≥{cut_pct:.1f}th pct)\n   {n_lt1} undisc. + {n_known_lt1} known ({fpr_full:.2f}% full / {fpr_gws:.2f}% GWS FPR)",
             ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_NAVY, linespacing=1.3, zorder=4)

    bg = u[~u["in_lt1"]]
    ax1.scatter(bg["neglogp25"], bg["pct_sutton"], s=19, c=FT_NEUTRAL, alpha=0.72, edgecolors="none", zorder=3)
    for cat_k, sz in [("pseudo", 58), ("nc_pos", 62), ("nc_eqtl", 66)]:
        sub_c = u[u["cat"] == cat_k]
        ax1.scatter(sub_c["neglogp25"], sub_c["pct_sutton"], s=sz, c=cat_color[cat_k],
                    edgecolors=FT_BG, linewidths=0.85, zorder=7)
    ax1.scatter(k["neglogp25"], k["pct_sutton"], s=62, facecolors="none", edgecolors=C_ORANGE,
                marker="D", linewidths=1.55, zorder=8)

    # Clean, collision-free direct callouts on the <1% FPR hits
    callouts = [
        ("rs9829683",  "LRRFIP2 rs9829683\n(NF-κB prom.)",  (6.5,  106.2), "left",   C_TEAL),
        ("rs1037700",  "RRM2B rs1037700*\n(SP1/GC UTR)",    (14.6, 106.2), "left",   C_NAVY),
        ("rs8035438",  "TMEM183AP3\n(CDS echo)",            (24.9, 106.2), "center", C_VIOLET),
        ("rs34909055", "MTMR10 rs34909055\n(NF-Y prom.)",   (36.6, 106.2), "right",  C_TEAL),
        ("rs9832423",  "LRRFIP2 rs9832423\n(CREB/ATF)",     (12.6,  80.5), "left",   C_TEAL),
        ("rs8036176",  "HERC2P10 / TMEM183AP3\n(FAN1 eQTL)",(13.2,  67.5), "left",   C_VIOLET),
    ]
    for rs, txt, xy_t, ha_t, col_t in callouts:
        r = u_idx.loc[rs]
        ax1.annotate(
            txt,
            xy=(float(r["neglogp25"]), float(r["pct_sutton"])),
            xytext=xy_t,
            ha=ha_t, va="center", fontsize=7.5, fontweight="bold", color=col_t, linespacing=1.18,
            arrowprops=dict(arrowstyle="-", color=col_t, lw=0.85, alpha=0.80, shrinkA=2, shrinkB=3),
            zorder=10,
        )

    ax1.text(36.4, 3.8, f"Gray dots: {n_undisc - n_lt1} LD bystanders filtered out (<{cut_pct:.1f}th pct)",
             ha="right", va="bottom", fontsize=7.6, color=FT_MUTED, style="italic")

    ax1.set_xlim(6.0, 37.2)
    ax1.set_ylim(0.0, 111.5)
    ax1.set_xticks([10, 15, 20, 25, 30, 35])
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_xlabel("FUMA 2025 GWAS significance (−log₁₀ p)", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax1.set_ylabel("Pure SUTTON percentile (0 GWAS)", fontsize=9.8, color=FT_TEXT)
    ax1.set_title(f"A. All {n_undisc} undiscovered FUMA 22 ∩ 25 SNVs (<1% FPR gate)",
                  loc="left", fontsize=10.8, fontweight="bold", color=FT_TEXT, pad=9)

    # ── Panel B: Complete unfiltered list of ALL 8 <1% FPR hits + Evo 2 20B SAE mechanism ──
    style_ft_axes(ax2, grid_axis="x")
    y = np.arange(len(df_top))[::-1].astype(float)

    ax2.axvline(cut_pct, color=C_NAVY, lw=0.95, ls="--", alpha=0.45, zorder=1)
    for yi, r in zip(y, df_top.itertuples()):
        col = cat_color[r.cat]
        ax2.hlines(yi, 97.0, r.pct, color=col, lw=3.6, alpha=0.88, zorder=4)
        ax2.scatter([r.pct], [yi], s=105, c=col, edgecolors=FT_BG, linewidths=1.05, zorder=6)

    # Aligned editorial columns: SUTTON | FUMA 22 p | FUMA 25 p | Evo 2 20B SAE Mechanism | Locus & eQTL
    cx_sut  = 100.32
    cx_f22  = 101.28
    cx_f25  = 102.42
    cx_mech = 103.58

    hdr_y = len(df_top) - 0.30
    ax2.text(cx_sut,  hdr_y, "SUTTON",    ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=FT_MUTED)
    ax2.text(cx_f22,  hdr_y, "FUMA 22 p", ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=FT_MUTED)
    ax2.text(cx_f25,  hdr_y, "FUMA 25 p", ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=FT_MUTED)
    ax2.text(cx_mech, hdr_y, "Evo 2 20B 65K SAE mechanism  ·  Locus & FUMA brain eQTL",
             ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=FT_MUTED)

    for yi, r in zip(y, df_top.itertuples()):
        col = cat_color[r.cat]
        ax2.text(cx_sut, yi, f"{r.pct:4.1f}%", va="center", ha="left",
                 fontsize=8.8, fontweight="bold", color=col)
        ax2.text(cx_f22, yi, _fmt_p(r.p22), va="center", ha="left",
                 fontsize=8.3, fontweight="bold" if r.p22 < 5e-8 else "normal",
                 color=FT_TEXT if r.p22 < 5e-8 else FT_MUTED)
        ax2.text(cx_f25, yi, _fmt_p(r.p25), va="center", ha="left",
                 fontsize=8.3, fontweight="bold", color=FT_TEXT)
        # Two-line crisp mechanistic readout: bold SAE latent mechanism on top, locus/eQTL below
        ax2.text(cx_mech, yi + 0.16, r.mech, va="center", ha="left",
                 fontsize=8.4, fontweight="bold", color=col)
        ax2.text(cx_mech, yi - 0.19, r.leq, va="center", ha="left",
                 fontsize=7.9, color=FT_MUTED)

    ax2.set_yticks(y)
    ax2.set_yticklabels(df_top["disp"].values, fontsize=9.2, fontweight="bold", color=FT_TEXT)
    for tick, cat_v in zip(ax2.get_yticklabels(), df_top["cat"]):
        tick.set_color(FT_TEXT if cat_v != "pseudo" else FT_MUTED)

    ax2.set_xlim(97.0, 108.9)
    ax2.set_ylim(-0.70, len(df_top) + 0.25)
    ax2.set_xticks([97.0, 98.0, 99.0, 100.0])
    ax2.set_xticklabels(["97%", "98%", "99%", "100%"])
    ax2.set_xlabel("Pure SUTTON percentile (zoomed to <1% FPR tail)", fontsize=9.8, color=FT_TEXT, labelpad=6)
    ax2.set_title(f"B. All {n_lt1} surviving undiscovered variants & Evo 2 20B SAE mechanisms",
                  loc="left", fontsize=10.8, fontweight="bold", color=FT_TEXT, pad=9)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_TEAL, markersize=8.2,
               label="NC regulatory hit + brain eQTL in both FUMAs (n = 4)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markersize=8.2,
               label="NC regulatory hit, positional / 0-shot even chr (n = 1)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_VIOLET, markersize=8.2,
               label="CDS-track pseudogene exon audit (n = 3; 2 FAN1 eQTL)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor=C_ORANGE,
               markeredgewidth=1.55, markersize=7.2, label="Known HD modifiers in FUMA 22 ∩ 25 (4 in <1% FPR; 33% PPV)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.048, 0.870), ncol=2,
               frameon=False, fontsize=8.5, columnspacing=1.8, handletextpad=0.45)

    add_ft_chrome(
        fig,
        "At <1% FPR, FUMA 2022, FUMA 2025, and Pure SUTTON isolate 8 undiscovered variants with explicit SAE mechanisms",
        f"Calibrated to <1% FPR ({fpr_full:.2f}% full universe = 8/2,400; {fpr_gws:.2f}% GWS SNVs = 8/927; 4/6 FUMA-retained known modifiers kept = 33.3% PPV) — zero manual filtering",
        "Source: FUMA 2022 & FUMA 2025 (FUMA_job789636) intersected with Pure SUTTON Top 2.7% (Evo 2 20B 65K SAE, 0 GWAS). SAE features & motif fold-enrichments from odd-chr atlas; *chr8 is 0-shot even chr.",
        left=0.050, top=0.972, bottom=0.015,
    )
    fig.subplots_adjust(left=0.052, right=0.988, top=0.750, bottom=0.120, wspace=0.36)

    save_ft(fig, [
        res_dir / "fuma_bayes_or_redo/integration_undiscovered_consensus_variants.png",
        ART_DIR / "integration_undiscovered_consensus_variants.png",
    ])
    print("[saved] Chart 5 Undiscovered Consensus (<1% FPR + SAE Mechanisms)")


def main():
    render_chart1()
    render_chart2()
    render_chart3()
    render_chart4_integration()
    render_chart5_undiscovered()


if __name__ == "__main__":
    main()
