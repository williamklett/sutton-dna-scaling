"""Step 14A (Polished): Render NMI-Publication-Grade Figures 1, 3, and 4.

Zero overlapping text, zero missing font glyphs, readable fonts at 180 mm double-column print width,
no baked-in poster titles or footnotes, lowercase bold panel labels (a, b, c, ...).
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
SC = BASE / "results/scaling_law"
P500 = BASE / "results/prospective_500/eval_prereg"
OUT_DIR = BASE / "results/nmi_figs"
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY   = "#0B4F8A"
C_TEAL   = "#0F766E"
C_ORANGE = "#D97706"
C_VIOLET = "#6D28D9"
C_RED    = "#DC2626"
C_CRIM   = "#9F1239"
C_SLATE  = "#64748B"
C_DARK   = "#0F172A"
C_MUTED  = "#475569"
C_GRID   = "#E2E8F0"
C_AXIS   = "#94A3B8"
C_GOLD   = "#B45309"

FAM_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": C_NAVY,   "marker": "o", "s": 76, "short": "Evo 2 (1-bp StripedHyena2)"},
    "Carbon (Causal 6-mer)":    {"color": C_ORANGE, "marker": "P", "s": 88, "short": "Carbon (6-mer Llama + FNS)"},
    "GENERator (Causal 6-mer)": {"color": C_VIOLET, "marker": "D", "s": 64, "short": "GENERator (6-mer Llama)"},
    "NT (Masked 6-mer)":        {"color": C_TEAL,   "marker": "s", "s": 66, "short": "NT-v1/v2 (6-mer Masked)"},
}


def setup_nmi_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"],
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": C_AXIS,
        "axes.linewidth": 0.9,
        "text.color": C_DARK,
        "axes.labelcolor": C_DARK,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 10.5,
        "legend.frameon": False,
        "legend.fontsize": 9.0,
        "savefig.dpi": 300,
    })


def clean_ax(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_AXIS)
    ax.spines["bottom"].set_color(C_AXIS)
    ax.tick_params(axis="both", which="major", length=3.5, width=0.8)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.12, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            color=C_DARK, ha="left", va="bottom")


def ols_ci(lx, y, lx_grid):
    res = stats.linregress(lx, y)
    n = len(lx)
    y_hat = res.intercept + res.slope * lx_grid
    resid = y - (res.intercept + res.slope * lx)
    s_err = np.sqrt(np.sum(resid**2) / max(n - 2, 1))
    t_val = stats.t.ppf(0.975, max(n - 2, 1))
    se = s_err * np.sqrt(1.0 / n + (lx_grid - lx.mean())**2 / np.sum((lx - lx.mean())**2))
    return res, y_hat, y_hat - t_val * se, y_hat + t_val * se


def fmt_p_plain(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        coef = p / (10**exp)
        sup = str(exp).replace("-", "−").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"p = {coef:.1f}×10{sup}"
    if p < 0.01:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}"


def save_fig(fig, name):
    for d in (OUT_DIR, ART_DIR):
        fig.savefig(d / name, dpi=300, bbox_inches="tight", pad_inches=0.14)
    print(f"[saved] {name}")


# ==============================================================================
# FIGURE 1: 3-PANEL HERO SCALING
# ==============================================================================
def render_fig1():
    setup_nmi_rc()
    df = pd.read_csv(SC / "multifamily_scaling_summary.tsv", sep="\t")
    ms = df[df["multi_species"]].copy()
    fine14 = pd.read_csv(SC / "p500_all14_fine_tau_summary.tsv", sep="\t").set_index("tag")
    ms["p500_fine"] = ms["tag"].map(fine14["sutton_all"])
    ms["p500_clean"] = ms["tag"].map(fine14["sutton_clean"])

    tg_pub_flops = {
        "NucleotideTransformer": 4.50e21,
        "evo2_1b_base":          6.00e21,
        "AIDO.DNA":              1.72e22,
        "evo2_7b":               1.68e23,
        "evo2_40b":              2.232e24,
    }
    tg_pub_labels = {
        "NucleotideTransformer": ("NT-v1 2.5B",   (-6,   6), "right",  "bottom"),
        "evo2_1b_base":          ("Evo 2 1B",     ( 0, -11), "center", "top"),
        "AIDO.DNA":              ("AIDO.DNA 7B",  ( 6,   6), "left",   "bottom"),
        "evo2_7b":               ("Evo 2 7B",     ( 6,   6), "left",   "bottom"),
        "evo2_40b":              ("Evo 2 40B",    (-4, -11), "center", "top"),
    }

    tg_pub = pd.read_csv(SC / "traitgym_official_preds/traitgym_official_on_4200_and_full.tsv", sep="\t")
    tg_pub = tg_pub[tg_pub["tg_model"].isin(tg_pub_flops.keys())].copy()
    tg_pub["flops"] = tg_pub["tg_model"].map(tg_pub_flops)
    tg_pub["log10_flops"] = np.log10(tg_pub["flops"])

    sup = tg_pub[tg_pub["readout"] == "Sup_LogReg"].sort_values("flops")
    emb = tg_pub[tg_pub["readout"] == "Emb_L2"].sort_values("flops")
    llr = tg_pub[tg_pub["readout"] == "absLLR"].sort_values("flops")

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))
    ax1, ax2, ax3 = axes
    plt.subplots_adjust(wspace=0.25, top=0.83, bottom=0.14)

    xmin = ms["flops"].min() * 0.42
    xmax = ms["flops"].max() * 5.2
    lx_grid = np.linspace(np.log10(ms["flops"].min()), np.log10(ms["flops"].max()), 120)
    x_grid = 10.0 ** lx_grid
    lx_pub = np.linspace(np.log10(sup["flops"].min()), np.log10(sup["flops"].max()), 80)
    x_pub = 10.0 ** lx_pub

    for ax, letter in zip(axes, ["a", "b", "c"]):
        clean_ax(ax, "y")
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Pretraining compute, C ≈ 6ND (FLOPs)", labelpad=5)
        add_panel_label(ax, letter, x=-0.13, y=1.04)

    # Panel a
    ax1.set_ylim(0.445, 0.695)
    ax1.set_ylabel("Held-out TraitGym AUROC (N = 4,200)")
    ax1.set_title("Published readouts (entangled)", loc="left", fontweight="bold", pad=6)
    ax1.axhline(0.50, color=C_AXIS, lw=0.9, zorder=1)
    ax1.axhline(0.6174, color=C_GOLD, lw=1.1, ls=":", alpha=0.85, zorder=1)
    ax1.text(xmax * 0.85, 0.620, "CADD v1.7", ha="right", va="bottom", fontsize=8.5, color=C_GOLD, fontweight="bold")

    res_sup, yh_sup, lo_sup, hi_sup = ols_ci(sup["log10_flops"].values, sup["roc_4200"].values, lx_pub)
    ax1.fill_between(x_pub, lo_sup, hi_sup, color=C_CRIM, alpha=0.11, lw=0, zorder=2)
    ax1.plot(x_pub, yh_sup, color=C_CRIM, lw=1.9, ls="--", zorder=4)
    ax1.scatter(sup["flops"], sup["roc_4200"], s=72, c=C_CRIM, marker="s", edgecolors="#FFFFFF", linewidths=0.9, zorder=7)
    for _, r in sup.iterrows():
        lbl, (dx, dy), ha, va = tg_pub_labels[r["tg_model"]]
        ax1.annotate(lbl, (r["flops"], r["roc_4200"]), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=8.1, color="#881337", fontweight="bold")

    ax1.scatter(ms["flops"], ms["d2_roc"], s=36, c=C_RED, marker="x", alpha=0.48, linewidths=1.2, zorder=3)
    ax1.scatter(emb["flops"], emb["roc_4200"], s=60, c=C_RED, marker="x", alpha=0.95, linewidths=1.7, zorder=5)
    evo_d2 = ms[ms["tag"].isin(["evo2_1b_base", "evo2_7b_base", "evo2_20b_40b"])].sort_values("flops")
    ax1.plot(evo_d2["flops"], evo_d2["d2_roc"], color=C_RED, lw=1.3, ls=":", alpha=0.75, zorder=3)

    ax1.scatter(ms["flops"], ms["llr_roc"], s=28, c=C_SLATE, marker="^", alpha=0.60, zorder=3)
    ax1.scatter(llr["flops"], llr["roc_4200"], s=40, c="#334155", marker="^", alpha=0.90, zorder=4)

    res_d2 = stats.linregress(ms["log10_flops"], ms["d2_roc"])
    ax1.text(0.03, 0.96,
             f"Sup. LogReg: r = {res_sup.rvalue:+.2f}, {fmt_p_plain(res_sup.pvalue)}\n"
             f"Mid-layer Dense L2: R² = {res_d2.rvalue**2:.2f} (n.s.)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.4, color=C_DARK, linespacing=1.32)
    ax1.text(xmin * 1.4, 0.550, "Dense L2 (no SAE)\nlight ×: all 14 · bold ×: official", fontsize=7.9,
             color=C_RED, fontweight="bold", va="bottom", linespacing=1.18)
    ax1.text(xmax * 0.85, 0.453, "Raw LM |LLR| (≤ 0.50)", ha="right", va="bottom", fontsize=8.3, color=C_MUTED, fontweight="bold")

    # Panel b
    ax2.set_ylim(0.445, 0.695)
    ax2.set_ylabel("Held-out TraitGym AUROC (N = 4,200)")
    ax2.set_title("Disentangled SUTTON (0 GWAS labels)", loc="left", fontweight="bold", pad=6)
    ax2.axhline(0.50, color=C_AXIS, lw=0.9, zorder=1)
    ax2.axhline(0.6174, color=C_GOLD, lw=1.1, ls=":", alpha=0.85, zorder=1)
    ax2.text(xmin * 1.4, 0.620, "CADD v1.7", ha="left", va="bottom", fontsize=8.5, color=C_GOLD, fontweight="bold")

    ax2.plot(sup["flops"], sup["roc_4200"], color=C_CRIM, lw=1.4, ls="--", alpha=0.38, zorder=2)
    ax2.scatter(sup["flops"], sup["roc_4200"], s=36, c=C_CRIM, marker="s", alpha=0.38, edgecolors="#FFFFFF", linewidths=0.6, zorder=3)
    ax2.text(3.8e21, 0.577, "Published\nSup. LogReg", ha="right", va="top", fontsize=8.1, color=C_CRIM, alpha=0.82, linespacing=1.12)

    res_s, yh_s, lo_s, hi_s = ols_ci(ms["log10_flops"].values, ms["sut_roc"].values, lx_grid)
    ax2.fill_between(x_grid, lo_s, hi_s, color=C_NAVY, alpha=0.11, lw=0, zorder=2)
    ax2.plot(x_grid, yh_s, color=C_DARK, lw=2.0, zorder=5)

    evo_s = ms[ms["family"] == "Evo 2 (Causal 1-bp)"].sort_values("flops")
    ax2.plot(evo_s["flops"], evo_s["sut_roc"], color=C_NAVY, lw=1.6, alpha=0.70, zorder=6)

    for fam, st in FAM_STYLE.items():
        sf = ms[ms["family"] == fam]
        ax2.errorbar(sf["flops"], sf["sut_roc"], yerr=sf["sut_rse"], fmt="none", ecolor=st["color"], elinewidth=0.9, alpha=0.35, zorder=6)
        ax2.scatter(sf["flops"], sf["sut_roc"], s=st["s"], c=st["color"], marker=st["marker"],
                    edgecolors="#FFFFFF", linewidths=0.9, zorder=8)

    x40 = 2.232e24
    y40_pub = float(sup[sup["tg_model"] == "evo2_40b"]["roc_4200"].iloc[0])
    y40_sut = float(ms[ms["tag"] == "evo2_20b_40b"]["sut_roc"].iloc[0])
    ax2.annotate("", xy=(x40, y40_sut - 0.005), xytext=(x40, y40_pub + 0.005),
                 arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.4), zorder=9)
    ax2.text(x40 * 0.65, 0.5*(y40_pub + y40_sut), "+0.069\n(p<5×10⁻⁴)", ha="right", va="center",
             fontsize=8.3, color=C_NAVY, fontweight="bold", linespacing=1.15)
    ax2.annotate("Evo 2 40B/20B*\n0.628", (x40, y40_sut), xytext=(6, 10), textcoords="offset points",
                 ha="right", va="bottom", fontsize=8.3, color=C_NAVY, fontweight="bold", linespacing=1.1)

    sp_s = stats.spearmanr(ms["log10_flops"].values, ms["sut_roc"].values).statistic
    ax2.text(0.03, 0.96,
             f"All 14 models: R² = {res_s.rvalue**2:.2f}, {fmt_p_plain(res_s.pvalue)}\n"
             f"Slope: +{res_s.slope:.3f} AUROC / decade (ρ = {sp_s:+.2f})",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.4, color=C_DARK, linespacing=1.32)

    # Panel c
    ax3.set_ylim(-11.0, 62.0)
    ax3.set_ylabel("494-locus fine-mapping ΔELBO (nats)")
    ax3.set_title("Prospective tight-LD fine-mapping (0.05-step τ)", loc="left", fontweight="bold", pad=6)
    ax3.axhline(0.0, color=C_AXIS, lw=0.9, zorder=1)
    ax3.axhline(41.64, color=C_GOLD, lw=1.1, ls=":", alpha=0.85, zorder=1)
    ax3.axhline(41.08, color=C_TEAL, lw=1.0, ls="-.", alpha=0.70, zorder=1)
    ax3.text(xmin * 1.4, 42.6, "AlphaGenome AVI (+41.6) · PolyFun (+41.1)", ha="left", va="bottom",
             fontsize=8.0, color=C_GOLD, fontweight="bold")

    res_p, yh_p, lo_p, hi_p = ols_ci(ms["log10_flops"].values, ms["p500_fine"].values, lx_grid)
    res_cl = stats.linregress(ms["log10_flops"].values, ms["p500_clean"].values)
    ax3.fill_between(x_grid, lo_p, hi_p, color=C_NAVY, alpha=0.11, lw=0, zorder=2)
    ax3.plot(x_grid, yh_p, color=C_DARK, lw=2.0, zorder=5)

    evo_p = ms[ms["family"] == "Evo 2 (Causal 1-bp)"].sort_values("flops")
    ax3.plot(evo_p["flops"], evo_p["p500_fine"], color=C_NAVY, lw=1.6, alpha=0.70, zorder=6)

    for fam, st in FAM_STYLE.items():
        sf = ms[ms["family"] == fam]
        ax3.scatter(sf["flops"], sf["p500_fine"], s=st["s"], c=st["color"], marker=st["marker"],
                    edgecolors="#FFFFFF", linewidths=0.9, zorder=8)

    d2_p500 = np.where(ms["tag"] == "carbon_3b", -8.16, np.where(ms["tag"] == "carbon_8b", -3.00, 0.0))
    ax3.scatter(ms["flops"], d2_p500, s=36, c=C_RED, marker="x", alpha=0.72, linewidths=1.3, zorder=4)
    ax3.text(xmax * 0.85, -4.8, "Dense L2 (no SAE): ≤ 0.0 nats (16/16)", ha="right", va="top",
             fontsize=8.2, color=C_RED, fontweight="bold")

    y40_p = float(ms[ms["tag"] == "evo2_20b_40b"]["p500_fine"].iloc[0])
    ax3.annotate("Evo 2 40B/20B*\n+45.1 nats", (x40, y40_p), xytext=(6, 8), textcoords="offset points",
                 ha="right", va="bottom", fontsize=8.2, color=C_NAVY, fontweight="bold", linespacing=1.1)

    ax3.text(0.03, 0.96,
             f"All 494 loci: R² = {res_p.rvalue**2:.2f}, {fmt_p_plain(res_p.pvalue)} (+{res_p.slope:.1f}/dec)\n"
             f"Clean 493 loci: R² = {res_cl.rvalue**2:.2f}, {fmt_p_plain(res_cl.pvalue)}",
             transform=ax3.transAxes, ha="left", va="top", fontsize=8.4, color=C_DARK, linespacing=1.32)

    handles = [
        plt.Line2D([], [], color=st["color"], marker=st["marker"], linestyle="None", markersize=7.2,
                   markeredgecolor="#FFFFFF", markeredgewidth=0.6, label=st["short"])
        for st in FAM_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=4,
               columnspacing=1.6, handletextpad=0.45, fontsize=9.2)
    save_fig(fig, "nmi_fig1_scaling.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 3 (NEW): MECHANISTIC SAE BIOLOGY
# ==============================================================================
def render_fig3():
    setup_nmi_rc()
    resc = json.loads((P500 / "step13b_concrete_enhancer_rescues.json").read_text())
    spec = pd.read_csv(SC / "step13b_evo2_latent_specialization.tsv", sep="\t")

    fig = plt.figure(figsize=(14.6, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.38, 1.0],
                          hspace=0.42, wspace=0.28)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    gs_b = gs[1, :].subgridspec(1, 2, wspace=0.35)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    # Panel a
    clean_ax(ax_a, "y")
    add_panel_label(ax_a, "a", x=-0.10, y=1.06)
    ax_a.set_title("Enhancer readout ablation & Ti/Tv decoupling (Evo 2 40B/20B*)", loc="left", fontweight="bold", pad=6)

    steps = [
        ("Dense L2\n(no SAE)",       0.499, 0.761, C_RED),
        ("SAE L1\n(all 65K)",        0.444, 0.656, "#EA580C"),
        ("Linear SAE\n(|α·Δz|)",     0.553, 0.528, C_ORANGE),
        ("Hard mask\n(signed)",      0.585, 0.578, "#0284C7"),
        ("SAE-Mag\n(unsigned)",      0.629, 0.627, C_VIOLET),
        ("Norm.\n(÷ u+m)",           0.668, 0.563, C_TEAL),
        ("SUTTON\n(+DHS wt)",        0.683, 0.541, C_NAVY),
        ("Ref-only\nSAE",            0.656, 0.536, "#64748B"),
        ("PhyloP+\n× DHS",           0.646, np.nan, "#94A3B8"),
        ("PhyloP\n447-way",          0.660, np.nan, "#94A3B8"),
    ]
    x = np.arange(len(steps))
    vals = [s[1] for s in steps]
    titv = [s[2] for s in steps]
    cols = [s[3] for s in steps]

    ax_a.bar(x, vals, width=0.64, color=cols, alpha=0.88, edgecolor="#FFFFFF", linewidth=0.8, zorder=3)
    ax_a.axvline(6.5, color=C_AXIS, ls="--", lw=1.0, zorder=2)
    ax_a.text(8.0, 0.735, "Held-out controls", fontsize=8.4, color=C_MUTED, fontweight="bold", ha="center", va="top")
    for xi, v in zip(x, vals):
        ax_a.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK)

    ax_a.set_ylim(0.40, 0.765)
    ax_a.set_ylabel("TraitGym Enhancers AUROC (N = 1,500)")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([s[0] for s in steps], fontsize=7.9)

    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(C_CRIM)
    ax_a2.tick_params(axis="y", colors=C_CRIM, labelsize=8.8)
    valid_tv = [(xi, tv) for xi, tv in zip(x, titv) if not np.isnan(tv)]
    ax_a2.plot([p[0] for p in valid_tv], [p[1] for p in valid_tv], color=C_CRIM, marker="o",
               markersize=5.2, lw=1.7, ls="-", zorder=6)
    ax_a2.set_ylim(0.45, 0.86)
    ax_a2.set_ylabel("Substitution chemistry (AUROC for is_tv)", color=C_CRIM, fontsize=9.3)
    ax_a2.annotate("Ti/Tv bias:\n0.761 to 0.541", xy=(6, 0.541), xytext=(4.1, 0.805),
                   arrowprops=dict(arrowstyle="->", color=C_CRIM, lw=1.1),
                   fontsize=8.2, color=C_CRIM, fontweight="bold", ha="center")

    # Panel c
    clean_ax(ax_c, "y")
    add_panel_label(ax_c, "c", x=-0.14, y=1.06)
    ax_c.set_title("Evo 2 65K SAE latent specialization across scale", loc="left", fontweight="bold", pad=6)

    order_m = ["Evo 2 1B_base", "Evo 2 7B_base", "Evo 2 7B (1M)", "Evo 2 40B/20B*"]
    sp = spec.set_index("model").loc[order_m].reset_index()
    xm = np.arange(len(sp))
    xlabels_m = ["Evo 2 1B\n(d=1,920)", "Evo 2 7B\nbase\n(d=4,096)", "Evo 2 7B\n1M\n(d=4,096)", "Evo 2\n40B/20B*\n(d=8,192)"]

    l1 = ax_c.plot(xm, sp["nc_reg_cnt"], color=C_NAVY, marker="o", markersize=7.5, lw=2.3,
                   label="Conserved NC-DHS latents (PhyloP≥0.3, w_dhs≥0.5)", zorder=5)
    for xi, yv in zip(xm, sp["nc_reg_cnt"]):
        ax_c.annotate(f"{int(yv)}", (xi, yv), xytext=(0, 7), textcoords="offset points",
                      ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_NAVY)
    ax_c.set_ylim(60, 172)
    ax_c.set_ylabel("Conserved NC-DHS latents (count)", color=C_NAVY)
    ax_c.tick_params(axis="y", colors=C_NAVY)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(xlabels_m, fontsize=8.5)

    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color(C_ORANGE)
    ax_c2.tick_params(axis="y", colors=C_ORANGE, labelsize=9.0)
    l2 = ax_c2.plot(xm, sp["cds_dom_pct"], color=C_ORANGE, marker="s", markersize=7.0, lw=2.0, ls="--",
                    label="CDS-dominant active latents (%)", zorder=4)
    for xi, yv in zip(xm, sp["cds_dom_pct"]):
        dy = -14 if xi > 0 else 7
        ax_c2.annotate(f"{yv:.1f}%", (xi, yv), xytext=(0, dy), textcoords="offset points",
                       ha="center", va="bottom" if dy > 0 else "top", fontsize=8.8, fontweight="bold", color=C_ORANGE)
    ax_c2.set_ylim(0, 31)
    ax_c2.set_ylabel("CDS-dominant latents (% of active 65K)", color=C_ORANGE)

    lines_c = l1 + l2
    ax_c.legend(lines_c, [l.get_label() for l in lines_c], loc="upper center",
                bbox_to_anchor=(0.5, 0.99), fontsize=8.0, frameon=False)

    # Panel b: Two concrete held-out even-chr rescues (zero bar/box collision!)
    motif_clean = {
        "TF_HNF1": "HNF1", "TF_SP1_GC": "SP1/GC", "TF_CREB_ATF": "CREB/ATF",
        "RNA_POLYA": "PolyA", "TF_PDX1_HOMEODOM": "PDX1", "TF_CTCF_CORE": "CTCF",
    }

    def plot_rescue(ax, entry, panel_lbl, title_main):
        clean_ax(ax, "x")
        if panel_lbl:
            add_panel_label(ax, panel_lbl, x=-0.16, y=1.12)
        cancel_pct = 100.0 * (1.0 - entry["signed_cancel_ratio"])
        sub_txt = (f"PIP = {entry['unif_pip']:.2f} · SUTTON #{entry['rk_sut']}/{entry['n_snvs']} vs. "
                   f"Dense L2 #{entry['rk_d2']}/{entry['n_snvs']} · {entry['bg_mass_pct']:.1f}% bg mass · "
                   f"{cancel_pct:.1f}% sign cancel.")
        ax.set_title(f"{title_main}\n{sub_txt}", loc="left", fontsize=9.1, pad=7, linespacing=1.35)
        # Bold first line via clean text? Keep title crisp and clean!

        feats = entry["top_feats"][:5][::-1]
        y_pos = np.arange(len(feats))
        losses = [f["loss"] for f in feats]
        gains  = [f["gain"] for f in feats]
        labels = [f"F{f['latent']} ({motif_clean.get(f['top_motif'], f['top_motif'])} {f['motif_fc']:.1f}×)" for f in feats]

        ax.barh(y_pos, losses, height=0.56, color=C_NAVY, alpha=0.88, label="Ref-to-Alt loss |Δz⁻|", zorder=3)
        ax.barh(y_pos, gains, left=losses, height=0.56, color=C_TEAL, alpha=0.78, label="Ref-to-Alt gain |Δz⁺|", zorder=3)
        for yi, f in zip(y_pos, feats):
            tot = f["loss"] + f["gain"]
            ax.text(tot + 0.55, yi, f"{f['contrib_pct']:.1f}%", va="center", ha="left",
                    fontsize=8.5, color=C_DARK, fontweight="bold")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel("Unsigned ±64 bp sparse latent shift (|Δz|)")
        xmax_b = max(f["loss"] + f["gain"] for f in feats) * 1.28
        ax.set_xlim(0, xmax_b)
        ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.45), fontsize=8.3,
                  facecolor="#FFFFFF", framealpha=0.88, edgecolor="none")

    plot_rescue(ax_b1, resc[1], "b",
                "Type 2 Diabetes · chr10:79205218 T>C (intronic)")
    plot_rescue(ax_b2, resc[0], "",
                "Prostate Cancer · chr2:63050708 C>G (promoter-2kb)")

    save_fig(fig, "nmi_fig3_sae_biology.png")
    plt.close(fig)


# ==============================================================================
# FIGURE 4: EASY VS HARD + Ti/Tv-STRATIFIED 4-TASK TRANSFER
# ==============================================================================
def render_fig4():
    setup_nmi_rc()
    pm = pd.read_csv(SC / "extended_data_table2_per_model_4task.tsv", sep="\t")
    eh = pd.read_csv(SC / "enhancers_vs_easy_scaling_summary.tsv", sep="\t").set_index("tag")
    pm["flops"] = 10.0 ** pm["lx"]
    pm["tg_prom_llr"] = pm["tag"].map(eh["tg_prom_llr"])
    pm["tg_enh_llr"]  = pm["tag"].map(eh["tg_enh_llr"])
    pm["me_easy_llr"] = pm["tag"].map(eh["me_easy_llr"])
    pm["me_enh_llr"]  = pm["tag"].map(eh["me_enh_llr"])

    fig, axes = plt.subplots(4, 2, figsize=(13.4, 11.8), sharex=True)
    plt.subplots_adjust(hspace=0.36, wspace=0.22, top=0.885, bottom=0.06)

    xmin = pm["flops"].min() * 0.45
    xmax = pm["flops"].max() * 4.5
    lx_grid = np.linspace(pm["lx"].min(), pm["lx"].max(), 100)
    x_grid = 10.0 ** lx_grid
    lx = pm["lx"].values
    x = pm["flops"].values

    panels = [
        (axes[0, 0], "a", "TraitGym Promoters (N = 130)", "AUROC", (0.42, 0.92), 0.50,
         [("SUTTON", pm["tg_prom_sutton"].values, C_NAVY, "o", "-"),
          ("Dense L2", pm["tg_prom_d2"].values, C_RED, "x", ":"),
          ("|LLR|", pm["tg_prom_llr"].values, C_SLATE, "^", "--")]),
        (axes[0, 1], "b", "TraitGym Enhancers (dELS + pELS, N = 1,500)", "AUROC", (0.42, 0.77), 0.50,
         [("SUTTON", pm["tg_enh_sutton"].values, C_NAVY, "o", "-"),
          ("Dense L2", pm["tg_enh_d2"].values, C_RED, "x", ":"),
          ("|LLR|", pm["tg_enh_llr"].values, C_SLATE, "^", "--")]),

        (axes[1, 0], "c", "Mendelian Promoters / Splice / UTR (N = 1,090)", "AUROC", (0.42, 0.98), 0.50,
         [("SAE-Mag", pm["me_easy_regDom_mag_pure"].values, C_VIOLET, "o", "-"),
          ("Dense L2", pm["me_easy_dense_l2"].values, C_RED, "x", ":"),
          ("−LLR", pm["me_easy_llr"].values, C_SLATE, "^", "--")]),
        (axes[1, 1], "d", "Mendelian Enhancers & Intronic (N = 150)", "AUROC", (0.42, 1.03), 0.50,
         [("SAE-Mag", pm["me_enh_regDom_mag_pure"].values, C_VIOLET, "o", "-"),
          ("NC SAE-Mag", pm["me_enh_nc_dhs_mag"].values, C_TEAL, "s", "-."),
          ("Dense L2", pm["me_enh_dense_l2"].values, C_RED, "x", ":"),
          ("−LLR", pm["me_enh_llr"].values, C_SLATE, "^", "--")]),

        (axes[2, 0], "e", "CAGI5 MPRA Promoters (4 elem., N = 782)", "Spearman ρ", (-0.12, 0.48), 0.0,
         [("SAE-Mag", pm["mp_prom_regDom_mag_pure"].values, C_VIOLET, "o", "-"),
          ("SUTTON", pm["mp_prom_sutton_or"].values, C_NAVY, "s", "-."),
          ("Dense L2", pm["mp_prom_dense_l2"].values, C_RED, "x", ":")]),
        (axes[2, 1], "f", "CAGI5 MPRA Enhancers — Transitions (Ti, N = 552)", "Spearman ρ", (-0.15, 0.42), 0.0,
         [("SAE-Mag", pm["mp_enh_ti_regDom_mag_pure"].values, C_VIOLET, "o", "-"),
          ("NC SAE-Mag", pm["mp_enh_ti_nc_dhs_mag"].values, C_TEAL, "s", "-."),
          ("Dense L2", pm["mp_enh_ti_dense_l2"].values, C_RED, "x", ":")]),

        (axes[3, 0], "g", "GTEx eQTL Promoters (N = 392)", "AUROC", (0.45, 0.635), 0.50,
         [("SUTTON", pm["gx_prom_sutton_or"].values, C_NAVY, "o", "-"),
          ("NC SAE-Mag", pm["gx_prom_nc_dhs_mag"].values, C_TEAL, "s", "-."),
          ("Dense L2", pm["gx_prom_dense_l2"].values, C_RED, "x", ":")]),
        (axes[3, 1], "h", "GTEx eQTL Enhancers — Transversions (Tv, N = 360)", "AUROC", (0.44, 0.705), 0.50,
         [("SAE-Mag", pm["gx_enh_tv_regDom_mag_pure"].values, C_VIOLET, "o", "-"),
          ("NC SAE-Mag", pm["gx_enh_tv_nc_dhs_mag"].values, C_TEAL, "s", "-."),
          ("Dense L2", pm["gx_enh_tv_dense_l2"].values, C_RED, "x", ":")]),
    ]

    for ax, letter, title, ylab, ylim, ref_y, series in panels:
        clean_ax(ax, "y")
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.axhline(ref_y, color=C_AXIS, lw=0.85, zorder=1)
        ax.set_ylabel(ylab, fontsize=10.0)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10.2, pad=5)
        add_panel_label(ax, letter, x=-0.12, y=1.04)

        stat_lines = []
        for name, yv, col, mk, ls in series:
            mask = np.isfinite(yv)
            res, yh, lo, hi = ols_ci(lx[mask], yv[mask], lx_grid)
            if ls == "-":
                ax.fill_between(x_grid, lo, hi, color=col, alpha=0.10, lw=0, zorder=2)
            ax.plot(x_grid, yh, color=col, lw=1.8 if ls == "-" else 1.4, ls=ls, alpha=0.88, zorder=4)
            ax.scatter(x[mask], yv[mask], s=42 if mk != "x" else 36, c=col, marker=mk,
                       edgecolors="#FFFFFF" if mk != "x" else None, linewidths=0.7 if mk != "x" else 1.3,
                       alpha=0.92, zorder=6)
            p_str = fmt_p_plain(res.pvalue) if res.pvalue < 0.05 else "n.s."
            v20 = yv[-1]
            stat_lines.append((col, f"{name}: R²={res.rvalue**2:.2f} ({p_str}) · 20B*={v20:.3f}"))

        for idx, (col, txt) in enumerate(stat_lines):
            ax.text(0.025, 0.96 - idx * 0.112, txt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8.2, color=col, fontweight="bold" if idx == 0 else "normal",
                    bbox=dict(facecolor="#FFFFFF", alpha=0.78, edgecolor="none", pad=0.8), zorder=9)

    axes[3, 0].set_xlabel("Pretraining compute, C ≈ 6ND (FLOPs)", labelpad=5)
    axes[3, 1].set_xlabel("Pretraining compute, C ≈ 6ND (FLOPs)", labelpad=5)

    fig.text(0.28, 0.962, "Promoters & transcribed DNA", ha="center", va="bottom",
             fontsize=11.5, fontweight="bold", color=C_MUTED)
    fig.text(0.74, 0.962, "Distal & proximal enhancers (Ti/Tv-stratified in f, h)", ha="center", va="bottom",
             fontsize=11.5, fontweight="bold", color=C_NAVY)

    leg_h = [
        plt.Line2D([], [], color=C_NAVY,   marker="o", lw=1.8, markersize=6, label="SUTTON (norm. Track 1+2)"),
        plt.Line2D([], [], color=C_VIOLET, marker="o", lw=1.8, markersize=6, label="SAE-Mag (unnorm. RegDom)"),
        plt.Line2D([], [], color=C_TEAL,   marker="s", lw=1.5, ls="-.", markersize=5.5, label="NC SAE-Mag (unnorm. Track 2)"),
        plt.Line2D([], [], color=C_RED,    marker="x", lw=1.4, ls=":", markersize=6, label="Dense L2 (no SAE)"),
        plt.Line2D([], [], color=C_SLATE,  marker="^", lw=1.4, ls="--", markersize=5.5, label="Raw LM LLR / |LLR|"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.5, 0.946), ncol=5,
               columnspacing=1.2, handletextpad=0.4, fontsize=8.8)

    save_fig(fig, "nmi_fig4_multitask_titv.png")
    plt.close(fig)


if __name__ == "__main__":
    render_fig1()
    render_fig3()
    render_fig4()
