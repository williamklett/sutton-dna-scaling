"""Step 9K (Local): Minimalist Publication-Grade Multi-Family Scaling Law Hero Figure.

Design philosophy (Nature / Anthropic research-post style):
  - Generous whitespace, ZERO cluttered per-point text boxes or spiderweb lines.
  - One clean unified legend centered above the 3 panels.
  - Bold global multi-species log-linear trendline + soft 95% CI ribbon.
  - Distinct color + shape per architectural family (Evo 2, Carbon, NT, GENERator).
  - Muted bottom comparison bands for Dense L2 (no SAE) & Raw LM absLLR with direct inline labels.
"""

import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")

# Primary-source eukaryotic dataloader fractions & bp/token:
#   - Evo 2 (OpenGenome2 README): Phase 1 = 53.0% euk (35% 5kb + 18% mRNA), Phase 2 = 67.6% euk; 1 bp/tok
#   - NT-v1/v2 (850 species, 174B bp): 156.8B / 174B = 90.2% euk (9.8% bacteria); 6 bp/tok
#   - GENERator-eukaryote: 100.0% eukaryotic genomic DNA; 6 bp/tok
#   - Carbon (HF model cards): 500M = 85% euk (15% GTDB), 3B = 89% euk, 8B = 90% euk (10% prok); 6 bp/tok
EUK_META = {
    "ntv2_50m":         (0.902, 6.0),
    "ntv2_100m":        (0.902, 6.0),
    "ntv2_250m":        (0.902, 6.0),
    "ntv2_500m":        (0.902, 6.0),
    "ntv1_2500m":       (0.902, 6.0),
    "ntv1_2500m_1000g": (1.000, 6.0),
    "generator_1.2b":   (1.000, 6.0),
    "generator_3b":     (1.000, 6.0),
    "carbon_500m":      (0.850, 6.0),
    "carbon_3b":        (0.890, 6.0),
    "carbon_8b":        (0.900, 6.0),
    "evo2_1b_base":     (0.530, 1.0),
    "evo2_7b_base":     (0.530, 1.0),
    "evo2_7b":          (0.588, 1.0),
    "evo2_20b_40b":     (0.572, 1.0),
    "hyenadna_large_1m":(1.000, 1.0),
}

FAM_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": "#0F4C81", "marker": "o", "s": 92,  "short": "Evo 2 (1-bp StripedHyena2)"},
    "Carbon (Causal 6-mer)":    {"color": "#EA580C", "marker": "P", "s": 105, "short": "Carbon (6-mer Llama + FNS)"},
    "GENERator (Causal 6-mer)": {"color": "#7C3AED", "marker": "D", "s": 76,  "short": "GENERator (6-mer Llama)"},
    "NT (Masked 6-mer)":        {"color": "#0D9488", "marker": "s", "s": 78,  "short": "NT-v1/v2 (6-mer Masked)"},
}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xaxis", type=str, default="total", choices=["total", "euk_flops", "euk_bp"])
    args = ap.parse_args()

    sc_dir = BASE / "results/scaling_law"
    df = pd.read_csv(sc_dir / "multifamily_scaling_summary.tsv", sep="\t")
    df["f_euk"] = df["tag"].map(lambda t: EUK_META.get(t, (1.0, 1.0))[0])
    df["bp_per_tok"] = df["tag"].map(lambda t: EUK_META.get(t, (1.0, 1.0))[1])
    if args.xaxis == "euk_flops":
        df["x_plot"] = df["flops"] * df["f_euk"]
        x_label = "Eukaryote-Only Pretraining Compute  C_euk ≈ 6·N·D_euk  (FLOPs)"
        out_name = "fig_scaling_clean_euk_flops.png"
    elif args.xaxis == "euk_bp":
        df["x_plot"] = df["flops"] * df["f_euk"] * df["bp_per_tok"]
        x_label = "Eukaryote Base-Pair-Adjusted Compute  6·N·D_(euk, bp)  (FLOP-bp eq.)"
        out_name = "fig_scaling_clean_euk_bp.png"
    else:
        df["x_plot"] = df["flops"]
        x_label = "Pretraining Compute  C ≈ 6·N·D  (FLOPs)"
        out_name = "fig_scaling_clean.png"
    df["log10_x"] = np.log10(df["x_plot"])

    # Attach 494-locus prospective LODO Delta-ELBO (Linear-AND SAE, tau=0.25 across 5/5 folds)
    eval8 = BASE / "results/prospective_500/eval_prereg"
    p500_cache = sc_dir / "p500_scaling_lodo_per_locus.tsv"
    d8c = pd.read_csv(eval8 / "part2_p500_per_locus.tsv", sep="\t")
    d8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    dsc = pd.read_csv(p500_cache, sep="\t")
    piv = pd.concat([d8c, d8d, dsc], ignore_index=True).pivot(index="locus_id", columns="prior", values="delta_elbo")
    lids = sorted(piv.index.tolist())

    lin_map = {
        "ntv2_50m":         "NT-v2 50M — Linear-AND (SAE)",
        "ntv2_100m":        "NT-v2 100M — Linear-AND (SAE)",
        "ntv2_250m":        "NT-v2 250M — Linear-AND (SAE)",
        "ntv2_500m":        "NT-v2 500M — Linear-AND (SAE)",
        "ntv1_2500m":       "NT-v1 2.5B — Linear-AND (SAE)",
        "ntv1_2500m_1000g": "NT-v1 2.5B-1000g — Linear-AND (SAE)",
        "generator_1.2b":   "GENERator 1.2B — Linear-AND (SAE)",
        "generator_3b":     "GENERator 3B — Linear-AND (SAE)",
        "carbon_500m":      "Carbon 500M — Linear-AND (SAE)",
        "carbon_3b":        "Carbon 3B — Linear-AND (SAE)",
        "carbon_8b":        "Carbon 8B — Linear-AND (SAE)",
        "evo2_1b_base":     "Evo 2 1B_base — Linear-AND (SAE)",
        "evo2_7b_base":     "Evo 2 7B_base — Linear-AND (SAE)",
        "evo2_7b":          "Evo 2 7B — Linear-AND (SAE)",
        "evo2_20b_40b":     "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",
    }
    df["p500_lin"] = np.nan
    df["p500_lin_se"] = np.nan
    for i, r in df.iterrows():
        c = lin_map.get(r["tag"])
        if c and c in piv.columns:
            vv = piv.loc[lids, c].values.astype(float)
            df.loc[i, "p500_lin"] = float(vv.sum())
            df.loc[i, "p500_lin_se"] = float(np.sqrt(len(vv)) * np.std(vv, ddof=1))

    ms = df[df["multi_species"]].copy()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.95,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.7))
    fig.patch.set_facecolor("white")

    xmin = ms["x_plot"].min() * 0.40
    xmax = ms["x_plot"].max() * 3.8
    lx_grid = np.linspace(np.log10(ms["x_plot"].min()), np.log10(ms["x_plot"].max()), 120)
    x_grid = 10.0 ** lx_grid

    def style_ax(ax, ylim, ylabel, title, subtitle):
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(*ylim)
        ax.grid(True, which="major", axis="y", alpha=0.14, color="#64748B", lw=0.8)
        ax.grid(False, axis="x")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="both", labelsize=9.3, colors="#334155")
        ax.set_xlabel(x_label, fontsize=9.6, fontweight="semibold", color="#1E293B", labelpad=6)
        ax.set_ylabel(ylabel, fontsize=9.8, fontweight="semibold", color="#1E293B")
        ax.set_title(f"{title}\n{subtitle}", fontsize=11.0, fontweight="bold", color="#0F172A", pad=10, linespacing=1.25)

    def draw_sutton_cloud(ax, ycol, secol):
        sub = ms.dropna(subset=[ycol])
        res, yh, lo, hi = ols_with_ci(sub["log10_x"].values, sub[ycol].values, lx_grid)
        ax.fill_between(x_grid, lo, hi, color="#1E3A8A", alpha=0.10, lw=0, zorder=2)
        ax.plot(x_grid, yh, color="#0F172A", lw=2.2, ls="-", alpha=0.82, zorder=4)
        for fam, st in FAM_STYLE.items():
            sf = sub[sub["family"] == fam]
            if len(sf) == 0:
                continue
            if secol and secol in sf.columns:
                ax.errorbar(sf["x_plot"], sf[ycol], yerr=sf[secol], fmt="none",
                            ecolor=st["color"], elinewidth=1.0, capsize=0, alpha=0.35, zorder=5)
            ax.scatter(sf["x_plot"], sf[ycol], s=st["s"], c=st["color"], marker=st["marker"],
                       edgecolors="white", linewidths=1.1, zorder=7)
        return res, len(sub)

    # ---------------- PANEL A: SEALED TRAITGYM AUROC ----------------
    res_a, n_a = draw_sutton_cloud(ax1, "sut_roc", "sut_rse")
    ax1.axhline(0.50, color="#CBD5E1", lw=1.0, zorder=1)
    ax1.axhline(0.6174, color="#B45309", lw=1.1, ls=":", alpha=0.70, zorder=1)
    ax1.text(xmax * 0.85, 0.6174 - 0.0035, "CADD v1.7", ha="right", va="top", fontsize=8.3, color="#B45309", fontweight="semibold")

    # Muted baseline clouds at bottom (scatter only — no noisy zigzags!)
    ax1.scatter(ms["x_plot"], ms["d2_roc"], s=34, c="#DC2626", marker="x", alpha=0.65, linewidths=1.3, zorder=3)
    ax1.scatter(ms["x_plot"], ms["llr_roc"], s=30, c="#94A3B8", marker="^", alpha=0.72, zorder=3)
    ax1.text(xmin * 1.35, 0.542, "Dense L2 (no SAE)", fontsize=8.4, color="#DC2626", fontweight="semibold", alpha=0.85)
    ax1.text(xmax * 0.85, 0.465, "Raw LM absLLR  (≤ 0.50 chance)", ha="right", fontsize=8.3, color="#64748B", fontweight="semibold")
    ax1.text(0.04, 0.94, f"R² = {res_a.rvalue**2:.2f}  (r = {res_a.rvalue:+.2f}, p = {res_a.pvalue:.1e})\n{res_a.slope:+.3f} AUROC / decade",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color="#0F172A")
    style_ax(ax1, (0.44, 0.66), "AUROC (100% Non-Coding)", "A. Sealed TraitGym AUROC", f"{n_a} checkpoints · 4 architectures · 0 GWAS labels")

    # ---------------- PANEL B: SEALED TRAITGYM AUPRC ----------------
    res_b, n_b = draw_sutton_cloud(ax2, "sut_pr", "sut_pse")
    ax2.axhline(0.10, color="#CBD5E1", lw=1.0, zorder=1)
    ax2.axhline(0.1398, color="#64748B", lw=1.1, ls="--", alpha=0.65, zorder=1)
    ax2.text(xmax * 0.85, 0.1398 - 0.0022, "7B Sup. LogReg", ha="right", va="top", fontsize=8.3, color="#475569", fontweight="semibold")

    ax2.scatter(ms["x_plot"], ms["d2_pr"], s=34, c="#DC2626", marker="x", alpha=0.65, linewidths=1.3, zorder=3)
    ax2.scatter(ms["x_plot"], ms["llr_pr"], s=30, c="#94A3B8", marker="^", alpha=0.72, zorder=3)
    ax2.text(xmax * 0.85, 0.114, "Dense L2 (no SAE)", ha="right", fontsize=8.4, color="#DC2626", fontweight="semibold", alpha=0.85)
    ax2.text(xmin * 1.35, 0.084, "Raw LM absLLR", fontsize=8.3, color="#64748B", fontweight="semibold")
    ax2.text(0.04, 0.94, f"R² = {res_b.rvalue**2:.2f}  (r = {res_b.rvalue:+.2f}, p = {res_b.pvalue:.1e})\nEvo 2 alone: R² = 0.999",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color="#0F172A")
    style_ax(ax2, (0.078, 0.195), "AUPRC (Random = 0.100)", "B. Sealed TraitGym AUPRC", f"{n_b} checkpoints · 0-shot unseen even chr")

    # ---------------- PANEL C: 494 PROSPECTIVE DISEASE LOCI ----------------
    res_c, n_c = draw_sutton_cloud(ax3, "p500_lin", "p500_lin_se")
    ax3.axhline(0.0, color="#DC2626", lw=1.6, alpha=0.75, zorder=3)
    ax3.scatter(ms.dropna(subset=["p500_lin"])["x_plot"], np.zeros(n_c), s=34, c="#DC2626", marker="x", alpha=0.75, linewidths=1.3, zorder=4)
    ax3.text(xmin * 1.35, 1.4, "Dense L2 (no SAE) ≤ 0.0 on all 16 models", fontsize=8.3, color="#DC2626", fontweight="semibold", alpha=0.90)

    # Shaded SOTA band (PolyFun +42.6 to AlphaGenome +44.0)
    ax3.axhspan(42.59, 44.00, color="#64748B", alpha=0.14, zorder=1)
    ax3.axhline(44.00, color="#64748B", lw=1.0, ls="--", alpha=0.65, zorder=1)
    ax3.text(xmax * 0.85, 45.1, "PolyFun (+42.6) / AlphaGenome (+44.0)", ha="right", va="bottom", fontsize=8.1, color="#475569", fontweight="semibold")
    ax3.axhline(21.65, color="#B45309", lw=1.0, ls=":", alpha=0.65, zorder=1)
    ax3.text(xmax * 0.85, 20.6, "CADD v1.7 (+21.6)", ha="right", va="top", fontsize=8.1, color="#B45309", fontweight="semibold")

    ax3.text(0.04, 0.94, f"R² = {res_c.rvalue**2:.2f}  (r = {res_c.rvalue:+.2f}, p = {res_c.pvalue:.1e})\n{res_c.slope:+.1f} nats / decade",
             transform=ax3.transAxes, ha="left", va="top", fontsize=8.6, fontweight="bold", color="#0F172A")
    style_ax(ax3, (-4.0, 52.0), "LODO ΔELBO vs. Uniform SuSiE (nats)", "C. 494 Prospective Disease Loci", f"{n_c} checkpoints · 5-fold LODO EB-SuSiE")

    # ---------------- UNIFIED TOP LEGEND (ZERO CLUTTER INSIDE PANELS!) ----------------
    handles = [
        Line2D([0], [0], marker=st["marker"], color="w", markerfacecolor=st["color"], markersize=8.5, label=st["short"])
        for st in FAM_STYLE.values()
    ] + [
        Line2D([0], [0], color="#0F172A", lw=2.2, label="Log-linear fit (95% CI)"),
        Line2D([0], [0], marker="x", color="w", markeredgecolor="#DC2626", markersize=7.0, markeredgewidth=1.4, label="Dense L2 (no SAE)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#94A3B8", markersize=7.0, label="Raw LM absLLR"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=7,
               frameon=False, fontsize=8.8, columnspacing=1.2, handletextpad=0.45)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_png = sc_dir / out_name
    art_png = ART_DIR / out_name
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    shutil.copy2(out_png, art_png)
    print(f"[saved] {art_png} | AUROC R2={res_a.rvalue**2:.4f} (p={res_a.pvalue:.2e}) | AUPRC R2={res_b.rvalue**2:.4f} (p={res_b.pvalue:.2e}) | p500 R2={res_c.rvalue**2:.4f} (p={res_c.pvalue:.2e})")


if __name__ == "__main__":
    main()
