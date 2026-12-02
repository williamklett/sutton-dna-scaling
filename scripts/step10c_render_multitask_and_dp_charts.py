"""Step 10C: Render Two Publication-Grade FT-Editorial Figures:
  1. fig_multitask_4panel_scaling.png — 4-Task Multi-Family Compute Scaling Across All 16 Frozen SAEs
     (TraitGym Complex GWAS + TraitGym Mendelian NC + CAGI5 Wet-Lab MPRA + GTEx v8 eQTLs).
  2. fig_dense_probe_interference_20b.png — Fair Odd-Chr Dense Linear Probe Control (1B -> 20B):
     Coding Scaling vs. Non-Coding Representational Interference Across TraitGym & 494 Disease Loci.
"""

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
SC_DIR = BASE / "results/scaling_law"
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
FIG_OUT = BASE / "results/poster_charts"
FIG_OUT.mkdir(parents=True, exist_ok=True)

# Exact unified palette from poster_chart1_hero_scaling.png
FAM_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": "#0F4C81", "marker": "o", "ms": 7.5, "label": "Evo 2 (1-bp StripedHyena2)"},
    "NT (Masked 6-mer)":        {"color": "#0D9488", "marker": "s", "ms": 6.6, "label": "NT-v1/v2 (6-mer Masked)"},
    "GENERator (Causal 6-mer)": {"color": "#7C3AED", "marker": "D", "ms": 6.6, "label": "GENERator (6-mer Llama)"},
    "Carbon (Causal 6-mer)":    {"color": "#EA580C", "marker": "P", "ms": 7.4, "label": "Carbon (6-mer Llama + FNS)"},
    "Human-Only Control":       {"color": "#64748B", "marker": "X", "ms": 7.2, "label": "Human-Only Control (excl. fit)"},
}

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "savefig.facecolor": "#ffffff",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
})


def fit_band(x, y, xgrid):
    lr = stats.linregress(x, y)
    yhat = lr.intercept + lr.slope * xgrid
    n = len(x)
    s_err = np.sqrt(np.sum((y - (lr.intercept + lr.slope * x)) ** 2) / max(n - 2, 1))
    tval = stats.t.ppf(0.975, max(n - 2, 1))
    xm = np.mean(x)
    sxx = np.sum((x - xm) ** 2)
    ci = tval * s_err * np.sqrt(1.0 / n + (xgrid - xm) ** 2 / max(sxx, 1e-12))
    return lr, yhat, yhat - ci, yhat + ci


def style_logx_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.7, linestyle="-", zorder=0)
    ax.set_xlim(19.65, 24.75)
    ax.set_xticks([20, 21, 22, 23, 24])
    ax.set_xticklabels([r"$10^{20}$", r"$10^{21}$", r"$10^{22}$", r"$10^{23}$", r"$10^{24}$"], fontsize=9.2)
    ax.tick_params(axis="y", labelsize=9.2)


def render_4panel_multitask():
    df_tg = pd.read_csv(SC_DIR / "multifamily_scaling_summary.tsv", sep="\t")
    df_mt = pd.read_csv(SC_DIR / "multitask_transfer_full_readouts.tsv", sep="\t")
    df_mt_sum = pd.read_csv(SC_DIR / "multitask_transfer_summary.tsv", sep="\t")
    df_mt = df_mt.merge(
        df_mt_sum[["tag", "mend_roc_sut", "mend_ap_sut", "eqtl_roc_sut", "mpra_mrho_sut"]],
        on="tag", how="left"
    )
    # Add official Evo2_40B Mendelian AUROC for reference comparison
    df_mt.loc[df_mt["tag"] == "evo2_20b_40b", "me_roc_neg_llr"] = 0.8244

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.3), dpi=220)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.795, bottom=0.095, wspace=0.22, hspace=0.38)

    # Editorial Header (pure white, Georgia serif, zero top rule!)
    fig.text(
        0.068, 0.954,
        "Zero-shot frozen SAEs uncover compute scaling across four orthogonal human-genetics regimes",
        fontfamily="Georgia", fontsize=16.5, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.068, 0.924,
        "14 multi-species DNA LMs (4 architectures, 9×10¹⁹ to 2.2×10²⁴ FLOPs) + iso-FLOPs human-only control (NT-1000G; HyenaDNA at 10¹⁷ in text). Zero task retraining.",
        fontsize=9.8, color="#475569",
    )

    # Shared compact legend cleanly ABOVE top row titles
    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F4C81", markeredgecolor="white", markersize=7.5, label="Evo 2 (1-bp SH2)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#0D9488", markeredgecolor="white", markersize=6.8, label="NT-v1/v2 (6-mer Masked)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#7C3AED", markeredgecolor="white", markersize=6.6, label="GENERator (6-mer Llama)"),
        Line2D([0], [0], marker="P", color="none", markerfacecolor="#EA580C", markeredgecolor="white", markersize=7.4, label="Carbon (6-mer + FNS)"),
        Line2D([0], [0], marker="X", color="none", markerfacecolor="#64748B", markeredgecolor="white", markersize=7.2, label="NT-1000G (Human Ctrl)"),
        Line2D([0], [0], color="#0F4C81", lw=2.0, label="SAE OLS fit (95% CI)"),
        Line2D([0], [0], marker="x", color="#dc2626", lw=1.1, ls="--", markersize=6.0, label="Dense L2 (no SAE)"),
        Line2D([0], [0], marker="^", color="#94a3b8", lw=0.0, markersize=5.5, label="Raw absLLR / −LLR"),
    ]
    fig.legend(
        handles=leg_handles, loc="upper left", bbox_to_anchor=(0.062, 0.905),
        ncol=4, frameon=False, fontsize=8.8, handletextpad=0.45, columnspacing=1.3,
    )

    xg = np.linspace(19.85, 24.48, 120)

    def plot_panel(ax, df_src, sae_col, d2_col, llr_col, title, subtitle, ylabel, ylim,
                   sae_name="SUTTON SAE", llr_name="Raw absLLR", ref_lines=None,
                   d2_fit=False, llr_fit=False, evo2_trace=False, annot_1000g=False,
                   box_loc="upper left", show_evo2_r2=False):
        style_logx_ax(ax)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=9.6, fontweight="bold", color="#1e293b")
        ax.set_xlabel(r"Pretraining compute, $C \approx 6ND$ (FLOPs)", fontsize=9.2, color="#334155")
        ax.set_title(title, loc="left", fontsize=11.0, fontweight="bold", color="#0f172a", pad=15)
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=8.4, color="#475569")

        if ref_lines:
            for yv, rlbl, rcol, x_off in ref_lines:
                ax.axhline(yv, color=rcol, lw=1.0, ls=":", alpha=0.85, zorder=1)
                ax.text(x_off, yv + 0.006 * (ylim[1] - ylim[0]), rlbl, fontsize=7.8, color=rcol, fontweight="bold", ha="right")

        ms = df_src[df_src["multi_species"] == True] if "multi_species" in df_src.columns else df_src[df_src["multi"] == True]
        ctrl = df_src[df_src["tag"] == "ntv1_2500m_1000g"]

        # Plot baselines first (subtle)
        if llr_col and llr_col in ms.columns:
            sub_l = ms.dropna(subset=[llr_col])
            ax.scatter(sub_l["log10_flops"], sub_l[llr_col], marker="^", s=26, color="#94a3b8", alpha=0.72, zorder=2, linewidths=0)
            if llr_fit and len(sub_l) >= 4:
                lr_l, yh_l, _, _ = fit_band(sub_l["log10_flops"].values, sub_l[llr_col].values, xg)
                ax.plot(xg, yh_l, color="#94a3b8", lw=1.2, ls=":", zorder=2)

        if d2_col and d2_col in ms.columns:
            sub_d = ms.dropna(subset=[d2_col])
            ax.scatter(sub_d["log10_flops"], sub_d[d2_col], marker="x", s=28, color="#dc2626", alpha=0.58, zorder=3, linewidths=1.1)
            if d2_fit and len(sub_d) >= 4:
                lr_d, yh_d, _, _ = fit_band(sub_d["log10_flops"].values, sub_d[d2_col].values, xg)
                ax.plot(xg, yh_d, color="#dc2626", lw=1.15, ls="--", alpha=0.75, zorder=3)

        # Main SAE regression band across 14 multi-species models
        sub_s = ms.dropna(subset=[sae_col])
        lr_s, yh_s, lo_s, hi_s = fit_band(sub_s["log10_flops"].values, sub_s[sae_col].values, xg)
        ax.fill_between(xg, lo_s, hi_s, color="#0F4C81", alpha=0.11, zorder=3)
        ax.plot(xg, yh_s, color="#0F4C81", lw=2.0, zorder=4)

        # Optional subtle Evo 2 within-family line
        if evo2_trace:
            ev = sub_s[sub_s["family"] == "Evo 2 (Causal 1-bp)"].sort_values("log10_flops")
            ax.plot(ev["log10_flops"], ev[sae_col], color="#0F4C81", lw=1.1, ls="-", alpha=0.45, zorder=4)

        # Plot family points
        for fam, st in FAM_STYLE.items():
            if fam == "Human-Only Control":
                continue
            fsub = sub_s[sub_s["family"] == fam]
            if len(fsub) > 0:
                ax.scatter(
                    fsub["log10_flops"], fsub[sae_col],
                    marker=st["marker"], s=st["ms"]**2 * 1.15,
                    facecolor=st["color"], edgecolor="white", linewidth=0.7, zorder=6,
                )

        # Plot NT-1000G iso-FLOPs human control
        if len(ctrl) > 0 and pd.notna(ctrl[sae_col].iloc[0]):
            cx, cy = float(ctrl["log10_flops"].iloc[0]), float(ctrl[sae_col].iloc[0])
            ax.scatter([cx], [cy], marker="X", s=62, facecolor="#64748B", edgecolor="white", linewidth=0.7, zorder=6)
            if annot_1000g:
                ax.annotate(
                    "NT-1000G\n(human ctrl)", xy=(cx, cy), xytext=(cx - 0.55, cy - 0.09),
                    fontsize=7.4, color="#475569", ha="center",
                    arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
                )

        # Annotate Evo 2 20B/40B cleanly
        e20 = sub_s[sub_s["tag"] == "evo2_20b_40b"]
        if len(e20) > 0:
            ex, ey = float(e20["log10_flops"].iloc[0]), float(e20[sae_col].iloc[0])
            ax.annotate(
                f"Evo 2 20B\n({ey:.3f})", xy=(ex, ey),
                xytext=(ex - 0.08, ey - 0.135 * (ylim[1] - ylim[0]) if ey > ylim[0] + 0.72 * (ylim[1] - ylim[0]) else ey + 0.085 * (ylim[1] - ylim[0])),
                fontsize=7.9, fontweight="bold", color="#0F4C81", ha="right",
                arrowprops=dict(arrowstyle="->", color="#0F4C81", lw=0.8),
            )

        # Stats callout box
        def fmt_p(pv):
            if pv < 0.001: return f"{pv:.1e}"
            if pv < 0.01:  return f"{pv:.3f}"
            return f"{pv:.2f}"

        lines = [f"{sae_name}: R² = {lr_s.rvalue**2:.2f}, p = {fmt_p(lr_s.pvalue)} ({lr_s.slope:+.3f}/dec)"]
        if show_evo2_r2:
            ev = sub_s[sub_s["family"] == "Evo 2 (Causal 1-bp)"]
            lr_ev = stats.linregress(ev["log10_flops"], ev[sae_col])
            lines.append(f"Evo 2 family alone: R² = {lr_ev.rvalue**2:.2f}")
        if d2_col in ms.columns:
            sd = ms.dropna(subset=[d2_col])
            lrd = stats.linregress(sd["log10_flops"], sd[d2_col])
            lines.append(f"Dense L2: R² = {lrd.rvalue**2:.2f}, p = {fmt_p(lrd.pvalue)}")
        if llr_col in ms.columns:
            sl = ms.dropna(subset=[llr_col])
            lrl = stats.linregress(sl["log10_flops"], sl[llr_col])
            lines.append(f"{llr_name}: R² = {lrl.rvalue**2:.2f}, p = {fmt_p(lrl.pvalue)}")

        bx, by, va = (0.03, 0.96, "top") if box_loc == "upper left" else (0.03, 0.05, "bottom")
        ax.text(
            bx, by, "\n".join(lines), transform=ax.transAxes, fontsize=7.8, va=va, ha="left",
            color="#1e293b", linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.93),
            zorder=8,
        )

    # Panel A: TraitGym Complex (N = 4,200)
    plot_panel(
        axes[0, 0], df_tg, "sut_roc", "d2_roc", "llr_roc",
        title="A. TraitGym Complex GWAS (N = 4,200)",
        subtitle="Common non-coding UKB traits · SUTTON (share-norm SAE)",
        ylabel="AUROC (even chr)", ylim=(0.44, 0.665),
        sae_name="SUTTON SAE", llr_name="Raw absLLR",
        ref_lines=[(0.6406, "GPN-Star-M447 (0.641, WGA)", "#b45309", 24.68), (0.6174, "CADD v1.7 (0.617)", "#64748b", 21.02)],
        d2_fit=True, show_evo2_r2=True, box_loc="lower left",
    )

    # Panel B: TraitGym Mendelian Non-Coding (N = 1,240)
    plot_panel(
        axes[0, 1], df_mt, "me_roc_regDom_mag", "me_roc_dense_l2_w64", "me_roc_neg_llr",
        title="B. TraitGym Mendelian Non-Coding (N = 1,240)",
        subtitle="Rare OMIM pathogenic NC · Frozen SAE (regDom mag)",
        ylabel="AUROC (even + chrX)", ylim=(0.35, 0.87),
        sae_name="SAE (regDom mag)", llr_name="Signed −LLR",
        ref_lines=[(0.7848, "Enformer (0.785, assays)", "#64748b", 23.60)],
        d2_fit=True, llr_fit=True, annot_1000g=True, box_loc="upper left",
    )

    # Panel C: Kircher / CAGI5 Saturation-Mutagenesis MPRA (N = 1,949, 8 Elements)
    plot_panel(
        axes[1, 0], df_mt, "mp_rho_regDom_mag", "mp_rho_dense_l2_w64", "mp_rho_raw_abs_llr",
        title="C. CAGI5 Saturation-Mutagenesis MPRA (N = 1,949)",
        subtitle="8 wet-lab promoters/enhancers (zero GWAS/LD) · SAE (regDom mag)",
        ylabel="Mean within-element Spearman ρ (|log2FC|)", ylim=(-0.06, 0.345),
        sae_name="SAE (regDom mag)", llr_name="Raw absLLR",
        d2_fit=True, show_evo2_r2=True, box_loc="upper left",
    )

    # Panel D: GTEx v8 Fine-Mapped Causal eQTLs (N = 3,854, 49 Tissues)
    plot_panel(
        axes[1, 1], df_mt, "eq_prox_nc_dhs_mag", "eq_prox_dense_l2_w64", "eq_prox_raw_abs_llr",
        title="D. GTEx v8 Fine-Mapped eQTLs — TSS-Proximal (49 Tissues)",
        subtitle="1:1 gene/MAF/TSS-matched (zero GWAS) · SAE (NC DHS×Ph+ mag)",
        ylabel="AUROC (even chr)", ylim=(0.450, 0.585),
        sae_name="SAE (NC DHS mag)", llr_name="Raw absLLR",
        d2_fit=True, box_loc="upper left",
    )
    # Add compact All-eQTL note in Panel D bottom-right
    axes[1, 1].text(
        0.97, 0.04,
        "16/16 models beat Dense L2 (med +0.048)\nAll 3,854 eQTLs: R² = 0.38, p = 0.020 (15/15 > absLLR)",
        transform=axes[1, 1].transAxes, fontsize=7.6, color="#0F4C81", ha="right", va="bottom",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#bfdbfe"),
    )

    fig.text(
        0.068, 0.014,
        "Source: Exact same 16 frozen odd-autosome SAEs evaluated 0-shot on held-out even chromosomes (+chrX for Mendelian/MPRA; 100% hg38 ref-match).\n"
        "Note: Inside pre-selected active MPRA elements, Dense L2 also scales (R² = 0.53) while raw absLLR is flat (R² = 0.00); on genome-wide GWAS & proximal eQTLs, Dense L2 collapses while SAE scales.",
        fontsize=7.6, color="#64748b", linespacing=1.35,
    )

    out1 = ART_DIR / "fig_multitask_4panel_scaling.png"
    out2 = FIG_OUT / "fig_multitask_4panel_scaling.png"
    fig.savefig(out1, dpi=220)
    shutil.copy2(out1, out2)
    plt.close(fig)
    print("Saved:", out1)


def render_dense_probe_interference():
    df_p500 = pd.read_csv(SC_DIR / "dense_probe_control/dense_probe_p500_summary.tsv", sep="\t")
    lu = df_p500.set_index("prior")

    # Crisp 2-panel FT-editorial slopegraph:
    # Panel A: 449 Non-Coding Disease Loci (90.9% of GWAS) — SUTTON doubles while every dense probe stalls or collapses
    # Panel B: 45 Coding Disease Loci (9.1% of GWAS) — Positive control: dense probes match SUTTON (p = 0.29-0.75)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 6.2), dpi=220)
    fig.subplots_adjust(left=0.072, right=0.975, top=0.79, bottom=0.14, wspace=0.14)

    fig.text(
        0.072, 0.930,
        "With identical odd-chr supervision, dense probes match SAEs on coding exons—but collapse on non-coding GWAS",
        fontfamily="Georgia", fontsize=13.8, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.072, 0.880,
        "Fair dense linear probes (NO SAE) vs. SUTTON (65K SAE) across 494 prospective tight-LD disease loci (5-fold LODO EB-SuSiE, 21,715 SNVs, Evo 2 1B to 20B).",
        fontsize=9.4, color="#475569",
    )

    series = [
        ("SUTTON (65K SAE)",         "Evo 2 1B — SUTTON (65K SAE)",        "Evo 2 20B — SUTTON (65K SAE)",        "#0F4C81", 3.2, "o", "-",  9.0, 5),
        ("DP_static (Ref-only)",     "Evo 2 1B — DP_static (OR-gate)",     "Evo 2 20B — DP_static (OR-gate)",     "#475569", 2.2, "s", "-",  7.2, 4),
        ("DP2_sub12 (12D orth. CDS)","Evo 2 1B — DP2_sub12_ph (OR-gate)",  "Evo 2 20B — DP2_sub12_ph (OR-gate)",  "#D97706", 2.2, "D", "-",  7.0, 4),
        ("DP1_lin (1D Δh probe)",    "Evo 2 1B — DP1_lin (OR-gate)",       "Evo 2 20B — DP1_lin (OR-gate)",       "#DC2626", 2.2, "^", "-",  7.2, 4),
        ("DP3_raw (Unnorm Δh)",      "Evo 2 1B — DP3_raw (OR-gate)",       "Evo 2 20B — DP3_raw (OR-gate)",       "#991B1B", 1.8, "v", ":",  6.6, 3),
        ("Dense L2 (No probe)",      "Evo 2 1B — Dense L2 (no probe)",     "Evo 2 20B — Dense L2 (no probe)",     "#94A3B8", 1.5, "x", "--", 6.5, 2),
    ]

    p_nc_map = {
        "SUTTON (65K SAE)":          "2.1× DP_static · 5.7× DP2",
        "DP_static (Ref-only)":      "−10.1 vs SAE (p=0.0026)",
        "DP2_sub12 (12D orth. CDS)": "−16.1 vs SAE (p=2e-4)",
        "DP1_lin (1D Δh probe)":     "−23.1 vs SAE (p<1e-4)",
        "DP3_raw (Unnorm Δh)":       "−29.3 vs SAE (p<1e-4)",
        "Dense L2 (No probe)":       "−19.5 vs SAE (p=0.0034)",
    }

    p_cd_map = {
        "DP2_sub12 (12D orth. CDS)": "p=0.29 vs SAE (n.s.)",
        "DP_static (Ref-only)":      "p=0.49 vs SAE (n.s.)",
        "DP1_lin (1D Δh probe)":     "p=0.75 vs SAE (n.s.)",
        "SUTTON (65K SAE)":          "65K SAE (+7.3)",
        "DP3_raw (Unnorm Δh)":       "Unnorm Δh",
        "Dense L2 (No probe)":       "No probe",
    }

    # --- Panel A: 449 Non-Coding Disease Loci ---
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#e2e8f0", lw=0.7, zorder=0)
    ax1.axhline(0, color="#334155", lw=0.9, zorder=1)
    # Shaded collapse zone below 0
    ax1.axhspan(-12, 0, color="#fef2f2", alpha=0.45, zorder=0)

    # Supervised frontier reference lines on 449 NC loci
    ax1.axhline(19.26, color="#0f766e", lw=1.0, ls=":", alpha=0.75, zorder=1)
    ax1.text(-0.18, 19.75, "PolyFun BLF NC (+19.3, 187 GWAS ann.)", fontsize=7.5, color="#0f766e", fontweight="bold", ha="left")
    ax1.axhline(16.47, color="#7c3aed", lw=1.0, ls=":", alpha=0.70, zorder=1)
    ax1.text(-0.18, 16.95, "AlphaGenome AVI NC (+16.5, 5k+ tracks)", fontsize=7.5, color="#7c3aed", ha="left")

    # Right-side y-offsets to guarantee zero text overlap
    nc_right_y = {
        "SUTTON (65K SAE)":          20.2,
        "DP_static (Ref-only)":       9.5,
        "DP2_sub12 (12D orth. CDS)":  3.6,
        "Dense L2 (No probe)":        0.65,
        "DP1_lin (1D Δh probe)":     -3.7,
        "DP3_raw (Unnorm Δh)":       -9.7,
    }
    nc_left_y = {
        "SUTTON (65K SAE)":          10.4,
        "DP_static (Ref-only)":       7.6,
        "DP2_sub12 (12D orth. CDS)":  5.3,
        "DP1_lin (1D Δh probe)":      2.3,
        "Dense L2 (No probe)":       -1.1,
        "DP3_raw (Unnorm Δh)":       -1.1,
    }

    for name, k1, k2, col, lw, mk, ls, ms, zo in series:
        y1 = float(lu.loc[k1, "elbo_nc"])
        y2 = float(lu.loc[k2, "elbo_nc"])
        ax1.plot([0, 1], [y1, y2], color=col, lw=lw, ls=ls, marker=mk, markersize=ms,
                 markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.9, zorder=zo)
        # Left value label (skip duplicate 0.0 for DP3_raw)
        if name != "DP3_raw (Unnorm Δh)":
            txt_col = "#64748b" if "Dense L2" in name else col
            ax1.text(-0.04, nc_left_y[name], f"{y1:+.1f}", ha="right", va="center",
                     fontsize=8.0, fontweight="bold" if "SUTTON" in name else "normal", color=txt_col)
        # Right rich annotation
        ry = nc_right_y[name]
        if "SUTTON" in name:
            lbl_txt = f"SUTTON (65K SAE): {y2:+.1f}\n({p_nc_map[name]})"
            ax1.text(1.04, ry, lbl_txt, ha="left", va="center", fontsize=8.4, fontweight="bold", color=col, linespacing=1.18,
                     bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88), zorder=6)
        else:
            txt_col = "#64748b" if "Dense L2" in name else col
            lbl_txt = f"{name}: {y2:+.1f}  [{p_nc_map[name]}]"
            ax1.text(1.04, ry, lbl_txt, ha="left", va="center", fontsize=7.6, color=txt_col,
                     fontweight="bold" if name in ("DP1_lin (1D Δh probe)", "DP2_sub12 (12D orth. CDS)") else "normal")

    ax1.set_xlim(-0.22, 2.28)
    ax1.set_ylim(-12.0, 23.2)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Evo 2 1B\n(d = 1,920)", "Evo 2 20B\n(d = 8,192)"], fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("5-Fold LODO EB-SuSiE ΔELBO (nats)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. 449 Non-Coding Disease Loci (90.9% of GWAS)", loc="left", fontsize=11.0, fontweight="bold", pad=12, color="#0f172a")

    # --- Panel B: 45 Coding Disease Loci (Positive Control) ---
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#e2e8f0", lw=0.7, zorder=0)
    ax2.axhline(0, color="#334155", lw=0.9, zorder=1)

    ax2.axhline(27.53, color="#7c3aed", lw=1.0, ls=":", alpha=0.70, zorder=1)
    ax2.text(-0.18, 28.1, "AlphaGenome AVI CD (+27.5)", fontsize=7.6, color="#7c3aed", ha="left")
    ax2.axhline(23.33, color="#0f766e", lw=1.0, ls=":", alpha=0.70, zorder=1)
    ax2.text(-0.18, 24.15, "PolyFun BLF CD (+23.3)", fontsize=7.5, color="#0f766e", fontweight="bold", ha="left")

    cd_right_y = {
        "DP2_sub12 (12D orth. CDS)": 26.2,
        "DP_static (Ref-only)":      24.1,
        "DP1_lin (1D Δh probe)":     22.0,
        "SUTTON (65K SAE)":          19.7,
        "DP3_raw (Unnorm Δh)":        4.4,
        "Dense L2 (No probe)":        0.7,
    }
    cd_left_y = {
        "DP_static (Ref-only)":      22.2,
        "DP2_sub12 (12D orth. CDS)": 19.3,
        "DP1_lin (1D Δh probe)":     17.4,
        "SUTTON (65K SAE)":          15.2,
        "Dense L2 (No probe)":        0.5,
        "DP3_raw (Unnorm Δh)":        0.5,
    }

    for name, k1, k2, col, lw, mk, ls, ms, zo in series:
        y1 = float(lu.loc[k1, "elbo_cd"])
        y2 = float(lu.loc[k2, "elbo_cd"])
        ax2.plot([0, 1], [y1, y2], color=col, lw=lw, ls=ls, marker=mk, markersize=ms,
                 markeredgecolor="white" if mk != "x" else col, markeredgewidth=0.9, zorder=zo)
        txt_col = "#64748b" if "Dense L2" in name else col
        if name != "DP3_raw (Unnorm Δh)":
            ax2.text(-0.04, cd_left_y[name], f"{y1:+.1f}", ha="right", va="center",
                     fontsize=8.0, fontweight="bold" if "SUTTON" in name else "normal", color=txt_col)
        ry = cd_right_y[name]
        # Short connector tick if shifted vertically from y2
        if abs(ry - y2) > 0.6 and "Dense L2" not in name:
            ax2.plot([1.015, 1.045], [y2, ry], color=col, lw=0.7, alpha=0.6)
        lbl_txt = f"{name}: {y2:+.1f}  [{p_cd_map[name]}]"
        ax2.text(1.06, ry, lbl_txt, ha="left", va="center", fontsize=7.6,
                 fontweight="bold" if "SUTTON" in name else "normal", color=txt_col,
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85) if "DP_static" in name else None)

    # Interpretive callout box cleanly centered in the empty y=7.5..17.5 band on the right of Panel B
    ax2.text(
        1.06, 12.2,
        "Positive Control Verdict\n"
        "On coding exons, dense probes scale\n"
        "smoothly (+17–22 to +23–24 nats) and\n"
        "match SUTTON (p = 0.29–0.75, n.s.).\n"
        "Across all 493 clean loci: SUTTON (+35.0)\n"
        "beats DP_static (+25.6, p=0.014), DP2\n"
        "(+19.8, p<5e-4), & DP1 (+12.0, p<5e-4)—\n"
        "driven 100% by non-coding loci (Panel A).",
        fontsize=7.45, color="#1e293b", ha="left", va="center",
        linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9),
    )

    ax2.set_xlim(-0.22, 2.38)
    ax2.set_ylim(-3.0, 30.2)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Evo 2 1B\n(d = 1,920)", "Evo 2 20B\n(d = 8,192)"], fontsize=9.2, fontweight="bold")
    ax2.set_title("B. 45 Coding Disease Loci (9.1% of GWAS · Control)", loc="left", fontsize=11.0, fontweight="bold", pad=12, color="#0f172a")

    fig.text(
        0.072, 0.022,
        "Source: step9g_gcp_dense_probe_control.py & step9q_eval_dense_probe_p500.py. All dense probes & SAEs use identical odd-chr supervision (PhyloP-447 + GENCODE strata + 10-organ DHS; zero GWAS).\n"
        "Two-sided paired bootstrap p-values across 449 non-coding loci (45 coding loci = loci containing any uniform SuSiE PIP >= 0.10 coding exon variant).",
        fontsize=7.5, color="#64748b", linespacing=1.32,
    )

    out1 = ART_DIR / "fig_dense_probe_interference_20b.png"
    out2 = FIG_OUT / "fig_dense_probe_interference_20b.png"
    fig.savefig(out1, dpi=220)
    shutil.copy2(out1, out2)
    plt.close(fig)
    print("Saved:", out1)


if __name__ == "__main__":
    render_dense_probe_interference()
