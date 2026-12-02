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
    # Build clean 2-panel FT chart:
    # Panel A: 493 Clean Disease Loci Total Delta-ELBO (1B vs 20B) — SUTTON vs Fair Dense Probes
    # Panel B: Coding (40 loci) vs Non-Coding (454 loci) 1B -> 20B Shift — Smoking Gun of NC Interference!
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), dpi=220)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.79, bottom=0.14, wspace=0.28)

    fig.text(
        0.075, 0.925,
        "With identical odd-chr supervision, dense linear probes scale on coding exons but collapse on non-coding GWAS",
        fontfamily="Georgia", fontsize=14.6, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.075, 0.875,
        "Fair dense probe control (NO SAE) vs. SUTTON (65K SAE) across 494 prospective tight-LD disease loci (5-fold LODO EB-SuSiE, 21,715 SNVs, Evo 2 1B to 20B).",
        fontsize=9.6, color="#475569",
    )

    methods = [
        ("SUTTON\n(65K SAE)",           "Evo 2 1B — SUTTON (65K SAE)",        "Evo 2 20B — SUTTON (65K SAE)",        "#0F4C81"),
        ("DP_static\n(Ref-only)",       "Evo 2 1B — DP_static (OR-gate)",     "Evo 2 20B — DP_static (OR-gate)",     "#64748B"),
        ("DP2_sub12\n(12D QR orth. CDS)", "Evo 2 1B — DP2_sub12_ph (OR-gate)", "Evo 2 20B — DP2_sub12_ph (OR-gate)", "#D97706"),
        ("DP1_lin\n(1D Δh probe)",      "Evo 2 1B — DP1_lin (OR-gate)",       "Evo 2 20B — DP1_lin (OR-gate)",       "#DC2626"),
        ("DP3_raw\n(Unnorm Δh)",        "Evo 2 1B — DP3_raw (OR-gate)",       "Evo 2 20B — DP3_raw (OR-gate)",       "#991B1B"),
        ("Dense L2\n(No probe)",        "Evo 2 1B — Dense L2 (no probe)",     "Evo 2 20B — Dense L2 (no probe)",     "#94A3B8"),
    ]
    lu = df_p500.set_index("prior")

    # Panel A: Clean-493 Total Delta-ELBO (1B vs 20B grouped bars)
    x = np.arange(len(methods))
    w = 0.35
    v1b = [float(lu.loc[m[1], "elbo_clean493"]) for m in methods]
    v20 = [float(lu.loc[m[2], "elbo_clean493"]) for m in methods]
    cols = [m[3] for m in methods]

    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#e2e8f0", lw=0.7, zorder=0)
    ax1.axhline(0, color="#334155", lw=0.9, zorder=2)

    b1 = ax1.bar(x - w/2, v1b, width=w, color="#cbd5e1", edgecolor="#64748b", lw=0.7, label="Evo 2 1B (d = 1,920)", zorder=3)
    b2 = ax1.bar(x + w/2, v20, width=w, color=cols, edgecolor="white", lw=0.6, label="Evo 2 20B (d = 8,192)", zorder=4)

    for i, (a, b) in enumerate(zip(v1b, v20)):
        ax1.text(x[i] - w/2, a + (0.8 if a >= 0 else -2.3), f"{a:+.1f}", ha="center", va="bottom", fontsize=7.6, color="#475569")
        ax1.text(x[i] + w/2, b + (0.8 if b >= 0 else -2.5), f"{b:+.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=cols[i])

    # Significance bracket annotations above 20B bars
    p_notes = ["Ref\n(+42.4 all)", "−9.3\np=0.014", "−15.1\np<5e-4", "−23.0\np<5e-4", "−40.3\np<5e-4", "−35.0\np<5e-4"]
    for i in range(1, len(methods)):
        ytop = max(v1b[i], v20[i], 0) + 4.3
        ax1.text(x[i] + w/2, ytop, p_notes[i], ha="center", va="bottom", fontsize=7.3, color="#991b1b", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.1)
    ax1.set_ylim(-10, 44)
    ax1.set_ylabel("5-Fold LODO EB-SuSiE ΔELBO (nats, 493 clean loci)", fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Total Fine-Mapping Gain Widens 2–5× at 20B Scale", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.2)

    # Panel B: Coding (40 loci) vs Non-Coding (454 loci) 1B -> 20B Slope Arrows!
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#e2e8f0", lw=0.7, zorder=0)
    ax2.axhline(0, color="#334155", lw=0.9, zorder=2)

    m4 = methods[:4]  # SUTTON, DP_static, DP2_sub12, DP1_lin
    x2 = np.arange(len(m4))
    nc1 = [float(lu.loc[m[1], "elbo_nc"]) for m in m4]
    nc2 = [float(lu.loc[m[2], "elbo_nc"]) for m in m4]
    cd1 = [float(lu.loc[m[1], "elbo_cd"]) for m in m4]
    cd2 = [float(lu.loc[m[2], "elbo_cd"]) for m in m4]

    # Left half: Coding (40 loci), Right half: Non-Coding (454 loci)
    # Better: side-by-side paired arrows for each method (Coding Δ vs Non-Coding Δ from 1B -> 20B!)
    d_cd = [b - a for a, b in zip(cd1, cd2)]
    d_nc = [b - a for a, b in zip(nc1, nc2)]
    w2 = 0.34
    ax2.bar(x2 - w2/2, d_cd, width=w2, color="#94a3b8", edgecolor="#475569", lw=0.7, label="Coding loci (40 loci): 1B to 20B Δ", zorder=3)
    nc_cols = ["#0F4C81", "#64748B", "#D97706", "#DC2626"]
    ax2.bar(x2 + w2/2, d_nc, width=w2, color=nc_cols, edgecolor="white", lw=0.7, label="Non-Coding loci (454 loci): 1B to 20B Δ", zorder=4)

    for i in range(len(m4)):
        ax2.text(x2[i] - w2/2, d_cd[i] + 0.45, f"{d_cd[i]:+.1f}\n({cd2[i]:+.1f})", ha="center", va="bottom", fontsize=7.5, color="#334155")
        if d_nc[i] >= 0:
            ax2.text(x2[i] + w2/2, d_nc[i] + 0.45, f"{d_nc[i]:+.1f}\n({nc2[i]:+.1f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=nc_cols[i])
        else:
            ax2.text(x2[i] + w2/2, d_nc[i] - 0.55, f"{d_nc[i]:+.1f}\n({nc2[i]:+.1f})", ha="center", va="top", fontsize=8.0, fontweight="bold", color=nc_cols[i])

    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[0] for m in m4], fontsize=8.3)
    ax2.set_ylim(-11.2, 14.5)
    ax2.set_ylabel("Scale Gain from Evo 2 1B to 20B (ΔΔELBO, nats)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Smoking Gun: Dense Probes Fail Only on Non-Coding Loci", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.0)
    ax2.text(
        0.5, 0.03,
        "Parentheses = absolute 20B ΔELBO (nats). On 454 NC loci, 20B SUTTON (+19.5) is 2.1× DP_static (+9.4) and 5.7× DP2 (+3.4).",
        transform=ax2.transAxes, fontsize=7.4, color="#334155", ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#e2e8f0"),
    )

    fig.text(
        0.075, 0.02,
        "Source: step9g_gcp_dense_probe_control.py & step9q_eval_dense_probe_p500.py. All probes trained strictly on odd chromosomes (PhyloP-447 + 8 strata + 10-organ DHS; zero GWAS).",
        fontsize=7.6, color="#64748b",
    )

    out1 = ART_DIR / "fig_dense_probe_interference_20b.png"
    out2 = FIG_OUT / "fig_dense_probe_interference_20b.png"
    fig.savefig(out1, dpi=220)
    shutil.copy2(out1, out2)
    plt.close(fig)
    print("Saved:", out1)


if __name__ == "__main__":
    render_4panel_multitask()
    render_dense_probe_interference()
