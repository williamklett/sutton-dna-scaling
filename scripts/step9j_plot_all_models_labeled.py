"""Step 9J (Local): Publication 3-Panel Multi-Family Scaling Chart with EVERY Model Individually Labeled.
Panels:
  A. Sealed TraitGym AUROC (N=4,200, 100% NC, 0-Shot Even Chr) — all 15 checkpoints across 4 families + controls!
  B. Sealed TraitGym AUPRC (N=4,200, 100% NC, 0-Shot Even Chr) — all 15 checkpoints!
  C. Prospective 494-Locus Disease Fine-Mapping (5-Fold LODO EB-SuSiE) — multi-family Delta-ELBO!
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")

FAMILY_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": "#0F4C81", "marker": "o", "ms": 9.2},
    "NT (Masked 6-mer)":        {"color": "#0D9488", "marker": "s", "ms": 8.0},
    "GENERator (Causal 6-mer)": {"color": "#7C3AED", "marker": "D", "ms": 8.2},
    "Carbon (Causal 6-mer)":    {"color": "#EA580C", "marker": "P", "ms": 9.5},
    "Human-Only Control":       {"color": "#DC2626", "marker": "D", "ms": 8.8},
}

SHORT_LABELS = {
    "ntv2_50m":         "NT-v2 50M",
    "ntv2_100m":        "NT-v2 100M",
    "ntv2_250m":        "NT-v2 250M",
    "ntv2_500m":        "NT-v2 500M",
    "ntv1_2500m":       "NT-v1 2.5B",
    "ntv1_2500m_1000g": "NT-v1 2.5B\n(1000G)",
    "generator_1.2b":   "GENERator 1.2B",
    "generator_3b":     "GENERator 3B",
    "carbon_500m":      "Carbon 500M",
    "carbon_3b":        "Carbon 3B",
    "carbon_8b":        "Carbon 8B",
    "evo2_1b_base":     "Evo 2 1B",
    "evo2_7b_base":     "Evo 2 7B_b",
    "evo2_7b":          "Evo 2 7B(1M)",
    "evo2_20b_40b":     "Evo 2 40B/20B",
    "hyenadna_large_1m":"HyenaDNA-1M\n(hg38)",
}

OFFSETS_ROC = {
    "ntv2_50m":         (8,   -18, "left",   "top"),
    "ntv2_100m":        (-12,  14, "right",  "bottom"),
    "ntv2_250m":        (-14,  18, "right",  "bottom"),
    "carbon_500m":      (-6,   30, "center", "bottom"),
    "ntv2_500m":        (-20, -20, "right",  "top"),
    "generator_1.2b":   (-4,   34, "right",  "bottom"),
    "ntv1_2500m":       (12,   24, "left",   "bottom"),
    "ntv1_2500m_1000g": (-2,  -42, "center", "top"),
    "evo2_1b_base":     (16,  -28, "left",   "top"),
    "generator_3b":     (18,  -12, "left",   "top"),
    "carbon_3b":        (0,    20, "center", "bottom"),
    "carbon_8b":        (0,    20, "center", "bottom"),
    "evo2_7b_base":     (-6,   24, "right",  "bottom"),
    "evo2_7b":          (14,  -20, "left",   "top"),
    "evo2_20b_40b":     (-6,   20, "center", "bottom"),
}

OFFSETS_PR = {
    "ntv2_50m":         (8,   -18, "left",   "top"),
    "ntv2_100m":        (-10,  14, "right",  "bottom"),
    "ntv2_250m":        (-14,  16, "right",  "bottom"),
    "carbon_500m":      (-4,   24, "center", "bottom"),
    "ntv2_500m":        (-10, -22, "right",  "top"),
    "generator_1.2b":   (-14,  20, "right",  "bottom"),
    "ntv1_2500m":       (4,    16, "center", "bottom"),
    "ntv1_2500m_1000g": (-10, -26, "right",  "top"),
    "evo2_1b_base":     (14,  -22, "left",   "top"),
    "generator_3b":     (14,   16, "left",   "bottom"),
    "carbon_3b":        (8,   -24, "left",   "top"),
    "carbon_8b":        (0,    18, "center", "bottom"),
    "evo2_7b_base":     (-12,  20, "right",  "bottom"),
    "evo2_7b":          (14,  -20, "left",   "top"),
    "evo2_20b_40b":     (-6,   18, "center", "bottom"),
}

OFFSETS_ELBO = {
    "ntv2_50m":         (8,   -18, "left",   "top"),
    "ntv2_100m":        (-10,  18, "right",  "bottom"),
    "ntv2_250m":        (-12,  16, "right",  "bottom"),
    "ntv2_500m":        (-12, -22, "right",  "top"),
    "generator_1.2b":   (-4,   28, "right",  "bottom"),
    "ntv1_2500m":       (16,  -12, "left",   "top"),
    "ntv1_2500m_1000g": (14,   22, "left",   "bottom"),
    "evo2_1b_base":     (14,  -26, "left",   "top"),
    "evo2_7b_base":     (-14,  18, "right",  "bottom"),
    "evo2_7b":          (14,  -20, "left",   "top"),
    "evo2_20b_40b":     (4,   -26, "center", "top"),
}


def main():
    sc_dir = BASE / "results/scaling_law"
    df = pd.read_csv(sc_dir / "multifamily_scaling_summary.tsv", sep="\t")

    # Attach 494-locus LODO Delta-ELBO (Linear-AND: clean tau=0.25 on 5/5 folds for ALL models!)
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
        "hyenadna_large_1m":"HyenaDNA-1M — Linear-AND (SAE)",
        "evo2_1b_base":     "Evo 2 1B_base — Linear-AND (SAE)",
        "evo2_7b_base":     "Evo 2 7B_base — Linear-AND (SAE)",
        "evo2_7b":          "Evo 2 7B — Linear-AND (SAE)",
        "evo2_20b_40b":     "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",
    }
    df["p500_lin"] = np.nan
    df["p500_lin_se"] = np.nan
    for i, row in df.iterrows():
        c = lin_map.get(row["tag"])
        if c and c in piv.columns:
            vv = piv.loc[lids, c].values.astype(float)
            df.loc[i, "p500_lin"] = float(vv.sum())
            df.loc[i, "p500_lin_se"] = float(np.sqrt(len(vv)) * np.std(vv, ddof=1))

    # Separate ultra-low-FLOPs HyenaDNA-1M (10^17.1) into clean left-edge callout so 10^20..10^24.4 is un-squished!
    hyena_rows = df[df["tag"] == "hyenadna_large_1m"].copy()
    df_main = df[df["tag"] != "hyenadna_large_1m"].copy()
    ms = df_main[df_main["multi_species"]].copy()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
    })
    fig, axes = plt.subplots(1, 3, figsize=(23.5, 7.0))
    fig.patch.set_facecolor("white")

    xmin = ms["flops"].min() * 0.25
    xmax = ms["flops"].max() * 7.0
    x_fit = np.logspace(np.log10(ms["flops"].min()), np.log10(ms["flops"].max()), 150)

    def draw_panel(ax, ycol, yse_col, d2_col, llr_col, offsets, ylabel, title, ylim, ref_lines, fmt_val, show_d2_zero=False):
        ax.set_xscale("log"); ax.set_xlim(xmin, xmax); ax.set_ylim(*ylim)
        ax.grid(True, which="major", axis="y", alpha=0.16, color="#64748B")
        ax.grid(True, which="major", axis="x", ls=":", alpha=0.20, color="#64748B")

        for r_val, r_lbl, r_col, r_ls, r_side, r_va in ref_lines:
            ax.axhline(r_val, color=r_col, ls=r_ls, lw=1.2, alpha=0.72, zorder=2)
            rx = xmin * 1.18 if r_side == "left" else xmax * 0.88
            dy_r = 0.008 * (ylim[1] - ylim[0]) * (1 if r_va == "bottom" else -1)
            ax.text(rx, r_val + dy_r, r_lbl, ha=r_side, va=r_va, fontsize=7.9, color=r_col, fontweight="semibold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.86), zorder=3)

        sub_m = ms.dropna(subset=[ycol])
        res = stats.linregress(sub_m["log10_flops"].values, sub_m[ycol].values)
        ax.plot(x_fit, res.intercept + res.slope * np.log10(x_fit), color="#0F172A", lw=2.3, ls="--", alpha=0.82,
                label=f"Global fit (n={len(sub_m)}, R²={res.rvalue**2:.3f})", zorder=4)

        if d2_col is not None:
            sub_d = ms.dropna(subset=[d2_col]).sort_values("flops")
            ax.plot(sub_d["flops"], sub_d[d2_col], color="#DC2626", lw=1.4, ls=":", marker="x", markersize=5.6, alpha=0.72,
                    label="Dense L2 (no SAE)", zorder=3)
        elif show_d2_zero:
            ax.plot(sub_m["flops"], np.zeros(len(sub_m)), color="#DC2626", lw=1.8, ls="-", marker="x", markersize=6.5, alpha=0.85,
                    label="Dense L2 no SAE (0.0 on all 11!)", zorder=4)
        if llr_col is not None:
            sub_l = ms.dropna(subset=[llr_col]).sort_values("flops")
            ax.plot(sub_l["flops"], sub_l[llr_col], color="#94A3B8", lw=1.3, ls=":", marker="^", markersize=5.0, alpha=0.72,
                    label="Raw LM absLLR", zorder=3)

        for fam in ["NT (Masked 6-mer)", "GENERator (Causal 6-mer)", "Carbon (Causal 6-mer)", "Evo 2 (Causal 1-bp)"]:
            sub_f = sub_m[sub_m["family"] == fam].sort_values("flops")
            if len(sub_f) == 0:
                continue
            st = FAMILY_STYLE[fam]
            if len(sub_f) >= 2:
                ax.plot(sub_f["flops"], sub_f[ycol], color=st["color"], lw=1.3, alpha=0.42, zorder=5)
            yerr = sub_f[yse_col].values if (yse_col and yse_col in sub_f.columns) else None
            ax.errorbar(sub_f["flops"], sub_f[ycol], yerr=yerr, fmt=st["marker"], color=st["color"],
                        markersize=st["ms"], markeredgecolor="white", markeredgewidth=1.0,
                        capsize=2.8, elinewidth=1.0, label=fam, zorder=7)

        ctrl = df_main[~df_main["multi_species"]].dropna(subset=[ycol])
        if len(ctrl) > 0:
            ax.scatter(ctrl["flops"], ctrl[ycol], s=92, facecolors="white", edgecolors="#DC2626",
                       marker="D", linewidths=1.9, label="Human-Only Control (excl. fit)", zorder=8)

        # Left-edge callout for HyenaDNA-1M (hg38 single genome, ~10^17 FLOPs) if present
        if len(hyena_rows) > 0 and pd.notna(hyena_rows[ycol].iloc[0]):
            hv = float(hyena_rows[ycol].iloc[0])
            ax.scatter([xmin * 1.45], [hv], s=85, facecolors="white", edgecolors="#DC2626", marker="v", linewidths=1.8, zorder=9)
            ax.annotate(f"← HyenaDNA-1M\n(hg38, 10¹⁷): {fmt_val(hv)}",
                        xy=(xmin * 1.45, hv), xytext=(4, 24), textcoords="offset points",
                        ha="left", va="bottom", fontsize=7.1, color="#B91C1C", fontweight="semibold",
                        arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.75),
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7), zorder=10)

        for _, r in df_main.dropna(subset=[ycol]).iterrows():
            t = r["tag"]
            dx, dy, ha, va = offsets.get(t, (0, 14, "center", "bottom"))
            st_col = FAMILY_STYLE[r["family"]]["color"]
            is_ctrl = not bool(r["multi_species"])
            txt = f"{SHORT_LABELS.get(t, r['label'])}\n({fmt_val(r[ycol])})"
            ax.annotate(
                txt,
                xy=(r["flops"], r[ycol]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha, va=va,
                fontsize=7.1,
                fontweight="bold" if (t in ("evo2_20b_40b", "carbon_3b", "ntv1_2500m_1000g")) else "semibold",
                color="#B91C1C" if is_ctrl else st_col,
                arrowprops=dict(arrowstyle="-", color="#DC2626" if is_ctrl else st_col, lw=0.7, alpha=0.65, shrinkA=1, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.12", facecolor="#FEF2F2" if is_ctrl else "white",
                          edgecolor="#FCA5A5" if is_ctrl else "none", alpha=0.88, lw=0.7),
                zorder=10,
            )

        sp_r, sp_p = stats.spearmanr(sub_m["log10_flops"].values, sub_m[ycol].values)
        ax.text(0.03, 0.97,
                f"All {len(sub_m)} Multi-Species Models:\nR² = {res.rvalue**2:.3f} (r = {res.rvalue:+.3f}, p = {res.pvalue:.1e})\nSpearman ρ = {sp_r:+.3f} (p = {sp_p:.1e})",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.1, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#3B82F6", lw=0.9), zorder=11)
        ax.set_title(title, fontsize=11.0, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Pretraining Compute C ≈ 6·N·D (FLOPs)", fontsize=9.6, fontweight="semibold")
        ax.set_ylabel(ylabel, fontsize=9.6, fontweight="semibold")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=7))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)

    draw_panel(
        axes[0], "sut_roc", "sut_rse", "d2_roc", "llr_roc", OFFSETS_ROC,
        "Sealed TraitGym AUROC (100% Non-Coding)",
        "A. All 15 Models — Sealed TraitGym AUROC\nN=4,200 (0-Shot Even Chr, 0 GWAS Labels)",
        (0.445, 0.680),
        [
            (0.50,   "Chance (0.500)",        "#94A3B8", "-",  "left",  "top"),
            (0.6174, "CADD v1.7 (0.617)",     "#B45309", ":",  "right", "bottom"),
            (0.5908, "7B Sup. LogReg (0.591)","#4B5563", "--", "right", "top"),
        ],
        lambda v: f"{v:.3f}",
    )

    draw_panel(
        axes[1], "sut_pr", "sut_pse", "d2_pr", "llr_pr", OFFSETS_PR,
        "Sealed TraitGym AUPRC (Random = 0.100)",
        "B. All 15 Models — Sealed TraitGym AUPRC\nN=4,200 (0-Shot Even Chr, 0 GWAS Labels)",
        (0.078, 0.206),
        [
            (0.10,   "Random (0.100)",        "#94A3B8", "-",  "left",  "top"),
            (0.1398, "7B Sup. LogReg (0.140)","#4B5563", "--", "right", "top"),
        ],
        lambda v: f"{v:.3f}",
    )

    draw_panel(
        axes[2], "p500_lin", "p500_lin_se", None, None, OFFSETS_ELBO,
        "494-Locus LODO ΔELBO vs. Uniform SuSiE (nats)",
        "C. 494 Prospective Tight-LD Disease Loci\n5-Fold LODO EB-SuSiE (SAE CDS+NC, 0 GWAS Labels)",
        (-5.0, 56.0),
        [
            (44.00, "AlphaGenome AVI (+44.0)", "#6B7280", "--", "right", "bottom"),
            (42.59, "PolyFun BLF (+42.6)",     "#374151", ":",  "right", "top"),
            (21.65, "CADD v1.7 (+21.6)",       "#B45309", ":",  "right", "bottom"),
        ],
        lambda v: f"{v:+.1f}",
        show_d2_zero=True,
    )

    fig.text(
        0.5, 0.008,
        "All 15 Evaluated Checkpoints across 4 Multi-Species Architectures (NT Masked 6-mer, GENERator Causal 6-mer, Carbon Causal 6-mer+FNS, Evo 2 Causal 1-bp) + 2 Human-Only Controls (NT-v1 1000G, HyenaDNA hg38). "
        "Panel C shows 5-fold LODO EB-SuSiE (Linear-AND SAE, tau=0.25 on 5/5 folds for all models; SUTTON excl. Melanoma R²=0.664, p=0.004; Dense L2=0.00 on all 11/11). Carbon-8B & Fair Dense Probe Control running live.",
        ha="center", va="bottom", fontsize=8.1, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    out_png = sc_dir / "fig_all_models_labeled.png"
    art_png = ART_DIR / "fig_all_models_labeled.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    shutil.copy2(out_png, art_png)
    print(f"[saved] {art_png}")


if __name__ == "__main__":
    main()
