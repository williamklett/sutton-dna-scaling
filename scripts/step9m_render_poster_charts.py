"""Step 9M (Local): Render Unified Poster-Ready 3-Chart Suite (100% SUTTON Naming).

Produces a visually coherent, print-ready 3-chart suite matching Chart 1's clean
Nature/Anthropic typography & palette (#0F4C81 navy, #0D9488 teal, #EA580C orange, #64748B slate):
  - poster_chart1_hero_scaling.png          (copy of fig_published_vs_sae_scaling.png)
  - poster_chart2_sutton_finemapping.png    (also updates or_gate_prospective494_chart.png — ZERO 'Bayes-OR'!)
  - poster_chart3_fuma2025_vs_sutton.png    (merged HD 2025 Locus Purging + GSE64810 Post-Mortem HD Cortex)
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")

CANONICAL_HD_MODIFIERS = {"FAN1", "MSH3", "PMS2", "MLH1", "TCERG1", "RRM2B", "PMS1", "LIG1"}


def fmt_p(p):
    if p < 0.0005:
        return "p<5e-4"
    if p < 0.001:
        return "p<1e-3"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def render_chart2():
    eval_dir = BASE / "results/prospective_500/eval_prereg"
    df_m = pd.read_csv(eval_dir / "or_gate_master_table_p500.tsv", sep="\t")
    df_h = pd.read_csv(eval_dir / "or_gate_head_to_head_p500.tsv", sep="\t")

    label_map = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]":      "AlphaGenome AVI + SUTTON*",
        "PolyFun BLF + 20B Bayes-OR [PH]":          "PolyFun BLF + SUTTON*",
        "CADD v1.7 + 20B Bayes-OR [PH]":            "CADD v1.7 + SUTTON*",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":         "Borzoi-SNIFF + SUTTON*",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]":  "SUTTON (Evo 2 20B SAE)*",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]":    "SUTTON NC Track (pre-reg)",
        "AlphaGenome AVI (Phred linear)":           "AlphaGenome AVI",
        "PolyFun Baseline-LF (187 ann)":            "PolyFun BLF (187 ann)",
        "Borzoi-SNIFF (BLF+Borzoi-102)":            "Borzoi-SNIFF",
        "CADD v1.7 PHRED (linear)":                 "CADD v1.7",
        "AlphaMissense (0-fill)":                   "AlphaMissense",
        "20B Dense L2 (no SAE)":                    "Evo 2 20B Dense L2 (no SAE)",
    }

    keep_order = [
        "AlphaGenome AVI + 20B Bayes-OR [PH]",
        "PolyFun BLF + 20B Bayes-OR [PH]",
        "CADD v1.7 + 20B Bayes-OR [PH]",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",
        "AlphaGenome AVI (Phred linear)",
        "PolyFun Baseline-LF (187 ann)",
        "Borzoi-SNIFF (BLF+Borzoi-102)",
        "CADD v1.7 PHRED (linear)",
        "AlphaMissense (0-fill)",
        "20B Dense L2 (no SAE)",
    ]

    df_p = df_m.set_index("model").loc[keep_order].reset_index()
    n_combos = 4
    n_ours = 2

    cat_color = {
        "Combo":         "#0D9488",
        "Ours (OR)":     "#0F4C81",
        "Ours (PREREG)": "#3B82F6",
        "Baseline":      "#64748B",
        "Ablation":      "#CBD5E1",
    }

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6, 7.6), sharey=True,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08}
    )
    fig.patch.set_facecolor("white")

    y_pos = np.arange(len(df_p))[::-1]
    colors = [cat_color[c] for c in df_p["cat"]]
    labels = [label_map[m] for m in df_p["model"]]

    # --- Panel A: Held-Out 5-Fold LODO EB-SuSiE Delta-ELBO ---
    ax1.barh(y_pos, df_p["elbo_all"].values, color=colors, edgecolor="#0F172A", linewidth=0.65, height=0.68)
    ax1.axvline(0.0, color="#0F172A", linewidth=1.0)
    ax1.axhline(y_pos[n_combos - 1] - 0.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.axhline(y_pos[n_combos + n_ours - 1] - 0.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.set_xlim(-2.5, 92.0)

    for y_i, row in zip(y_pos, df_p.itertuples()):
        txt = f"{row.elbo_all:+.1f}  (NC {row.elbo_nc:+.1f} | CD {row.elbo_cd:+.1f}, {fmt_p(row.p_elbo_perm)})"
        ax1.text(max(row.elbo_all, 0.0) + 1.0, y_i, txt, va="center", ha="left", fontsize=8.8, color="#0F172A",
                 fontweight="bold" if row.cat in ("Ours (OR)", "Combo") else "normal")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=10.0)
    for tick, cat in zip(ax1.get_yticklabels(), df_p["cat"]):
        if cat in ("Ours (OR)", "Combo"):
            tick.set_fontweight("bold")
            tick.set_color("#0F172A")
        else:
            tick.set_color("#334155")

    ax1.set_xlabel("Held-Out 5-Fold LODO EB-SuSiE ΔELBO vs. Uniform (nats)", fontsize=10.2, fontweight="semibold", color="#1E293B", labelpad=6)
    ax1.set_title("A. Prospective Fine-Mapping Gain (494 Loci, 29 Diseases)", fontsize=11.6, fontweight="bold", color="#0F172A", pad=10)
    ax1.grid(axis="x", alpha=0.16, color="#64748B")

    # --- Panel B: Sequence-Only AUROC & Orthogonality Gain ---
    ax2.barh(y_pos, df_p["roc_all"].values - 0.5, left=0.5, color=colors, edgecolor="#0F172A", linewidth=0.65, height=0.68)
    ax2.errorbar(df_p["roc_all"].values, y_pos, xerr=1.96 * df_p["roc_se"].values,
                 fmt="none", ecolor="#0F172A", elinewidth=1.1, capsize=2.8, zorder=5)
    ax2.axvline(0.5, color="#0F172A", linewidth=1.0)
    ax2.axhline(y_pos[n_combos - 1] - 0.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.axhline(y_pos[n_combos + n_ours - 1] - 0.5, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax2.set_xlim(0.465, 0.775)

    h_map = df_h.set_index("comparison").to_dict("index")
    combo_p_key = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]": "Combo: AVI + OR       vs AVI (lin)",
        "PolyFun BLF + 20B Bayes-OR [PH]":     "Combo: PolyFun + OR   vs PolyFun BLF",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":    "Combo: SNIFF + OR     vs Borzoi-SNIFF",
        "CADD v1.7 + 20B Bayes-OR [PH]":       "Combo: CADD + OR      vs CADD v1.7",
    }

    for y_i, row in zip(y_pos, df_p.itertuples()):
        if row.model in combo_p_key:
            hr = h_map[combo_p_key[row.model]]
            txt = f"{row.roc_all:.3f}  (Δ{hr['dROC']:+.3f} vs base, {fmt_p(hr['p_roc'])})"
        else:
            txt = f"{row.roc_all:.3f}  (NC {row.roc_nc:.3f} | CD {row.roc_cd:.3f})"
        x_t = max(row.roc_all + 1.96 * row.roc_se, row.roc_all) + 0.0045
        ax2.text(x_t, y_i, txt, va="center", ha="left", fontsize=8.7, color="#0F172A",
                 fontweight="bold" if row.cat in ("Ours (OR)", "Combo") else "normal")

    ax2.set_xlabel("Sequence-Only AUROC (324 Causal / 18,389 SNVs, 95% Cluster CI)", fontsize=10.2, fontweight="semibold", color="#1E293B", labelpad=6)
    ax2.set_title("B. Sequence-Only Ranking & Orthogonality Gain", fontsize=11.6, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="x", alpha=0.16, color="#64748B")

    # Unified top legend
    leg_handles = [
        Patch(facecolor="#0D9488", edgecolor="#0F172A", linewidth=0.6, label="Baseline + SUTTON Combo"),
        Patch(facecolor="#0F4C81", edgecolor="#0F172A", linewidth=0.6, label="SUTTON (Evo 2 20B SAE, 0 GWAS)"),
        Patch(facecolor="#3B82F6", edgecolor="#0F172A", linewidth=0.6, label="SUTTON NC Track (pre-reg)"),
        Patch(facecolor="#64748B", edgecolor="#0F172A", linewidth=0.6, label="Published Baselines"),
        Patch(facecolor="#CBD5E1", edgecolor="#0F172A", linewidth=0.6, label="Dense L2 Ablation (no SAE)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5,
               frameon=False, fontsize=9.2, columnspacing=1.2)

    fig.suptitle("SUTTON (Evo 2 20B SAE) vs. Published Fine-Mapping Priors & Combinations — 494 Prospective Disease Loci",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.985)
    fig.text(
        0.5, 0.014,
        "*SUTTON combines pre-registered odd-chr coding (CDS Ph03) + non-coding (DHS*Ph+) SAE tracks via Bayesian-OR (w_cd=0.05; 0 GWAS labels). "
        "Panel A p-values = paired permutation vs. Uniform SuSiE (SUTTON = +42.4 all 494, +35.0 excl. 1 multi-mode Melanoma locus). "
        "Panel B ΔAUROC p-values = 2,000-resample locus-cluster bootstrap vs. baseline alone.",
        ha="center", fontsize=8.2, color="#475569"
    )

    fig.subplots_adjust(left=0.18, right=0.98, top=0.835, bottom=0.11, wspace=0.07)

    out_poster = eval_dir / "poster_chart2_sutton_finemapping.png"
    fig.savefig(out_poster, dpi=240, bbox_inches="tight")
    shutil.copy2(out_poster, eval_dir / "or_gate_prospective494_chart.png")
    shutil.copy2(out_poster, ART_DIR / "poster_chart2_sutton_finemapping.png")
    shutil.copy2(out_poster, ART_DIR / "or_gate_prospective494_chart.png")
    plt.close(fig)
    print(f"[saved] {ART_DIR / 'poster_chart2_sutton_finemapping.png'} (+ updated or_gate_prospective494_chart.png)")


def render_chart3():
    fuma_dir = BASE / "results/fuma_bayes_or_redo"
    df_loc = pd.read_csv(fuma_dir / "fuma2025_sutton_locus_summary.tsv", sep="\t")
    df_genes = pd.read_csv(fuma_dir / "fuma2025_sutton_genes.tsv", sep="\t")
    df_de = pd.read_csv(fuma_dir / "fuma2025_sutton_DE_GSE64810.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.8, 7.6),
        gridspec_kw={"width_ratios": [1.05, 1.12], "wspace": 0.34}
    )
    fig.patch.set_facecolor("white")

    # --- Panel A: HD 2025 Locus Purging (Raw FUMA 77 -> Frozen SUTTON 21 Genes, 8/8 Canonical Retained) ---
    loc_labels = [f"L{int(r.FUMA_Locus):02d} chr{int(r.chr)} ({r.Top_Gene})" for r in df_loc.itertuples()]
    y_l = np.arange(len(df_loc))[::-1]
    n_fuma = df_loc["FUMA_nGenes"].values
    n_sut = [int(df_genes[(df_genes["GenomicLocus"] == gl) & df_genes["sel_sutton_strict"]].shape[0])
             for gl in df_loc["FUMA_Locus"]]

    ax1.barh(y_l + 0.19, n_fuma, height=0.36, color="#CBD5E1", edgecolor="#475569", linewidth=0.7,
             label=f"Raw FUMA 2025 ({sum(n_fuma)} genes)")
    ax1.barh(y_l - 0.19, n_sut, height=0.36, color="#0F4C81", edgecolor="#0F172A", linewidth=0.7,
             label=f"Frozen SUTTON Strict ({sum(n_sut)} genes)")

    for yi, nf, no, r in zip(y_l, n_fuma, n_sut, df_loc.itertuples()):
        star = " ★" if r.Top_Gene in CANONICAL_HD_MODIFIERS else ""
        ax1.text(nf + 0.35, yi + 0.19, f"{nf}", va="center", fontsize=8.6, color="#475569")
        ax1.text(no + 0.35, yi - 0.19, f"{no} ({r.Top_Gene}{star}, PIP={r.Top_PIP_SUTTON:.2f})",
                 va="center", fontsize=8.4, color="#0F4C81", fontweight="bold")

    ax1.set_yticks(y_l)
    ax1.set_yticklabels(loc_labels, fontsize=9.1, fontweight="bold", color="#1E293B")
    ax1.set_xlim(0, 24.5)
    ax1.set_xlabel("Candidate Genes Mapped per HD 2025 Genomic Risk Locus", fontsize=10.0, fontweight="semibold", color="#1E293B", labelpad=6)
    ax1.set_title(f"A. Zero-Shot HD 2025 Locus Purging ({sum(n_fuma)} → {sum(n_sut)} Genes, 8/8 ★)",
                  fontsize=11.4, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.grid(axis="x", alpha=0.16, color="#64748B")

    # --- Panel B: Post-Mortem HD Cortex (GSE64810) SUTTON Genes vs Purged FUMA Bystanders ---
    fm_de = df_de[df_de["sel_sutton_pos_eqtl"] & df_de["stat"].notna()].copy()
    fm_de["grp_lbl"] = "Fine-Mapped (SUTTON)"
    byst_sig = df_de[(~df_de["sel_sutton_pos_eqtl"]) & (df_de["padj"] < 0.05) & df_de["stat"].notna()].copy()
    byst_sig["grp_lbl"] = "Purged LD Bystander (FDR<0.05)"
    byst_sig = byst_sig.reindex(byst_sig["stat"].abs().sort_values(ascending=False).index[:8])

    fm_de = fm_de.sort_values("stat", ascending=True).reset_index(drop=True)
    byst_sig = byst_sig.sort_values("stat", ascending=True).reset_index(drop=True)
    n_b, gap = len(byst_sig), 2.6
    y_de = np.concatenate([np.arange(n_b, dtype=float), np.arange(len(fm_de), dtype=float) + n_b + gap])
    plot_de = pd.concat([byst_sig, fm_de], ignore_index=True)

    dir_col = {"+": "#0F4C81", "-": "#EA580C", "": "#94A3B8", "mixed": "#94A3B8"}
    bar_colors = ["#E2E8F0" if r.grp_lbl.startswith("Purged") else dir_col.get(str(r.fm_eqtl_dir), "#94A3B8")
                  for r in plot_de.itertuples()]
    hatches = ["///" if r.grp_lbl.startswith("Purged") else "" for r in plot_de.itertuples()]

    bars = ax2.barh(y_de, plot_de["stat"].values, color=bar_colors, edgecolor="#0F172A", linewidth=0.65, height=0.72)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)

    ax2.axvline(0.0, color="#0F172A", linewidth=1.0)
    split_y = n_b - 0.5 + gap / 2.0
    ax2.axhline(split_y, color="#BE123C", linestyle="--", linewidth=1.15)
    ax2.set_xlim(-4.65, 5.25)

    ax2.text(-4.50, split_y + 0.45, "▲ Frozen SUTTON Fine-Mapped HD 2025 Genes",
             fontsize=8.6, fontweight="bold", color="#0F4C81", va="bottom",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.95))
    ax2.text(-4.50, split_y - 0.45, "▼ Purged FUMA 2025 LD Bystanders (FDR<0.05 in GSE64810)",
             fontsize=8.6, fontweight="bold", color="#9F1239", va="top",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF1F2", edgecolor="#FECDD3", alpha=0.95))

    ylabs = [f"{r.symbol}{' ★' if r.is_canonical_hd else ''}{' *' if r.padj < 0.05 else ''} [L{int(r.GenomicLocus)}]"
             for r in plot_de.itertuples()]
    ax2.set_yticks(y_de)
    ax2.set_yticklabels(ylabs, fontsize=8.4)
    for tick, r in zip(ax2.get_yticklabels(), plot_de.itertuples()):
        if r.is_canonical_hd or r.padj < 0.05:
            tick.set_fontweight("bold")
        if r.grp_lbl.startswith("Purged"):
            tick.set_color("#64748B")
        else:
            tick.set_color("#0F172A")

    ax2.set_xlabel("DESeq2 Wald Statistic (GSE64810 Post-Mortem HD vs. Control Cortex)\n← lower in HD    |    higher in HD →",
                   fontsize=9.8, fontweight="semibold", color="#1E293B", labelpad=5)
    ax2.set_title("B. Post-Mortem HD Cortex (GSE64810): Retained vs. Purged Genes",
                  fontsize=11.4, fontweight="bold", color="#0F172A", pad=10)
    ax2.grid(axis="x", alpha=0.16, color="#64748B")
    ax2.legend(handles=[
        Patch(facecolor="#0F4C81", edgecolor="#0F172A", linewidth=0.6, label="SUTTON: higher expr → later onset (+)"),
        Patch(facecolor="#EA580C", edgecolor="#0F172A", linewidth=0.6, label="SUTTON: higher expr → earlier onset (−)"),
        Patch(facecolor="#94A3B8", edgecolor="#0F172A", linewidth=0.6, label="SUTTON: no cortex eQTL dir"),
        Patch(facecolor="#E2E8F0", edgecolor="#0F172A", linewidth=0.6, hatch="///", label="Purged FUMA LD bystander (FDR<0.05)"),
    ], loc="lower right", fontsize=7.9, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)

    fig.suptitle("Deployment to Huntington's Disease (HD 2025 GWAS): Frozen SUTTON vs. Raw FUMA Gene Mapping",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.98)
    fig.text(
        0.5, 0.012,
        "Frozen SUTTON (Evo 2 20B SAE, odd-chr calibrated, τ=0.25, 0 HD params tuned) deployed to 13 HD 2025 loci: ΔELBO = +2.12 (11W/0L vs. Uniform, p=0.0010), "
        "purging 73% of raw FUMA candidates (77 → 21) while retaining 8/8 ★ canonical HD DNA-repair modifiers (* = FDR<0.05 in GSE64810 cortex DESeq2).",
        ha="center", fontsize=8.2, color="#475569"
    )

    fig.subplots_adjust(left=0.155, right=0.98, top=0.885, bottom=0.125, wspace=0.35)

    out_poster = fuma_dir / "poster_chart3_fuma2025_vs_sutton.png"
    fig.savefig(out_poster, dpi=240, bbox_inches="tight")
    shutil.copy2(out_poster, ART_DIR / "poster_chart3_fuma2025_vs_sutton.png")
    plt.close(fig)
    print(f"[saved] {ART_DIR / 'poster_chart3_fuma2025_vs_sutton.png'}")


def main():
    # Copy spotless Chart 1 as poster_chart1_hero_scaling.png
    shutil.copy2(ART_DIR / "fig_published_vs_sae_scaling.png", ART_DIR / "poster_chart1_hero_scaling.png")
    print(f"[saved] {ART_DIR / 'poster_chart1_hero_scaling.png'}")
    render_chart2()
    render_chart3()


if __name__ == "__main__":
    main()
