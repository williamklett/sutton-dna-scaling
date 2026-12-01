"""Generate publication-grade Figure 7: TraitGym Out-of-Domain Non-Coding Generalization
(Strictly Held-Out Even Chromosomes: 740 Mendelian + 1,510 UKBB Complex GWAS variants).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)


def main():
    summ = pd.read_csv(RES / "traitgym_head_to_head_summary.tsv", sep="\t")
    paired = pd.read_csv(RES / "traitgym_paired_significance.tsv", sep="\t")
    cons = pd.read_csv(RES / "traitgym_consequence_breakdown.tsv", sep="\t")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    fig.subplots_adjust(hspace=0.38, wspace=0.42, left=0.17, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(
        "Out-of-Domain Non-Coding Generalization on TraitGym (Held-Out Even Chromosomes: Zero Leakage)",
        fontsize=13, fontweight="bold", y=0.97,
    )

    show_models = [
        ("off_CADD.plus.RawScore", "CADD RawScore (ext.)", "#E6AB02"),
        ("off_GPN-MSA_LLR.minus.score", "GPN-MSA LLR (ext.)", "#A6761D"),
        ("off_phyloP-241m.plus.score", "PhyloP-241m (ext.)", "#B8860B"),
        ("off_Enformer_L2_L2.plus.all", "Enformer L2 (S2O ext.)", "#9E9AC8"),
        ("off_Borzoi_L2_L2.plus.all", "Borzoi L2 (S2O ext.)", "#7570B3"),
        ("off_evo2_40b_LLR.minus.score", "Evo2-40B LLR (official)", "#386CB0"),
        ("sae_dels_over_rep_w64", "SAE dELS/Rep (expl.)", "#005A32"),
        ("sae_dels_l1_w64", "SAE cCRE dELS L1 (expl.)", "#238B45"),
        ("sae_func_over_rep_w64", "SAE Func/Rep (pre-reg)", "#1B9E77"),
        ("sae_ccre_enh_l1_w64", "SAE cCRE Enh (pre-reg)", "#41AE76"),
        ("sae_func_l1_w64", "SAE HD-v2 Func (pre-reg)", "#66C2A4"),
        ("sae_nonrep_act_l1_w64", "SAE Non-Repeat (pre-reg)", "#A6D854"),
        ("off_evo2_7b_LLR.minus.score", "Evo2-7B LLR (official)", "#D95F02"),
        ("off_evo2_7b_Embeddings.plus.euclidean_distance", "Evo2-7B Embed L2 (off.)", "#FD8D3C"),
        ("sae_unfilt_l1_w64", "SAE Unfiltered L1 (ZS)", "#E7298A"),
        ("sae_rep_l1_w64", "SAE Repeat-Only (ctrl)", "#B2182B"),
    ]

    for ax, ds, title in [
        (axes[0, 0], "mendelian", "A. Mendelian Non-Coding (n=740; 74 1:9 groups)"),
        (axes[0, 1], "complex", "B. UKBB Complex GWAS Non-Coding (n=1,510; 151 1:9 groups)"),
    ]:
        sub = summ[summ["dataset"] == ds].set_index("col")
        present = [(c, lbl, col) for c, lbl, col in show_models if c in sub.index]
        # Sort by auprc_chrom_w descending
        present.sort(key=lambda t: sub.loc[t[0], "auprc_chrom_w"], reverse=True)
        yp = np.arange(len(present))[::-1]
        vals = [sub.loc[c, "auprc_chrom_w"] for c, _, _ in present]
        cols = [col for _, _, col in present]
        lbls = [lbl for _, lbl, _ in present]

        ax.barh(yp, vals, height=0.68, color=cols, alpha=0.92, edgecolor="#222222", lw=0.4)
        ax.axvline(0.10, color="#666666", ls="--", lw=1.0, label="Random baseline (0.10)")
        max_v = max(vals)
        for i, v in enumerate(vals):
            ax.text(v + max_v * 0.015, yp[i], f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold")
        ax.set_yticks(yp)
        ax.set_yticklabels(lbls, fontsize=8.2)
        ax.set_xlim(0, max_v * 1.18)
        ax.set_xlabel("Official TraitGym Weighted-Chrom AUPRC")
        ax.set_title(title, fontweight="bold", loc="left")
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    # --- Panel C: Paired Cluster-Bootstrap ΔAUPRC vs Official Evo2-7B LLR & Unfiltered SAE ---
    ax = axes[1, 0]
    p_rows = []
    for ds, ds_lbl in [("mendelian", "Mendelian"), ("complex", "Complex")]:
        sub_p = paired[paired["dataset"] == ds]
        for target_sub, short in [
            ("Func SAE vs Unfiltered SAE", "Func SAE − Unfilt SAE"),
            ("NonRep SAE vs Unfiltered SAE", "NonRep SAE − Unfilt SAE"),
            ("Func SAE vs Official Evo2-7B LLR", "Func SAE − Evo2-7B LLR"),
            ("vs Official Evo2-7B LLR", "Best ZS SAE − Evo2-7B LLR"),
            ("SAE+dLL (LOCV) vs Official Evo2-7B LogReg", "SAE+dLL − Evo2-7B LogReg"),
            ("Complementarity: CADD+SAE vs CADD", "CADD+SAE − CADD"),
        ]:
            if short == "Best ZS SAE − Evo2-7B LLR":
                m = sub_p[sub_p["comparison"].str.startswith("Best ZS SAE") & sub_p["comparison"].str.endswith("vs Official Evo2-7B LLR")]
                disp_short = "cCRE Loss − Evo2-7B LLR" if ds == "mendelian" else "dELS/Rep (expl.) − Evo2-7B LLR"
            else:
                m = sub_p[sub_p["comparison"] == target_sub]
                disp_short = short
            if len(m) > 0:
                r = m.iloc[0]
                p_rows.append((f"{ds_lbl}: {disp_short}", r["diff_ap"], r["ap_ci_lo"], r["ap_ci_hi"], r["boot_p_ap"], ds))

    yp = np.arange(len(p_rows))[::-1]
    ax.axvline(0.0, color="#333333", ls="--", lw=1.1)
    for i, (lbl, diff, lo, hi, pval, ds) in enumerate(p_rows):
        col = "#1B9E77" if (diff > 0 and pval < 0.05) else ("#B2182B" if (diff < 0 and pval < 0.05) else "#7F7F7F")
        ax.errorbar(diff, yp[i], xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, ms=6.5)
        ptxt = f"p={pval:.4f}" if pval >= 0.0005 else "p<0.0005"
        ax.text(hi + 0.005, yp[i], f"{diff:+.3f} ({ptxt})", va="center", fontsize=7.5, fontweight="bold", color=col)
    ax.set_yticks(yp)
    ax.set_yticklabels([r[0] for r in p_rows], fontsize=8.0)
    lo_min = min(r[2] for r in p_rows)
    hi_max = max(r[3] for r in p_rows)
    span = max(hi_max - lo_min, 0.1)
    ax.set_xlim(lo_min - 0.12 * span, hi_max + 0.42 * span)
    ax.set_xlabel("Paired ΔGlobal AUPRC (95% Cluster-Bootstrap CI over Match Groups)")
    ax.set_title("C. Paired Significance: Repeat Deconvolution & Complementarity", fontweight="bold", loc="left")

    # --- Panel D: Consequence-Class Breakdown (Complex GWAS + Mendelian Non-Coding) ---
    ax = axes[1, 1]
    # Focus on Complex GWAS consequences with n >= 40 plus top Mendelian non-coding classes
    c_comp = cons[cons["dataset"] == "complex"].sort_values("n", ascending=False).head(7)
    classes = c_comp["consequence"].tolist()
    short_names = [
        c.replace("_variant", "").replace("non_coding_transcript_exon", "ncRNA exon").replace("3_prime_UTR", "3' UTR").replace("5_prime_UTR", "5' UTR")
        for c in classes
    ]
    x = np.arange(len(classes))
    w = 0.16
    series_cfg = [
        ("ap_CADD", "CADD", "#E6AB02"),
        ("ap_Borzoi", "Borzoi", "#7570B3"),
        ("ap_Best_ZS_SAE", "Best ZS SAE", "#1B9E77"),
        ("ap_Evo2_7B_LLR", "Evo2-7B LLR", "#D95F02"),
        ("ap_Unfilt_SAE", "Unfilt SAE", "#E7298A"),
    ]
    for k, (col, lbl, clr) in enumerate(series_cfg):
        vals = [c_comp.iloc[j][col] for j in range(len(classes))]
        ax.bar(x + (k - 2) * w, vals, width=w, color=clr, label=lbl, alpha=0.9)
    ax.axhline(0.10, color="#666666", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sn}\n(n={int(c_comp.iloc[j]['n'])})" for j, sn in enumerate(short_names)], fontsize=7.8, rotation=15, ha="right")
    ax.set_ylabel("AUPRC (Complex GWAS Non-Coding)")
    ax.set_ylim(0, 0.63)
    ax.set_title("D. Complex GWAS AUPRC by Non-Coding Regulatory Class", fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=True)

    out_path = FIG / "fig7_traitgym_generalization_benchmark.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
