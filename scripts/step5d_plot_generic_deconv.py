"""Generate publication-grade Figure 8: Principled Generic SAE Deconvolution
(Method 1: Purifying Selection, Method 2: Neutral-SNP Whitening, Method 3: Conservation Projection,
Method 4: Generic Hybrid) vs. v1 Hand-Picked Masks & External Baselines.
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


def pick_best_by_family(df: pd.DataFrame, col: str, families: list):
    picked = []
    for fam in families:
        sub = df[df["family"] == fam].sort_values(col, ascending=False)
        if len(sub) > 0:
            picked.append(sub.iloc[0])
    return picked


def main():
    tg = pd.read_csv(RES / "step5_traitgym_generic_deconv_summary.tsv", sep="\t")
    hd = pd.read_csv(RES / "step5_hd_generic_deconv_summary.tsv", sep="\t")
    aud = pd.read_csv(RES / "step5_learned_weights_mechanistic_audit.tsv", sep="\t")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.4))
    fig.subplots_adjust(hspace=0.38, wspace=0.50, left=0.20, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(
        "Principled Generic SAE Deconvolution (Zero Hand-Picked Masks) vs. v1 Masks & External Baselines",
        fontsize=13, fontweight="bold", y=0.97,
    )

    fam_colors = {
        "M1: Purifying-Selection": "#1B9E77",
        "M2: Neutral-Whitened": "#66A61E",
        "M3: Conservation-Proj": "#005A32",
        "M4: Generic Hybrid": "#0868AC",
        "v1 Reference": "#7570B3",
        "External": "#E6AB02",
    }

    # Panels A & B: TraitGym Complex & Mendelian
    for ax, ds, title in [
        (axes[0, 0], "complex", "A. UKBB Complex GWAS Non-Coding (n=1,510; 151 1:9 groups)"),
        (axes[0, 1], "mendelian", "B. Mendelian Non-Coding (n=740; 74 1:9 groups)"),
    ]:
        sub = tg[tg["dataset"] == ds]
        best_gen = pick_best_by_family(
            sub, "auprc_chrom_w",
            ["M1: Purifying-Selection", "M2: Neutral-Whitened", "M3: Conservation-Proj", "M4: Generic Hybrid"],
        )
        # Also include top 2nd-best M1/M3 if distinct? Keep clean: best of each M1..M4 + key v1 & external refs
        keep_refs = [
            "Official_CADD_Raw", "Official_PhyloP_241m", "Official_GPN_MSA_LLR",
            "Official_Enformer_L2", "Official_Borzoi_L2", "Official_Evo2_40B_LLR",
            "Official_Evo2_7B_LLR", "v1_dELS_over_Rep_expl", "v1_HD_Func_SAE", "v1_Unfilt_SAE",
        ]
        ref_rows = [sub[sub["method"] == m].iloc[0] for m in keep_refs if (sub["method"] == m).any()]
        plot_df = pd.DataFrame(best_gen + ref_rows).drop_duplicates(subset=["method"]).sort_values("auprc_chrom_w", ascending=False)

        pretty_tg = {
            "Official_CADD_Raw": "CADD RawScore",
            "Official_PhyloP_241m": "PhyloP-241m",
            "Official_GPN_MSA_LLR": "GPN-MSA LLR",
            "Official_Enformer_L2": "Enformer L2",
            "Official_Borzoi_L2": "Borzoi L2",
            "Official_Evo2_40B_LLR": "Evo 2 40B LLR",
            "Official_Evo2_7B_LLR": "Evo 2 7B LLR",
            "v1_dELS_over_Rep_expl": "v1 dELS / Repeat (BED expl.)",
            "v1_HD_Func_SAE": "v1 HD Func SAE (BED)",
            "v1_Unfilt_SAE": "v1 Unfiltered SAE",
            "M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64": "M4: IDF×PhyloP +/- Ratio (0 BED)",
            "M4_NeutralIDF_x_PhyloP_pos_w64": "M4: Neutral-IDF × PhyloP+ (0 BED)",
            "M3_Cons_PhyloP_EB_PosOverNeg_LogRatio_exp": "M3: PhyloP-EB +/- Ratio (0 BED)",
            "M3_Cons_PhyloP_EB_PosOverNeg_LogRatio_w64": "M3: PhyloP-EB +/- Ratio (0 BED)",
            "M3_Cons_PhyloP_EB_MeanPerShift_w64": "M3: PhyloP-EB / Shift (0 BED)",
            "M3_Cons_PhyloP_DiagRidge_signed_L1_w64": "M3: PhyloP DiagRidge (0 BED)",
            "M3_Cons_PhyloP_Ridge_NetDrop_w64": "M3: PhyloP Ridge NetDrop (0 BED)",
            "M3_Cons_PhyloP_EB_ComCentered_L1_w64": "M3: PhyloP-EB Com-Centered (0 BED)",
            "M2_Neutral_IDF_x_Sharp_MeanPerShift_w64": "M2: Neutral-IDF×Sharp (0 ann.!)",
            "M2_Neutral_IDF2_Loss_w64": "M2: Neutral-IDF² Loss (0 ann.!)",
            "M1_CondLogit_LocalAll_exp": "M1: Purifying-Sel CondLogit (0 ann.)",
            "M1_SelLR_LocalAll_w64": "M1: Purifying-Sel LR (0 ann.)",
        }
        yp = np.arange(len(plot_df))[::-1]
        vals = plot_df["auprc_chrom_w"].values
        cols = [fam_colors.get(f, "#888888") for f in plot_df["family"].values]
        lbls = [pretty_tg.get(m, m.replace("Official_", "").replace("_", " ")) for m in plot_df["method"].values]

        ax.barh(yp, vals, height=0.68, color=cols, alpha=0.92, edgecolor="#222222", lw=0.4)
        ax.axvline(0.10, color="#666666", ls="--", lw=1.0)
        mv = max(vals)
        for i, v in enumerate(vals):
            ax.text(v + mv * 0.015, yp[i], f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold")
        ax.set_yticks(yp)
        ax.set_yticklabels(lbls, fontsize=8.0)
        ax.set_xlim(0, mv * 1.18)
        ax.set_xlabel("Official TraitGym Weighted-Chrom AUPRC")
        ax.set_title(title, fontweight="bold", loc="left")

    # Panel C: HD GWAS SuSiE-RSS (ΔELBO vs Mean Causal PIP)
    ax = axes[1, 0]
    hd_standalone = hd[~hd["method"].str.startswith("Joint_")]
    best_hd = pick_best_by_family(
        hd_standalone, "susie_delta_elbo",
        ["M1: Purifying-Selection", "M2: Neutral-Whitened", "M3: Conservation-Proj", "M4: Generic Hybrid"],
    )
    # Also include highest-PIP generic M2/M3/M4 and Joint M4+CADD!
    extra_hd = hd[hd["method"].isin([
        "M2_Neutral_IDF_x_Sharp_MeanPerShift_w64",
        "M3_Cons_PhyloP_EB_log1p_signed_w64",
        "M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64",
        "Joint_M4_Generic_plus_CADD",
    ])]
    hd_refs = hd[hd["family"].isin(["v1 Reference", "External"])]
    hd_plot = pd.concat([pd.DataFrame(best_hd), extra_hd, hd_refs], ignore_index=True).drop_duplicates(subset=["method"])
    ax.axvline(0.0, color="#888888", ls="--", lw=1.0)
    ax.axhline(0.3338, color="#444444", ls=":", lw=1.2, label="Uniform SuSiE-RSS (PIP=0.334)")
    # Explicit label offsets + optional leader lines so ZERO labels collide!
    label_map = {
        "Joint_M4_Generic_plus_CADD": ("Joint M4 Generic + CADD", (-102, 20), True),
        "External_CADD_v17": ("CADD v1.7 (linear)", (12, -3), True),
        "M4_NeutralIDF_x_PhyloP_pos_w64": ("M4: IDF × PhyloP+ (0 BED)", (12, -8), True),
        "M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64": ("M4: IDF×PhyloP +/- Ratio", (-42, 26), True),
        "M3_Cons_PhyloP_EB_PosOverNeg_LogRatio_exp": ("M3: PhyloP-EB +/- Ratio", (-145, -32), True),
        "M3_Cons_PhyloP_EB_pos_L1_w64": ("M3: PhyloP-EB+ L1", (-120, -10), True),
        "M3_Cons_PhyloP_EB_log1p_signed_w64": ("M3: PhyloP-EB signed", (-112, -8), True),
        "M2_Neutral_IDF_x_Sharp_MeanPerShift_w64": ("M2: IDF×Sharp (0 ann.!)", (-82, 24), True),
        "v1_HD_Func_SAE": ("v1 HD Func SAE (BED)", (-130, -14), True),
        "M1_SelLR_LocalAll_w64": ("M1: Purifying-Sel LR", (10, -10), False),
        "M2_Neutral_IDF2_Loss_w64": ("M2: Neutral-IDF² Loss", (10, 4), False),
        "External_PhyloP447": ("PhyloP-447", (-62, 10), True),
        "v1_Unfilt_SAE": ("v1 Unfiltered SAE", (10, -18), True),
        "External_Evo2_abs_dLL": ("Evo 2 |Δ log P|", (-12, 22), True),
    }
    for _, r in hd_plot.iterrows():
        m = r["method"]
        is_joint = m.startswith("Joint_")
        col = "#D95F02" if is_joint else fam_colors.get(r["family"], "#666666")
        mk = "*" if is_joint else "o"
        sz = 190 if is_joint else 90
        ax.scatter(r["susie_delta_elbo"], r["susie_mean_pip"], s=sz, marker=mk, color=col, edgecolor="#111111", lw=0.8, zorder=6 if is_joint else 5)
        lbl, (dx, dy), use_arrow = label_map.get(m, (m.replace("External_", "").replace("v1_", "v1 ").replace("_", " "), (6, 4), False))
        ap = dict(arrowstyle="-", color="#aaaaaa", lw=0.7) if use_arrow else None
        ax.annotate(lbl, (r["susie_delta_elbo"], r["susie_mean_pip"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=7.6, fontweight="bold", color=col, arrowprops=ap)
    ax.set_xlim(-2.6, 12.2)
    ax.set_ylim(0.275, 0.595)
    ax.set_xlabel("Zero-Label HD GWAS Bayesian Evidence Gain (ΔELBO vs. Uniform SuSiE-RSS)")
    ax.set_ylabel("Mean HD Causal Benchmark PIP (τ = 1.0, n = 11)")
    ax.set_title("C. HD GWAS SuSiE-RSS: Generic SAE Priors vs. v1 & CADD", fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    # Panel D: Mechanistic Weight Audit (Standardized Mean Learned Weight by Atlas Category!)
    ax = axes[1, 1]
    cat_cols = ["repeat_artifact", "unmapped_nonrep", "gc_enriched_nr", "ccre_dELS", "ccre_PLS", "reg_utr", "coding_splice"]
    cat_lbls = ["Repeat\nArtifact", "Unmapped\nNon-Rep", "GC-Rich\nNon-Rep", "ENCODE\ndELS", "ENCODE\nPLS", "Reg /\nUTR", "Coding /\nSplice"]
    show_w = [
        ("M1_CondLogit_LocalAll", "M1: Purifying-Sel CondLogit", "#1B9E77"),
        ("M2_Neutral_IDF", "M2: Neutral-SNP IDF", "#A6D854"),
        ("M2_IDF_x_Sharp", "M2: Neutral-IDF × Sharpness", "#41AB5D"),
        ("M3_PhyloP_EB", "M3: PhyloP-447 EB", "#005A32"),
    ]
    x = np.arange(len(cat_cols))
    w = 0.19
    a_idx = aud.set_index("weight_method")
    for k, (wn, lbl, col) in enumerate(show_w):
        if wn not in a_idx.index:
            continue
        raw_v = np.array([a_idx.loc[wn, c] for c in cat_cols], dtype=float)
        # Z-score across the 7 categories so different units share one clean comparison axis
        z_v = (raw_v - raw_v.mean()) / (raw_v.std() + 1e-12)
        ax.bar(x + (k - 1.5) * w, z_v, width=w, color=col, label=lbl, alpha=0.92, edgecolor="#222222", lw=0.4)
    ax.axhline(0.0, color="#333333", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_lbls, fontsize=8.0)
    ax.set_ylabel("Standardized Mean Feature Weight (z-score across classes)")
    ax.set_title("D. Zero-BED Weight Audit: Repeats vs. Functional Biology", fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    out_path = FIG / "fig8_generic_sae_deconvolution.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
