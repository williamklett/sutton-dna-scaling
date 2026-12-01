"""Generate publication-grade Figure 6: HD GWAS External Baselines & Functionally-Informed SuSiE-RSS."""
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
    summ = pd.read_csv(RES / "hd_external_head_to_head_summary.tsv", sep="\t")
    sweep = pd.read_csv(RES / "hd_susie_rss_tau_sweep.tsv", sep="\t")
    pip = pd.read_csv(RES / "hd_susie_rss_benchmark_pips.tsv", sep="\t")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.46, left=0.14, right=0.97, top=0.92, bottom=0.07)
    fig.suptitle(
        "Huntington's Disease GWAS Fine-Mapping: Repeat-Deconvolved Evo 2 SAE vs. External Baselines & SuSiE-RSS",
        fontsize=13, fontweight="bold", y=0.97,
    )

    # --- Panel A: High-LD (r2 >= 0.8) Raw vs Class-Residualized Ranking ---
    ax = axes[0, 0]
    raw_order = [
        ("sae_z_func_sum_w64", "SAE Z-Func (64bp)", "#1B9E77"),
        ("sae_func_l1_sum_w64", "SAE Func L1 (64bp)", "#1B9E77"),
        ("joint_sae_cadd", "Joint Func SAE + CADD", "#7570B3"),
        ("cadd_v17_phred", "CADD v1.7 PHRED", "#E6AB02"),
        ("gwas_abs_z", "Marginal GWAS |Z|", "#666666"),
        ("sae_nonrep_act_l1_w64", "SAE Non-Repeat (no ann.)", "#66A61E"),
        ("phyloP447way", "PhyloP 447-mammal", "#A6761D"),
        ("abs_dll_full_mean", "Evo 2 |Δ log P| full", "#D95F02"),
        ("sae_l1_sum_w64", "Unfiltered SAE L1", "#E7298A"),
        ("sae_rep_l1_sum_w64", "Repeat-Only SAE (ctrl)", "#B2182B"),
    ]
    cresid_map = {
        "sae_z_func_sum_w64": "cresid_sae_z_func_sum_w64",
        "sae_func_l1_sum_w64": "cresid_sae_func_l1_sum_w64",
        "joint_sae_cadd": "cresid_joint_sae_cadd",
        "cadd_v17_phred": "cresid_cadd_v17_phred",
        "sae_nonrep_act_l1_w64": "cresid_sae_nonrep_act_l1_w64",
        "phyloP447way": "cresid_phyloP447way",
        "abs_dll_full_mean": "cresid_abs_dll_full_mean",
    }
    s_idx = summ.set_index("scorer_col")
    y_pos = np.arange(len(raw_order))[::-1]
    raw_vals = [s_idx.loc[c, "mean_pct_08"] * 100 for c, _, _ in raw_order]
    colors = [col for _, _, col in raw_order]
    labels = [lbl for _, lbl, _ in raw_order]

    ax.barh(y_pos + 0.16, raw_vals, height=0.34, color=colors, alpha=0.92, label="Raw High-LD (r² ≥ 0.8)")
    for i, (c, _, _) in enumerate(raw_order):
        ax.text(raw_vals[i] + 1.0, y_pos[i] + 0.16, f"{raw_vals[i]:.1f}%", va="center", fontsize=8, fontweight="bold")
        if c in cresid_map and cresid_map[c] in s_idx.index:
            cv = s_idx.loc[cresid_map[c], "mean_pct_08"] * 100
            ax.barh(y_pos[i] - 0.18, cv, height=0.30, color=colors[i], alpha=0.38, edgecolor=colors[i], hatch="///")
            ax.text(cv + 1.0, y_pos[i] - 0.18, f"{cv:.1f}%", va="center", fontsize=7.5, color="#333333")
    # Proxy legend entry for hatched bars
    from matplotlib.patches import Patch
    h_raw = Patch(facecolor="#1B9E77", alpha=0.92, label="Raw High-LD (r² ≥ 0.8)")
    h_res = Patch(facecolor="#888888", alpha=0.35, edgecolor="#333333", hatch="///", label="Class-Residualized (no exon bias)")
    ax.axvline(50.0, color="#999999", ls="--", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(0, 114)
    ax.set_xlabel("Mean Causal Rank Percentile in Strict High-LD Blocks (n = 11)")
    ax.set_title("A. High-LD Fine-Mapping: Raw vs. Class-Residualized", fontweight="bold", loc="left")
    ax.legend(handles=[h_raw, h_res], loc="lower right", fontsize=7.5, frameon=True)

    # --- Panel B: Bayesian SuSiE-RSS Mean PIP vs GWAS Evidence (ΔELBO) across tau ---
    ax = axes[0, 1]
    prior_styles = [
        ("Joint_SAE_CADD", "SuSiE + Joint (Func SAE + CADD)", "#7570B3", "o", "-"),
        ("Func_SAE_L1", "SuSiE + Functional SAE", "#1B9E77", "s", "-"),
        ("CADD_v17", "SuSiE + CADD v1.7", "#E6AB02", "^", "--"),
        ("NonRep_SAE", "SuSiE + Non-Repeat SAE", "#66A61E", "D", ":"),
        ("Evo2_abs_dLL", "SuSiE + Evo 2 |Δ log P|", "#D95F02", "v", "-."),
    ]
    unif_row = sweep[sweep["prior"] == "Uniform"].iloc[0]
    ax.axhline(unif_row["mean_pip"], color="#444444", ls=":", lw=1.2, label=f"Uniform SuSiE-RSS ({unif_row['mean_pip']:.3f})")
    ax.axvline(0.0, color="#999999", ls="--", lw=1.0)
    tau_offsets = {
        "Joint_SAE_CADD": (0.8, -0.014),
        "Func_SAE_L1": (-3.0, 0.008),
        "CADD_v17": (0.7, 0.008),
        "NonRep_SAE": (0.6, -0.015),
        "Evo2_abs_dLL": (-2.6, 0.012),
    }
    for pr, lbl, col, mk, ls in prior_styles:
        sub = sweep[sweep["prior"] == pr].sort_values("tau")
        ax.plot(sub["delta_elbo_vs_uniform"], sub["mean_pip"], color=col, marker=mk, ls=ls, lw=2.0, ms=6.5, label=lbl)
        r1 = sub[sub["tau"] == 1.0].iloc[0]
        ox, oy = tau_offsets[pr]
        ax.annotate("τ=1", (r1["delta_elbo_vs_uniform"], r1["mean_pip"]),
                    xytext=(r1["delta_elbo_vs_uniform"] + ox, r1["mean_pip"] + oy),
                    fontsize=7.5, color=col, fontweight="bold")
    ax.set_xlabel("Total GWAS Bayesian Evidence Gain vs. Uniform SuSiE-RSS (ΔELBO, zero labels)")
    ax.set_ylabel("Mean Causal Benchmark PIP (n = 11)")
    ax.set_title("B. Functionally-Informed SuSiE-RSS (τ ∈ {0.5, 1, 1.5, 2})", fontweight="bold", loc="left")
    ax.set_xlim(-22, 13.5)
    ax.set_ylim(0.22, 0.62)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # --- Panel C: Per-Benchmark SuSiE-RSS PIP Comparison (tau=1.0) ---
    ax = axes[1, 0]
    piv = pip.pivot_table(index=["gene", "rsid", "tier"], columns="prior", values="pip").reset_index()
    piv["max_p"] = piv[["Uniform", "Func_SAE_L1", "CADD_v17", "Joint_SAE_CADD"]].max(axis=1)
    piv_show = piv[piv["max_p"] > 0.02].sort_values("Func_SAE_L1", ascending=True).reset_index(drop=True)
    y_b = np.arange(len(piv_show))
    w = 0.19
    ax.barh(y_b + 1.5 * w, piv_show["Joint_SAE_CADD"], height=w, color="#7570B3", label="SuSiE + Joint (SAE+CADD)")
    ax.barh(y_b + 0.5 * w, piv_show["Func_SAE_L1"], height=w, color="#1B9E77", label="SuSiE + Func SAE (p=0.0039 vs Unif)")
    ax.barh(y_b - 0.5 * w, piv_show["CADD_v17"], height=w, color="#E6AB02", label="SuSiE + CADD v1.7")
    ax.barh(y_b - 1.5 * w, piv_show["Uniform"], height=w, color="#AAAAAA", label="Uniform SuSiE-RSS")
    b_labels = [
        f"{r.gene} {r.rsid}\n({'UTR' if 'UTR' in r.tier else 'Splice' if 'Splice' in r.tier else 'Coding'})"
        for _, r in piv_show.iterrows()
    ]
    ax.set_yticks(y_b)
    ax.set_yticklabels(b_labels, fontsize=8)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Bayesian Posterior Inclusion Probability (PIP, τ = 1.0)")
    ax.set_title("C. SuSiE-RSS Causal PIPs Across Active HD Signals", fontweight="bold", loc="left")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.25), fontsize=7.5, frameon=True, framealpha=0.95)

    # --- Panel D: Incremental Significance & Non-Coding rs3512 Spotlight ---
    ax = axes[1, 1]
    lr = pd.read_csv(RES / "hd_incremental_lr_test.tsv", sep="\t")
    # Plot -log10(LR p-value) for adding Func SAE on top of each baseline model
    lr_labels = [
        "GWAS |Z| + Evo 2 |Δ log P|",
        "GWAS |Z| + PhyloP447",
        "GWAS |Z| + CADD v1.7",
        "GWAS |Z| + CADD + PhyloP447",
        "GWAS + CADD + PhyloP + VEP",
    ]
    neglogp = -np.log10(np.maximum(lr["lr_p_value"].values, 1e-20))
    y_lr = np.arange(len(lr))[::-1]
    bar_cols = ["#1B9E77" if p < 0.05 else "#80B1D3" for p in lr["lr_p_value"].values]
    ax.barh(y_lr, neglogp, height=0.55, color=bar_cols, edgecolor="#222222", lw=0.6)
    ax.axvline(-np.log10(0.05), color="#B2182B", ls="--", lw=1.2, label="p = 0.05 threshold")
    ax.axvline(-np.log10(0.005), color="#7570B3", ls=":", lw=1.2, label="p = 0.005 threshold")
    for i, (nlp, pval, chi2) in enumerate(zip(neglogp, lr["lr_p_value"].values, lr["lr_chi2"].values)):
        ptxt = f"p = {pval:.1e}" if pval < 0.001 else f"p = {pval:.4f}"
        ax.text(nlp + 0.15, y_lr[i], f"χ²={chi2:.1f} ({ptxt})", va="center", fontsize=8, fontweight="bold")
    ax.set_yticks(y_lr)
    ax.set_yticklabels(lr_labels, fontsize=8.5)
    ax.set_xlim(0, max(neglogp) + 2.8)
    ax.set_xlabel("-log10(Likelihood-Ratio p-value) of Adding log(Func SAE)")
    ax.set_title("D. Incremental Value of Func SAE Over Standard Baselines", fontweight="bold", loc="left")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    out_path = FIG / "fig6_hd_susie_and_external_baselines.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved", out_path)


if __name__ == "__main__":
    main()
