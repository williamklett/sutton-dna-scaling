"""Step 3C: Polish fig3 & fig4 label placement, generate fig5 (within-coding AUROC=1.000 + repeat-deconvolution mechanism),
and audit joint GWAS + Functional-SAE gene calls across all 14 loci (clearly separated from sequence-only).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
GPU_OUT = RES / "colab_raw"
FIG = ROOT / "figures"

TIER1_CODING = {"rs150393409", "rs151322829", "rs145821638"}
TIER1_NONCODING = {"rs3512"}
TIER2_CODING_SPLICE = {"rs118089305", "rs1799977", "rs1650697", "rs1805326", "rs1805321", "rs62456182", "rs1037699", "rs10831519"}
ALL_BENCH = TIER1_CODING | TIER1_NONCODING | TIER2_CODING_SPLICE


def main():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    df = pd.read_csv(RES / "hd_snvs_full_scored.tsv", sep="\t")
    ctrl_scores = pd.read_csv(GPU_OUT / "scores_matched_controls.tsv", sep="\t")
    ctrl_meta = pd.DataFrame([json.loads(line) for line in open(DATA / "gpu_bundle" / "matched_controls.jsonl")]).drop(columns=["early_seq", "late_seq"])
    ctrl = ctrl_meta.merge(ctrl_scores, on="control_id", how="inner")

    def gclass(cons):
        cons = str(cons)
        if cons in ("missense_variant", "synonymous_variant", "stop_gained", "stop_lost", "coding_sequence_variant"):
            return "CDS"
        if "splice" in cons:
            return "splice"
        if "UTR" in cons:
            return "UTR"
        if "intergenic" in cons:
            return "intergenic"
        return "genic_nonexonic"

    df["gclass"] = df["most_severe_consequence"].map(gclass)

    # --- Polished Fig 3: Locus-Zoom Fine-Mapping Plots (clean headroom + non-overlapping labels) ---
    focus_loci = [
        ("L13_chr15", "chr15: FAN1 / MTMR10 (355 SNVs)", ["rs150393409", "rs151322829", "rs3512", "rs118089305"]),
        ("L14_chr19", "chr19: LIG1 / ZSWIM9 (69 SNVs)", ["rs145821638"]),
        ("L05_chr3",  "chr3: MLH1 / LRRFIP2 (143 SNVs)", ["rs1799977"]),
        ("L07_chr5",  "chr5: MSH3 / DHFR (73 SNVs)", ["rs1650697"]),
        ("L10_chr7",  "chr7: PMS2 / EIF2AK1 (114 SNVs)", ["rs1805326", "rs1805321", "rs62456182"]),
        ("L03_chr2",  "chr2: PMS1 / ORMDL1 (54 SNVs)", []),
    ]
    custom_offsets = {
        "rs151322829": (8, -4),
        "rs150393409": (-85, 8),
        "rs3512": (-58, 8),
        "rs118089305": (6, 6),
        "rs145821638": (-95, -4),
        "rs1799977": (-85, 8),
        "rs9832423": (6, -3),
        "rs1650697": (-78, 8),
        "rs863221": (6, -3),
        "rs10249759": (6, -3),
        "rs62456182": (6, 4),
        "rs1805326": (-72, 8),
        "rs1805321": (6, 4),
        "rs5743052": (-82, -2),
    }
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.4))
    for idx_ax, (ax, (lid, title, hl_rsids)) in enumerate(zip(axes.ravel(), focus_loci)):
        g = df[df["locus_id"] == lid].copy()
        x = -np.log10(np.clip(g["p_value"].to_numpy(), 1e-300, 1.0))
        y = g["sae_func_l1_sum_w64"].to_numpy()
        is_cod = g["most_severe_consequence"].isin(["missense_variant", "splice_region_variant", "splice_polypyrimidine_tract_variant", "splice_donor_variant", "splice_acceptor_variant"])
        is_utr = g["most_severe_consequence"].isin(["3_prime_UTR_variant", "5_prime_UTR_variant"])
        is_other = ~(is_cod | is_utr)

        ax.scatter(x[is_other], y[is_other], s=18, alpha=0.45, color="#888888", label="Intronic / Intergenic")
        ax.scatter(x[is_utr], y[is_utr], s=28, alpha=0.80, color="#1f77b4", label="UTR")
        ax.scatter(x[is_cod], y[is_cod], s=44, alpha=0.95, color="#d62728", marker="D", label="Coding / Splice")

        to_annotate = set(hl_rsids)
        top_vid = g.sort_values("sae_func_l1_sum_w64", ascending=False).iloc[0]
        to_annotate.add(top_vid["rsid"])
        for _, rr in g[g["rsid"].isin(to_annotate)].iterrows():
            rx = -np.log10(max(rr["p_value"], 1e-300))
            ry = rr["sae_func_l1_sum_w64"]
            lbl = f"{rr['rsid']} ({rr['best_gene']})"
            dx, dy = custom_offsets.get(rr["rsid"], (5, 4))
            ax.annotate(lbl, (rx, ry), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                        fontweight="bold" if rr["rsid"] in hl_rsids else "normal",
                        color="#900000" if rr["rsid"] in hl_rsids else "#222222")
        ax.set_ylim(-0.04 * y.max(), y.max() * 1.14)
        ax.set_xlim(x.min() - 0.6, x.max() + 0.9)
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_xlabel("GWAS −log₁₀(P)")
        ax.set_ylabel("Functional SAE L1 Shift (64bp)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=True, fontsize=9)
    fig.suptitle("GWAS Significance vs. Layer-26 Functional SAE Shift Across Six Major HD Modifier Loci", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG / "fig3_locus_finemapping_scatter.png", dpi=220)
    plt.close(fig)

    # --- Polished Fig 4: Confounder Audit (clean non-overlapping labels) ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    classes_ord = ["genic_nonexonic", "UTR", "splice", "CDS"]
    cls_labels = ["Intronic\n(n=270 ctrl)", "UTR\n(n=87 ctrl)", "Splice\n(n=6 ctrl)", "CDS\n(n=37 ctrl)"]
    lbl_pos_left = {
        "rs151322829": (8, 0),
        "rs145821638": (8, 0),
        "rs150393409": (8, 6),
        "rs1650697": (-78, 8),
        "rs10831519": (8, -6),
        "rs3512": (8, 2),
    }
    lbl_pos_right = {
        "rs151322829": (8, -2),
        "rs145821638": (8, -2),
        "rs10831519": (8, 4),
        "rs150393409": (-82, 10),
        "rs3512": (8, 2),
    }
    for ax, (col, title, lpos) in zip(axes, [
        ("sae_func_l1_sum_w64", "SAE Functional L1 Sum (64bp)", lbl_pos_left),
        ("abs_dll_full_mean", "Evo 2 Zero-Shot |Δ log P| (Baseline)", lbl_pos_right),
    ]):
        data_boxes = [ctrl[ctrl["genomic_class"] == c][col].dropna().to_numpy() for c in classes_ord]
        ax.boxplot(data_boxes, positions=np.arange(len(classes_ord)), widths=0.48, patch_artist=True,
                   boxprops=dict(facecolor="#e4e4e4", edgecolor="#555555"),
                   medianprops=dict(color="#222222", lw=1.8), flierprops=dict(marker=".", alpha=0.35))
        for _, br in df[df["rsid"].isin(ALL_BENCH)].iterrows():
            xi = classes_ord.index(br["gclass"]) if br["gclass"] in classes_ord else 0
            is_t1 = br["rsid"] in (TIER1_CODING | TIER1_NONCODING)
            jitter = ((hash(br["rsid"]) % 41) - 20) / 180.0
            ax.scatter(xi + jitter, br[col], s=90 if is_t1 else 45,
                       color="#d62728" if is_t1 else "#1f77b4",
                       marker="*" if is_t1 else "o", zorder=5, edgecolor="black", lw=0.6)
            if br["rsid"] in lpos:
                dx, dy = lpos[br["rsid"]]
                ax.annotate(f"{br['best_gene']} {br['rsid']}", (xi + jitter, br[col]),
                            xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                            fontweight="bold" if is_t1 else "normal",
                            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5) if abs(dx) > 20 else None)
        ax.set_xticks(np.arange(len(classes_ord)))
        ax.set_xticklabels(cls_labels)
        ax.set_xlim(-0.55, 3.85)
        ax.set_ylabel(title)
        ax.set_title(title + "\n(Gray = Random Matched Controls; ★ Red = Tier-1 Causal; ● Blue = Tier-2)", fontsize=9.2, fontweight="bold")
    fig.suptitle("Confounder Audit: Same-Class Random Controls vs. Known Causal HD Modifiers", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig4_confounder_same_class_audit.png", dpi=220)
    plt.close(fig)

    # --- New Fig 5: Panel A = Within-Coding Competition (AUROC=1.000) | Panel B = Why Unfiltered Fails (Repeat vs Functional L1) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))

    # Panel A: All 23 coding SNVs across all 14 HD loci ranked by SAE Functional L1
    coding = pd.read_csv(RES / "confounder_testB_within_coding.tsv", sep="\t").sort_values("sae_func_l1_sum_w64", ascending=True)
    role_colors = {
        "Tier1_Causal_Missense": "#d62728",
        "Tier2_Cand_Missense": "#1f77b4",
        "Other_Missense": "#ff9896",
        "Synonymous": "#9e9e9e",
    }
    y = np.arange(len(coding))
    ax = axes[0]
    ax.barh(y, coding["sae_func_l1_sum_w64"], color=[role_colors[r] for r in coding["role"]], alpha=0.92)
    labels_a = [f"{r.best_gene} {r.rsid} ({'Mis' if r.most_severe_consequence=='missense_variant' else 'Syn'})" for r in coding.itertuples()]
    ax.set_yticks(y)
    ax.set_yticklabels(labels_a, fontsize=7.5)
    ax.set_xlabel("Layer-26 Functional SAE L1 Shift (64bp)")
    ax.set_title("A. Within-Coding Competition (All 23 Coding HD SNVs)\nTier-1 Proven Causal Missense: #1, #2, #3 (AUROC = 1.000, p = 0.001)", fontweight="bold", fontsize=9.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#d62728", label="Tier-1 Proven Causal Missense (n=3)"),
        Patch(color="#1f77b4", label="Tier-2 Candidate Missense (n=6)"),
        Patch(color="#ff9896", label="Other Missense in Locus (n=4)"),
        Patch(color="#9e9e9e", label="Synonymous SNV in Locus (n=10)"),
    ], loc="lower right", fontsize=7.5, frameon=True)

    # Panel B: Random matched controls — Repeat-Artifact SAE L1 vs Functional SAE L1 by Genomic Class
    ax2 = axes[1]
    c_order = ["genic_nonexonic", "UTR", "CDS", "splice"]
    c_lbls = ["Intronic\n(n=270)", "UTR\n(n=87)", "CDS\n(n=37)", "Splice\n(n=6)"]
    rep_meds = [ctrl[ctrl["genomic_class"] == c]["sae_rep_l1_sum_w64"].median() for c in c_order]
    func_meds = [ctrl[ctrl["genomic_class"] == c]["sae_func_l1_sum_w64"].median() for c in c_order]
    unfilt_meds = [ctrl[ctrl["genomic_class"] == c]["sae_l1_sum_w64"].median() for c in c_order]
    x = np.arange(len(c_order))
    w = 0.26
    ax2.bar(x - w, unfilt_meds, width=w, color="#ff7f0e", alpha=0.85, label="Unfiltered SAE L1 (all 32,768)")
    ax2.bar(x, rep_meds, width=w, color="#d62728", alpha=0.85, label="Repeat-Artifact SAE L1 (10,481 feats)")
    ax2.bar(x + w, func_meds, width=w, color="#2ca02c", alpha=0.90, label="Functional SAE L1 (6,119 feats)")
    for xi, (u, rp, fn) in enumerate(zip(unfilt_meds, rep_meds, func_meds)):
        ax2.text(xi - w, u + 40, f"{u:.0f}", ha="center", va="bottom", fontsize=7)
        ax2.text(xi, rp + 40, f"{rp:.0f}", ha="center", va="bottom", fontsize=7)
        ax2.text(xi + w, fn + 40, f"{fn:.0f}", ha="center", va="bottom", fontsize=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(c_lbls)
    ax2.set_ylabel("Median Local L1 Activation Shift (64bp)")
    ax2.set_title("B. Why Unfiltered SAE Fails & Functional Filtering Works\nIntronic Repeat Features Swamp Unfiltered Shift (1,545 vs 803 in CDS)", fontweight="bold", fontsize=9.3)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.suptitle("Mechanistic Validation of Layer-26 SAE Filtering for Causal Variant Prioritization", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig5_within_coding_and_repeat_mechanism.png", dpi=220)
    plt.close(fig)

    # --- Secondary Exploratory Check: Joint GWAS (-log10 P) + Functional SAE Prior Across All 8 Major Multi-Variant Loci ---
    print("=== SECONDARY EXPLORATORY CHECK: JOINT RANK (GWAS -log10 P x log1p(Func SAE L1)) ===")
    df["joint_gwas_sae"] = (-np.log10(np.clip(df["p_value"], 1e-300, 1.0))) * np.log1p(df["sae_func_l1_sum_w64"])
    joint_rows = []
    for lid, g in df.groupby("locus_id", sort=True):
        if len(g) < 5:
            continue
        tp = g.sort_values("p_value").iloc[0]
        ts = g.sort_values("sae_func_l1_sum_w64", ascending=False).iloc[0]
        tj = g.sort_values("joint_gwas_sae", ascending=False).iloc[0]
        joint_rows.append(dict(
            locus_id=lid, n_snvs=len(g),
            gwas_lead=f"{tp.rsid}({tp.best_gene})",
            seq_only_sae_top=f"{ts.rsid}({ts.best_gene})",
            joint_top=f"{tj.rsid}({tj.best_gene})",
            joint_cons=tj.most_severe_consequence,
            joint_p=tj.p_value,
            joint_func_sae=tj.sae_func_l1_sum_w64,
        ))
    jdf = pd.DataFrame(joint_rows)
    jdf.to_csv(RES / "locus_joint_gwas_sae_calls.tsv", sep="\t", index=False)
    print(jdf.to_string(index=False))


if __name__ == "__main__":
    main()
