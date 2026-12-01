"""Step 3B: Rigorous Confounder & Artifact Audit for Layer-26 SAE Fine-Mapping.
Tests whether Functional-SAE fine-mapping is merely a 'coding-exon detector' or genuinely separates
causal variants within the same genomic class (coding vs coding controls, missense vs synonymous, noncoding vs noncoding).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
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


def genomic_class(cons: str) -> str:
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


def main():
    df = pd.read_csv(RES / "hd_snvs_full_scored.tsv", sep="\t")
    df["gclass"] = df["most_severe_consequence"].map(genomic_class)

    ctrl_scores = pd.read_csv(GPU_OUT / "scores_matched_controls.tsv", sep="\t")
    ctrl_meta = pd.DataFrame([json.loads(line) for line in open(DATA / "gpu_bundle" / "matched_controls.jsonl")]).drop(columns=["early_seq", "late_seq"])
    ctrl = ctrl_meta.merge(ctrl_scores, on="control_id", how="inner")

    key_metrics = [
        "abs_dll_full_mean",
        "dense_max_l2_w64",
        "sae_l1_sum_w64",
        "sae_func_l1_sum_w64",
        "sae_z_func_sum_w64",
        "sae_cs_l1_sum_w64",
        "sae_func_flips_sum_w64",
        "sae_ru_l1_sum_w64",
        "sae_rep_l1_sum_w64",
    ]

    print("=================================================================")
    print("TEST A: RANDOM MATCHED CONTROL DISTRIBUTIONS BY GENOMIC CLASS")
    print("=================================================================")
    for cls in ["CDS", "splice", "UTR", "genic_nonexonic"]:
        sub = ctrl[ctrl["genomic_class"] == cls]
        print(f"\nClass={cls} (n_controls={len(sub)}):")
        for m in ["abs_dll_full_mean", "sae_l1_sum_w64", "sae_func_l1_sum_w64", "sae_z_func_sum_w64", "sae_cs_l1_sum_w64", "sae_func_flips_sum_w64", "sae_rep_l1_sum_w64"]:
            vals = sub[m].dropna()
            print(f"  {m:24s}: median={vals.median():8.3f} | mean={vals.mean():8.3f} | p90={vals.quantile(0.90):8.3f} | max={vals.max():8.3f}")

    # Compute exact class-matched empirical percentiles and z-scores for every HD SNV!
    # For splice (only 6 controls), also compare against CDS+splice combined and UTR
    print("\n=================================================================")
    print("TEST A2: BENCHMARKS vs SAME-CLASS RANDOM MATCHED CONTROLS")
    print("=================================================================")
    class_audit_rows = []
    for _, r in df[df["rsid"].isin(ALL_BENCH)].sort_values(["locus_id", "p_value"]).iterrows():
        cls = r["gclass"]
        c_pool = ctrl[ctrl["genomic_class"] == cls]
        if len(c_pool) < 10:
            c_pool = ctrl[ctrl["genomic_class"].isin(["CDS", "splice", "UTR"])]
            pool_name = "CDS+splice+UTR"
        else:
            pool_name = cls
        row_out = dict(
            rsid=r["rsid"], gene=r["best_gene"], locus=r["locus_id"],
            cons=r["most_severe_consequence"], gclass=cls, ctrl_pool=f"{pool_name}(n={len(c_pool)})",
        )
        for m in ["abs_dll_full_mean", "sae_l1_sum_w64", "sae_func_l1_sum_w64", "sae_z_func_sum_w64", "sae_cs_l1_sum_w64", "sae_func_flips_sum_w64"]:
            cv = np.sort(c_pool[m].dropna().to_numpy())
            pct = 100.0 * np.searchsorted(cv, float(r[m]), side="right") / len(cv)
            row_out[f"samecls_pct_{m}"] = pct
        class_audit_rows.append(row_out)
    ca_df = pd.DataFrame(class_audit_rows)
    ca_df.to_csv(RES / "confounder_testA_same_class_controls.tsv", sep="\t", index=False)
    print(ca_df[[
        "rsid", "gene", "gclass", "ctrl_pool",
        "samecls_pct_abs_dll_full_mean", "samecls_pct_sae_func_l1_sum_w64",
        "samecls_pct_sae_z_func_sum_w64", "samecls_pct_sae_cs_l1_sum_w64", "samecls_pct_sae_func_flips_sum_w64"
    ]].to_string(index=False, float_format=lambda x: f"{x:5.1f}%"))

    print("\n=================================================================")
    print("TEST B: WITHIN-CODING COMPETITION (ALL CODING SNVs IN HD LOCI)")
    print("=================================================================")
    coding = df[df["most_severe_consequence"].isin(["missense_variant", "synonymous_variant"])].copy()
    coding["role"] = np.where(
        coding["rsid"].isin(TIER1_CODING), "Tier1_Causal_Missense",
        np.where(coding["rsid"].isin(TIER2_CODING_SPLICE), "Tier2_Cand_Missense",
                 np.where(coding["most_severe_consequence"] == "missense_variant", "Other_Missense", "Synonymous"))
    )
    coding = coding.sort_values("sae_func_l1_sum_w64", ascending=False)
    coding.to_csv(RES / "confounder_testB_within_coding.tsv", sep="\t", index=False)
    print(coding[[
        "locus_id", "rsid", "best_gene", "role", "most_severe_consequence",
        "abs_dll_full_mean", "sae_func_l1_sum_w64", "sae_z_func_sum_w64", "sae_cs_l1_sum_w64", "sae_func_flips_sum_w64"
    ]].to_string(index=False, float_format=lambda x: f"{x:7.2f}"))

    print("\n--- AUROC: Tier1 Causal Missense (n=3) vs Synonymous (n=%d) ---" % (coding["role"] == "Synonymous").sum())
    t1 = coding[coding["role"] == "Tier1_Causal_Missense"]
    syn = coding[coding["role"] == "Synonymous"]
    oth = coding[coding["role"].isin(["Synonymous", "Other_Missense"])]
    for m in ["abs_dll_full_mean", "dense_max_l2_w64", "sae_l1_sum_w64", "sae_func_l1_sum_w64", "sae_z_func_sum_w64", "sae_cs_l1_sum_w64", "sae_func_flips_sum_w64"]:
        u1, p1 = stats.mannwhitneyu(t1[m], syn[m], alternative="greater")
        auc1 = u1 / (len(t1) * len(syn))
        u2, p2 = stats.mannwhitneyu(t1[m], oth[m], alternative="greater")
        auc2 = u2 / (len(t1) * len(oth))
        print(f"  {m:24s}: AUROC(T1 vs Syn)={auc1:.3f} (p={p1:.3f}) | AUROC(T1 vs Syn+OtherMis)={auc2:.3f} (p={p2:.3f})")

    print("\n=================================================================")
    print("TEST C: CLASS-RESIDUALIZED SCORES (STRIPPING OUT EXON-LOCATION BIAS)")
    print("=================================================================")
    # Standardize EVERY HD SNV by the mean & SD of random matched controls of its OWN genomic class!
    # (Using log1p first because L1 sums are right-skewed)
    df_res = df.copy()
    for m in ["abs_dll_full_mean", "sae_func_l1_sum_w64", "sae_z_func_sum_w64", "sae_cs_l1_sum_w64", "sae_func_flips_sum_w64"]:
        zvals = np.zeros(len(df_res))
        for cls in df_res["gclass"].unique():
            mask = df_res["gclass"] == cls
            cp = ctrl[ctrl["genomic_class"] == cls]
            if len(cp) < 10:
                cp = ctrl[ctrl["genomic_class"].isin(["CDS", "splice", "UTR"])]
            ref_log = np.log1p(np.maximum(cp[m].to_numpy(), 0.0))
            mu, sd = float(ref_log.mean()), max(float(ref_log.std(ddof=1)), 1e-6)
            zvals[mask] = (np.log1p(np.maximum(df_res.loc[mask, m].to_numpy(), 0.0)) - mu) / sd
        df_res[f"cls_resid_z_{m}"] = zvals

    # Evaluate class-residualized z-scores inside LD_r2_08 and Full_locus for our benchmarks!
    from step3_analyze_finemapping import BENCHMARKS, load_ld_partners, compute_rank_stats
    resid_cols = [
        ("abs_dll_full_mean", "Raw Evo2 |dLL|"),
        ("cls_resid_z_abs_dll_full_mean", "Class-Residualized Evo2 |dLL|"),
        ("sae_func_l1_sum_w64", "Raw SAE Functional L1"),
        ("cls_resid_z_sae_func_l1_sum_w64", "Class-Residualized SAE Func L1"),
        ("cls_resid_z_sae_z_func_sum_w64", "Class-Residualized SAE Z-Func"),
        ("cls_resid_z_sae_cs_l1_sum_w64", "Class-Residualized SAE Cod/Spl"),
        ("cls_resid_z_sae_func_flips_sum_w64", "Class-Residualized SAE Flips"),
    ]
    # Also compute trivial VEP-only annotation rule (no AI at all: missense/splice=3, syn/UTR=2, intron/intergenic=1)
    vep_map = {
        "missense_variant": 3.0, "splice_donor_variant": 3.0, "splice_acceptor_variant": 3.0,
        "splice_region_variant": 3.0, "splice_polypyrimidine_tract_variant": 3.0,
        "3_prime_UTR_variant": 2.0, "5_prime_UTR_variant": 2.0, "synonymous_variant": 2.0,
    }
    df_res["vep_trivial_score"] = df_res["most_severe_consequence"].map(lambda c: vep_map.get(str(c), 1.0))
    resid_cols.append(("vep_trivial_score", "Trivial VEP-class rule (no AI)"))

    for scope in ["LD_r2_08", "Full_locus"]:
        print(f"\n--- Scope: {scope} (All benchmarks with partners) ---")
        recs = []
        for b in BENCHMARKS:
            m = df_res[df_res["rsid"] == b["rsid"]]
            if len(m) != 1: continue
            row = m.iloc[0]
            vid, lid = row["variant_id"], row["locus_id"]
            if scope == "LD_r2_08":
                ldm = load_ld_partners(lid, vid)
                vids = [v for v, r2 in ldm.items() if r2 >= 0.8]
                sub = df_res[(df_res["locus_id"] == lid) & (df_res["variant_id"].isin(vids))].set_index("variant_id")
            else:
                sub = df_res[df_res["locus_id"] == lid].set_index("variant_id")
            if len(sub) < 2 or vid not in sub.index: continue
            for col, lbl in resid_cols:
                rk, pct, n_set, _ = compute_rank_stats(sub[col], vid)
                recs.append(dict(rsid=b["rsid"], tier=b["tier"], scorer=lbl, rank=rk, rank_pct=pct, top1=int(rk <= 1.0), top3=int(rk <= 3.0)))
        rdf = pd.DataFrame(recs)
        agg = rdf.groupby("scorer").agg(
            n=("rsid", "nunique"),
            mean_pct=("rank_pct", "mean"),
            mrr=("rank", lambda x: float((1.0 / x).mean())),
            top1=("top1", "sum"),
            top3=("top3", "sum"),
        ).sort_values("mean_pct", ascending=False)
        for nm, rr in agg.iterrows():
            print(f"  {nm:34s} | mean_pct={100*rr['mean_pct']:5.1f}% | MRR={rr['mrr']:.3f} | top1={int(rr['top1'])}/{int(rr['n'])} | top3={int(rr['top3'])}/{int(rr['n'])}")

    print("\n=================================================================")
    print("TEST D: DEEP DIVE ON rs3512 (NONCODING 3' UTR) & L03_chr2 (PMS1)")
    print("=================================================================")
    # Check top-10 in L13_chr15_C01 (rs3512's cluster) and strictly in rs3512's r2>=0.8 partners!
    rs3512_row = df[df["rsid"] == "rs3512"].iloc[0]
    ld3512 = load_ld_partners("L13_chr15", rs3512_row["variant_id"])
    p3512 = [v for v, r2 in ld3512.items() if r2 >= 0.8]
    sub3512 = df[(df["locus_id"] == "L13_chr15") & (df["variant_id"].isin(p3512))].sort_values("sae_func_l1_sum_w64", ascending=False)
    print(f"\nTop 10 of rs3512's {len(sub3512)} strict high-LD SNVs (r2 >= 0.8) by SAE Functional L1:")
    print(sub3512[["rsid", "best_gene", "most_severe_consequence", "p_value", "abs_dll_full_mean", "sae_func_l1_sum_w64", "sae_ru_l1_sum_w64", "sae_z_func_sum_w64"]].head(10).to_string(index=False))

    # Check top-10 in L03_chr2 (PMS1 vs ORMDL1 — zero coding variants!)
    sub_pms1 = df[df["locus_id"] == "L03_chr2"].sort_values("sae_func_l1_sum_w64", ascending=False)
    print(f"\nTop 10 of L03_chr2 (54 SNVs, PMS1 vs ORMDL1/OSGEPL1/ANKAR — all noncoding!) by SAE Functional L1:")
    print(sub_pms1[["rsid", "best_gene", "most_severe_consequence", "p_value", "abs_dll_full_mean", "sae_func_l1_sum_w64", "sae_ru_l1_sum_w64", "sae_z_func_sum_w64"]].head(10).to_string(index=False))

    # Plot Confounder Audit Figure 4: Box/strip plot of random controls by class vs HD causal benchmarks!
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    classes_ord = ["genic_nonexonic", "UTR", "splice", "CDS"]
    cls_labels = ["Intronic\n(n=270 ctrl)", "UTR\n(n=87 ctrl)", "Splice\n(n=6 ctrl)", "CDS\n(n=37 ctrl)"]
    for ax, (col, title) in zip(axes, [
        ("sae_func_l1_sum_w64", "SAE Functional L1 Sum (64bp)"),
        ("abs_dll_full_mean", "Evo 2 Zero-Shot |Δ log P| (Baseline)"),
    ]):
        data_boxes = [ctrl[ctrl["genomic_class"] == c][col].dropna().to_numpy() for c in classes_ord]
        bp = ax.boxplot(data_boxes, positions=np.arange(len(classes_ord)), widths=0.5, patch_artist=True,
                        boxprops=dict(facecolor="#e0e0e0", edgecolor="#555555"),
                        medianprops=dict(color="#222222", lw=1.8), flierprops=dict(marker=".", alpha=0.35))
        # Overlay Tier-1 and Tier-2 HD benchmarks!
        for _, br in df[df["rsid"].isin(ALL_BENCH)].iterrows():
            xi = classes_ord.index(br["gclass"]) if br["gclass"] in classes_ord else 0
            is_t1 = br["rsid"] in (TIER1_CODING | TIER1_NONCODING)
            jitter = (hash(br["rsid"]) % 100 - 50) / 350.0
            ax.scatter(xi + jitter, br[col], s=75 if is_t1 else 45,
                       color="#d62728" if is_t1 else "#1f77b4",
                       marker="*" if is_t1 else "o", zorder=5, edgecolor="black", lw=0.5)
            if is_t1 or br["rsid"] in ("rs10831519", "rs1650697", "rs1037699"):
                ax.annotate(f"{br['best_gene']}\n{br['rsid']}", (xi + jitter, br[col]),
                            xytext=(5, 2), textcoords="offset points", fontsize=7,
                            fontweight="bold" if is_t1 else "normal")
        ax.set_xticks(np.arange(len(classes_ord)))
        ax.set_xticklabels(cls_labels)
        ax.set_ylabel(title)
        ax.set_title(title + "\n(Gray = Random Matched Controls; ★ Red = Tier-1 Causal; ● Blue = Tier-2)", fontsize=9.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Confounder Audit: Do Causal HD Variants Beat Same-Class Random Substitutions?", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig4_confounder_same_class_audit.png", dpi=220)
    plt.close(fig)
    print("\nSaved fig4_confounder_same_class_audit.png")


if __name__ == "__main__":
    main()
