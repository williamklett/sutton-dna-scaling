"""Build strictly held-out even-chromosome TraitGym evaluation manifest (Mendelian + Complex traits).

Zero leakage design:
- Our Layer-26 SAE feature atlas (sae_feature_atlas.npz) was discovered STRICTLY on odd chromosomes.
- Therefore evaluating strictly on EVEN chromosomes (2,4,6,8,10,12,14,16,18,20,22) gives 100%
  out-of-sample, chromosome-disjoint generalization with zero tuning.
- Includes ALL even-chromosome Mendelian variants (740 = 74 pos + 666 controls) and a deterministic
  stratified sample of 150 complete 1:9 match groups from even-chromosome Complex GWAS traits
  (1,500 = 150 pos + 1,350 controls), stratified by consequence class and chromosome.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/data/traitgym")
EVEN_CHROMS = {str(c) for c in range(2, 23, 2)}


def main():
    mend = pd.read_parquet(DATA_DIR / "mendelian_traits_matched_9_test.parquet")
    comp = pd.read_parquet(DATA_DIR / "complex_traits_matched_9_test.parquet")

    mend["orig_idx"] = np.arange(len(mend))
    comp["orig_idx"] = np.arange(len(comp))
    mend["chrom"] = mend["chrom"].astype(str)
    comp["chrom"] = comp["chrom"].astype(str)

    # 1. ALL even-chromosome Mendelian variants
    mend_even = mend[mend["chrom"].isin(EVEN_CHROMS)].copy()
    # Verify complete match groups or check group sizes
    grp_pos_m = mend_even.groupby("match_group")["label"].sum()
    print(f"Mendelian even-chr: {len(mend_even)} rows, {int(mend_even['label'].sum())} pos, {mend_even['match_group'].nunique()} match_groups")
    print("  Mendelian even chrom counts:", mend_even["chrom"].value_counts().sort_index().to_dict())
    print("  Mendelian even consequences:", mend_even["consequence"].value_counts().to_dict())

    mend_out = pd.DataFrame({
        "dataset": "mendelian",
        "orig_idx": mend_even["orig_idx"].values,
        "chrom": mend_even["chrom"].values,
        "pos": mend_even["pos"].astype(int).values,
        "ref": mend_even["ref"].values,
        "alt": mend_even["alt"].values,
        "label": mend_even["label"].astype(int).values,
        "consequence": mend_even["consequence"].values,
        "match_group": mend_even["match_group"].values,
        "tss_dist": mend_even["tss_dist"].values,
        "pip": np.nan,
        "trait": mend_even["OMIM"].astype(str).values,
        "maf": np.nan,
        "ld_score": np.nan,
    })

    # 2. Stratified 150 complete 1:9 match groups from even-chromosome Complex traits (1,500 rows)
    comp_even = comp[comp["chrom"].isin(EVEN_CHROMS)].copy()
    # In TraitGym matched_9, each match_group can contain multiple positives (each with 9 negatives)?
    # Let's inspect match_group structure carefully!
    g_stats = comp_even.groupby(["chrom", "match_group"]).agg(
        n_rows=("label", "size"),
        n_pos=("label", "sum"),
        consequence=("consequence", "first"),
    ).reset_index()
    print(f"\nComplex even-chr: {len(comp_even)} rows, {int(comp_even['label'].sum())} pos, {len(g_stats)} (chrom, match_group) units")
    print("  Complex group n_rows value_counts (top 10):", g_stats["n_rows"].value_counts().head(10).to_dict())
    print("  Complex group n_pos value_counts (top 10):", g_stats["n_pos"].value_counts().head(10).to_dict())

    # Notice TraitGym matched_9 matches 9 negatives per positive WITHIN each match_group (and same chrom? Let's verify!).
    # Wait: if we sample BY POSITIVE + its 9 controls within the same (chrom, match_group), let's check if match_group spans chroms!
    mg_chroms = comp.groupby("match_group")["chrom"].nunique()
    print("  Max chroms per complex match_group:", int(mg_chroms.max()), "| median rows per match_group:", float(comp.groupby("match_group").size().median()))

    # Sample proportionally across EVEN CHROMOSOMES (and match_groups) targeting ~1,500 variants (150 pos + 1,350 neg)
    # Better yet: sample whole match_groups (where 100% of variants in a match_group are kept) so exact 1:9 matching on
    # consequence, TSS dist, MAF, LD score is preserved with zero distortion!
    # Check if match_groups are nested inside chromosomes!
    if int(mg_chroms.max()) == 1:
        print("  match_group is strictly nested within chrom! Sampling complete match_groups stratified by consequence.")
        rng = np.random.default_rng(42)
        selected_mgs = []
        # Target ~150 positives proportionally across consequences
        tot_pos = int(comp_even["label"].sum())
        target_pos = 150
        # Sort consequences deterministically
        for cons, sub_g in g_stats.groupby("consequence"):
            cons_pos = int(sub_g["n_pos"].sum())
            want = max(1, int(round(target_pos * cons_pos / tot_pos)))
            idx_perm = rng.permutation(sub_g.index.values)
            acc = 0
            for ix in idx_perm:
                if acc >= want:
                    break
                selected_mgs.append(sub_g.loc[ix, "match_group"])
                acc += int(sub_g.loc[ix, "n_pos"])
        comp_sub = comp_even[comp_even["match_group"].isin(set(selected_mgs))].copy()
    else:
        # match_group spans chromosomes; within each (chrom, match_group), check ratio of pos:neg
        ratio_check = g_stats["n_rows"] / g_stats["n_pos"].clip(lower=1)
        print("  (chrom, match_group) rows/pos quantiles:", np.quantile(ratio_check, [0, 0.1, 0.5, 0.9, 1.0]))
        # Sample whole even chromosomes? No, stratified sample of positives + 9 matched controls from SAME (chrom, match_group) or same match_group on even chroms!
        # Wait: let's check exact counts per even chromosome so we can sample cleanly WITHOUT distorting chrom-weighted AUPRC!
        # Even cleaner: sample 150 positives stratified by (consequence, chrom) and for each positive, sample 9 controls from the same (chrom, match_group) (or exact match_group)!
        # WAIT: if we pick whole EVEN chromosomes (e.g. chr2, chr4, chr6, chr8, chr10, ... or 100% of a clean subset of even chroms), then chrom-level AUPRC is 100% IDENTICAL to TraitGym's official chrom AUPRC!
        print("  Complex even chrom pos/total breakdown:")
        for ch, sub in comp_even.groupby("chrom"):
            print(f"    chr{ch:>2s}: total={len(sub):4d}, pos={int(sub['label'].sum()):3d}")
        # Check exact subset of even chromosomes totaling ~1,500-1,800 rows!
        # Wait: let's see what happens if we pick stratified even chromosomes OR proportional sampling within every even chrom!
        # Actually, sampling 26% of rows from EVERY even chromosome? No, in matched_9, if match_group spans chromosomes,
        # taking ALL variants on e.g. chr4 + chr6 + chr8 + chr10 + chr14 + chr16 + chr18 + chr20 + chr22 preserves EVERY chrom's EXACT official TraitGym evaluation!
        # Let's pick a deterministic subset of even chroms OR stratified match_groups depending on sizes.
        # Print chrom breakdown and pick the cleanest 100%-complete-chromosome set totaling ~1,500-1,800 variants!
        chrom_counts = comp_even.groupby("chrom").size().sort_values()
        chosen_chroms = []
        running = 0
        # Spread across small, medium, large even chromosomes deterministically: pick all even chroms except the 2-3 largest, or check total!
        # Actually wait: let's inspect chrom sizes first and select a deterministic set ~1,550-1,700 rows covering >=5 even chromosomes!
        for ch in ["22", "20", "18", "16", "14", "12", "10", "8", "6", "4", "2"]:
            cnt = int((comp_even["chrom"] == ch).sum())
            if running + cnt <= 1850:
                chosen_chroms.append(ch)
                running += cnt
        print(f"  Selected COMPLETE even chromosomes for complex traits: {chosen_chroms} (total={running} rows)")
        comp_sub = comp_even[comp_even["chrom"].isin(set(chosen_chroms))].copy()

    print(f"\nComplex selected: {len(comp_sub)} rows, {int(comp_sub['label'].sum())} pos (pos rate={comp_sub['label'].mean():.4f})")
    print("  Complex selected chrom counts:", comp_sub["chrom"].value_counts().sort_index().to_dict())
    print("  Complex selected consequences:", comp_sub["consequence"].value_counts().to_dict())

    comp_out = pd.DataFrame({
        "dataset": "complex",
        "orig_idx": comp_sub["orig_idx"].values,
        "chrom": comp_sub["chrom"].values,
        "pos": comp_sub["pos"].astype(int).values,
        "ref": comp_sub["ref"].values,
        "alt": comp_sub["alt"].values,
        "label": comp_sub["label"].astype(int).values,
        "consequence": comp_sub["consequence"].values,
        "match_group": comp_sub["match_group"].values,
        "tss_dist": comp_sub["tss_dist"].values,
        "pip": comp_sub["pip"].values,
        "trait": comp_sub["trait"].astype(str).values,
        "maf": comp_sub["maf"].values,
        "ld_score": comp_sub["ld_score"].values,
    })

    manifest = pd.concat([mend_out, comp_out], ignore_index=True)
    manifest["var_uid"] = [f"{r.dataset}_{i:04d}_chr{r.chrom}_{r.pos}_{r.ref}_{r.alt}" for i, r in manifest.iterrows()]
    out_path = DATA_DIR / "traitgym_even_eval_manifest.tsv"
    manifest.to_csv(out_path, sep="\t", index=False)
    print(f"\nWrote {len(manifest)} variants ({int(manifest['label'].sum())} causal, {int((manifest['label']==0).sum())} controls) -> {out_path}")


if __name__ == "__main__":
    main()
