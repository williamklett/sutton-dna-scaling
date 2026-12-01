"""Extract top candidate causal variants for all HD GWAS LD clusters lacking an
experimentally verified (Tier 1) causal mechanism, comparing:
  1. SAE + SuSiE-RSS (M4 Generic Ratio & M2 Zero-Annotation Sharp priors, tau=1.0)
  2. SAE Only (M4 Generic Ratio & M2 Zero-Annotation Sharp, zero GWAS p-values)
  3. Traditional baselines (Uniform SuSiE-RSS, GWAS |Z|, CADD v1.7 + SuSiE-RSS)
Plus top shifted Evo 2 SAE features & biological track annotations for mechanistic follow-up.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/scripts")
import step5c_evaluate_generic_deconv as s5

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
RAW5 = RES / "step5_colab_raw"


def zstd(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)


def main():
    hd = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    bench = pd.read_csv(RES / "step1_benchmarks_inventory.tsv", sep="\t")
    atlas = pd.read_csv(RES / "sae_atlas_active_features.tsv", sep="\t").set_index("feature_id")

    # 1. Exact Step 5 generic weights (odd-chr only calibration!)
    st1 = np.load(RAW5 / "stage1_odd_conservation_sharpness.npz", allow_pickle=True)
    cal_meta, cal_mats = s5.load_sparse_bundle(RAW5 / "stage2_odd_selection_sparse.npz")
    m_common = (cal_meta["role"] == "common_af05").values
    A_com = cal_mats["loss_w64"][m_common] + cal_mats["gain_w64"][m_common]
    df_com = np.asarray((A_com > 0).sum(axis=0)).ravel().astype(np.float64)
    idf_A = np.log((float(m_common.sum()) + 1.0) / (df_com + 1.0))

    cnt = st1["feat_cnt"].astype(np.float64)
    sharp = 1.0 - np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 1.0)
    w_idf_sharp = idf_A * sharp

    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_raw_diff = np.where(
        ph_cnt > 0,
        st1["feat_phylop_bin_sum"].astype(np.float64) / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]),
        0.0,
    )
    w_phylop_eb = (ph_cnt / (ph_cnt + 50.0)) * ph_raw_diff
    w_idf_ph_pos = idf_A * np.maximum(w_phylop_eb, 0.0)
    w_ph_neg = np.maximum(-w_phylop_eb, 0.0)

    # Align HD sparse matrices
    hd_smeta, hd_smats = s5.load_sparse_bundle(RAW5 / "stage3_hd_940_sparse.npz")
    vid_to_s = {v: i for i, v in enumerate(hd_smeta["variant_id"].values)}
    perm_hd = np.array([vid_to_s[v] for v in hd["variant_id"].values], dtype=int)
    hd_mats = {k: m[perm_hd] for k, m in hd_smats.items()}
    A_hd = hd_mats["loss_w64"] + hd_mats["gain_w64"]

    hd["M4_Ratio"] = np.log(
        (np.asarray(A_hd @ w_idf_ph_pos).ravel() + 0.5) / (np.asarray(A_hd @ w_ph_neg).ravel() + 0.5)
    )
    hd["M2_Sharp"] = np.asarray(A_hd @ w_idf_sharp).ravel() / (np.asarray(A_hd.sum(axis=1)).ravel() + 1.0)
    hd["M4_z"] = zstd(hd["M4_Ratio"].values)
    hd["M2_z"] = zstd(hd["M2_Sharp"].values)
    hd["CADD_z"] = zstd(hd["cadd_v17_phred"].values)

    # 2. Run SuSiE-RSS across all 14 loci for Uniform, CADD, M4_Ratio, M2_Sharp, Joint(M4+CADD)
    vid_to_row = {v: i for i, v in enumerate(hd["variant_id"].values)}
    pip_maps = {k: {} for k in ["unif", "cadd", "m4", "m2", "joint_m4_cadd"]}
    z_map = {}

    for lid in sorted(hd["locus_id"].unique()):
        ld_path = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        if not ld_path.exists():
            continue
        d = np.load(ld_path, allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        ridx = np.array([vid_to_row[v] for v in vids], dtype=int)
        for v, zv in zip(vids, d["z_alt"]):
            z_map[v] = float(zv)

        prior_specs = [
            ("unif", None),
            ("cadd", hd["CADD_z"].values),
            ("m4", hd["M4_z"].values),
            ("m2", hd["M2_z"].values),
            ("joint_m4_cadd", 0.5 * (hd["M4_z"].values + hd["CADD_z"].values)),
        ]
        for tag, zvec in prior_specs:
            if zvec is None:
                pw = None
            else:
                sv = np.clip(np.nan_to_num(zvec[ridx], nan=0.0), -3.0, 5.0)
                pw = np.exp(sv - sv.max())
                pw = pw / pw.sum()
            res = s5.susie_rss(d["z_alt"], d["R"], n=float(d["n_gwas"]), L=10, prior_weights=pw, min_s_reg=0.05)
            for v, p in zip(vids, res["pip"]):
                pip_maps[tag][v] = float(p)

    hd["z_gwas"] = hd["variant_id"].map(z_map)
    for tag, pmap in pip_maps.items():
        hd[f"pip_{tag}"] = hd["variant_id"].map(pmap).fillna(np.nan)

    # Also compute WITHIN-CLUSTER SuSiE-RSS (L=1 on each LD cluster's own R_cl & z_cl)
    # so secondary clusters next to p=1e-37 primary signals (e.g., L13_chr15_C07/C08/C12, L07_chr5_C06)
    # get genuine normalized within-cluster PIPs!
    cl_pip_maps = {k: {} for k in ["unif", "cadd", "m4", "m2", "joint_m4_cadd"]}
    ld_signed_cache = {}
    for lid in sorted(hd["locus_id"].unique()):
        ld_path = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        if ld_path.exists():
            d = np.load(ld_path, allow_pickle=True)
            vids = [str(v) for v in d["variant_ids"]]
            ld_signed_cache[lid] = (vids, {v: i for i, v in enumerate(vids)}, d["R"], d["z_alt"], float(d["n_gwas"]))

    for cl_id, g in hd.groupby("ld_cluster_r2_02"):
        if len(g) < 2:
            continue
        lid = str(g["locus_id"].iloc[0])
        if lid not in ld_signed_cache:
            continue
        vids_all, v2i, R_all, z_all, n_gwas = ld_signed_cache[lid]
        cl_vids = [v for v in g["variant_id"].values if v in v2i]
        if len(cl_vids) < 2:
            continue
        idx_ld = np.array([v2i[v] for v in cl_vids], dtype=int)
        idx_hd = np.array([vid_to_row[v] for v in cl_vids], dtype=int)
        R_cl = R_all[np.ix_(idx_ld, idx_ld)]
        z_cl = z_all[idx_ld]
        prior_specs = [
            ("unif", None),
            ("cadd", hd["CADD_z"].values),
            ("m4", hd["M4_z"].values),
            ("m2", hd["M2_z"].values),
            ("joint_m4_cadd", 0.5 * (hd["M4_z"].values + hd["CADD_z"].values)),
        ]
        for tag, zvec in prior_specs:
            if zvec is None:
                pw = None
            else:
                sv = np.clip(np.nan_to_num(zvec[idx_hd], nan=0.0), -3.0, 5.0)
                pw = np.exp(sv - sv.max())
                pw = pw / pw.sum()
            res = s5.susie_rss(z_cl, R_cl, n=n_gwas, L=1, prior_weights=pw, min_s_reg=0.05)
            for v, p in zip(cl_vids, res["pip"]):
                cl_pip_maps[tag][v] = float(p)

    for tag, pmap in cl_pip_maps.items():
        hd[f"clpip_{tag}"] = hd["variant_id"].map(pmap).fillna(np.nan)

    # Helper: top 3 shifted M4-weighted SAE features for a given row index in hd!
    def top_sae_features(row_idx: int, topk: int = 3) -> str:
        row_loss = hd_mats["loss_w64"][row_idx]
        row_gain = hd_mats["gain_w64"][row_idx]
        row_tot = row_loss + row_gain
        cols = row_tot.indices
        vals = row_tot.data
        if len(cols) == 0:
            return "none"
        # Rank by M4 positive contribution (idf * max(phylop_eb, 0) * shift)
        contrib = vals * w_idf_ph_pos[cols]
        order = np.argsort(-contrib)[:topk]
        # Build quick lookup of loss vs gain
        loss_dict = dict(zip(row_loss.indices, row_loss.data))
        gain_dict = dict(zip(row_gain.indices, row_gain.data))
        parts = []
        for oi in order:
            f = int(cols[oi])
            dl = loss_dict.get(f, 0.0)
            dg = gain_dict.get(f, 0.0)
            sign = "-" if dl >= dg else "+"
            if f in atlas.index:
                a = atlas.loc[f]
                trk = str(a["val_best_track"]) if pd.notna(a["val_best_track"]) else str(a["disc_category"])
                fold = float(a["val_best_fold"]) if pd.notna(a["val_best_fold"]) else 1.0
                cat = str(a["disc_category"])
                parts.append(f"f{f}({sign}{vals[oi]:.1f},{cat}/{trk}:{fold:.1f}x,eb={w_phylop_eb[f]:+.2f})")
            else:
                parts.append(f"f{f}({sign}{vals[oi]:.1f},eb={w_phylop_eb[f]:+.2f})")
        return "; ".join(parts)

    # 3. Classify EVERY multi-SNP LD cluster (ld_cluster_r2_02 with size >= 2)
    tier1_clusters = set(bench[bench["tier"].str.startswith("Tier1")]["ld_cluster"])
    tier2_clusters = set(bench[bench["tier"].str.startswith("Tier2")]["ld_cluster"]) - tier1_clusters
    bench_by_cluster = bench.groupby("ld_cluster").apply(
        lambda g: ", ".join(f"{r.rsid}({r.gene},{r.tier})" for _, r in g.iterrows()), include_groups=False
    ).to_dict()

    cluster_rows = []
    candidate_rows = []

    for cl_id, g in hd.groupby("ld_cluster_r2_02"):
        n_cl = len(g)
        if n_cl < 2:
            continue
        lid = str(g["locus_id"].iloc[0])
        if cl_id in tier1_clusters:
            status = "Verified_Tier1"
        elif cl_id in tier2_clusters:
            status = "Putative_Tier2_NoWetLab"
        else:
            status = "Unmapped_NoMechanism"

        g = g.copy()
        g["hd_row_idx"] = g.index.values

        # Rank inside this LD cluster by:
        #   - M4 + SuSiE-RSS, M2 + SuSiE-RSS, Joint(M4+CADD) + SuSiE-RSS
        #   - M4 Alone, M2 Alone (zero GWAS!)
        #   - Uniform SuSiE-RSS, CADD + SuSiE-RSS, GWAS p-value
        def top_row(col, asc=False):
            sub = g.dropna(subset=[col]) if g[col].notna().any() else g
            return sub.sort_values(col, ascending=asc).iloc[0]

        # Use locus-wide PIP when locus-wide max PIP >= 0.05, else within-cluster L=1 SuSiE-RSS PIP!
        use_cl = bool((g["pip_m4"].max() < 0.05) and g["clpip_m4"].notna().any())
        p_sfx = "clpip" if use_cl else "pip"

        r_gwas = top_row("p_value", asc=True)
        r_unif = top_row(f"{p_sfx}_unif", asc=False)
        r_cadd_s = top_row(f"{p_sfx}_cadd", asc=False)
        r_m4_s = top_row(f"{p_sfx}_m4", asc=False)
        r_m2_s = top_row(f"{p_sfx}_m2", asc=False)
        r_j_s = top_row(f"{p_sfx}_joint_m4_cadd", asc=False)
        r_m4_a = top_row("M4_Ratio", asc=False)
        r_m2_a = top_row("M2_Sharp", asc=False)

        cluster_rows.append({
            "ld_cluster": cl_id,
            "locus_id": lid,
            "status": status,
            "susie_scope": "within_cluster_L1" if use_cl else "locus_wide_L10",
            "n_snvs": n_cl,
            "min_p": float(g["p_value"].min()),
            "existing_bench": bench_by_cluster.get(cl_id, ""),
            "gwas_lead": f"{r_gwas.rsid} ({r_gwas.best_gene}, {r_gwas.most_severe_consequence})",
            "unif_susie_top1": f"{r_unif.rsid} ({r_unif.best_gene}, PIP={r_unif[f'{p_sfx}_unif']:.3f})",
            "cadd_susie_top1": f"{r_cadd_s.rsid} ({r_cadd_s.best_gene}, PIP={r_cadd_s[f'{p_sfx}_cadd']:.3f})",
            "m4_susie_top1": f"{r_m4_s.rsid} ({r_m4_s.best_gene}, PIP={r_m4_s[f'{p_sfx}_m4']:.3f}, {r_m4_s.most_severe_consequence})",
            "m2_susie_top1": f"{r_m2_s.rsid} ({r_m2_s.best_gene}, PIP={r_m2_s[f'{p_sfx}_m2']:.3f}, {r_m2_s.most_severe_consequence})",
            "m4_only_top1": f"{r_m4_a.rsid} ({r_m4_a.best_gene}, z={r_m4_a.M4_z:+.2f}, {r_m4_a.most_severe_consequence})",
            "m2_only_top1": f"{r_m2_a.rsid} ({r_m2_a.best_gene}, z={r_m2_a.M2_z:+.2f}, {r_m2_a.most_severe_consequence})",
            "joint_susie_top1": f"{r_j_s.rsid} ({r_j_s.best_gene}, PIP={r_j_s[f'{p_sfx}_joint_m4_cadd']:.3f})",
            "consensus_m4s_m4a": bool(r_m4_s.rsid == r_m4_a.rsid),
            "consensus_m4s_m2s": bool(r_m4_s.rsid == r_m2_s.rsid),
        })

        # For all non-Tier1 clusters, emit detailed Top-3 under each key method!
        if status != "Verified_Tier1":
            g["rk_m4_susie"] = g[f"{p_sfx}_m4"].rank(ascending=False, method="min")
            g["rk_m2_susie"] = g[f"{p_sfx}_m2"].rank(ascending=False, method="min")
            g["rk_m4_only"] = g["M4_Ratio"].rank(ascending=False, method="min")
            g["rk_m2_only"] = g["M2_Sharp"].rank(ascending=False, method="min")
            g["rk_unif_susie"] = g[f"{p_sfx}_unif"].rank(ascending=False, method="min")
            g["rk_cadd_susie"] = g[f"{p_sfx}_cadd"].rank(ascending=False, method="min")

            pick_mask = (
                (g["rk_m4_susie"] <= 3) | (g["rk_m2_susie"] <= 3) |
                (g["rk_m4_only"] <= 2) | (g["rk_m2_only"] <= 2)
            )
            sub_p = g[pick_mask].sort_values([f"{p_sfx}_m4", "M4_Ratio"], ascending=[False, False])
            for _, r in sub_p.iterrows():
                candidate_rows.append({
                    "ld_cluster": cl_id,
                    "locus_id": lid,
                    "status": status,
                    "susie_scope": "within_cluster_L1" if use_cl else "locus_wide_L10",
                    "n_snvs_cluster": n_cl,
                    "rsid": r["rsid"],
                    "variant_id": r["variant_id"],
                    "best_gene": r["best_gene"],
                    "consequence": r["most_severe_consequence"],
                    "p_value": r["p_value"],
                    "beta": r["beta"],
                    "r2_with_lead": r["r2_with_cluster_02_lead"],
                    "pip_unif": round(float(r[f"{p_sfx}_unif"]), 4) if pd.notna(r[f"{p_sfx}_unif"]) else np.nan,
                    "pip_cadd": round(float(r[f"{p_sfx}_cadd"]), 4) if pd.notna(r[f"{p_sfx}_cadd"]) else np.nan,
                    "pip_m4_susie": round(float(r[f"{p_sfx}_m4"]), 4) if pd.notna(r[f"{p_sfx}_m4"]) else np.nan,
                    "pip_m2_susie": round(float(r[f"{p_sfx}_m2"]), 4) if pd.notna(r[f"{p_sfx}_m2"]) else np.nan,
                    "pip_joint_m4_cadd": round(float(r[f"{p_sfx}_joint_m4_cadd"]), 4) if pd.notna(r[f"{p_sfx}_joint_m4_cadd"]) else np.nan,
                    "M4_z": round(float(r["M4_z"]), 3),
                    "M2_z": round(float(r["M2_z"]), 3),
                    "cadd_phred": round(float(r["cadd_v17_phred"]), 2) if pd.notna(r["cadd_v17_phred"]) else np.nan,
                    "phylop447": round(float(r["phyloP447way"]), 2) if pd.notna(r["phyloP447way"]) else np.nan,
                    "rk_m4_susie": int(r["rk_m4_susie"]) if pd.notna(r["rk_m4_susie"]) else -1,
                    "rk_m2_susie": int(r["rk_m2_susie"]) if pd.notna(r["rk_m2_susie"]) else -1,
                    "rk_m4_only": int(r["rk_m4_only"]),
                    "rk_m2_only": int(r["rk_m2_only"]),
                    "rk_unif_susie": int(r["rk_unif_susie"]) if pd.notna(r["rk_unif_susie"]) else -1,
                    "top_sae_features": top_sae_features(int(r["hd_row_idx"]), topk=3),
                })

    cl_df = pd.DataFrame(cluster_rows).sort_values(["status", "min_p"])
    cand_df = pd.DataFrame(candidate_rows)
    cl_df.to_csv(RES / "step5_hd_ld_cluster_summary_all.tsv", sep="\t", index=False)
    cand_df.to_csv(RES / "step5_unverified_hd_ld_candidates.tsv", sep="\t", index=False)

    print("=== GROUP A: COMPLETELY UNMAPPED LD CLUSTERS (ZERO TIER-1 OR TIER-2 MECHANISM) ===")
    ua = cl_df[cl_df["status"] == "Unmapped_NoMechanism"].sort_values(["n_snvs", "min_p"], ascending=[False, True])
    for _, r in ua.iterrows():
        print(f"\n[{r.ld_cluster}] n={r.n_snvs} SNPs | min_p={r.min_p:.2e}")
        print(f"  GWAS lead     : {r.gwas_lead}")
        print(f"  Unif SuSiE #1 : {r.unif_susie_top1}")
        print(f"  CADD SuSiE #1 : {r.cadd_susie_top1}")
        print(f"  M4 + SuSiE #1 : {r.m4_susie_top1}")
        print(f"  M2 + SuSiE #1 : {r.m2_susie_top1}")
        print(f"  M4 ONLY #1    : {r.m4_only_top1}")
        print(f"  M2 ONLY #1    : {r.m2_only_top1}")
        print(f"  Joint M4+CADD : {r.joint_susie_top1}")
        # Print top 3 detail rows for this cluster
        sub = cand_df[(cand_df["ld_cluster"] == r.ld_cluster)].head(5)
        for _, c in sub.iterrows():
            print(
                f"    -> {c.rsid:12s} ({str(c.best_gene):10s} | {str(c.consequence):32s}) "
                f"p={c.p_value:.1e} r2={c.r2_with_lead:.2f} | PIP: Unif={c.pip_unif:.3f} CADD={c.pip_cadd:.3f} "
                f"M4+S={c.pip_m4_susie:.3f}(#{c.rk_m4_susie}) M2+S={c.pip_m2_susie:.3f}(#{c.rk_m2_susie}) | "
                f"Alone: M4=#{c.rk_m4_only}(z={c.M4_z:+.1f}) M2=#{c.rk_m2_only}(z={c.M2_z:+.1f}) | CADD={c.cadd_phred} PhyloP={c.phylop447}"
            )
            print(f"       SAE features: {c.top_sae_features}")

    print("\n\n=== GROUP B: TIER-2 PUTATIVE-ONLY LD CLUSTERS (NO WET-LAB CONFIRMATION YET) ===")
    ub = cl_df[cl_df["status"] == "Putative_Tier2_NoWetLab"].sort_values("min_p")
    for _, r in ub.iterrows():
        print(f"\n[{r.ld_cluster}] n={r.n_snvs} SNPs | min_p={r.min_p:.2e} | Tier2={r.existing_bench}")
        print(f"  Unif SuSiE #1 : {r.unif_susie_top1}")
        print(f"  CADD SuSiE #1 : {r.cadd_susie_top1}")
        print(f"  M4 + SuSiE #1 : {r.m4_susie_top1}")
        print(f"  M2 + SuSiE #1 : {r.m2_susie_top1}")
        print(f"  M4 ONLY #1    : {r.m4_only_top1}")
        print(f"  M2 ONLY #1    : {r.m2_only_top1}")


if __name__ == "__main__":
    main()
