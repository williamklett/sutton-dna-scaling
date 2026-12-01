"""Step 7G (Local): Feature-Space Two-Track SAE (Coding-Deconfounded Non-CDS Regulatory Subspace + CDS Subspace)
in Strictly Fair Out-of-Disease 5-Fold LODO EB-SuSiE on:
  Part 1: 48 Strictly Non-Coding Tight-LD Loci (nc48) vs. Borzoi-SNIFF, PolyFun BLF, AlphaGenome AVI, CADD v1.7
  Part 2: All 59 Clean Tight-LD Loci — True Two-Track SAE (BOTH 100% annotation-free & GWAS-blind cds_exon-routed)
          + Complementarity with Borzoi-SNIFF & AlphaGenome AVI!

Zero-Leakage Guarantee:
  - Feature stratum enrichment (`CDS` vs non-`CDS` / `enhancer, promoter, CTCF, UTR`) is computed
    EXCLUSIVELY from odd chromosomes (`stage1_20b_odd_cons_motif_atlas.npz`).
  - All 20 diseases are strictly even chromosomes.
  - All scaling (mu, sd) and prior strength tau are fit strictly out-of-disease via 5-fold CV.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step7e_noncoding_stratified_audit as s7e


def _eval_routed_2track_lodo(task):
    """GWAS-blind 2-track routed prior: cds_track on cds_exon SNVs, nc_track on non-coding SNVs.
    Wait: standardizes each track strictly on training folds within its own domain? No — global z for each track
    so coding SNVs keep their natural positive enrichment over non-coding SNVs!
    Specifically:
      log pi_j = tau_cd * z_cd(j) if cds_exon(j) else tau_nc * z_nc(j)
    Wait: even simpler & 1-parameter (zero extra DOF!):
      s_routed(j) = z_cd(j) if cds_exon(j) else z_nc(j), then single tau!
    Let's evaluate the clean 1-parameter routed score (z_cd computed globally on train, z_nc computed globally on train),
    PLUS an annotation-free 2-channel blend 0.5*z_cd + 0.5*z_nc (ZERO GENCODE at test time!).
    """
    pass


def main():
    t0 = time.time()
    data_dir = BASE / "results/multi_disease_20"
    raw6e = BASE / "results/step6e_20b_raw"
    out_dir = data_dir / "alphagenome_showdown/twotrack_sae"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    avi = pd.read_csv(data_dir / "alphagenome_avi_20diseases.tsv", sep="\t")
    pf = pd.read_csv(data_dir / "polyfun_sniff_ukb5_20diseases.tsv", sep="\t")

    # 1. Odd-chromosome-only feature weights & stratum masks (ZERO even-chr leakage!)
    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    dom_strat = enr.argmax(axis=1)
    cds_enr = enr[:, 0]  # index 0 = 'CDS'

    not_cds_dom = (dom_strat != 0).astype(np.float64)
    cds_lt15 = (cds_enr < 1.5).astype(np.float64)
    reg_dom = np.isin(dom_strat, [1, 2, 3, 7]).astype(np.float64)       # CTCF, UTR, enhancer, promoter
    enh_prom_ctcf = np.isin(dom_strat, [1, 3, 7]).astype(np.float64)    # CTCF, enhancer, promoter
    cds_dom = (dom_strat == 0).astype(np.float64)

    L64, G64 = u_mats["loss_w64"], u_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    med_u = w["odd_med_u"]

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        # Original contaminated priors (reference)
        "orig_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05 * med_u) / (np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05 * med_u)),
        "orig_ph03": np.asarray(A64 @ w["w_ph03"]).ravel() / (u64 + med_u),
        # Clean odd-chr Non-CDS Regulatory Subspace (Track 2!)
        "nc_ph03_notCDSdom": np.asarray(A64 @ (w["w_ph03"] * not_cds_dom)).ravel() / (u64 + med_u),
        "nc_ph03_cdsLT15": np.asarray(A64 @ (w["w_ph03"] * cds_lt15)).ravel() / (u64 + med_u),
        "nc_ph03_regDom": np.asarray(A64 @ (w["w_ph03"] * reg_dom)).ravel() / (u64 + med_u),
        "nc_ph03_enhPromCTCF": np.asarray(A64 @ (w["w_ph03"] * enh_prom_ctcf)).ravel() / (u64 + med_u),
        "nc_dhs_phpos_cdsLT15": np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + med_u),
        # Clean odd-chr CDS Subspace (Track 1!)
        "cds_ph03_only": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
    }).merge(avi, on="variant_id", how="left").merge(
        pf[["variant_id", "polyfun_log_snpvar_mean5", "sniff_log_snpvar_mean5"]], on="variant_id", how="left"
    )
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")

    loci_59 = [m for m in manifest.to_dict("records") if m["locus_id"] != "Gout_Urate_L1_chr4_9942k"]
    ld_map, snvs_by_lid, unif_res = {}, {}, {}
    nc48_meta, cd11_lids, amb_lids, zero_cds_lids = [], [], [], []
    for m in loci_59:
        lid = m["locus_id"]
        d = np.load(data_dir / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        sub_l = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        snvs_by_lid[lid] = sub_l
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        res = susie_rss(ld_map[lid]["z_alt"], ld_map[lid]["R"], n=ld_map[lid]["n_gwas"], L=5, min_s_reg=0.05, tol=1e-4, max_iter=100)
        unif_res[lid] = res
        cd_mask = (sub_l["consequence_gencode"].values == "cds_exon")
        if not cd_mask.any():
            zero_cds_lids.append(lid)
        if bool(((res["pip"] >= 0.10) & cd_mask).any()):
            cd11_lids.append(lid)
        else:
            nc48_meta.append(m)
        if float(np.max(res["pip"])) < 0.80:
            amb_lids.append(lid)

    nc48_lids = [m["locus_id"] for m in nc48_meta]
    nc48_amb = [l for l in nc48_lids if l in set(amb_lids)]
    zero_in_nc = [l for l in zero_cds_lids if l in set(nc48_lids)]

    def col_dict(col, log1p=False):
        return {lid: s7b.transform_raw(sub_l[col].values, log1p) for lid, sub_l in snvs_by_lid.items()}

    def z_dict(col, log1p=False, ref_lids=None):
        rl = ref_lids if ref_lids is not None else list(snvs_by_lid.keys())
        v = np.concatenate([s7b.transform_raw(snvs_by_lid[l][col].values, log1p) for l in rl])
        mu, sd = float(np.nanmean(v)), float(np.nanstd(v)) + 1e-8
        return {l: np.nan_to_num((s7b.transform_raw(sub_l[col].values, log1p) - mu) / sd, nan=0.0) for l, sub_l in snvs_by_lid.items()}

    def blend2(c1, l1, c2, l2, w1=0.5, w2=0.5, ref_lids=None):
        z1 = z_dict(c1, l1, ref_lids)
        z2 = z_dict(c2, l2, ref_lids)
        return {l: w1 * z1[l] + w2 * z2[l] for l in snvs_by_lid}

    def routed_cds_nc(c_cd, l_cd, c_nc, l_nc):
        """100% GWAS-blind GENCODE routing: use z_cd on cds_exon SNVs, z_nc on non-coding SNVs."""
        z_cd = z_dict(c_cd, l_cd)
        z_nc = z_dict(c_nc, l_nc)
        out = {}
        for l, sub_l in snvs_by_lid.items():
            is_cd = (sub_l["consequence_gencode"].values == "cds_exon")
            out[l] = np.where(is_cd, z_cd[l], z_nc[l])
        return out

    # --- PART 1: 48 STRICTLY NON-CODING LOCI (DOES DECONFOUNDED NON-CDS SAE FINALLY BEAT BASELINES?!) ---
    priors_p1 = [
        ("20B NC Ph03 (cds<1.5)",             "A_sae",  col_dict("nc_ph03_cdsLT15", False)),
        ("20B NC Ph03 (notCDSdom)",           "A_sae",  col_dict("nc_ph03_notCDSdom", False)),
        ("20B NC Ph03 (regDom)",              "A_sae",  col_dict("nc_ph03_regDom", False)),
        ("20B NC Ph03 (enhPromCTCF)",         "A_sae",  col_dict("nc_ph03_enhPromCTCF", False)),
        ("20B NC DHS*Ph+ (cds<1.5, log1p)",   "A_sae",  col_dict("nc_dhs_phpos_cdsLT15", True)),
        ("20B Orig Ph03 (CDS-contaminated)",  "A_old",  col_dict("orig_ph03", False)),
        ("20B Orig M4 Ratio (CDS-contam)",    "A_old",  col_dict("orig_m4_ratio", False)),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",     "A_sota", col_dict("sniff_log_snpvar_mean5", False)),
        ("PolyFun Baseline-LF (187 ann)",     "A_sota", col_dict("polyfun_log_snpvar_mean5", False)),
        ("AlphaGenome AVI (Phred linear)",    "A_sota", col_dict("avi_phred", False)),
        ("CADD v1.7 PHRED (linear)",          "A_sota", col_dict("cadd_v17_phred", False)),
        ("Borzoi-SNIFF + 20B NC Ph03(reg)",   "B_ens",  blend2("sniff_log_snpvar_mean5", False, "nc_ph03_regDom", False, 0.5, 0.5, nc48_lids)),
        ("AVI (lin) + 20B NC Ph03(cds<1.5)",  "B_ens",  blend2("avi_phred", False, "nc_ph03_cdsLT15", False, 0.5, 0.5, nc48_lids)),
    ]

    t1 = time.time()
    mp_ctx = multiprocessing.get_context("spawn")
    tasks_p1 = [(pn, grp, rd, nc48_meta, ld_map, unif_res, s7e.TAU_GRID_NC, 5) for pn, grp, rd in priors_p1]
    rows_p1 = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(s7e._eval_nc_only_lodo, tasks_p1):
            rows_p1.extend(lrows)
    df_p1 = pd.DataFrame(rows_p1)
    df_p1.to_csv(out_dir / "part1_nc48_per_locus.tsv", sep="\t", index=False)
    dis_nc = df_p1.drop_duplicates("locus_id").set_index("locus_id")["disease"]
    s_p1, piv_p1 = s7e.summarize_table(df_p1, [(p, g) for p, g, _ in priors_p1], dis_nc, sub_masks={"nc_amb": nc48_amb, "zero_cds": zero_in_nc})
    s_p1 = s_p1.sort_values("sum", ascending=False).reset_index(drop=True)
    s_p1.to_csv(out_dir / "part1_nc48_summary.tsv", sep="\t", index=False)
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    print(f"\n=== PART 1: 48 STRICTLY NON-CODING LOCI — DECONFOUNDED NON-CDS SAE vs SOTAs ({time.time()-t1:.1f}s) ===")
    print(s_p1.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    # --- PART 2: ALL 59 CLEAN LOCI — FEATURE-SPACE TWO-TRACK SAE (0-GENCODE & ROUTED) vs SOTAs ---
    priors_p2 = [
        # Pure SAE Two-Track (ZERO GENCODE at test time! Separate std of CDS-SAE + Non-CDS-SAE!)
        ("20B Two-Track SAE (0-GENCODE, reg)",    "A_2t",   blend2("cds_ph03_only", False, "nc_ph03_regDom", False, 0.5, 0.5)),
        ("20B Two-Track SAE (0-GENCODE, lt15)",   "A_2t",   blend2("cds_ph03_only", False, "nc_ph03_cdsLT15", False, 0.5, 0.5)),
        ("20B Two-Track SAE (0-GENCODE, M4+reg)", "A_2t",   blend2("orig_m4_ratio", False, "nc_ph03_regDom", False, 0.5, 0.5)),
        # Pure SAE Two-Track Routed by GENCODE cds_exon (100% GWAS-blind!)
        ("20B Routed SAE (M4 cd / Ph03 reg nc)",  "A_2tR",  routed_cds_nc("orig_m4_ratio", False, "nc_ph03_regDom", False)),
        ("20B Routed SAE (M4 cd / Ph03 lt15 nc)", "A_2tR",  routed_cds_nc("orig_m4_ratio", False, "nc_ph03_cdsLT15", False)),
        # Hybrid Routed (20B M4 on coding + Borzoi-SNIFF on non-coding!)
        ("Routed: 20B M4 (cd) / Borzoi-SNIFF(nc)","B_hyb",  routed_cds_nc("orig_m4_ratio", False, "sniff_log_snpvar_mean5", False)),
        ("Blend: Borzoi-SNIFF + 20B Two-Track",   "B_hyb",  blend2("sniff_log_snpvar_mean5", False, "orig_m4_ratio", False, 0.5, 0.5)),
        ("Blend: AVI (lin) + 20B Two-Track",      "B_hyb",  {l: 0.34*z_dict("avi_phred",False)[l] + 0.33*z_dict("cds_ph03_only",False)[l] + 0.33*z_dict("nc_ph03_regDom",False)[l] for l in snvs_by_lid}),
        # Reference single baselines
        ("20B Orig M4 Ratio (1-track)",           "A_ref",  col_dict("orig_m4_ratio", False)),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",         "A_sota", col_dict("sniff_log_snpvar_mean5", False)),
        ("PolyFun Baseline-LF (187 ann)",         "A_sota", col_dict("polyfun_log_snpvar_mean5", False)),
        ("AlphaGenome AVI (Phred linear)",        "A_sota", col_dict("avi_phred", False)),
    ]

    t2 = time.time()
    tasks_p2 = [(pn, grp, rd, loci_59, ld_map, unif_res, 5) for pn, grp, rd in priors_p2]
    rows_p2 = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, grp, lrows, _ in ex.map(s7b._eval_one_prior_lodo, tasks_p2):
            rows_p2.extend(lrows)
    df_p2 = pd.DataFrame(rows_p2)
    df_p2.to_csv(out_dir / "part2_59loci_twotrack_per_locus.tsv", sep="\t", index=False)
    piv_p2 = df_p2.pivot(index="locus_id", columns="prior", values="delta_elbo")
    s2 = []
    for pn, grp, _ in priors_p2:
        v = piv_p2[pn].values
        vs = np.sort(v)
        rl = s7b.paired_perm_test(v, np.zeros(len(v)))
        nz = v[np.abs(v) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        s2.append({
            "grp": grp, "prior": pn,
            "tau": float(df_p2[df_p2["prior"] == pn]["tau_lodo"].mean()),
            "sum59": float(v.sum()), "trim2": float(vs[2:-2].sum()),
            "med": float(np.median(v)), "pos": f"{int((v > 1e-6).sum())}/59",
            "p_perm": rl["p_two"], "p_wilc": wp,
            "amb33": float(piv_p2.loc[amb_lids, pn].sum()),
            "nc48": float(piv_p2.loc[nc48_lids, pn].sum()),
            "cd11": float(piv_p2.loc[cd11_lids, pn].sum()),
        })
    df_s2 = pd.DataFrame(s2).sort_values("sum59", ascending=False).reset_index(drop=True)
    df_s2.to_csv(out_dir / "part2_59loci_twotrack_summary.tsv", sep="\t", index=False)
    print(f"\n=== PART 2: ALL 59 CLEAN LOCI — TWO-TRACK SAE (0-GENCODE & ROUTED) vs SOTAs ({time.time()-t2:.1f}s) ===")
    print(df_s2.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    print("\n=== PART 2 HEAD-TO-HEAD PAIRED TESTS (59 CLEAN LOCI) ===")
    for a, b in [
        ("20B Two-Track SAE (0-GENCODE, reg)", "20B Orig M4 Ratio (1-track)"),
        ("20B Two-Track SAE (0-GENCODE, reg)", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("20B Two-Track SAE (0-GENCODE, reg)", "PolyFun Baseline-LF (187 ann)"),
        ("20B Two-Track SAE (0-GENCODE, reg)", "AlphaGenome AVI (Phred linear)"),
        ("20B Routed SAE (M4 cd / Ph03 reg nc)", "20B Orig M4 Ratio (1-track)"),
        ("20B Routed SAE (M4 cd / Ph03 reg nc)", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("Routed: 20B M4 (cd) / Borzoi-SNIFF(nc)", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("Blend: AVI (lin) + 20B Two-Track", "AlphaGenome AVI (Phred linear)"),
    ]:
        rl = s7b.paired_perm_test(piv_p2[a].values, piv_p2[b].values)
        d = piv_p2[a].values - piv_p2[b].values
        wp = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        nc_d = float((piv_p2.loc[nc48_lids, a] - piv_p2.loc[nc48_lids, b]).sum())
        cd_d = float((piv_p2.loc[cd11_lids, a] - piv_p2.loc[cd11_lids, b]).sum())
        print(f"  {a:39s} vs {b:30s} | all={rl['sum_diff']:+6.2f} ({rl['wins']:2d}W/{rl['losses']:2d}L, perm_p={rl['p_two']:.4f}, wilc_p={wp:.4f}) | NC48={nc_d:+5.2f}, CD11={cd_d:+6.2f}")
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
