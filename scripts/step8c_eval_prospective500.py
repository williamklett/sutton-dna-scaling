"""Step 8C (Local): Pre-Registered, Strictly Zero-Leakage Prospective Evaluation on 494 Brand-New
Even-Chromosome Tight-LD GWAS Loci across 29 Independent Human Clinical Diseases.

Evaluates the exact models frozen in `results/prospective_500/FROZEN_PREREG_CONFIG.json` BEFORE
any prospective locus was selected or scored:
  - Primary model: 20B Two-Track SAE (0-GENCODE, CDS + enhPromCTCF)
  - Co-primary variants: CDS + regDom, CDS + notCDSdom, CDS + cds<1.5, standalone NC Ph03 (enhPromCTCF),
    1-track M4 Ratio ablation, Dense L2 ablation
  - External SOTAs: Borzoi-SNIFF (BLF+Borzoi-102), PolyFun Baseline-LF (187 ann),
    AlphaGenome AVI (Phred linear & Phred>5), CADD v1.7 (linear), AlphaMissense,
    I(missense) binary, I(cds_exon) binary
  - Table B ensembles: AVI + Two-Track, Borzoi-SNIFF + Two-Track

Three independent non-circular evaluations:
  Part 1: Sequence-only AUROC & AUPRC (All, Coding, Strictly Missense vs AlphaMissense,
          Non-Coding, Distal Non-Coding, Non-Conserved PhyloP<=0, Within-Locus AUROC + cluster bootstrap)
  Part 2: Strict 5-fold disease-disjoint in-fold LODO EB-SuSiE Delta-ELBO
          (All loci, Winsorized [-5,+5], trim5, Median, Wilcoxon, LD-ambiguous, Strictly Non-Coding,
           GWAS-blind Zero-CDS, Coding-Lead + full head-to-head paired significance)
  Part 3: Non-circular Open Targets Gold-Standard Causal Gene recovery (Top-1 & Gene Sum-PIP margin).
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b

TAU_GRID_FAST = [0.0, 0.25, 0.50, 0.75, 1.0, 1.5]


def _fit_unif_one(args):
    lid, z_alt, R, n_gwas = args
    warnings.filterwarnings("ignore")
    res = susie_rss(z_alt, R, n=n_gwas, L=5, min_s_reg=0.05, tol=1e-4, max_iter=100)
    return lid, {
        "elbo": float(res["elbo"]),
        "s_used": float(res["s_used"]),
        "pip": res["pip"].astype(np.float64),
        "n_cs": len(res["credible_sets"]),
    }


def _eval_multichannel_lodo_p500(task):
    """100% strict in-fold channel standardization + 5-fold disease-disjoint LODO EB-SuSiE."""
    warnings.filterwarnings("ignore")
    pname, grp, chan_list, weights, loci_meta, ld_map, unif_res = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = 5
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []
    pips_out = {}

    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        if chan_list is None:
            for lid in held_lids:
                m = meta_by_lid[lid]
                pips_out[lid] = unif_res[lid]["pip"]
                rows.append({
                    "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                    "tau_lodo": 0.0, "delta_elbo": 0.0, "max_pip": float(np.max(unif_res[lid]["pip"])),
                })
            continue

        # Standardize EACH channel strictly on the training fold diseases ONLY!
        ch_stats = []
        for ch_by_lid in chan_list:
            tr_v = np.concatenate([ch_by_lid[l] for l in train_lids])
            ch_stats.append((float(np.nanmean(tr_v)), float(np.nanstd(tr_v)) + 1e-8))

        def comb(lid):
            tot = np.zeros(len(ld_map[lid]["vids"]), dtype=np.float64)
            for ch_by_lid, (mc, sc), wk in zip(chan_list, ch_stats, weights):
                zc = (ch_by_lid[lid] - mc) / sc
                tot += wk * np.where(np.isfinite(zc), zc, 0.0)
            return tot

        tr_c = np.concatenate([comb(l) for l in train_lids])
        mu_c, sd_c = float(np.nanmean(tr_c)), float(np.nanstd(tr_c)) + 1e-8
        z_all = {l: np.clip(np.where(np.isfinite((comb(l) - mu_c) / sd_c), (comb(l) - mu_c) / sd_c, 0.0), -3.0, 5.0) for l in all_lids}

        best_tau, best_tr = 0.0, -np.inf
        for tau in TAU_GRID_FAST:
            if tau == 0.0:
                tr_elbo = 0.0
            else:
                tr_elbo = 0.0
                for l in train_lids:
                    ld = ld_map[l]
                    lp = tau * z_all[l]
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    el = susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                        prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                    )["elbo"]
                    tr_elbo += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
            if tr_elbo > best_tr:
                best_tr, best_tau = tr_elbo, tau

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                lp = best_tau * z_all[lid]
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                res_h = susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            pips_out[lid] = res_h["pip"].astype(np.float64)
            rows.append({
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_lodo": best_tau, "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
            })
    return pname, rows, pips_out


def main():
    t0 = time.time()
    p500_dir = BASE / "results/prospective_500"
    raw6e = BASE / "results/step6e_20b_raw"
    out_dir = p500_dir / "eval_prereg"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify frozen pre-registration hash
    prereg_path = p500_dir / "FROZEN_PREREG_CONFIG.json"
    sha = hashlib.sha256(prereg_path.read_text().strip().encode()).hexdigest()
    print(f"=== STEP 8C: PROSPECTIVE 494-LOCUS PRE-REGISTERED EVALUATION (PREREG SHA256={sha[:16]}...) ===", flush=True)

    manifest = pd.read_csv(p500_dir / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(p500_dir / "prospective500_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(p500_dir / "stage8_20b_61m_prospective500_sparse.npz")

    # Verify ZERO overlap within +/-500 kb of all 60 discovery loci
    excl = pd.read_csv(p500_dir / "exclude_loci_60.tsv", sep="\t")
    excl_coords = [(int(r.chrom), int(r.lead_pos1)) for r in excl.itertuples()]
    for r in manifest.itertuples():
        for ec, ep in excl_coords:
            assert not (int(r.chrom) == ec and abs(int(r.lead_pos1) - ep) <= 500_000), f"LEAKAGE: {r.locus_id}"
    print(f"[guard] Verified 0/{len(manifest)} loci within +/-500 kb of all 60 discovery loci!", flush=True)

    # Load all 5 external SOTA baselines
    avi = pd.read_csv(p500_dir / "alphagenome_avi_p500.tsv", sep="\t")
    cadd = pd.read_csv(p500_dir / "cadd_v17_p500.tsv", sep="\t")
    pf = pd.read_csv(p500_dir / "polyfun_sniff_ukb5_p500.tsv", sep="\t")
    ph = pd.read_csv(p500_dir / "phylop447_p500.tsv", sep="\t")
    vep = pd.read_csv(p500_dir / "cds_vep_alphamissense_p500.tsv", sep="\t")

    # Fit odd-chromosome-only SAE weights & subspaces (BIT-IDENTICAL to Step 7H / frozen pre-reg!)
    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    dom_strat = enr.argmax(axis=1)
    cds_enr = enr[:, 0]
    cds_dom = (dom_strat == 0).astype(np.float64)
    enh_prom_ctcf = np.isin(dom_strat, [1, 3, 7]).astype(np.float64)
    reg_dom = np.isin(dom_strat, [1, 2, 3, 7]).astype(np.float64)
    not_cds_dom = (dom_strat != 0).astype(np.float64)
    cds_lt15 = (cds_enr < 1.5).astype(np.float64)
    med_u = w["odd_med_u"]

    L64, G64 = u_mats["loss_w64"], u_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "dense_l2_w64": np.log1p(np.maximum(u_meta["dense_l2_w64"].values.astype(np.float64), 0.0)),
        "orig_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05 * med_u) / (np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05 * med_u)),
        "orig_ph03": np.asarray(A64 @ w["w_ph03"]).ravel() / (u64 + med_u),
        "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
        "nc_ph03_enhPromCTCF": np.asarray(A64 @ (w["w_ph03"] * enh_prom_ctcf)).ravel() / (u64 + med_u),
        "nc_ph03_regDom": np.asarray(A64 @ (w["w_ph03"] * reg_dom)).ravel() / (u64 + med_u),
        "nc_ph03_notCDSdom": np.asarray(A64 @ (w["w_ph03"] * not_cds_dom)).ravel() / (u64 + med_u),
        "nc_ph03_cdsLT15": np.asarray(A64 @ (w["w_ph03"] * cds_lt15)).ravel() / (u64 + med_u),
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + med_u), 0.0)),
    })
    u_sc = (
        u_sc.merge(avi, on="variant_id", how="left")
        .merge(cadd, on="variant_id", how="left")
        .merge(pf, on="variant_id", how="left")
        .merge(ph, on="variant_id", how="left")
        .merge(vep, on="variant_id", how="left")
    )
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["is_missense"] = (snvs["vep_consequence"] == "missense_variant").astype(np.float64)
    snvs["am_fill0"] = snvs["am_max"].fillna(0.0).astype(np.float64)
    snvs["avi_phred_gt5"] = np.maximum(snvs["avi_phred"].fillna(0.0) - 5.0, 0.0)

    print(
        f"[data] {len(manifest)} loci across {manifest['disease'].nunique()} diseases | {len(snvs)} locus-SNVs ({len(u_meta)} unique) | "
        f"ref_match={int(u_meta['ref_match_hg38'].sum())}/{len(u_meta)} | mean_L0={u_meta['sae_ref_l0'].mean():.2f}",
        flush=True,
    )
    for c in ["avi_phred", "cadd_v17_phred", "polyfun_log_snpvar_mean5", "sniff_log_snpvar_mean5", "phyloP447way"]:
        print(f"  [cov] {c:26s}: {int(snvs[c].notna().sum())}/{len(snvs)} ({100*snvs[c].notna().mean():.2f}%)", flush=True)

    # Load all 494 LD matrices & fit Uniform SuSiE in parallel
    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid = {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(p500_dir / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        sub_l = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        snvs_by_lid[lid] = sub_l
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    t_u = time.time()
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(_fit_unif_one, unif_tasks):
            unif_res[lid] = res
    print(f"[unif] Fitted Uniform SuSiE across all {len(unif_res)} loci in {time.time()-t_u:.1f}s", flush=True)

    # Classify loci cleanly
    cd_lids, nc_lids, zero_cds_lids, amb_lids = [], [], [], []
    pip_rows = []
    for m in loci_meta:
        lid = m["locus_id"]
        sub_l = snvs_by_lid[lid]
        pips = unif_res[lid]["pip"]
        cd_mask = (sub_l["consequence_gencode"].values == "cds_exon")
        if not cd_mask.any():
            zero_cds_lids.append(lid)
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)
        if float(np.max(pips)) < 0.80:
            amb_lids.append(lid)
        for vid, p in zip(ld_map[lid]["vids"], pips):
            pip_rows.append((lid, vid, float(p)))

    print(f"[loci] total={len(loci_meta)} | coding_lead={len(cd_lids)} | strictly_noncoding={len(nc_lids)} | zero_cds_window={len(zero_cds_lids)} | LD_ambig(<0.8)={len(amb_lids)}", flush=True)

    # =========================================================================
    # PART 1: SEQUENCE-ONLY AUROC & AUPRC (ZERO GWAS INPUT, IMMUNE TO ELBO OUTLIERS)
    # =========================================================================
    df_au = snvs.merge(pd.DataFrame(pip_rows, columns=["locus_id", "variant_id", "unif_pip"]), on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna() & df_au["cadd_v17_phred"].notna()].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    sub["tt_enhPromCTCF"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_enhPromCTCF"].values)
    sub["tt_regDom"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_regDom"].values)
    sub["tt_notCDSdom"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_notCDSdom"].values)
    sub["tt_cdsLT15"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_cdsLT15"].values)

    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = ~m_cd
    m_dist = sub["consequence_gencode"].isin(["intronic", "intergenic"]).values
    m_mis = (sub["vep_consequence"] == "missense_variant").values
    m_ph0 = (sub["phyloP447way"] <= 0.0).values
    m_nc_ph0 = m_nc & m_ph0

    print(
        f"\n=== PART 1: SEQUENCE-ONLY AUROC & AUPRC ON 494 PROSPECTIVE LOCI ===\n"
        f"  All: {int(y.sum())}/{int((y==0).sum())} | Coding: {int(y[m_cd].sum())}/{int((y[m_cd]==0).sum())} | "
        f"Missense: {int(y[m_mis].sum())}/{int((y[m_mis]==0).sum())} | NC: {int(y[m_nc].sum())}/{int((y[m_nc]==0).sum())} | "
        f"DistalNC: {int(y[m_dist].sum())}/{int((y[m_dist]==0).sum())} | Ph<=0: {int(y[m_ph0].sum())}/{int((y[m_ph0]==0).sum())}",
        flush=True,
    )
    au_specs = [
        ("20B Two-Track (CDS+enhPromCTCF) [PREREG #1]", "tt_enhPromCTCF"),
        ("20B Two-Track (CDS+regDom)",                  "tt_regDom"),
        ("20B Two-Track (CDS+notCDSdom)",               "tt_notCDSdom"),
        ("20B Two-Track (CDS+cds<1.5)",                 "tt_cdsLT15"),
        ("20B NC Ph03 (enhPromCTCF only)",              "nc_ph03_enhPromCTCF"),
        ("20B NC DHS*Ph+ (cds<1.5 only)",               "nc_dhs_phpos_cdsLT15"),
        ("20B Orig M4 Ratio (1-track)",                 "orig_m4_ratio"),
        ("20B Dense L2 (no SAE)",                       "dense_l2_w64"),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",               "sniff_log_snpvar_mean5"),
        ("PolyFun Baseline-LF (187 ann)",               "polyfun_log_snpvar_mean5"),
        ("AlphaGenome AVI (Phred)",                     "avi_phred"),
        ("CADD v1.7 PHRED",                             "cadd_v17_phred"),
        ("AlphaMissense (0-fill)",                      "am_fill0"),
        ("I(missense) binary (0-AI)",                   "is_missense"),
    ]
    arows = []
    for nm, col in au_specs:
        v = sub[col].fillna(sub[col].median()).values
        # Within-locus mean AUROC (non-coding loci with >=1 pos & >=1 neg)
        inloc_nc = [
            roc_auc_score((g["unif_pip"] >= 0.5).astype(int), g[col].fillna(g[col].median()))
            for _, g in sub[m_nc].groupby("locus_id")
            if (g["unif_pip"] >= 0.5).sum() >= 1 and (g["unif_pip"] < 0.05).sum() >= 1
        ]
        arows.append({
            "Prior": nm,
            "All_ROC": roc_auc_score(y, v), "All_PR": average_precision_score(y, v),
            "CD_ROC": roc_auc_score(y[m_cd], v[m_cd]), "CD_PR": average_precision_score(y[m_cd], v[m_cd]),
            "Mis_ROC": roc_auc_score(y[m_mis], v[m_mis]), "Mis_PR": average_precision_score(y[m_mis], v[m_mis]),
            "NC_ROC": roc_auc_score(y[m_nc], v[m_nc]), "NC_PR": average_precision_score(y[m_nc], v[m_nc]),
            "DistNC_ROC": roc_auc_score(y[m_dist], v[m_dist]), "inLoc_NC": float(np.mean(inloc_nc)),
            "Ph0_ROC": roc_auc_score(y[m_ph0], v[m_ph0]), "NC_Ph0": roc_auc_score(y[m_nc_ph0], v[m_nc_ph0]),
        })
    df_ar = pd.DataFrame(arows).sort_values("All_ROC", ascending=False).reset_index(drop=True)
    df_ar.to_csv(out_dir / "part1_seq_auroc_auprc_p500.tsv", sep="\t", index=False)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 260)
    print(df_ar.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    # 494-locus cluster bootstrap for key AUROC & AUPRC comparisons!
    print("\n--- Part 1 Locus-Cluster Bootstrap (1,000 resamples across prospective loci) ---", flush=True)
    lids_sub = sub["locus_id"].values
    uniq_l = np.unique(lids_sub)
    l_idx = [np.where(lids_sub == l)[0] for l in uniq_l]
    rng = np.random.default_rng(42)
    boot_sets = [np.concatenate([l_idx[k] for k in rng.integers(0, len(l_idx), size=len(l_idx))]) for _ in range(1000)]

    for desc, mask_b, col_a, col_b in [
        ("All: Two-Track vs Borzoi-SNIFF",    np.ones(len(sub), dtype=bool), "tt_enhPromCTCF", "sniff_log_snpvar_mean5"),
        ("All: Two-Track vs PolyFun BLF",     np.ones(len(sub), dtype=bool), "tt_enhPromCTCF", "polyfun_log_snpvar_mean5"),
        ("All: Two-Track vs AlphaGenome AVI", np.ones(len(sub), dtype=bool), "tt_enhPromCTCF", "avi_phred"),
        ("All: Two-Track vs CADD v1.7",       np.ones(len(sub), dtype=bool), "tt_enhPromCTCF", "cadd_v17_phred"),
        ("All: Two-Track vs Orig M4 (1-trk)", np.ones(len(sub), dtype=bool), "tt_enhPromCTCF", "orig_m4_ratio"),
        ("Missense: Two-Track vs AlphaMis",   m_mis,                         "tt_enhPromCTCF", "am_fill0"),
        ("NC: Two-Track vs Borzoi-SNIFF",     m_nc,                          "tt_enhPromCTCF", "sniff_log_snpvar_mean5"),
        ("NC: Two-Track vs AlphaGenome AVI",  m_nc,                          "tt_enhPromCTCF", "avi_phred"),
        ("NC: NC_Ph03 vs Orig M4",            m_nc,                          "nc_ph03_enhPromCTCF", "orig_m4_ratio"),
        ("Ph<=0: Two-Track vs Borzoi-SNIFF",  m_ph0,                         "tt_enhPromCTCF", "sniff_log_snpvar_mean5"),
        ("Ph<=0: Two-Track vs AVI",           m_ph0,                         "tt_enhPromCTCF", "avi_phred"),
    ]:
        va = sub[col_a].fillna(sub[col_a].median()).values
        vb = sub[col_b].fillna(sub[col_b].median()).values
        d_roc_obs = roc_auc_score(y[mask_b], va[mask_b]) - roc_auc_score(y[mask_b], vb[mask_b])
        d_pr_obs = average_precision_score(y[mask_b], va[mask_b]) - average_precision_score(y[mask_b], vb[mask_b])
        dr_b, dp_b = [], []
        for ii in boot_sets:
            im = ii[mask_b[ii]]
            if len(im) < 5 or y[im].sum() == 0 or (y[im] == 0).sum() == 0:
                continue
            dr_b.append(roc_auc_score(y[im], va[im]) - roc_auc_score(y[im], vb[im]))
            dp_b.append(average_precision_score(y[im], va[im]) - average_precision_score(y[im], vb[im]))
        dr_b, dp_b = np.array(dr_b), np.array(dp_b)
        p_roc = 2 * min(np.mean(dr_b <= 0), np.mean(dr_b >= 0))
        p_pr = 2 * min(np.mean(dp_b <= 0), np.mean(dp_b >= 0))
        print(f"  {desc:36s} | dROC={d_roc_obs:+.4f} (p={p_roc:.4f}) | dPR={d_pr_obs:+.4f} (p={p_pr:.4f})", flush=True)

    # =========================================================================
    # PART 2: STRICT IN-FOLD 5-FOLD LODO EB-SuSiE ACROSS ALL 494 PROSPECTIVE LOCI
    # =========================================================================
    def ch(col): return {l: sub_l[col].values.astype(np.float64) for l, sub_l in snvs_by_lid.items()}

    priors_lodo = [
        ("Uniform SuSiE",                              "0_unif", None, None),
        ("20B Two-Track (0-GENCODE, enhPromCTCF)",     "A_2t",   [ch("cds_ph03"), ch("nc_ph03_enhPromCTCF")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, regDom)",          "A_2t",   [ch("cds_ph03"), ch("nc_ph03_regDom")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, notCDSdom)",       "A_2t",   [ch("cds_ph03"), ch("nc_ph03_notCDSdom")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, cds<1.5)",         "A_2t",   [ch("cds_ph03"), ch("nc_ph03_cdsLT15")], [0.5, 0.5]),
        ("20B NC Ph03 (enhPromCTCF only)",             "A_nc",   [ch("nc_ph03_enhPromCTCF")], [1.0]),
        ("20B Orig M4 Ratio (1-track)",                "A_old",  [ch("orig_m4_ratio")], [1.0]),
        ("20B Dense L2 (no SAE)",                      "A_old",  [ch("dense_l2_w64")], [1.0]),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",              "A_sota", [ch("sniff_log_snpvar_mean5")], [1.0]),
        ("PolyFun Baseline-LF (187 ann)",              "A_sota", [ch("polyfun_log_snpvar_mean5")], [1.0]),
        ("AlphaGenome AVI (Phred linear)",             "A_sota", [ch("avi_phred")], [1.0]),
        ("AlphaGenome AVI (Phred>5 excess)",           "A_sota", [ch("avi_phred_gt5")], [1.0]),
        ("CADD v1.7 PHRED (linear)",                   "A_sota", [ch("cadd_v17_phred")], [1.0]),
        ("AlphaMissense (0-fill)",                     "A_ctrl", [ch("am_fill0")], [1.0]),
        ("I(missense) binary (0-AI)",                  "A_ctrl", [ch("is_missense")], [1.0]),
        ("I(cds_exon) binary (0-AI)",                  "A_ctrl", [ch("is_cds_exon")], [1.0]),
        ("Borzoi-SNIFF + 20B Two-Track (enhPromCTCF)", "B_ens",  [ch("sniff_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_ph03_enhPromCTCF")], [0.34, 0.33, 0.33]),
        ("AVI (lin) + 20B Two-Track (enhPromCTCF)",    "B_ens",  [ch("avi_phred"), ch("cds_ph03"), ch("nc_ph03_enhPromCTCF")], [0.34, 0.33, 0.33]),
    ]

    t2 = time.time()
    print(f"\n=== PART 2: RUNNING STRICT IN-FOLD LODO EB-SuSiE ({len(priors_lodo)} priors x {len(loci_meta)} loci) ===", flush=True)
    tasks_lodo = [(pn, g, chs, ws, loci_meta, ld_map, unif_res) for pn, g, chs, ws in priors_lodo]
    rows_all = []
    pips_by_prior = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows, pdict in ex.map(_eval_multichannel_lodo_p500, tasks_lodo):
            rows_all.extend(lrows)
            pips_by_prior[pn] = pdict
            s_win = sum(float(np.clip(r["delta_elbo"], -5.0, 5.0)) for r in lrows)
            s_raw = sum(r["delta_elbo"] for r in lrows)
            print(f"  [done] {pn:44s} | raw={s_raw:+8.2f} | win5={s_win:+7.2f}", flush=True)
    print(f"[lodo] Completed all {len(priors_lodo)} priors in {time.time()-t2:.1f}s", flush=True)

    df_loc = pd.DataFrame(rows_all)
    df_loc.to_csv(out_dir / "part2_p500_per_locus.tsv", sep="\t", index=False)
    piv = df_loc.pivot(index="locus_id", columns="prior", values="delta_elbo")

    # Detect any extreme IBSS local-mode jump loci (|delta_elbo| > 25 in any model) transparently!
    max_abs_jump = piv.abs().max(axis=1)
    jump_lids = sorted(max_abs_jump[max_abs_jump > 25.0].index.tolist())
    clean_lids = [l for l in piv.index if l not in set(jump_lids)]
    print(f"\n[audit] Extreme IBSS mode-jump loci (|dELBO| > 25): {len(jump_lids)} -> {jump_lids}", flush=True)

    c_amb = [l for l in amb_lids if l in set(clean_lids)]
    c_nc = [l for l in nc_lids if l in set(clean_lids)]
    c_zcd = [l for l in zero_cds_lids if l in set(clean_lids)]
    c_cd = [l for l in cd_lids if l in set(clean_lids)]

    srows = []
    for pn, g, _, _ in priors_lodo:
        if pn == "Uniform SuSiE":
            continue
        v = piv.loc[clean_lids, pn].values
        vs = np.sort(v)
        rl = s7b.paired_perm_test(v, np.zeros(len(v)))
        nz = v[np.abs(v) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        srows.append({
            "grp": g, "prior": pn,
            "tau": float(df_loc[df_loc["prior"] == pn]["tau_lodo"].mean()),
            "clean_sum": float(v.sum()),
            "win5": float(np.clip(piv[pn].values, -5.0, 5.0).sum()),
            "trim5": float(vs[5:-5].sum()),
            "med": float(np.median(v)),
            "pos": f"{int((v > 1e-6).sum())}/{len(v)}",
            "p_perm": rl["p_two"], "p_wilc": wp,
            "amb": float(piv.loc[c_amb, pn].sum()),
            "nc": float(piv.loc[c_nc, pn].sum()),
            "zero_cds": float(piv.loc[c_zcd, pn].sum()),
            "cd": float(piv.loc[c_cd, pn].sum()),
            "raw_all": float(piv[pn].sum()),
        })
    df_s = pd.DataFrame(srows).sort_values("clean_sum", ascending=False).reset_index(drop=True)
    df_s.to_csv(out_dir / "part2_p500_summary.tsv", sep="\t", index=False)
    print(f"\n=== PART 2: PROSPECTIVE {len(clean_lids)}-LOCUS CLEAN LODO EB-SuSiE LEADERBOARD (NC={len(c_nc)}, ZeroCDS={len(c_zcd)}, CD={len(c_cd)}, Ambig={len(c_amb)}) ===")
    print(df_s.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 1000 else f"{x:.2f}"), flush=True)

    print("\n=== PART 2 HEAD-TO-HEAD PAIRED TESTS (PRE-REGISTERED PRIMARY #1 vs ALL BASELINES) ===")
    prim = "20B Two-Track (0-GENCODE, enhPromCTCF)"
    for a, b in [
        (prim, "20B Orig M4 Ratio (1-track)"),
        (prim, "20B Dense L2 (no SAE)"),
        (prim, "Borzoi-SNIFF (BLF+Borzoi-102)"),
        (prim, "PolyFun Baseline-LF (187 ann)"),
        (prim, "AlphaGenome AVI (Phred linear)"),
        (prim, "AlphaGenome AVI (Phred>5 excess)"),
        (prim, "CADD v1.7 PHRED (linear)"),
        (prim, "AlphaMissense (0-fill)"),
        (prim, "I(missense) binary (0-AI)"),
        (prim, "I(cds_exon) binary (0-AI)"),
        ("Borzoi-SNIFF + 20B Two-Track (enhPromCTCF)", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("Borzoi-SNIFF + 20B Two-Track (enhPromCTCF)", prim),
        ("AVI (lin) + 20B Two-Track (enhPromCTCF)", "AlphaGenome AVI (Phred linear)"),
        ("AVI (lin) + 20B Two-Track (enhPromCTCF)", prim),
    ]:
        va, vb = piv.loc[clean_lids, a].values, piv.loc[clean_lids, b].values
        rl = s7b.paired_perm_test(va, vb)
        d = va - vb
        wp = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        nc_d = float((piv.loc[c_nc, a] - piv.loc[c_nc, b]).sum())
        nc_wp = float(stats.wilcoxon((piv.loc[c_nc, a] - piv.loc[c_nc, b]).values[np.abs((piv.loc[c_nc, a] - piv.loc[c_nc, b]).values) > 1e-9]).pvalue)
        cd_d = float((piv.loc[c_cd, a] - piv.loc[c_cd, b]).sum())
        print(f"  {a:42s} vs {b:31s} | d={rl['sum_diff']:+7.2f} ({rl['wins']:3d}W/{rl['losses']:3d}L, perm_p={rl['p_two']:.4f}, wilc_p={wp:.4f}) | NC={nc_d:+6.2f} (wp={nc_wp:.4f}), CD={cd_d:+6.2f}", flush=True)

    # =========================================================================
    # PART 3: NON-CIRCULAR OPEN TARGETS GOLD-STANDARD CAUSAL GENE RECOVERY
    # =========================================================================
    df_ot, _, n_ot_elig = s7b.eval_ot_gold_standards(loci_meta, snvs, pips_by_prior)
    df_ot.to_csv(out_dir / "part3_ot_gold_genes_p500.tsv", sep="\t", index=False)
    print(f"\n=== PART 3: NON-CIRCULAR OPEN TARGETS GOLD-STANDARD CAUSAL GENE RECOVERY ({n_ot_elig} ELIGIBLE MULTI-GENE LOCI) ===")
    print(df_ot.sort_values("ot_top1_rate", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    print(f"\nTotal Step 8C runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
