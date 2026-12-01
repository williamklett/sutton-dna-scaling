"""Step 7D (Local): Ultimate Head-to-Head Showdown —
Frozen Evo 2 20B blocks.19 61M SAE vs. Google DeepMind AlphaGenome Variant Impact (AVI, atlas-2026-09-08)
vs. Calico Borzoi-102 (6,385 tracks) vs. CADD v1.7 vs. PhyloP-447 vs. 20B Dense L2
on BOTH:
  1. Huntington's Disease GWAS (8 multi-SNP loci / 11 curated benchmarks, strict LOLO EB-SuSiE)
  2. 20 Independent Human Diseases (59 clean tight-LD loci / 60 total, strict LODO EB-SuSiE
     Delta-ELBO + 33 LD-ambiguous loci + pure sequence-only AUROC/AUPRC with locus-cluster bootstrap)
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6g_stage3_eval_20b_sae as s6g
import step6f_lolo_eb_susie_harness as s6f
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step7c_borzoi_head_to_head as s7c


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)


def run_hd_showdown():
    print("\n" + "=" * 90)
    print("PART 1: HUNTINGTON'S DISEASE GWAS (8 MULTI-SNP LOCI / 11 BENCHMARKS) — ALPHAGENOME AVI SHOWDOWN")
    print("=" * 90, flush=True)
    hd, benchmarks, loci, locus_data, _ = s6f.load_hd_and_loci(BASE / "results/eval_61m/step6g_20b_hd_scores.tsv")
    avi = pd.read_csv(BASE / "results/eval_61m/alphagenome_avi_hd_940.tsv", sep="\t")
    hd = hd.merge(avi, on="variant_id", how="left")
    b_hd = s7c.match_borzoi_table(hd, BASE / "results/eval_61m/borzoi102_hd_940.parquet", "rsid", "ref", "alt")
    for c in b_hd.columns:
        hd[c] = b_hd[c].values
    print(f"[hd] AlphaGenome AVI coverage: {int(hd['avi_phred'].notna().sum())}/{len(hd)}", flush=True)

    hd_genes = dict(zip(hd["variant_id"].astype(str), hd["best_gene"].fillna("").astype(str)))
    hd_bench_map = {l: [] for l in loci}
    for r in benchmarks.itertuples():
        if r.locus_id in hd_bench_map:
            m = hd[(hd["locus_id"] == r.locus_id) & (hd["rsid"] == r.rsid)]
            if len(m) > 0:
                hd_bench_map[r.locus_id].append((r.rsid, r.gene, r.tier, str(m["variant_id"].iloc[0])))

    unif_res = {}
    for lid in loci:
        ld = locus_data[lid]
        unif_res[lid] = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=None, min_s_reg=0.05)

    def raw_col(col, log1p=False):
        return s6f.transform_raw(hd[col].values, log1p)

    def combo(c1, l1, c2, l2, w1=0.5, w2=0.5):
        return w1 * zscore(raw_col(c1, l1)) + w2 * zscore(raw_col(c2, l2))

    priors = [
        ("Uniform SuSiE",                    "A_single", None),
        ("AlphaGenome AVI (Phred log1p)",    "A_single", raw_col("avi_phred", True)),
        ("AlphaGenome AVI (Raw logit)",      "A_single", raw_col("avi_raw", False)),
        ("20B 61M M4 Cons-Sharp Loss",       "A_single", raw_col("sae20b_m4_cons_sharp_loss_w64", True)),
        ("20B 61M M4 Ratio",                 "A_single", raw_col("sae20b_m4_ratio_w64", False)),
        ("20B 61M PhyloP>0.3 Share",         "A_single", raw_col("sae20b_ph03_share_w64", False)),
        ("20B 61M M2 Bg-NonRep (0-cons)",    "A_single", raw_col("sae20b_m2_idf_bgnonrep_share_w64", False)),
        ("Borzoi Mean-6 PC0",                "A_single", raw_col("borzoi_mean6_pc0", False)),
        ("CADD v1.7 PHRED",                  "A_single", raw_col("cadd_v17_phred", True)),
        ("PhyloP-447way (log1p max0)",       "A_single", raw_col("phyloP447way", True)),
        ("20B Dense L2 (no SAE)",            "A_single", raw_col("sae20b_dense_l2_w64", True)),
        ("AlphaGenome AVI + 20B M4 Loss",    "B_ens",    combo("avi_phred", True, "sae20b_m4_cons_sharp_loss_w64", True)),
        ("AlphaGenome AVI + 20B M4 Ratio",   "B_ens",    combo("avi_phred", True, "sae20b_m4_ratio_w64", False)),
        ("AlphaGenome AVI + Borzoi Mean-6",  "B_ens",    combo("avi_phred", True, "borzoi_mean6_pc0", False)),
        ("AlphaGenome AVI + CADD v1.7",      "B_ens",    combo("avi_phred", True, "cadd_v17_phred", True)),
    ]

    tasks = [(pn, tg, raw, loci, locus_data, unif_res, hd_genes, hd_bench_map) for pn, tg, raw in priors]
    mp_ctx = multiprocessing.get_context("spawn")
    rows, pips_all = [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for srow, prows in ex.map(s6f._eval_one_prior, tasks):
            rows.append(srow)
            pips_all.extend(prows)

    out_dir = BASE / "results/multi_disease_20/alphagenome_showdown"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_hd = pd.DataFrame(rows).sort_values(["table", "mean_pip"], ascending=[True, False]).reset_index(drop=True)
    df_pips = pd.DataFrame(pips_all)
    df_hd.to_csv(out_dir / "hd_alphagenome_summary.tsv", sep="\t", index=False)
    df_pips.to_csv(out_dir / "hd_alphagenome_pips.tsv", sep="\t", index=False)

    show = ["table", "prior", "tau_mean", "heldout_delta_elbo", "mean_pip", "n_pip_gt_05", "top1_ld08", "mean_cs_size", "canon_genes_8"]
    print(df_hd[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- HD Exact Paired Permutation Tests (11 Benchmarks Mean PIP) ---")
    piv_p = df_pips.pivot(index="rsid", columns="prior", values="pip")
    for a, b in [
        ("20B 61M M4 Cons-Sharp Loss", "AlphaGenome AVI (Phred log1p)"),
        ("20B 61M M4 Cons-Sharp Loss", "AlphaGenome AVI (Raw logit)"),
        ("AlphaGenome AVI + 20B M4 Loss", "AlphaGenome AVI (Phred log1p)"),
        ("AlphaGenome AVI + 20B M4 Loss", "AlphaGenome AVI + CADD v1.7"),
        ("AlphaGenome AVI + 20B M4 Loss", "AlphaGenome AVI + Borzoi Mean-6"),
        ("AlphaGenome AVI (Phred log1p)", "CADD v1.7 PHRED"),
        ("AlphaGenome AVI (Phred log1p)", "Borzoi Mean-6 PC0"),
    ]:
        st = s6f.exact_paired_perm_test(piv_p[a].values, piv_p[b].values)
        print(f"  {a:32s} vs {b:32s} | dPIP={st['mean_diff']:+.3f} [{st['ci_lo']:+.3f},{st['ci_hi']:+.3f}] | {st['wins']}W/{st['losses']}L | p={st['perm_p_two']:.4f}")

    # Per-benchmark breakdown (MSH3, FAN1, MLH1, PMS2, LIG1, etc.)
    print("\n--- HD Per-Benchmark PIP Comparison (Uniform vs CADD vs Borzoi vs AlphaGenome AVI vs 20B M4 vs AVI+20B) ---")
    pcols = ["Uniform SuSiE", "CADD v1.7 PHRED", "Borzoi Mean-6 PC0", "AlphaGenome AVI (Phred log1p)", "20B 61M M4 Cons-Sharp Loss", "AlphaGenome AVI + 20B M4 Loss"]
    meta_b = df_pips[df_pips["prior"] == "Uniform SuSiE"][["locus_id", "rsid", "gene", "tier"]].set_index("rsid")
    print(meta_b.join(piv_p[pcols]).round(3).to_string())


def run_20dis_showdown():
    print("\n" + "=" * 90)
    print("PART 2: 20 INDEPENDENT HUMAN DISEASES (60 TIGHT-LD LOCI) — ALPHAGENOME AVI SHOWDOWN")
    print("=" * 90, flush=True)
    data_dir = BASE / "results/multi_disease_20"
    raw6e_dir = BASE / "results/step6e_20b_raw"
    out_dir = data_dir / "alphagenome_showdown"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    u_uniq = pd.read_csv(data_dir / "20diseases_unique_snvs.tsv", sep="\t")
    avi = pd.read_csv(data_dir / "alphagenome_avi_20diseases.tsv", sep="\t")
    b_u = s7c.match_borzoi_table(u_uniq, data_dir / "borzoi102_20diseases.parquet", "rsid", "ref", "alt")
    b_u["variant_id"] = u_uniq["variant_id"].astype(str).values

    w = s7b.fit_odd_chr_weights(raw6e_dir)
    L64, G64 = u_mats["loss_w64"], u_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    med_u = w["odd_med_u"]

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "dense_l2_w64": u_meta["dense_l2_w64"].values.astype(np.float64),
        "sae20b_m4_loss": np.asarray(L64 @ w["w_m4_sharp"]).ravel(),
        "sae20b_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05*med_u)/(np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05*med_u)),
        "sae20b_ph03_share": np.asarray(A64 @ w["w_ph03"]).ravel() / (u64 + med_u),
        "sae20b_dhs_share": np.asarray(A64 @ w["w_dhs_enr"]).ravel() / (u64 + med_u),
    }).merge(avi, on="variant_id", how="left").merge(b_u[["variant_id", "borzoi_mean6_pc0", "borzoi_max6_pc0"]], on="variant_id", how="left")

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    ok = snvs["avi_phred"].notna()
    print(f"[20dis] AlphaGenome AVI coverage: {int(ok.sum())}/{len(snvs)} locus-SNVs", flush=True)
    print(f"Spearman(AlphaGenome AVI, 20B M4 Ratio)   = {spearmanr(snvs.loc[ok,'avi_phred'], snvs.loc[ok,'sae20b_m4_ratio']).statistic:.3f}")
    print(f"Spearman(AlphaGenome AVI, 20B M4 Loss)    = {spearmanr(snvs.loc[ok,'avi_phred'], snvs.loc[ok,'sae20b_m4_loss']).statistic:.3f}")
    print(f"Spearman(AlphaGenome AVI, Borzoi Mean-6)  = {spearmanr(snvs.loc[ok & snvs['borzoi_mean6_pc0'].notna(),'avi_phred'], snvs.loc[ok & snvs['borzoi_mean6_pc0'].notna(),'borzoi_mean6_pc0']).statistic:.3f}")
    print(f"Spearman(AlphaGenome AVI, CADD v1.7)      = {spearmanr(snvs.loc[ok,'avi_phred'], snvs.loc[ok,'cadd_v17_phred']).statistic:.3f}", flush=True)

    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid, unif_res = {}, {}, {}
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(data_dir / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_res[lid] = susie_rss(ld_map[lid]["z_alt"], ld_map[lid]["R"], n=ld_map[lid]["n_gwas"], L=5, min_s_reg=0.05, tol=1e-4, max_iter=100)

    # A. Pure Sequence-Only Prior AUROC/AUPRC across ALL 60 Tight-LD Loci!
    pip_rows = []
    for lid, res in unif_res.items():
        for vid, p in zip(ld_map[lid]["vids"], res["pip"]):
            pip_rows.append((lid, vid, float(p)))
    df_au = snvs.merge(pd.DataFrame(pip_rows, columns=["locus_id", "variant_id", "unif_pip"]), on=["locus_id", "variant_id"], how="left")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["avi_phred"].notna() & df_au["borzoi_mean6_pc0"].notna()].copy()
    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_nc = (~sub["consequence_gencode"].isin(["cds_exon"])).values
    m_cd = (sub["consequence_gencode"].isin(["cds_exon"])).values
    m_ph0 = (sub["phyloP447way"] <= 0.0).values

    sub["avi_plus_m4ratio"] = zscore(np.log1p(np.maximum(sub["avi_phred"], 0))) + 0.5 * zscore(sub["sae20b_m4_ratio"])
    sub["avi_plus_ph03"]    = zscore(np.log1p(np.maximum(sub["avi_phred"], 0))) + 0.5 * zscore(sub["sae20b_ph03_share"])
    sub["avi_plus_borzoi"]  = zscore(np.log1p(np.maximum(sub["avi_phred"], 0))) + 0.5 * zscore(sub["borzoi_mean6_pc0"])
    sub["avi_plus_cadd"]    = zscore(np.log1p(np.maximum(sub["avi_phred"], 0))) + 0.5 * zscore(np.log1p(np.maximum(sub["cadd_v17_phred"], 0)))

    au_cols = [
        ("AlphaGenome AVI (Phred)",          "avi_phred"),
        ("AlphaGenome AVI (Raw)",            "avi_raw"),
        ("20B 61M PhyloP>0.3 Share",         "sae20b_ph03_share"),
        ("20B 61M M4 Ratio",                 "sae20b_m4_ratio"),
        ("20B 61M M4 Cons-Sharp Loss",       "sae20b_m4_loss"),
        ("20B 61M DHS Share (0-cons)",       "sae20b_dhs_share"),
        ("Borzoi Mean-6 PC0",                "borzoi_mean6_pc0"),
        ("CADD v1.7 PHRED",                  "cadd_v17_phred"),
        ("AlphaGenome AVI + 20B M4 Ratio",   "avi_plus_m4ratio"),
        ("AlphaGenome AVI + 20B PhyloP>0.3", "avi_plus_ph03"),
        ("AlphaGenome AVI + Borzoi Mean-6",  "avi_plus_borzoi"),
        ("AlphaGenome AVI + CADD v1.7",      "avi_plus_cadd"),
    ]
    print(f"\n--- 20-DISEASE SEQUENCE-ONLY PRIOR AUROC & AUPRC ({int(y.sum())} high-PIP vs {int((y==0).sum())} bystanders; NC={int(y[m_nc].sum())}, Coding={int(y[m_cd].sum())}, Ph<=0={int(y[m_ph0].sum())}) ---")
    au_rows = []
    for nm, col in au_cols:
        v = sub[col].values
        au_rows.append((nm, roc_auc_score(y, v), average_precision_score(y, v), roc_auc_score(y[m_nc], v[m_nc]), average_precision_score(y[m_nc], v[m_nc]), roc_auc_score(y[m_cd], v[m_cd]), roc_auc_score(y[m_ph0], v[m_ph0])))
    print(pd.DataFrame(au_rows, columns=["Prior", "AUROC", "AUPRC", "NC_AUROC", "NC_AUPRC", "Coding_AUROC", "Ph<=0_AUROC"]).sort_values("AUROC", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    # B. Strictly Out-of-Disease LODO EB-SuSiE Delta-ELBO across ALL 60 Loci!
    def col_dict(col, log1p=False):
        return {lid: s7b.transform_raw(sub_l[col].values, log1p) for lid, sub_l in snvs_by_lid.items()}

    def combo_dict(c1, l1, c2, l2, w1=0.5, w2=0.5):
        v1 = s7b.transform_raw(snvs[c1].values, l1)
        v2 = s7b.transform_raw(snvs[c2].values, l2)
        m1, s1 = float(np.nanmean(v1)), float(np.nanstd(v1)) + 1e-8
        m2, s2 = float(np.nanmean(v2)), float(np.nanstd(v2)) + 1e-8
        return {
            lid: w1 * np.nan_to_num((s7b.transform_raw(sub_l[c1].values, l1) - m1) / s1, nan=0.0)
               + w2 * np.nan_to_num((s7b.transform_raw(sub_l[c2].values, l2) - m2) / s2, nan=0.0)
            for lid, sub_l in snvs_by_lid.items()
        }

    priors_20 = [
        ("Uniform SuSiE",                    "A_single", None),
        ("AlphaGenome AVI (Phred log1p)",    "A_single", col_dict("avi_phred", True)),
        ("AlphaGenome AVI (Raw logit)",      "A_single", col_dict("avi_raw", False)),
        ("20B 61M M4 Ratio",                 "A_single", col_dict("sae20b_m4_ratio", False)),
        ("20B 61M PhyloP>0.3 Share",         "A_single", col_dict("sae20b_ph03_share", False)),
        ("20B 61M M4 Cons-Sharp Loss",       "A_single", col_dict("sae20b_m4_loss", True)),
        ("Borzoi Mean-6 PC0",                "A_single", col_dict("borzoi_mean6_pc0", False)),
        ("CADD v1.7 PHRED",                  "A_single", col_dict("cadd_v17_phred", True)),
        ("AlphaGenome AVI + 20B M4 Ratio",   "B_ens",    combo_dict("avi_phred", True, "sae20b_m4_ratio", False, 0.5, 0.5)),
        ("AlphaGenome AVI + 20B M4 Loss",    "B_ens",    combo_dict("avi_phred", True, "sae20b_m4_loss", True, 0.5, 0.5)),
        ("AlphaGenome AVI + 20B PhyloP>0.3", "B_ens",    combo_dict("avi_phred", True, "sae20b_ph03_share", False, 0.5, 0.5)),
        ("AlphaGenome AVI + Borzoi Mean-6",  "B_ens",    combo_dict("avi_phred", True, "borzoi_mean6_pc0", False, 0.5, 0.5)),
        ("AlphaGenome AVI + CADD v1.7",      "B_ens",    combo_dict("avi_phred", True, "cadd_v17_phred", True, 0.5, 0.5)),
    ]

    t1 = time.time()
    tasks = [(pn, tg, rd, loci_meta, ld_map, unif_res, 5) for pn, tg, rd in priors_20]
    mp_ctx = multiprocessing.get_context("spawn")
    all_rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, tg, lrows, _ in ex.map(s7b._eval_one_prior_lodo, tasks):
            all_rows.extend(lrows)
            clean_sum = sum(r["delta_elbo"] for r in lrows if r["locus_id"] != "Gout_Urate_L1_chr4_9942k")
            print(f"  [done] {pn:34s} | Clean59 dELBO={clean_sum:+7.2f}", flush=True)
    print(f"[lodo] Finished {len(priors_20)} priors in {time.time()-t1:.1f}s", flush=True)

    df_loc = pd.DataFrame(all_rows)
    df_loc.to_csv(out_dir / "20dis_alphagenome_per_locus.tsv", sep="\t", index=False)

    piv = df_loc.pivot(index="locus_id", columns="prior", values="delta_elbo")
    dis_map = df_loc.drop_duplicates("locus_id").set_index("locus_id")["disease"]
    unif_mp = df_loc[df_loc["prior"] == "Uniform SuSiE"].set_index("locus_id")["max_pip"]
    ambig = set(unif_mp[unif_mp < 0.80].index) - {"Gout_Urate_L1_chr4_9942k"}
    clean = piv.drop(index=["Gout_Urate_L1_chr4_9942k"])
    clean_dis = clean.groupby(dis_map.loc[clean.index]).sum()
    clean_amb = clean.loc[sorted(ambig)]

    srows = []
    for pn, tg, _ in priors_20:
        rl = s7b.paired_perm_test(clean[pn].values, np.zeros(len(clean)))
        rd = s7b.paired_perm_test(clean_dis[pn].values, np.zeros(len(clean_dis)))
        srows.append({
            "table": tg, "prior": pn,
            "mean_tau": float(df_loc[df_loc["prior"] == pn]["tau_lodo"].mean()),
            "clean59_dELBO": float(clean[pn].sum()),
            "ambig33_dELBO": float(clean_amb[pn].sum()),
            "loci_pos": int((clean[pn] > 1e-6).sum()),
            "dis_pos": int((clean_dis[pn] > 1e-6).sum()),
            "p_loc_vs_unif": rl["p_two"],
            "p_dis_vs_unif": rd["p_two"],
            "raw60_dELBO": float(piv[pn].sum()),
        })
    df_s = pd.DataFrame(srows).sort_values(["table", "clean59_dELBO"], ascending=[True, False]).reset_index(drop=True)
    df_s.to_csv(out_dir / "20dis_alphagenome_summary.tsv", sep="\t", index=False)

    print("\n=== 20-DISEASE CLEAN 59-LOCUS LODO EB-SuSiE LEADERBOARD (ALPHAGENOME AVI vs 20B 61M SAE) ===")
    print(df_s.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) >= 0.001 else f"{x:.4f}"))

    print("\n=== 20-DISEASE CLEAN 59-LOCUS PAIRWISE SIGNIFICANCE ===")
    for a, b in [
        ("AlphaGenome AVI (Phred log1p)",    "20B 61M M4 Ratio"),
        ("AlphaGenome AVI (Raw logit)",      "20B 61M M4 Ratio"),
        ("AlphaGenome AVI (Phred log1p)",    "20B 61M M4 Cons-Sharp Loss"),
        ("AlphaGenome AVI (Phred log1p)",    "Borzoi Mean-6 PC0"),
        ("AlphaGenome AVI (Phred log1p)",    "CADD v1.7 PHRED"),
        ("AlphaGenome AVI + 20B M4 Ratio",   "AlphaGenome AVI (Phred log1p)"),
        ("AlphaGenome AVI + 20B M4 Loss",    "AlphaGenome AVI (Phred log1p)"),
        ("AlphaGenome AVI + 20B PhyloP>0.3", "AlphaGenome AVI (Phred log1p)"),
        ("AlphaGenome AVI + 20B M4 Ratio",   "AlphaGenome AVI + CADD v1.7"),
        ("AlphaGenome AVI + 20B M4 Ratio",   "AlphaGenome AVI + Borzoi Mean-6"),
    ]:
        rl = s7b.paired_perm_test(clean[a].values, clean[b].values)
        rd = s7b.paired_perm_test(clean_dis[a].values, clean_dis[b].values)
        print(f"  {a:32s} vs {b:32s} | loc: {rl['sum_diff']:+6.2f} ({rl['wins']}W/{rl['losses']}L, p={rl['p_two']:.4f}) | dis: ({rd['wins']}W/{rd['losses']}L, p={rd['p_two']:.4f})")


if __name__ == "__main__":
    run_hd_showdown()
    run_20dis_showdown()
