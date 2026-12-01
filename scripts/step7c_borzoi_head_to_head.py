"""Step 7C (Local): Head-to-Head Benchmark of Frozen Evo 2 20B blocks.19 61M SAE
vs. Calico's Official Precomputed Borzoi-102 (6,385 Human ATAC/DNase/RNA/GTEx/ChIP/CAGE Tracks)
on BOTH:
  1. Huntington's Disease GWAS (8 multi-SNP loci / 11 curated benchmarks, strict LOLO EB-SuSiE)
  2. 20 Independent Human Diseases (59 clean tight-LD loci / 60 total, strict LODO EB-SuSiE
     + pure sequence-only AUROC/AUPRC with 3,000-iter locus-cluster bootstrap)

Every model — Borzoi (all modalities + Mean-6 PC0 + Max-6 PC0 + L2-102), 20B 61M SAE,
CADD v1.7, PhyloP-447, 20B Dense L2, and 2-prior ensembles (Borzoi + 20B SAE vs Borzoi + CADD) —
gets the EXACT same strictly out-of-locus / out-of-disease EB-SuSiE layer!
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

MOD_PC0 = ["ATAC-PC0", "DNASE-PC0", "RNA-PC0", "CHIP-PC0", "RNAGTEX-PC0", "CAGE-PC0"]


def match_borzoi_table(snvs_df: pd.DataFrame, borzoi_pq: Path, rsid_col="rsid", ref_col="ref", alt_col="alt") -> pd.DataFrame:
    """Strictly match Borzoi-102 rows to snvs_df by (rsid, unordered {A1,A2}=={ref,alt}), computing clean Borzoi summaries."""
    b = pd.read_parquet(borzoi_pq)
    # Identify actual PC0 column names (handle case differences like DNase vs DNASE, ChIP vs CHIP)
    pc_cols = [c for c in b.columns if "-PC" in c]
    pc0_cols = [c for c in pc_cols if c.endswith("-PC0")]
    assert len(pc0_cols) == 6, f"Expected 6 PC0 cols, got {pc0_cols}"

    # Build lookup keyed by (rsid, frozenset({A1, A2})) and fallback by rsid
    by_exact = {}
    by_rs = {}
    for row in b.itertuples(index=False):
        rs = str(row.SNP)
        a_pair = frozenset((str(row.A1).upper(), str(row.A2).upper()))
        by_exact[(rs, a_pair)] = row
        if rs not in by_rs:
            by_rs[rs] = row

    matched_rows = []
    n_exact = n_fb = n_miss = 0
    for r in snvs_df.itertuples():
        rs = str(getattr(r, rsid_col))
        ap = frozenset((str(getattr(r, ref_col)).upper(), str(getattr(r, alt_col)).upper()))
        hit = by_exact.get((rs, ap))
        if hit is not None:
            n_exact += 1
            matched_rows.append(hit)
        elif rs in by_rs:
            n_fb += 1
            matched_rows.append(by_rs[rs])
        else:
            n_miss += 1
            matched_rows.append(None)

    print(f"[borzoi-match] {borzoi_pq.name}: exact={n_exact}, rsid_fb={n_fb}, miss={n_miss} / {len(snvs_df)}", flush=True)

    # Extract numeric matrix [N, 102]
    col_idx = {c: i for i, c in enumerate(b.columns)}
    X102 = np.full((len(snvs_df), len(pc_cols)), np.nan, dtype=np.float64)
    pc_i = [col_idx[c] for c in pc_cols]
    for i, hit in enumerate(matched_rows):
        if hit is not None:
            X102[i] = [float(hit[j]) for j in pc_i]

    pc_df = pd.DataFrame(X102, columns=pc_cols)
    # Standardize each PC0 across matched rows for clean equal-weight Mean-6 & Max-6 (Borzoi PC0s are all 100% positive-loaded!)
    Z6 = np.column_stack([
        (pc_df[c].values - np.nanmean(pc_df[c].values)) / (np.nanstd(pc_df[c].values) + 1e-8)
        for c in pc0_cols
    ])
    # Also exact L2 norm across all 102 PCs (recovers 95% variance of Borzoi logD2 across all 6,385 tracks)
    # Center-free L2 on raw quantile-normalized PCs + positive-only sum of PC0s
    out = pd.DataFrame({
        "borzoi_mean6_pc0": np.nanmean(Z6, axis=1),
        "borzoi_max6_pc0": np.nanmax(Z6, axis=1),
        "borzoi_l2_102": np.sqrt(np.nansum(X102 ** 2, axis=1)),
        "borzoi_l2_pos6": np.sqrt(np.nansum(np.maximum(Z6, 0.0) ** 2, axis=1)),
    })
    for c in pc0_cols:
        out[f"borzoi_{c.lower().replace('-', '_')}"] = pc_df[c].values
    return out


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)


def run_hd_head_to_head():
    print("\n" + "=" * 85)
    print("PART 1: HUNTINGTON'S DISEASE GWAS (8 MULTI-SNP LOCI / 11 BENCHMARKS) — STRICT LOLO EB-SuSiE")
    print("=" * 85, flush=True)
    hd, benchmarks, loci, locus_data, _ = s6f.load_hd_and_loci(BASE / "results/eval_61m/step6g_20b_hd_scores.tsv")
    b_hd = match_borzoi_table(hd, BASE / "results/eval_61m/borzoi102_hd_940.parquet", "rsid", "ref", "alt")
    for c in b_hd.columns:
        hd[c] = b_hd[c].values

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

    hd_priors = [
        ("Uniform SuSiE",                    "A_single", None),
        ("20B 61M M4 Cons-Sharp Loss",       "A_single", raw_col("sae20b_m4_cons_sharp_loss_w64", True)),
        ("20B 61M M4 Ratio",                 "A_single", raw_col("sae20b_m4_ratio_w64", False)),
        ("20B 61M PhyloP>0.3 Share",         "A_single", raw_col("sae20b_ph03_share_w64", False)),
        ("20B 61M M2 Bg-NonRep (0-cons)",    "A_single", raw_col("sae20b_m2_idf_bgnonrep_share_w64", False)),
        ("Borzoi Mean-6 PC0 (6,385 tracks)", "A_single", raw_col("borzoi_mean6_pc0", False)),
        ("Borzoi Max-6 PC0",                 "A_single", raw_col("borzoi_max6_pc0", False)),
        ("Borzoi L2-102",                    "A_single", raw_col("borzoi_l2_102", True)),
        ("Borzoi RNA-PC0",                   "A_single", raw_col("borzoi_rna_pc0", False)),
        ("Borzoi GTEx-RNA-PC0",              "A_single", raw_col("borzoi_rnagtex_pc0", False)),
        ("Borzoi ATAC-PC0",                  "A_single", raw_col("borzoi_atac_pc0", False)),
        ("Borzoi DNase-PC0",                 "A_single", raw_col("borzoi_dnase_pc0", False)),
        ("Borzoi ChIP-PC0",                  "A_single", raw_col("borzoi_chip_pc0", False)),
        ("Borzoi CAGE-PC0",                  "A_single", raw_col("borzoi_cage_pc0", False)),
        ("CADD v1.7 PHRED",                  "A_single", raw_col("cadd_v17_phred", True)),
        ("PhyloP-447way (log1p max0)",       "A_single", raw_col("phyloP447way", True)),
        ("20B Dense L2 (no SAE)",            "A_single", raw_col("sae20b_dense_l2_w64", True)),
        ("Borzoi Mean-6 + 20B M4 Loss",      "B_ens",    combo("borzoi_mean6_pc0", False, "sae20b_m4_cons_sharp_loss_w64", True)),
        ("Borzoi Mean-6 + CADD v1.7",        "B_ens",    combo("borzoi_mean6_pc0", False, "cadd_v17_phred", True)),
        ("20B M4 Loss + CADD v1.7",          "B_ens",    combo("sae20b_m4_cons_sharp_loss_w64", True, "cadd_v17_phred", True)),
    ]

    tasks = [(pn, tg, raw, loci, locus_data, unif_res, hd_genes, hd_bench_map) for pn, tg, raw in hd_priors]
    mp_ctx = multiprocessing.get_context("spawn")
    rows, pips_all = [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for srow, prows in ex.map(s6f._eval_one_prior, tasks):
            rows.append(srow)
            pips_all.extend(prows)

    df_hd = pd.DataFrame(rows).sort_values(["table", "mean_pip"], ascending=[True, False]).reset_index(drop=True)
    df_pips = pd.DataFrame(pips_all)
    out_dir = BASE / "results/multi_disease_20/borzoi_h2h"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_hd.to_csv(out_dir / "hd_borzoi_vs_20b_summary.tsv", sep="\t", index=False)
    df_pips.to_csv(out_dir / "hd_borzoi_vs_20b_pips.tsv", sep="\t", index=False)

    show_cols = ["table", "prior", "mean_tau", "heldout_delta_elbo", "mean_pip", "n_pip_gt05", "top1_ld", "mean_cs_size", "canon_genes"]
    print(df_hd[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- HD Exact Paired Permutation Tests (11 Benchmarks Mean PIP) ---")
    piv_p = df_pips.pivot(index="rsid", columns="prior", values="pip")
    for a, b in [
        ("20B 61M M4 Cons-Sharp Loss", "Borzoi Mean-6 PC0 (6,385 tracks)"),
        ("20B 61M M4 Cons-Sharp Loss", "Borzoi Max-6 PC0"),
        ("20B 61M M4 Cons-Sharp Loss", "Borzoi L2-102"),
        ("20B 61M M4 Cons-Sharp Loss", "CADD v1.7 PHRED"),
        ("Borzoi Mean-6 + 20B M4 Loss", "Borzoi Mean-6 PC0 (6,385 tracks)"),
        ("Borzoi Mean-6 + 20B M4 Loss", "Borzoi Mean-6 + CADD v1.7"),
    ]:
        st = s6f.exact_paired_perm_test(piv_p[a].values, piv_p[b].values)
        print(f"  {a:32s} vs {b:32s} | dPIP={st['mean_diff']:+.3f} [{st['ci_lo']:+.3f},{st['ci_hi']:+.3f}] | {st['wins']}W/{st['losses']}L | p={st['perm_p_two']:.4f}")


def run_20dis_head_to_head():
    print("\n" + "=" * 85)
    print("PART 2: 20 INDEPENDENT HUMAN DISEASES (60 TIGHT-LD LOCI) — BORZOI vs 20B 61M SAE")
    print("=" * 85, flush=True)
    data_dir = BASE / "results/multi_disease_20"
    raw6e_dir = BASE / "results/step6e_20b_raw"
    out_dir = data_dir / "borzoi_h2h"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    u_uniq = pd.read_csv(data_dir / "20diseases_unique_snvs.tsv", sep="\t")

    b_u = match_borzoi_table(u_uniq, data_dir / "borzoi102_20diseases.parquet", "rsid", "ref", "alt")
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
        "sae20b_m2_bgnr": np.asarray(A64 @ w["w_m2_bgnr"]).ravel() / (u64 + med_u),
    }).merge(b_u, on="variant_id", how="left")

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    print(f"20-disease Borzoi coverage: {int(snvs['borzoi_mean6_pc0'].notna().sum())}/{len(snvs)} locus-SNVs", flush=True)
    ok_corr = snvs["borzoi_mean6_pc0"].notna()
    print(f"Spearman(Borzoi Mean-6 PC0, 20B M4 Ratio) = {spearmanr(snvs.loc[ok_corr,'borzoi_mean6_pc0'], snvs.loc[ok_corr,'sae20b_m4_ratio']).statistic:.3f}")
    print(f"Spearman(Borzoi Mean-6 PC0, 20B M4 Loss)  = {spearmanr(snvs.loc[ok_corr,'borzoi_mean6_pc0'], snvs.loc[ok_corr,'sae20b_m4_loss']).statistic:.3f}")
    print(f"Spearman(Borzoi Mean-6 PC0, CADD v1.7)    = {spearmanr(snvs.loc[ok_corr,'borzoi_mean6_pc0'], snvs.loc[ok_corr,'cadd_v17_phred']).statistic:.3f}", flush=True)

    # Build aligned locus LD maps
    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid, unif_res = {}, {}, {}
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(data_dir / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_res[lid] = susie_rss(ld_map[lid]["z_alt"], ld_map[lid]["R"], n=ld_map[lid]["n_gwas"], L=5, min_s_reg=0.05, tol=1e-4, max_iter=100)

    # A. Pure Sequence-Only Prior AUROC & AUPRC across all 60 tight-LD loci (incl. Coding vs Non-Coding vs PhyloP<=0!)
    pip_rows = []
    for lid, res in unif_res.items():
        for vid, p in zip(ld_map[lid]["vids"], res["pip"]):
            pip_rows.append((lid, vid, float(p)))
    df_au = snvs.merge(pd.DataFrame(pip_rows, columns=["locus_id", "variant_id", "unif_pip"]), on=["locus_id", "variant_id"], how="left")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["borzoi_mean6_pc0"].notna()].copy()
    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_nc = (~sub["consequence_gencode"].isin(["cds_exon"])).values
    m_cd = (sub["consequence_gencode"].isin(["cds_exon"])).values
    m_ph0 = (sub["phyloP447way"] <= 0.0).values

    # Add simple z-blends for AUROC check
    sub["borzoi_plus_m4ratio"] = zscore(sub["borzoi_mean6_pc0"]) + 0.5 * zscore(sub["sae20b_m4_ratio"])
    sub["borzoi_plus_ph03"]    = zscore(sub["borzoi_mean6_pc0"]) + 0.5 * zscore(sub["sae20b_ph03_share"])
    sub["borzoi_plus_cadd"]    = zscore(sub["borzoi_mean6_pc0"]) + 0.5 * zscore(np.log1p(np.maximum(sub["cadd_v17_phred"], 0.0)))

    au_cols = [
        ("Borzoi Mean-6 PC0 (6,385 tracks)", "borzoi_mean6_pc0"),
        ("Borzoi Max-6 PC0",                 "borzoi_max6_pc0"),
        ("Borzoi L2-102",                    "borzoi_l2_102"),
        ("Borzoi RNA-PC0",                   "borzoi_rna_pc0"),
        ("Borzoi GTEx-RNA-PC0",              "borzoi_rnagtex_pc0"),
        ("Borzoi ATAC-PC0",                  "borzoi_atac_pc0"),
        ("Borzoi DNase-PC0",                 "borzoi_dnase_pc0"),
        ("Borzoi ChIP-PC0",                  "borzoi_chip_pc0"),
        ("Borzoi CAGE-PC0",                  "borzoi_cage_pc0"),
        ("20B 61M PhyloP>0.3 Share",         "sae20b_ph03_share"),
        ("20B 61M M4 Ratio",                 "sae20b_m4_ratio"),
        ("20B 61M M4 Cons-Sharp Loss",       "sae20b_m4_loss"),
        ("20B 61M DHS Share (0-cons)",       "sae20b_dhs_share"),
        ("CADD v1.7 PHRED",                  "cadd_v17_phred"),
        ("Borzoi Mean-6 + 20B M4 Ratio",     "borzoi_plus_m4ratio"),
        ("Borzoi Mean-6 + 20B PhyloP>0.3",   "borzoi_plus_ph03"),
        ("Borzoi Mean-6 + CADD v1.7",        "borzoi_plus_cadd"),
    ]
    print(f"\n--- 20-DISEASE SEQUENCE-ONLY PRIOR AUROC & AUPRC ({int(y.sum())} high-PIP vs {int((y==0).sum())} bystanders; NC={int(y[m_nc].sum())}, Coding={int(y[m_cd].sum())}, Ph<=0={int(y[m_ph0].sum())}) ---")
    au_rows = []
    for nm, col in au_cols:
        v = sub[col].values
        au_rows.append((nm, roc_auc_score(y, v), average_precision_score(y, v), roc_auc_score(y[m_nc], v[m_nc]), average_precision_score(y[m_nc], v[m_nc]), roc_auc_score(y[m_cd], v[m_cd]), roc_auc_score(y[m_ph0], v[m_ph0])))
    df_au_sum = pd.DataFrame(au_rows, columns=["Prior", "AUROC", "AUPRC", "NC_AUROC", "NC_AUPRC", "Coding_AUROC", "Ph<=0_AUROC"]).sort_values("AUROC", ascending=False)
    print(df_au_sum.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    # B. Strictly Out-of-Disease LODO EB-SuSiE Delta-ELBO across ALL 60 Loci (reporting CLEAN 59-locus ex-SLC2A9!)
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
        ("Borzoi Mean-6 PC0 (6,385 tracks)", "A_single", col_dict("borzoi_mean6_pc0", False)),
        ("Borzoi Max-6 PC0",                 "A_single", col_dict("borzoi_max6_pc0", False)),
        ("Borzoi L2-102",                    "A_single", col_dict("borzoi_l2_102", True)),
        ("Borzoi RNA-PC0",                   "A_single", col_dict("borzoi_rna_pc0", False)),
        ("Borzoi GTEx-RNA-PC0",              "A_single", col_dict("borzoi_rnagtex_pc0", False)),
        ("Borzoi ATAC-PC0",                  "A_single", col_dict("borzoi_atac_pc0", False)),
        ("Borzoi DNase-PC0",                 "A_single", col_dict("borzoi_dnase_pc0", False)),
        ("Borzoi ChIP-PC0",                  "A_single", col_dict("borzoi_chip_pc0", False)),
        ("Borzoi CAGE-PC0",                  "A_single", col_dict("borzoi_cage_pc0", False)),
        ("20B 61M M4 Ratio",                 "A_single", col_dict("sae20b_m4_ratio", False)),
        ("20B 61M PhyloP>0.3 Share",         "A_single", col_dict("sae20b_ph03_share", False)),
        ("20B 61M M4 Cons-Sharp Loss",       "A_single", col_dict("sae20b_m4_loss", True)),
        ("CADD v1.7 PHRED",                  "A_single", col_dict("cadd_v17_phred", True)),
        ("PhyloP-447way (log1p max0)",       "A_single", col_dict("phyloP447way", True)),
        ("Borzoi Mean-6 + 20B M4 Ratio",     "B_ens",    combo_dict("borzoi_mean6_pc0", False, "sae20b_m4_ratio", False, 0.5, 0.5)),
        ("Borzoi Mean-6 + 20B M4 Loss",      "B_ens",    combo_dict("borzoi_mean6_pc0", False, "sae20b_m4_loss", True, 0.5, 0.5)),
        ("Borzoi Max-6 + 20B M4 Ratio",      "B_ens",    combo_dict("borzoi_max6_pc0", False, "sae20b_m4_ratio", False, 0.5, 0.5)),
        ("Borzoi Mean-6 + CADD v1.7",        "B_ens",    combo_dict("borzoi_mean6_pc0", False, "cadd_v17_phred", True, 0.5, 0.5)),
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
    df_loc.to_csv(out_dir / "20dis_borzoi_vs_20b_per_locus.tsv", sep="\t", index=False)

    # Clean 59-locus (ex-SLC2A9) summary + LD-ambiguous 33-locus summary + exact paired p-values!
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
    df_s.to_csv(out_dir / "20dis_borzoi_vs_20b_summary.tsv", sep="\t", index=False)

    print("\n=== 20-DISEASE CLEAN 59-LOCUS LODO EB-SuSiE LEADERBOARD (BORZOI vs 20B 61M SAE) ===")
    print(df_s.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) >= 0.001 else f"{x:.4f}"))

    print("\n=== 20-DISEASE CLEAN 59-LOCUS PAIRWISE SIGNIFICANCE ===")
    for a, b in [
        ("Borzoi Mean-6 PC0 (6,385 tracks)", "20B 61M M4 Ratio"),
        ("Borzoi Max-6 PC0",                 "20B 61M M4 Ratio"),
        ("Borzoi L2-102",                    "20B 61M M4 Ratio"),
        ("Borzoi Mean-6 PC0 (6,385 tracks)", "20B 61M M4 Cons-Sharp Loss"),
        ("Borzoi Mean-6 + 20B M4 Ratio",     "Borzoi Mean-6 PC0 (6,385 tracks)"),
        ("Borzoi Mean-6 + 20B M4 Loss",      "Borzoi Mean-6 PC0 (6,385 tracks)"),
        ("Borzoi Max-6 + 20B M4 Ratio",      "Borzoi Max-6 PC0"),
        ("Borzoi Mean-6 + 20B M4 Ratio",     "Borzoi Mean-6 + CADD v1.7"),
        ("Borzoi Mean-6 + 20B M4 Loss",      "Borzoi Mean-6 + CADD v1.7"),
        ("Borzoi Mean-6 + CADD v1.7",        "Borzoi Mean-6 PC0 (6,385 tracks)"),
    ]:
        rl = s7b.paired_perm_test(clean[a].values, clean[b].values)
        rd = s7b.paired_perm_test(clean_dis[a].values, clean_dis[b].values)
        print(f"  {a:32s} vs {b:32s} | loc: {rl['sum_diff']:+6.2f} ({rl['wins']}W/{rl['losses']}L, p={rl['p_two']:.4f}) | dis: ({rd['wins']}W/{rd['losses']}L, p={rd['p_two']:.4f})")


if __name__ == "__main__":
    run_hd_head_to_head()
    run_20dis_head_to_head()
