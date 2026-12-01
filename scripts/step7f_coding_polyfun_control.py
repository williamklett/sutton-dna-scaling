"""Step 7F (Local): The Ultimate Reviewer Stress-Test —
Trivial GENCODE Coding Flag I(cds_exon), Ensembl Missense Flag I(missense), AlphaMissense,
Official Published PolyFun (187-annotation Baseline-LF), Official Published Borzoi-SNIFF
(Baseline-LF + Borzoi-102), AlphaGenome AVI (linear), CADD v1.7 (linear), and
Frozen Evo 2 20B 61M SAE — strictly out-of-disease 5-fold LODO EB-SuSiE across all 59 clean loci.

Includes:
  Part A: Pure single-prior & combined 1-slope LODO EB-SuSiE across 59 clean loci (ex-SLC2A9).
  Part B: "Free Coding Intercept" Stress-Test — give EVERY model an explicit LODO-fit
          beta_cds * I(cds_exon) intercept + tau * z_prior to prove whether each model adds
          signal BEYOND simply knowing where GENCODE coding exons are!
  Part C: Sequence-only AUROC & AUPRC (all 72 vs 2,745, coding-only, missense-only, non-coding, PhyloP<=0).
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
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step7c_borzoi_head_to_head as s7c


def _eval_with_free_cds_intercept(task):
    """Give a prior an explicit LODO-fit coding intercept: log pi_j = beta_cds * I(cds_exon_j) + tau * z_j."""
    warnings.filterwarnings("ignore")
    pname, grp, raw_by_lid, is_cd_by_lid, loci_meta, ld_map, unif_res, L_susie = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    beta_grid = [0.0, 1.0, 2.0, 3.0]
    tau_grid = [0.0, 0.25, 0.50, 0.75] if raw_by_lid is not None else [0.0]

    n_folds = min(5, len(diseases))
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []

    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        if raw_by_lid is not None:
            tr_vals = np.concatenate([raw_by_lid[l] for l in train_lids])
            mu = float(np.nanmean(tr_vals))
            sd = float(np.nanstd(tr_vals)) + 1e-8
            z_cache = {
                l: np.clip(np.where(np.isfinite((raw_by_lid[l] - mu) / sd), (raw_by_lid[l] - mu) / sd, 0.0), -3.0, 5.0)
                for l in all_lids
            }
        else:
            z_cache = {l: np.zeros(len(ld_map[l]["vids"])) for l in all_lids}

        cache = {}

        def get_de(l, beta, tau):
            cd_mask = is_cd_by_lid[l]
            has_cd = bool(cd_mask.any())
            key = (l, beta if has_cd else 0.0, tau)
            if key in cache:
                return cache[key]
            if (not has_cd or beta == 0.0) and tau == 0.0:
                cache[key] = 0.0
                return 0.0
            ld = ld_map[l]
            lp = (beta * cd_mask.astype(np.float64)) + (tau * z_cache[l])
            lp -= np.max(lp)
            pi = np.exp(lp)
            pi /= pi.sum()
            el = susie_rss(
                ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
            )["elbo"]
            de = float(el - unif_res[l]["elbo"])
            cache[key] = de
            return de

        best_bt = (0.0, 0.0)
        best_tr = -np.inf
        for beta in beta_grid:
            for tau in tau_grid:
                tr_elbo = sum(float(np.clip(get_de(l, beta, tau), -10.0, 10.0)) for l in train_lids)
                if tr_elbo > best_tr:
                    best_tr = tr_elbo
                    best_bt = (beta, tau)

        bb, bt = best_bt
        for lid in held_lids:
            m = meta_by_lid[lid]
            rows.append({
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "beta_cds": bb, "tau": bt, "delta_elbo": get_de(lid, bb, bt),
            })
    return pname, rows


def main():
    t0 = time.time()
    data_dir = BASE / "results/multi_disease_20"
    out_dir = data_dir / "alphagenome_showdown/polyfun_coding_control"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    u_uniq = pd.read_csv(data_dir / "20diseases_unique_snvs.tsv", sep="\t")
    avi = pd.read_csv(data_dir / "alphagenome_avi_20diseases.tsv", sep="\t")
    vep = pd.read_csv(data_dir / "cds55_vep_alphamissense.tsv", sep="\t")
    pf = pd.read_csv(data_dir / "polyfun_sniff_ukb5_20diseases.tsv", sep="\t")
    b_u = s7c.match_borzoi_table(u_uniq, data_dir / "borzoi102_20diseases.parquet", "rsid", "ref", "alt")
    b_u["variant_id"] = u_uniq["variant_id"].astype(str).values

    w = s7b.fit_odd_chr_weights(BASE / "results/step6e_20b_raw")
    L64, G64 = u_mats["loss_w64"], u_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    med_u = w["odd_med_u"]

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "sae20b_m4_loss": np.asarray(L64 @ w["w_m4_sharp"]).ravel(),
        "sae20b_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05 * med_u) / (np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05 * med_u)),
        "sae20b_ph03_share": np.asarray(A64 @ w["w_ph03"]).ravel() / (u64 + med_u),
        "sae20b_dhs_share": np.asarray(A64 @ w["w_dhs_enr"]).ravel() / (u64 + med_u),
    })
    u_sc = (
        u_sc.merge(avi, on="variant_id", how="left")
        .merge(vep, on="variant_id", how="left")
        .merge(pf[["variant_id", "polyfun_log_snpvar_mean5", "sniff_log_snpvar_mean5"]], on="variant_id", how="left")
        .merge(b_u[["variant_id", "borzoi_mean6_pc0"]], on="variant_id", how="left")
    )
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["is_missense"] = (snvs["vep_consequence"] == "missense_variant").astype(np.float64)
    snvs["am_fill0"] = snvs["am_max"].fillna(0.0).astype(np.float64)

    # Fill tiny missing PolyFun/SNIFF (~1-2% non-UKB SNVs) with median log SNPVAR (zero leakage since median across background)
    for c in ["polyfun_log_snpvar_mean5", "sniff_log_snpvar_mean5"]:
        cov = snvs[c].notna().sum()
        print(f"[coverage] {c}: {cov}/{len(snvs)} ({100*cov/len(snvs):.1f}%)", flush=True)

    loci_59 = [m for m in manifest.to_dict("records") if m["locus_id"] != "Gout_Urate_L1_chr4_9942k"]
    ld_map, snvs_by_lid, unif_res, is_cd_by_lid = {}, {}, {}, {}
    cd11_lids, nc48_lids, amb_lids = [], [], []
    pip_rows = []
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
        is_cd_by_lid[lid] = cd_mask
        if bool(((res["pip"] >= 0.10) & cd_mask).any()):
            cd11_lids.append(lid)
        else:
            nc48_lids.append(lid)
        if float(np.max(res["pip"])) < 0.80:
            amb_lids.append(lid)
        for vid, p in zip(vids, res["pip"]):
            pip_rows.append((lid, vid, float(p)))

    # --- PART C FIRST (2 SECONDS): SEQUENCE-ONLY AUROC & AUPRC INCLUDING POLYFUN & BORZOI-SNIFF ---
    df_au = snvs.merge(pd.DataFrame(pip_rows, columns=["locus_id", "variant_id", "unif_pip"]), on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna()].copy()
    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = (~m_cd)
    m_ph0 = (sub["phyloP447way"] <= 0.0).values
    print(f"\n=== PART C: SEQUENCE-ONLY AUROC / AUPRC ON 59 CLEAN LOCI (N+={int(y.sum())}, N-={int((y==0).sum())}; CD={int(y[m_cd].sum())}, NC={int(y[m_nc].sum())}, Ph<=0={int(y[m_ph0].sum())}) ===")
    au_list = [
        ("20B 61M M4 Ratio",               "sae20b_m4_ratio"),
        ("20B 61M PhyloP>0.3 Share",       "sae20b_ph03_share"),
        ("20B 61M DHS Share (0-cons)",     "sae20b_dhs_share"),
        ("PolyFun Baseline-LF (187 ann)",  "polyfun_log_snpvar_mean5"),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",  "sniff_log_snpvar_mean5"),
        ("Borzoi Mean-6 PC0",              "borzoi_mean6_pc0"),
        ("AlphaGenome AVI (Phred)",        "avi_phred"),
        ("CADD v1.7 PHRED",                "cadd_v17_phred"),
        ("I(cds_exon) binary (0-AI)",      "is_cds_exon"),
        ("I(missense) binary (0-AI)",      "is_missense"),
        ("AlphaMissense (0-fill)",         "am_fill0"),
    ]
    arows = []
    for nm, col in au_list:
        v = sub[col].fillna(sub[col].median()).values
        arows.append((
            nm,
            roc_auc_score(y, v), average_precision_score(y, v),
            roc_auc_score(y[m_cd], v[m_cd]), average_precision_score(y[m_cd], v[m_cd]),
            roc_auc_score(y[m_nc], v[m_nc]), average_precision_score(y[m_nc], v[m_nc]),
            roc_auc_score(y[m_ph0], v[m_ph0]),
        ))
    df_ar = pd.DataFrame(arows, columns=["Prior", "All_ROC", "All_PR", "CD_ROC", "CD_PR", "NC_ROC", "NC_PR", "Ph0_ROC"]).sort_values("All_ROC", ascending=False)
    print(df_ar.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    df_ar.to_csv(out_dir / "partC_sequence_only_auroc_auprc.tsv", sep="\t", index=False)

    # Exact native zero-parameter PolyFun & Borzoi-SNIFF (pi_j proportional to geometric-mean SNPVAR!)
    print("\n=== NATIVE ZERO-PARAMETER POLYFUN & BORZOI-SNIFF (pi_j propto SNPVAR, exact published prior) ===")
    for nm, col in [("Native PolyFun Baseline-LF (pi=SNPVAR)", "polyfun_log_snpvar_mean5"), ("Native Borzoi-SNIFF (pi=SNPVAR)", "sniff_log_snpvar_mean5")]:
        med_c = float(snvs[col].median())
        des = {}
        for m in loci_59:
            lid = m["locus_id"]
            lp = snvs_by_lid[lid][col].fillna(med_c).values.astype(np.float64)
            lp = lp - np.max(lp)
            pi = np.exp(lp); pi /= pi.sum()
            ld = ld_map[lid]
            el = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5, prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100)["elbo"]
            des[lid] = float(el - unif_res[lid]["elbo"])
        vals = np.array([des[m["locus_id"]] for m in loci_59])
        rl = s7b.paired_perm_test(vals, np.zeros(len(vals)))
        print(f"  {nm:40s} | sum59={vals.sum():+7.2f} (p={rl['p_two']:.4f}, pos={int((vals>1e-6).sum())}/59) | amb33={sum(des[l] for l in amb_lids):+6.2f} | nc48={sum(des[l] for l in nc48_lids):+6.2f} | cd11={sum(des[l] for l in cd11_lids):+6.2f}", flush=True)

    # --- PART A: 1-SLOPE LODO EB-SuSiE ACROSS ALL 59 CLEAN LOCI ---
    def col_dict(col, log1p=False):
        return {lid: s7b.transform_raw(sub_l[col].values, log1p) for lid, sub_l in snvs_by_lid.items()}

    def combo_dict(c1, l1, c2, l2):
        v1 = s7b.transform_raw(snvs[c1].values, l1)
        v2 = s7b.transform_raw(snvs[c2].values, l2)
        m1, s1 = float(np.nanmean(v1)), float(np.nanstd(v1)) + 1e-8
        m2, s2 = float(np.nanmean(v2)), float(np.nanstd(v2)) + 1e-8
        return {
            lid: 0.5 * np.nan_to_num((s7b.transform_raw(sub_l[c1].values, l1) - m1) / s1, nan=0.0)
               + 0.5 * np.nan_to_num((s7b.transform_raw(sub_l[c2].values, l2) - m2) / s2, nan=0.0)
            for lid, sub_l in snvs_by_lid.items()
        }

    priors_a = [
        ("I(cds_exon) binary (0-AI)",        "A_ctrl", col_dict("is_cds_exon", False)),
        ("I(missense) binary (0-AI)",        "A_ctrl", col_dict("is_missense", False)),
        ("AlphaMissense (0-fill)",           "A_ctrl", col_dict("am_fill0", False)),
        ("PolyFun Baseline-LF (187 ann)",    "A_sota", col_dict("polyfun_log_snpvar_mean5", False)),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",    "A_sota", col_dict("sniff_log_snpvar_mean5", False)),
        ("AlphaGenome AVI (Phred linear)",   "A_sota", col_dict("avi_phred", False)),
        ("CADD v1.7 PHRED (linear)",         "A_sota", col_dict("cadd_v17_phred", False)),
        ("20B 61M M4 Ratio",                 "A_20b",  col_dict("sae20b_m4_ratio", False)),
        ("20B 61M PhyloP>0.3 Share",         "A_20b",  col_dict("sae20b_ph03_share", False)),
        ("20B 61M M4 Cons-Sharp Loss",       "A_20b",  col_dict("sae20b_m4_loss", True)),
        ("I(cds_exon) + AVI (linear)",       "B_ens",  combo_dict("is_cds_exon", False, "avi_phred", False)),
        ("PolyFun BLF + 20B M4 Ratio",       "B_ens",  combo_dict("polyfun_log_snpvar_mean5", False, "sae20b_m4_ratio", False)),
        ("Borzoi-SNIFF + 20B M4 Ratio",      "B_ens",  combo_dict("sniff_log_snpvar_mean5", False, "sae20b_m4_ratio", False)),
        ("Borzoi-SNIFF + 20B PhyloP>0.3",    "B_ens",  combo_dict("sniff_log_snpvar_mean5", False, "sae20b_ph03_share", False)),
        ("AVI (lin) + 20B PhyloP>0.3",       "B_ens",  combo_dict("avi_phred", False, "sae20b_ph03_share", False)),
    ]

    t1 = time.time()
    mp_ctx = multiprocessing.get_context("spawn")
    tasks_a = [(pn, tg, rd, loci_59, ld_map, unif_res, 5) for pn, tg, rd in priors_a]
    rows_a = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, tg, lrows, _ in ex.map(s7b._eval_one_prior_lodo, tasks_a):
            rows_a.extend(lrows)
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(out_dir / "partA_59loci_per_locus.tsv", sep="\t", index=False)
    piv_a = df_a.pivot(index="locus_id", columns="prior", values="delta_elbo")
    sa = []
    for pn, tg, _ in priors_a:
        v = piv_a[pn].values
        vs = np.sort(v)
        rl = s7b.paired_perm_test(v, np.zeros(len(v)))
        nz = v[np.abs(v) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        sa.append({
            "grp": tg, "prior": pn,
            "tau": float(df_a[df_a["prior"] == pn]["tau_lodo"].mean()),
            "sum59": float(v.sum()), "trim2": float(vs[2:-2].sum()),
            "med": float(np.median(v)), "pos": f"{int((v > 1e-6).sum())}/59",
            "p_perm": rl["p_two"], "p_wilc": wp,
            "amb33": float(piv_a.loc[amb_lids, pn].sum()),
            "nc48": float(piv_a.loc[nc48_lids, pn].sum()),
            "cd11": float(piv_a.loc[cd11_lids, pn].sum()),
        })
    df_sa = pd.DataFrame(sa).sort_values("sum59", ascending=False).reset_index(drop=True)
    df_sa.to_csv(out_dir / "partA_59loci_summary.tsv", sep="\t", index=False)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    print(f"\n=== PART A: 59 CLEAN LOCI LODO EB-SuSiE (POLYFUN, BORZOI-SNIFF, CODING FLAGS, 20B SAE; {time.time()-t1:.1f}s) ===")
    print(df_sa.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    print("\n=== PART A HEAD-TO-HEAD PAIRED TESTS (59 CLEAN LOCI) ===")
    for a, b in [
        ("20B 61M M4 Ratio", "I(cds_exon) binary (0-AI)"),
        ("20B 61M M4 Ratio", "I(missense) binary (0-AI)"),
        ("20B 61M M4 Ratio", "I(cds_exon) + AVI (linear)"),
        ("20B 61M M4 Ratio", "PolyFun Baseline-LF (187 ann)"),
        ("20B 61M M4 Ratio", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("PolyFun BLF + 20B M4 Ratio", "PolyFun Baseline-LF (187 ann)"),
        ("Borzoi-SNIFF + 20B M4 Ratio", "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("Borzoi-SNIFF + 20B PhyloP>0.3", "Borzoi-SNIFF (BLF+Borzoi-102)"),
    ]:
        rl = s7b.paired_perm_test(piv_a[a].values, piv_a[b].values)
        d = piv_a[a].values - piv_a[b].values
        wp = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        nc_d = float((piv_a.loc[nc48_lids, a] - piv_a.loc[nc48_lids, b]).sum())
        cd_d = float((piv_a.loc[cd11_lids, a] - piv_a.loc[cd11_lids, b]).sum())
        print(f"  {a:31s} vs {b:31s} | all={rl['sum_diff']:+6.2f} ({rl['wins']:2d}W/{rl['losses']:2d}L, perm_p={rl['p_two']:.4f}, wilc_p={wp:.4f}) | NC48={nc_d:+5.2f}, CD11={cd_d:+6.2f}")

    # --- PART B: GIVE EVERY MODEL A FREE LODO-FIT beta_cds * I(cds_exon) INTERCEPT! ---
    priors_b = [
        ("Free I(cds_exon) ONLY",         "ctrl", None),
        ("I(cds_exon) + PolyFun BLF",     "sota", col_dict("polyfun_log_snpvar_mean5", False)),
        ("I(cds_exon) + Borzoi-SNIFF",    "sota", col_dict("sniff_log_snpvar_mean5", False)),
        ("I(cds_exon) + AVI (linear)",    "sota", col_dict("avi_phred", False)),
        ("I(cds_exon) + CADD (linear)",   "sota", col_dict("cadd_v17_phred", False)),
        ("I(cds_exon) + 20B M4 Ratio",    "20b",  col_dict("sae20b_m4_ratio", False)),
        ("I(cds_exon) + 20B PhyloP>0.3",  "20b",  col_dict("sae20b_ph03_share", False)),
        ("I(cds_exon) + 20B M4 Loss",     "20b",  col_dict("sae20b_m4_loss", True)),
    ]
    t2 = time.time()
    tasks_b = [(pn, tg, rd, is_cd_by_lid, loci_59, ld_map, unif_res, 5) for pn, tg, rd in priors_b]
    rows_b = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_with_free_cds_intercept, tasks_b):
            rows_b.extend(lrows)
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(out_dir / "partB_free_cds_per_locus.tsv", sep="\t", index=False)
    piv_b = df_b.pivot(index="locus_id", columns="prior", values="delta_elbo")
    sb = []
    for pn, tg, _ in priors_b:
        v = piv_b[pn].values
        d_vs_ctrl = v - piv_b["Free I(cds_exon) ONLY"].values
        rl_c = s7b.paired_perm_test(v, piv_b["Free I(cds_exon) ONLY"].values)
        sb.append({
            "grp": tg, "prior": pn,
            "beta_cd": float(df_b[df_b["prior"] == pn]["beta_cds"].mean()),
            "tau": float(df_b[df_b["prior"] == pn]["tau"].mean()),
            "sum59": float(v.sum()),
            "gain_over_cds": float(d_vs_ctrl.sum()),
            "p_vs_cds": rl_c["p_two"],
            "amb33": float(piv_b.loc[amb_lids, pn].sum()),
            "nc48": float(piv_b.loc[nc48_lids, pn].sum()),
            "cd11": float(piv_b.loc[cd11_lids, pn].sum()),
        })
    df_sb = pd.DataFrame(sb).sort_values("sum59", ascending=False).reset_index(drop=True)
    df_sb.to_csv(out_dir / "partB_free_cds_summary.tsv", sep="\t", index=False)
    print(f"\n=== PART B: FREE I(cds_exon) INTERCEPT CONTROL (DOES MODEL BEAT KNOWING WHERE EXONS ARE?; {time.time()-t2:.1f}s) ===")
    print(df_sb.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
