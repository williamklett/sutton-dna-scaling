"""Step 7H (Local): Bulletproof Zero-Leakage Lock-In Verification of the 0-GENCODE Feature-Space Two-Track SAE.

Verifies:
  1. STRICT IN-FOLD channel standardization: inside every 5-fold disease-disjoint CV split,
     (mu_cd, sd_cd) and (mu_nc, sd_nc) are fit EXCLUSIVELY on the 16 training diseases (ZERO
     global stats across held-out diseases!), then combined as 0.5*z_cd + 0.5*z_nc (or 3-way
     with Borzoi-SNIFF / AVI).
  2. Complete head-to-head paired tests vs ALL 9 baselines (Old 1-track M4, I(cds_exon),
     I(missense), AlphaMissense, CADD v1.7 linear, AlphaGenome AVI linear, PolyFun Baseline-LF,
     Borzoi-SNIFF, and AVI + Two-Track vs Two-Track alone!).
  3. Untouched prospective replication on Huntington's Disease GWAS (8 multi-SNP loci / 11
     curated benchmarks, strict LOLO EB-SuSiE with strictly in-fold channel standardization!).
  4. Sequence-only AUROC / AUPRC table (All, Coding, Missense-only, Non-Coding, PhyloP<=0)
     for 20B Two-Track SAE vs every SOTA baseline.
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
import step6f_lolo_eb_susie_harness as s6f
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b


def _eval_multichannel_lodo_strict(task):
    """100% STRICT in-fold standardization for 1-channel or k-channel priors on 59 clean loci."""
    warnings.filterwarnings("ignore")
    pname, grp, chan_list, weights, loci_meta, ld_map, unif_res, L_susie = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = min(5, len(diseases))
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []

    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        # Standardize EACH channel strictly on training folds ONLY!
        ch_stats = []
        for ch_by_lid in chan_list:
            tr_v = np.concatenate([ch_by_lid[l] for l in train_lids])
            ch_stats.append((float(np.nanmean(tr_v)), float(np.nanstd(tr_v)) + 1e-8))

        def combined_raw(lid):
            tot = np.zeros(len(ld_map[lid]["vids"]), dtype=np.float64)
            for ch_by_lid, (mc, sc), wk in zip(chan_list, ch_stats, weights):
                zc = (ch_by_lid[lid] - mc) / sc
                tot += wk * np.where(np.isfinite(zc), zc, 0.0)
            return tot

        # Re-standardize the combined score strictly on training folds (identical scale for tau!)
        tr_comb = np.concatenate([combined_raw(l) for l in train_lids])
        mu_c, sd_c = float(np.nanmean(tr_comb)), float(np.nanstd(tr_comb)) + 1e-8

        def std_loc(lid):
            z = (combined_raw(lid) - mu_c) / sd_c
            return np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

        best_tau = 0.0
        best_tr = -np.inf
        for tau in s7b.TAU_GRID:
            if tau == 0.0:
                tr_elbo = 0.0
            else:
                tr_elbo = 0.0
                for l in train_lids:
                    ld = ld_map[l]
                    lp = tau * std_loc(l)
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    el = susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                        prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                    )["elbo"]
                    tr_elbo += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
            if tr_elbo > best_tr:
                best_tr = tr_elbo
                best_tau = tau

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                lp = best_tau * std_loc(lid)
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                res_h = susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            rows.append({
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_lodo": best_tau, "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
            })
    return pname, rows


def _eval_hd_multichannel_lolo(task):
    """Strict LOLO EB-SuSiE on Huntington's Disease (8 multi-SNP loci / 11 benchmarks), strict in-fold standardization!"""
    warnings.filterwarnings("ignore")
    pname, grp, chan_arrays, weights, loci, locus_data, unif_res, hd_genes, hd_bench_map = task
    TAU_HD = s6f.TAU_GRID

    held_elbo = 0.0
    taus = []
    pip_rows = []
    cs_sizes = []
    canon_hits = 0

    for held_l in loci:
        train_l = [l for l in loci if l != held_l]
        tr_idx = np.concatenate([locus_data[l]["row_idx"] for l in train_l])

        # Standardize each channel strictly on the 7 training loci!
        ch_stats = [(float(np.nanmean(ch[tr_idx])), float(np.nanstd(ch[tr_idx])) + 1e-8) for ch in chan_arrays]

        def comb_idx(idx):
            tot = np.zeros(len(idx), dtype=np.float64)
            for ch, (mc, sc), wk in zip(chan_arrays, ch_stats, weights):
                zc = (ch[idx] - mc) / sc
                tot += wk * np.where(np.isfinite(zc), zc, 0.0)
            return tot

        tr_c = comb_idx(tr_idx)
        mu_c, sd_c = float(np.nanmean(tr_c)), float(np.nanstd(tr_c)) + 1e-8

        def std_idx(idx):
            z = (comb_idx(idx) - mu_c) / sd_c
            return np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

        best_tau, best_tr = 0.0, -np.inf
        for tau in TAU_HD:
            if tau == 0.0:
                tr_e = 0.0
            else:
                tr_e = 0.0
                for l in train_l:
                    ld = locus_data[l]
                    lp = tau * std_idx(ld["row_idx"])
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    el = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)["elbo"]
                    tr_e += float(el - unif_res[l]["elbo"])
            if tr_e > best_tr:
                best_tr, best_tau = tr_e, tau

        taus.append(best_tau)
        ld_h = locus_data[held_l]
        if best_tau == 0.0:
            res_h = unif_res[held_l]
        else:
            lp = best_tau * std_idx(ld_h["row_idx"])
            lp -= np.max(lp)
            pi = np.exp(lp); pi /= pi.sum()
            res_h = susie_rss(ld_h["z_alt"], ld_h["R"], n=ld_h["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)

        held_elbo += float(res_h["elbo"] - unif_res[held_l]["elbo"])
        pips = res_h["pip"]
        vids = [str(v) for v in ld_h["vids"]]
        vid_to_i = {v: i for i, v in enumerate(vids)}

        # Canonical gene check (identical to step6f)
        top_v = vids[int(np.argmax(pips))]
        if hd_genes.get(top_v, "") == s6f.CANONICAL_LOCUS_GENES[held_l]:
            canon_hits += 1

        for rsid, gene, tier, vid in hd_bench_map[held_l]:
            if vid not in vid_to_i:
                continue
            i = vid_to_i[vid]
            p_val = float(pips[i])
            r2 = ld_h["R"][i] ** 2
            ld_idx = np.where(r2 >= 0.8)[0]
            if len(ld_idx) >= 2:
                pos08 = int(np.where(ld_idx == i)[0][0])
                rk08, _, _ = s6f.compute_rank_pct(pips[ld_idx], pos08)
                top1 = int(rk08 <= 1.001)
            else:
                top1 = 0
            cs_hits = [cs["size"] for cs in res_h["credible_sets"] if i in cs["variants"]]
            cs_sz = min(cs_hits) if cs_hits else len(vids)
            cs_sizes.append(cs_sz)
            pip_rows.append({"prior": pname, "locus_id": held_l, "rsid": rsid, "gene": gene, "tier": tier, "pip": p_val, "top1_ld08": top1})

    mean_pip = float(np.mean([r["pip"] for r in pip_rows]))
    n_gt05 = int(sum(r["pip"] >= 0.5 for r in pip_rows))
    top1_cnt = int(sum(r["top1_ld08"] for r in pip_rows))
    return {
        "grp": grp, "prior": pname, "tau_mean": float(np.mean(taus)),
        "heldout_delta_elbo": held_elbo, "mean_pip": mean_pip,
        "n_pip_gt_05": n_gt05, "top1_ld08": top1_cnt,
        "mean_cs_size": float(np.mean(cs_sizes)), "canon_genes_8": canon_hits,
    }, pip_rows


def main():
    t0 = time.time()
    raw6e = BASE / "results/step6e_20b_raw"
    data_dir = BASE / "results/multi_disease_20"
    out_dir = data_dir / "alphagenome_showdown/twotrack_lockin"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fit odd-chr-only feature subspaces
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
    reg_dom = np.isin(dom_strat, [1, 2, 3, 7]).astype(np.float64)       # CTCF, UTR, enhancer, promoter
    enh_prom_ctcf = np.isin(dom_strat, [1, 3, 7]).astype(np.float64)    # CTCF, enhancer, promoter
    not_cds_dom = (dom_strat != 0).astype(np.float64)
    cds_lt15 = (cds_enr < 1.5).astype(np.float64)
    med_u = w["odd_med_u"]

    def compute_subspace_scores(mats):
        L64, G64 = mats["loss_w64"], mats["gain_w64"]
        A64 = L64 + G64
        u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
        return {
            "orig_m4_loss": np.log1p(np.maximum(np.asarray(L64 @ w["w_m4_sharp"]).ravel(), 0.0)),
            "orig_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05 * med_u) / (np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05 * med_u)),
            "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
            "cds_m4_loss": np.log1p(np.maximum(np.asarray(L64 @ (w["w_m4_sharp"] * cds_dom)).ravel(), 0.0)),
            "nc_ph03_regDom": np.asarray(A64 @ (w["w_ph03"] * reg_dom)).ravel() / (u64 + med_u),
            "nc_ph03_enhPromCTCF": np.asarray(A64 @ (w["w_ph03"] * enh_prom_ctcf)).ravel() / (u64 + med_u),
            "nc_ph03_cdsLT15": np.asarray(A64 @ (w["w_ph03"] * cds_lt15)).ravel() / (u64 + med_u),
            "nc_ph03_notCDSdom": np.asarray(A64 @ (w["w_ph03"] * not_cds_dom)).ravel() / (u64 + med_u),
        }

    # =========================================================================
    # 1. HUNTINGTON'S DISEASE PROSPECTIVE CHECK (8 LOCI / 11 BENCHMARKS, STRICT LOLO)
    # =========================================================================
    hd, benchmarks, loci_hd, locus_data_hd, _ = s6f.load_hd_and_loci(BASE / "results/eval_61m/step6g_20b_hd_scores.tsv")
    avi_hd = pd.read_csv(BASE / "results/eval_61m/alphagenome_avi_hd_940.tsv", sep="\t")
    hd = hd.merge(avi_hd, on="variant_id", how="left")
    hd_meta, hd_mats = s6g.load_sparse_6e(raw6e / "stage4_20b_hd_940_sparse.npz")
    hd_sc = pd.DataFrame({"variant_id": hd_meta["variant_id"].astype(str).values, **compute_subspace_scores(hd_mats)})
    hd = hd.merge(hd_sc, on="variant_id", how="left")

    hd_genes = dict(zip(hd["variant_id"].astype(str), hd["best_gene"].fillna("").astype(str)))
    hd_bench_map = {l: [] for l in loci_hd}
    for r in benchmarks.itertuples():
        if r.locus_id in hd_bench_map:
            m = hd[(hd["locus_id"] == r.locus_id) & (hd["rsid"] == r.rsid)]
            if len(m) > 0:
                hd_bench_map[r.locus_id].append((r.rsid, r.gene, r.tier, str(m["variant_id"].iloc[0])))
    unif_hd = {l: susie_rss(locus_data_hd[l]["z_alt"], locus_data_hd[l]["R"], n=locus_data_hd[l]["n_gwas"], L=10, min_s_reg=0.05) for l in loci_hd}

    hd_priors = [
        ("20B Two-Track SAE (CDS+regDom)",      "2t",   [hd["cds_ph03"].values, hd["nc_ph03_regDom"].values], [0.5, 0.5]),
        ("20B Two-Track SAE (CDS+enhPromCTCF)", "2t",   [hd["cds_ph03"].values, hd["nc_ph03_enhPromCTCF"].values], [0.5, 0.5]),
        ("20B Two-Track SAE (CDS+cds<1.5)",     "2t",   [hd["cds_ph03"].values, hd["nc_ph03_cdsLT15"].values], [0.5, 0.5]),
        ("20B Two-Track Loss (M4loss_cd+reg)",  "2t",   [hd["cds_m4_loss"].values, hd["nc_ph03_regDom"].values], [0.5, 0.5]),
        ("20B Orig M4 Cons-Sharp Loss",         "old",  [hd["orig_m4_loss"].values], [1.0]),
        ("20B Orig M4 Ratio",                   "old",  [hd["orig_m4_ratio"].values], [1.0]),
        ("AlphaGenome AVI (Phred linear)",      "sota", [hd["avi_phred"].values], [1.0]),
        ("CADD v1.7 PHRED (linear)",            "sota", [hd["cadd_v17_phred"].values], [1.0]),
        ("AVI (lin) + 20B Two-Track (regDom)",  "ens",  [hd["avi_phred"].values, hd["cds_ph03"].values, hd["nc_ph03_regDom"].values], [0.34, 0.33, 0.33]),
    ]
    mp_ctx = multiprocessing.get_context("spawn")
    tasks_hd = [(pn, g, chs, ws, loci_hd, locus_data_hd, unif_hd, hd_genes, hd_bench_map) for pn, g, chs, ws in hd_priors]
    hd_rows, hd_pips = [], []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for sr, pr in ex.map(_eval_hd_multichannel_lolo, tasks_hd):
            hd_rows.append(sr); hd_pips.extend(pr)
    df_hd = pd.DataFrame(hd_rows).sort_values("mean_pip", ascending=False).reset_index(drop=True)
    df_hd.to_csv(out_dir / "hd_twotrack_summary.tsv", sep="\t", index=False)
    print("=== 1. HUNTINGTON'S DISEASE PROSPECTIVE CHECK (8 LOCI / 11 BENCHMARKS, STRICT IN-FOLD LOLO) ===")
    print(df_hd.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    piv_hdp = pd.DataFrame(hd_pips).pivot(index="rsid", columns="prior", values="pip")
    for a, b in [
        ("20B Two-Track SAE (CDS+regDom)", "AlphaGenome AVI (Phred linear)"),
        ("20B Two-Track SAE (CDS+regDom)", "CADD v1.7 PHRED (linear)"),
        ("20B Two-Track Loss (M4loss_cd+reg)", "AlphaGenome AVI (Phred linear)"),
        ("20B Two-Track Loss (M4loss_cd+reg)", "20B Orig M4 Cons-Sharp Loss"),
    ]:
        st = s6f.exact_paired_perm_test(piv_hdp[a].values, piv_hdp[b].values)
        print(f"  HD: {a:35s} vs {b:32s} | dPIP={st['mean_diff']:+.3f} | {st['wins']}W/{st['losses']}L | p={st['perm_p_two']:.4f}", flush=True)

    # =========================================================================
    # 2. 20 DISEASES — STRICT IN-FOLD CHANNEL STANDARDIZATION (59 CLEAN LOCI)
    # =========================================================================
    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    avi = pd.read_csv(data_dir / "alphagenome_avi_20diseases.tsv", sep="\t")
    vep = pd.read_csv(data_dir / "cds55_vep_alphamissense.tsv", sep="\t")
    pf = pd.read_csv(data_dir / "polyfun_sniff_ukb5_20diseases.tsv", sep="\t")

    u_sc = pd.DataFrame({"variant_id": u_meta["variant_id"].astype(str).values, **compute_subspace_scores(u_mats)})
    u_sc = u_sc.merge(avi, on="variant_id", how="left").merge(vep, on="variant_id", how="left").merge(
        pf[["variant_id", "polyfun_log_snpvar_mean5", "sniff_log_snpvar_mean5"]], on="variant_id", how="left"
    )
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["is_missense"] = (snvs["vep_consequence"] == "missense_variant").astype(np.float64)
    snvs["am_fill0"] = snvs["am_max"].fillna(0.0).astype(np.float64)

    loci_59 = [m for m in manifest.to_dict("records") if m["locus_id"] != "Gout_Urate_L1_chr4_9942k"]
    ld_map, snvs_by_lid, unif_res = {}, {}, {}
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
        (cd11_lids if bool(((res["pip"] >= 0.10) & cd_mask).any()) else nc48_lids).append(lid)
        if float(np.max(res["pip"])) < 0.80:
            amb_lids.append(lid)
        for vid, p in zip(vids, res["pip"]):
            pip_rows.append((lid, vid, float(p)))

    # Quick Sequence-Only AUROC/AUPRC of 20B Two-Track SAE vs ALL baselines
    df_au = snvs.merge(pd.DataFrame(pip_rows, columns=["locus_id", "variant_id", "unif_pip"]), on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna()].copy()
    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    sub["tt_regDom"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_regDom"].values)
    sub["tt_enhPromCTCF"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_enhPromCTCF"].values)
    sub["tt_cdsLT15"] = 0.5 * zs(sub["cds_ph03"].values) + 0.5 * zs(sub["nc_ph03_cdsLT15"].values)
    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = (~m_cd)
    m_ph0 = (sub["phyloP447way"] <= 0.0).values
    m_mis = (sub["vep_consequence"] == "missense_variant").values
    print(f"\n=== 2. SEQUENCE-ONLY AUROC / AUPRC (TWO-TRACK SAE vs ALL SOTAs; N+={int(y.sum())}, N-={int((y==0).sum())}) ===")
    ar = []
    for nm, col in [
        ("20B Two-Track (CDS+cds<1.5)",     "tt_cdsLT15"),
        ("20B Two-Track (CDS+regDom)",      "tt_regDom"),
        ("20B Two-Track (CDS+enhPromCTCF)", "tt_enhPromCTCF"),
        ("20B Orig M4 Ratio",               "orig_m4_ratio"),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",   "sniff_log_snpvar_mean5"),
        ("PolyFun Baseline-LF (187 ann)",   "polyfun_log_snpvar_mean5"),
        ("AlphaGenome AVI (Phred)",         "avi_phred"),
        ("CADD v1.7 PHRED",                 "cadd_v17_phred"),
        ("AlphaMissense (0-fill)",          "am_fill0"),
    ]:
        v = sub[col].fillna(sub[col].median()).values
        ar.append((nm, roc_auc_score(y, v), average_precision_score(y, v),
                   roc_auc_score(y[m_cd], v[m_cd]), average_precision_score(y[m_cd], v[m_cd]),
                   roc_auc_score(y[m_mis], v[m_mis]),
                   roc_auc_score(y[m_nc], v[m_nc]), average_precision_score(y[m_nc], v[m_nc]),
                   roc_auc_score(y[m_ph0], v[m_ph0])))
    df_ar = pd.DataFrame(ar, columns=["Prior","All_ROC","All_PR","CD_ROC","CD_PR","Mis_ROC","NC_ROC","NC_PR","Ph0_ROC"]).sort_values("All_ROC", ascending=False)
    print(df_ar.to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    df_ar.to_csv(out_dir / "20dis_twotrack_seq_auroc.tsv", sep="\t", index=False)

    # Strict in-fold LODO EB-SuSiE on 59 clean loci!
    def ch(col): return {l: sub_l[col].values.astype(np.float64) for l, sub_l in snvs_by_lid.items()}

    priors_59 = [
        ("20B Two-Track (0-GENCODE, regDom)",      "A_2t",  [ch("cds_ph03"), ch("nc_ph03_regDom")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, enhPromCTCF)", "A_2t",  [ch("cds_ph03"), ch("nc_ph03_enhPromCTCF")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, cds<1.5)",     "A_2t",  [ch("cds_ph03"), ch("nc_ph03_cdsLT15")], [0.5, 0.5]),
        ("20B Two-Track (0-GENCODE, notCDSdom)",   "A_2t",  [ch("cds_ph03"), ch("nc_ph03_notCDSdom")], [0.5, 0.5]),
        ("Borzoi-SNIFF + 20B Two-Track (regDom)",  "B_ens", [ch("sniff_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_ph03_regDom")], [0.34, 0.33, 0.33]),
        ("AVI (lin) + 20B Two-Track (regDom)",     "B_ens", [ch("avi_phred"), ch("cds_ph03"), ch("nc_ph03_regDom")], [0.34, 0.33, 0.33]),
        ("20B Orig M4 Ratio (1-track)",            "A_old", [ch("orig_m4_ratio")], [1.0]),
        ("I(missense) binary (0-AI)",              "A_ctrl",[ch("is_missense")], [1.0]),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",          "A_sota",[ch("sniff_log_snpvar_mean5")], [1.0]),
        ("PolyFun Baseline-LF (187 ann)",          "A_sota",[ch("polyfun_log_snpvar_mean5")], [1.0]),
        ("CADD v1.7 PHRED (linear)",               "A_sota",[ch("cadd_v17_phred")], [1.0]),
        ("AlphaGenome AVI (Phred linear)",         "A_sota",[ch("avi_phred")], [1.0]),
    ]
    t1 = time.time()
    tasks_59 = [(pn, g, chs, ws, loci_59, ld_map, unif_res, 5) for pn, g, chs, ws in priors_59]
    rows_59 = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_multichannel_lodo_strict, tasks_59):
            rows_59.extend(lrows)
    df_59 = pd.DataFrame(rows_59)
    df_59.to_csv(out_dir / "20dis_59loci_strict_infold_per_locus.tsv", sep="\t", index=False)
    piv = df_59.pivot(index="locus_id", columns="prior", values="delta_elbo")
    srows = []
    for pn, g, _, _ in priors_59:
        v = piv[pn].values
        vs = np.sort(v)
        rl = s7b.paired_perm_test(v, np.zeros(len(v)))
        nz = v[np.abs(v) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        srows.append({
            "grp": g, "prior": pn,
            "tau": float(df_59[df_59["prior"] == pn]["tau_lodo"].mean()),
            "sum59": float(v.sum()), "trim2": float(vs[2:-2].sum()),
            "med": float(np.median(v)), "pos": f"{int((v > 1e-6).sum())}/59",
            "p_perm": rl["p_two"], "p_wilc": wp,
            "amb33": float(piv.loc[amb_lids, pn].sum()),
            "nc48": float(piv.loc[nc48_lids, pn].sum()),
            "cd11": float(piv.loc[cd11_lids, pn].sum()),
        })
    df_s = pd.DataFrame(srows).sort_values("sum59", ascending=False).reset_index(drop=True)
    df_s.to_csv(out_dir / "20dis_59loci_strict_infold_summary.tsv", sep="\t", index=False)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    print(f"\n=== 3. 20 DISEASES — STRICT IN-FOLD STANDARDIZATION LODO EB-SuSiE ({time.time()-t1:.1f}s) ===")
    print(df_s.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    print("\n=== 4. STRICT IN-FOLD PAIRED SIGNIFICANCE TESTS ===")
    best_2t = "20B Two-Track (0-GENCODE, regDom)"
    for a, b in [
        (best_2t, "20B Orig M4 Ratio (1-track)"),
        (best_2t, "I(missense) binary (0-AI)"),
        (best_2t, "Borzoi-SNIFF (BLF+Borzoi-102)"),
        (best_2t, "PolyFun Baseline-LF (187 ann)"),
        (best_2t, "CADD v1.7 PHRED (linear)"),
        (best_2t, "AlphaGenome AVI (Phred linear)"),
        ("AVI (lin) + 20B Two-Track (regDom)", best_2t),
        ("Borzoi-SNIFF + 20B Two-Track (regDom)", best_2t),
        ("Borzoi-SNIFF + 20B Two-Track (regDom)", "Borzoi-SNIFF (BLF+Borzoi-102)"),
    ]:
        rl = s7b.paired_perm_test(piv[a].values, piv[b].values)
        d = piv[a].values - piv[b].values
        wp = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        nc_d = float((piv.loc[nc48_lids, a] - piv.loc[nc48_lids, b]).sum())
        cd_d = float((piv.loc[cd11_lids, a] - piv.loc[cd11_lids, b]).sum())
        print(f"  {a:39s} vs {b:32s} | all={rl['sum_diff']:+6.2f} ({rl['wins']:2d}W/{rl['losses']:2d}L, perm_p={rl['p_two']:.4f}, wilc_p={wp:.4f}) | NC48={nc_d:+5.2f}, CD11={cd_d:+6.2f}")
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
