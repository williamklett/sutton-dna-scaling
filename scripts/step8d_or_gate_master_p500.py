"""Step 8D (Local): Unified Master Table & Publication Chart for Prospective 494-Locus Replication.

Computes strict 5-fold disease-disjoint in-fold LODO EB-SuSiE (exact same folds, tau grid, s_reg,
and clipping as Step 8C) for:
  - [PREREG L35]  20B NC DHS*Ph+ (cds<1.5 only)  (pre-registered standalone in FROZEN_PREREG_CONFIG.json line 35)
  - [POST-HOC]    20B Bayes-OR (CDS+DHS*Ph+, w_cd=0.05)  (exact Bayesian mixture prior)
  - [POST-HOC]    20B Linear-AND (CDS+DHS*Ph+, 50/50)    (exact AND-vs-OR ablation on same two tracks)
  - [POST-HOC]    PolyFun BLF + 20B Bayes-OR(0.05)
  - [POST-HOC]    Borzoi-SNIFF + 20B Bayes-OR(0.05)
  - [POST-HOC]    AlphaGenome AVI (lin) + 20B Bayes-OR(0.05)
  - [POST-HOC]    CADD v1.7 (lin) + 20B Bayes-OR(0.05)
  - [POST-HOC]    PolyFun BLF + 20B NC DHS*Ph+

Merges bit-identically with Step 8C saved per-locus baselines (`part2_p500_per_locus.tsv`), computes
exact 2,000-resample locus-cluster bootstrap AUROC/AUPRC + paired permutation & Wilcoxon ELBO p-values,
saves `or_gate_master_table_p500.tsv`, and renders a publication-grade multi-panel chart
`or_gate_prospective494_chart.png`.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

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
    }


def _eval_spec_lodo_p500(task):
    """100% strict in-fold channel standardization (including Bayes-OR inside each training fold)
    and 5-fold disease-disjoint LODO EB-SuSiE — bit-identical protocol to Step 8C."""
    warnings.filterwarnings("ignore")
    pname, grp, mode, payload, loci_meta, ld_map, unif_res = task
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

        def fit_stat(ch_dict):
            tr_v = np.concatenate([ch_dict[l] for l in train_lids])
            return float(np.nanmean(tr_v)), float(np.nanstd(tr_v)) + 1e-8

        def z_of(arr, mu, sd):
            z = (arr - mu) / sd
            return np.where(np.isfinite(z), z, 0.0)

        if mode == "linear":
            chan_list, weights = payload
            ch_stats = [fit_stat(c) for c in chan_list]
            raw_by_lid = {}
            for l in all_lids:
                tot = np.zeros(len(ld_map[l]["vids"]), dtype=np.float64)
                for ch_dict, (mc, sc), wk in zip(chan_list, ch_stats, weights):
                    tot += wk * z_of(ch_dict[l], mc, sc)
                raw_by_lid[l] = tot
        elif mode == "bayes_or":
            cd_ch, nc_ch, w_cd = payload
            mc, sc = fit_stat(cd_ch)
            mn, sn = fit_stat(nc_ch)
            lw_cd, lw_nc = np.log(w_cd), np.log(1.0 - w_cd)
            raw_by_lid = {}
            for l in all_lids:
                zc = np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0)
                zn = np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0)
                raw_by_lid[l] = np.logaddexp(lw_cd + zc, lw_nc + zn)
        elif mode == "blend_base_or":
            base_ch, cd_ch, nc_ch, w_cd, w_base = payload
            mb, sb = fit_stat(base_ch)
            mc, sc = fit_stat(cd_ch)
            mn, sn = fit_stat(nc_ch)
            lw_cd, lw_nc = np.log(w_cd), np.log(1.0 - w_cd)
            or_by_lid = {}
            for l in all_lids:
                zc = np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0)
                zn = np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0)
                or_by_lid[l] = np.logaddexp(lw_cd + zc, lw_nc + zn)
            mo, so = fit_stat(or_by_lid)
            raw_by_lid = {}
            for l in all_lids:
                raw_by_lid[l] = w_base * z_of(base_ch[l], mb, sb) + (1.0 - w_base) * z_of(or_by_lid[l], mo, so)
        else:
            raise ValueError(mode)

        mu_c, sd_c = fit_stat(raw_by_lid)
        z_all = {l: np.clip(z_of(raw_by_lid[l], mu_c, sd_c), -3.0, 5.0) for l in all_lids}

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
    p500 = BASE / "results/prospective_500"
    raw6e = BASE / "results/step6e_20b_raw"
    out_dir = p500 / "eval_prereg"

    manifest = pd.read_csv(p500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(p500 / "prospective500_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(p500 / "stage8_20b_61m_prospective500_sparse.npz")

    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    cds_dom = (enr.argmax(axis=1) == 0).astype(np.float64)
    cds_lt15 = (enr[:, 0] < 1.5).astype(np.float64)
    med_u = w["odd_med_u"]

    A64 = u_mats["loss_w64"] + u_mats["gain_w64"]
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "dense_l2_w64": np.log1p(np.maximum(u_meta["dense_l2_w64"].values.astype(np.float64), 0.0)),
        "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + med_u), 0.0)),
    })
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv", "phylop447_p500.tsv", "cds_vep_alphamissense_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(p500 / fn, sep="\t"), on="variant_id", how="left")
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["is_missense"] = (snvs["vep_consequence"] == "missense_variant").astype(np.float64)
    snvs["am_fill0"] = snvs["am_max"].fillna(0.0).astype(np.float64)
    snvs["avi_phred_gt5"] = np.maximum(snvs["avi_phred"].fillna(0.0) - 5.0, 0.0)

    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid = {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(p500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    t_u = time.time()
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(_fit_unif_one, unif_tasks):
            unif_res[lid] = res
    print(f"[unif] Fitted Uniform SuSiE across 494 loci in {time.time()-t_u:.1f}s", flush=True)

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        pips = unif_res[lid]["pip"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    new_specs = [
        ("20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",      "A_prereg", "linear",        ([ch("nc_dhs_phpos_cdsLT15")], [1.0])),
        ("20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",    "A_or",     "bayes_or",      (ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05)),
        ("20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",   "A_abl",    "linear",        ([ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15")], [0.5, 0.5])),
        ("PolyFun BLF + 20B Bayes-OR [PH]",            "B_ens",    "blend_base_or", (ch("polyfun_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("Borzoi-SNIFF + 20B Bayes-OR [PH]",           "B_ens",    "blend_base_or", (ch("sniff_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("AlphaGenome AVI + 20B Bayes-OR [PH]",        "B_ens",    "blend_base_or", (ch("avi_phred"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("CADD v1.7 + 20B Bayes-OR [PH]",              "B_ens",    "blend_base_or", (ch("cadd_v17_phred"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("PolyFun BLF + 20B NC DHS*Ph+ [PH]",          "B_ens",    "linear",        ([ch("polyfun_log_snpvar_mean5"), ch("nc_dhs_phpos_cdsLT15")], [0.5, 0.5])),
    ]

    print(f"[lodo] Launching single 8-worker wave for {len(new_specs)} priors x 494 loci...", flush=True)
    t_l = time.time()
    tasks = [(pn, g, mode, pl, loci_meta, ld_map, unif_res) for pn, g, mode, pl in new_specs]
    new_rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows, _ in ex.map(_eval_spec_lodo_p500, tasks):
            new_rows.extend(lrows)
            s_raw = sum(r["delta_elbo"] for r in lrows)
            s_win = sum(float(np.clip(r["delta_elbo"], -5.0, 5.0)) for r in lrows)
            print(f"  [done] {pn:44s} | raw={s_raw:+8.2f} | win5={s_win:+7.2f}", flush=True)
    print(f"[lodo] Finished 8-prior wave in {time.time()-t_l:.1f}s", flush=True)

    df_8c = pd.read_csv(out_dir / "part2_p500_per_locus.tsv", sep="\t")
    df_8d = pd.DataFrame(new_rows)
    df_8d.to_csv(out_dir / "step8d_or_gate_per_locus.tsv", sep="\t", index=False)
    df_all = pd.concat([df_8c, df_8d], ignore_index=True)
    piv = df_all.pivot(index="locus_id", columns="prior", values="delta_elbo")

    # Part 1 scores & 2000-resample cluster bootstrap
    df_pip = pd.read_csv(out_dir / "unif_pip_p500.tsv", sep="\t")
    df_au = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna() & df_au["cadd_v17_phred"].notna()].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    z_cd = zs(sub["cds_ph03"].values)
    z_dhs = zs(sub["nc_dhs_phpos_cdsLT15"].values)
    sub["or05"] = np.logaddexp(np.log(0.05) + np.clip(z_cd, -3.0, 8.0), np.log(0.95) + np.clip(z_dhs, -3.0, 5.0))
    sub["lin_dhs"] = 0.5 * z_cd + 0.5 * z_dhs
    sub["pf_or"] = 0.5 * zs(sub["polyfun_log_snpvar_mean5"].values) + 0.5 * zs(sub["or05"].values)
    sub["sn_or"] = 0.5 * zs(sub["sniff_log_snpvar_mean5"].values) + 0.5 * zs(sub["or05"].values)
    sub["avi_or"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["or05"].values)
    sub["cadd_or"] = 0.5 * zs(sub["cadd_v17_phred"].values) + 0.5 * zs(sub["or05"].values)
    sub["pf_dhs"] = 0.5 * zs(sub["polyfun_log_snpvar_mean5"].values) + 0.5 * zs(sub["nc_dhs_phpos_cdsLT15"].values)

    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = ~m_cd
    m_mis = (sub["vep_consequence"] == "missense_variant").values
    lids_sub = sub["locus_id"].values
    uniq_l = np.unique(lids_sub)
    l_idx = [np.where(lids_sub == l)[0] for l in uniq_l]
    rng = np.random.default_rng(42)
    boot_sets = [np.concatenate([l_idx[k] for k in rng.integers(0, len(l_idx), size=len(l_idx))]) for _ in range(2000)]

    # Canonical list for unified master chart & table
    chart_models = [
        ("AlphaGenome AVI + 20B Bayes-OR [PH]",        "avi_or",                   "Combo"),
        ("PolyFun BLF + 20B Bayes-OR [PH]",            "pf_or",                    "Combo"),
        ("Borzoi-SNIFF + 20B Bayes-OR [PH]",           "sn_or",                    "Combo"),
        ("CADD v1.7 + 20B Bayes-OR [PH]",              "cadd_or",                  "Combo"),
        ("PolyFun BLF + 20B NC DHS*Ph+ [PH]",          "pf_dhs",                   "Combo"),
        ("20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",    "or05",                     "Ours (OR)"),
        ("20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",      "nc_dhs_phpos_cdsLT15",     "Ours (PREREG)"),
        ("20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",   "lin_dhs",                  "Ablation"),
        ("20B Dense L2 (no SAE)",                      "dense_l2_w64",             "Ablation"),
        ("AlphaGenome AVI (Phred linear)",             "avi_phred",                "Baseline"),
        ("AlphaGenome AVI (Phred>5 excess)",           "avi_phred_gt5",            "Baseline"),
        ("PolyFun Baseline-LF (187 ann)",              "polyfun_log_snpvar_mean5", "Baseline"),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",              "sniff_log_snpvar_mean5",   "Baseline"),
        ("CADD v1.7 PHRED (linear)",                   "cadd_v17_phred",           "Baseline"),
        ("AlphaMissense (0-fill)",                     "am_fill0",                 "Baseline"),
        ("I(cds_exon) binary (0-AI)",                  "is_cds_exon",              "Baseline"),
        ("I(missense) binary (0-AI)",                  "is_missense",              "Baseline"),
    ]

    all_lids = sorted(piv.index.tolist())
    mrows = []
    for pn, col, cat in chart_models:
        v_el = piv.loc[all_lids, pn].values
        rl = s7b.paired_perm_test(v_el, np.zeros(len(v_el)))
        nz = v_el[np.abs(v_el) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        v_sc = sub[col].fillna(sub[col].median()).values
        roc_all = roc_auc_score(y, v_sc)
        pr_all = average_precision_score(y, v_sc)
        roc_nc = roc_auc_score(y[m_nc], v_sc[m_nc])
        roc_cd = roc_auc_score(y[m_cd], v_sc[m_cd])
        roc_mis = roc_auc_score(y[m_mis], v_sc[m_mis])
        rb = np.array([roc_auc_score(y[ii], v_sc[ii]) for ii in boot_sets])
        p_roc_null = 2.0 * min(float(np.mean(rb <= 0.5)), float(np.mean(rb >= 0.5)))
        se_roc = float(rb.std())
        mrows.append({
            "cat": cat, "model": pn,
            "elbo_all": float(v_el.sum()), "elbo_win5": float(np.clip(v_el, -5.0, 5.0).sum()),
            "elbo_nc": float(piv.loc[nc_lids, pn].sum()), "elbo_cd": float(piv.loc[cd_lids, pn].sum()),
            "p_elbo_perm": rl["p_two"], "p_elbo_wilc": wp,
            "roc_all": roc_all, "roc_se": se_roc, "p_roc_null": p_roc_null,
            "pr_all": pr_all, "roc_nc": roc_nc, "roc_cd": roc_cd, "roc_mis": roc_mis,
        })
    df_m = pd.DataFrame(mrows).sort_values("elbo_all", ascending=False).reset_index(drop=True)
    df_m.to_csv(out_dir / "or_gate_master_table_p500.tsv", sep="\t", index=False)

    print("\n=== UNIFIED 494-LOCUS MASTER TABLE: OR-GATE, BASELINES & COMBINATIONS ===")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 260)
    print(df_m.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) < 1 else f"{x:+.2f}"), flush=True)

    # Head-to-head paired p-values: (1) Bayes-OR vs baselines, (2) Combo vs Baseline
    print("\n=== PAIRED HEAD-TO-HEAD P-VALUES (ELBO perm/wilc across 494 loci + ROC 2000-boot) ===")
    pair_specs = [
        ("20B Bayes-OR vs Linear-AND (same 2 tracks)",  "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]", "lin_dhs"),
        ("20B Bayes-OR vs 20B Dense L2 (no SAE)",       "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "20B Dense L2 (no SAE)",                    "dense_l2_w64"),
        ("20B Bayes-OR vs AlphaGenome AVI (lin)",       "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "AlphaGenome AVI (Phred linear)",           "avi_phred"),
        ("20B Bayes-OR vs PolyFun BLF",                 "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "PolyFun Baseline-LF (187 ann)",            "polyfun_log_snpvar_mean5"),
        ("20B Bayes-OR vs Borzoi-SNIFF",                "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "Borzoi-SNIFF (BLF+Borzoi-102)",            "sniff_log_snpvar_mean5"),
        ("20B Bayes-OR vs CADD v1.7 (lin)",             "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "CADD v1.7 PHRED (linear)",                 "cadd_v17_phred"),
        ("20B Bayes-OR vs AlphaMissense",               "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "AlphaMissense (0-fill)",                   "am_fill0"),
        ("20B Bayes-OR vs I(cds_exon)",                 "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",    "I(cds_exon) binary (0-AI)",                "is_cds_exon"),
        ("Combo: AVI + OR       vs AVI (lin)",          "AlphaGenome AVI + 20B Bayes-OR [PH]",     "avi_or",  "AlphaGenome AVI (Phred linear)",           "avi_phred"),
        ("Combo: PolyFun + OR   vs PolyFun BLF",        "PolyFun BLF + 20B Bayes-OR [PH]",         "pf_or",   "PolyFun Baseline-LF (187 ann)",            "polyfun_log_snpvar_mean5"),
        ("Combo: SNIFF + OR     vs Borzoi-SNIFF",       "Borzoi-SNIFF + 20B Bayes-OR [PH]",        "sn_or",   "Borzoi-SNIFF (BLF+Borzoi-102)",            "sniff_log_snpvar_mean5"),
        ("Combo: CADD + OR      vs CADD v1.7",          "CADD v1.7 + 20B Bayes-OR [PH]",           "cadd_or", "CADD v1.7 PHRED (linear)",                 "cadd_v17_phred"),
        ("Combo: PolyFun + DHS  vs PolyFun BLF",        "PolyFun BLF + 20B NC DHS*Ph+ [PH]",       "pf_dhs",  "PolyFun Baseline-LF (187 ann)",            "polyfun_log_snpvar_mean5"),
    ]
    hrows = []
    for desc, pa, ca, pb, cb in pair_specs:
        ea, eb = piv.loc[all_lids, pa].values, piv.loc[all_lids, pb].values
        rl = s7b.paired_perm_test(ea, eb)
        d = ea - eb
        nz = d[np.abs(d) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        va, vb = sub[ca].fillna(sub[ca].median()).values, sub[cb].fillna(sub[cb].median()).values
        dr0 = roc_auc_score(y, va) - roc_auc_score(y, vb)
        dr_b = np.array([roc_auc_score(y[ii], va[ii]) - roc_auc_score(y[ii], vb[ii]) for ii in boot_sets])
        p_roc = 2.0 * min(float(np.mean(dr_b <= 0)), float(np.mean(dr_b >= 0)))
        hrows.append({
            "comparison": desc, "dELBO": rl["sum_diff"], "W": rl["wins"], "L": rl["losses"],
            "p_elbo_perm": rl["p_two"], "p_elbo_wilc": wp,
            "dELBO_nc": float((piv.loc[nc_lids, pa] - piv.loc[nc_lids, pb]).sum()),
            "dELBO_cd": float((piv.loc[cd_lids, pa] - piv.loc[cd_lids, pb]).sum()),
            "dROC": dr0, "p_roc": p_roc,
        })
        print(
            f"  {desc:44s} | dELBO={rl['sum_diff']:+7.2f} (NC={hrows[-1]['dELBO_nc']:+6.2f}, CD={hrows[-1]['dELBO_cd']:+6.2f}, p_perm={rl['p_two']:.4f}, p_wilc={wp:.4f}) | dROC={dr0:+.4f} (p={p_roc:.4f})",
            flush=True,
        )
    df_h = pd.DataFrame(hrows)
    df_h.to_csv(out_dir / "or_gate_head_to_head_p500.tsv", sep="\t", index=False)

    # Render clean publication-quality chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Keep concise, clean display labels
    label_map = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]":      "AVI + 20B Bayes-OR*",
        "PolyFun BLF + 20B Bayes-OR [PH]":          "PolyFun + 20B Bayes-OR*",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":         "Borzoi-SNIFF + 20B Bayes-OR*",
        "CADD v1.7 + 20B Bayes-OR [PH]":            "CADD v1.7 + 20B Bayes-OR*",
        "PolyFun BLF + 20B NC DHS*Ph+ [PH]":        "PolyFun + 20B NC DHS*Ph+*",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]":  "20B Bayes-OR (CDS+DHS*Ph+)*",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]":    "20B NC DHS*Ph+ [PREREG]",
        "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]": "20B Linear-AND (ablation)*",
        "20B Dense L2 (no SAE)":                    "20B Dense L2 (no SAE)",
        "AlphaGenome AVI (Phred linear)":           "AlphaGenome AVI (lin)",
        "AlphaGenome AVI (Phred>5 excess)":         "AlphaGenome AVI (>5)",
        "PolyFun Baseline-LF (187 ann)":            "PolyFun Baseline-LF (187)",
        "Borzoi-SNIFF (BLF+Borzoi-102)":            "Borzoi-SNIFF",
        "CADD v1.7 PHRED (linear)":                 "CADD v1.7",
        "AlphaMissense (0-fill)":                   "AlphaMissense",
        "I(cds_exon) binary (0-AI)":                "I(cds_exon) binary",
        "I(missense) binary (0-AI)":                "I(missense) binary",
    }
    keep_order = [
        "PolyFun BLF + 20B Bayes-OR [PH]",
        "AlphaGenome AVI + 20B Bayes-OR [PH]",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]",
        "CADD v1.7 + 20B Bayes-OR [PH]",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",
        "AlphaGenome AVI (Phred linear)",
        "PolyFun Baseline-LF (187 ann)",
        "Borzoi-SNIFF (BLF+Borzoi-102)",
        "CADD v1.7 PHRED (linear)",
        "I(cds_exon) binary (0-AI)",
        "AlphaMissense (0-fill)",
        "I(missense) binary (0-AI)",
        "20B Dense L2 (no SAE)",
    ]
    df_p = df_m.set_index("model").loc[keep_order].reset_index()
    # Sort within groups: Combos by ELBO desc, Ours, Baselines by ELBO desc
    g_combos = df_p[df_p["cat"] == "Combo"].sort_values("elbo_all", ascending=False)
    g_ours = df_p[df_p["cat"].isin(["Ours (OR)", "Ours (PREREG)"])]
    g_base = df_p[df_p["cat"].isin(["Baseline", "Ablation"])].sort_values("elbo_all", ascending=False)
    df_p = pd.concat([g_combos, g_ours, g_base], ignore_index=True)

    cat_color = {
        "Combo": "#0f766e",
        "Ours (OR)": "#2563eb",
        "Ours (PREREG)": "#60a5fa",
        "Baseline": "#64748b",
        "Ablation": "#cbd5e1",
    }
    def fmt_p(p):
        if p < 0.0005: return "p<5e-4"
        if p < 0.001:  return "p<1e-3"
        if p < 0.01:   return f"p={p:.3f}"
        return f"p={p:.2f}"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 8.2), sharey=True, gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.08})
    y_pos = np.arange(len(df_p))[::-1]
    colors = [cat_color[c] for c in df_p["cat"]]
    labels = [label_map[m] for m in df_p["model"]]

    # Panel 1: Strict 5-Fold LODO EB-SuSiE Delta-ELBO (494 prospective loci)
    bars1 = ax1.barh(y_pos, df_p["elbo_all"].values, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.68)
    ax1.axvline(0.0, color="#0f172a", linewidth=0.9)
    ax1.axhline(y_pos[len(g_combos) - 1] - 0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax1.axhline(y_pos[len(g_combos) + len(g_ours) - 1] - 0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
    max_el = max(df_p["elbo_all"].max(), 50.0)
    ax1.set_xlim(-3.0, max_el + 24.0)
    for y_i, row in zip(y_pos, df_p.itertuples()):
        txt = f"{row.elbo_all:+.1f}  (NC {row.elbo_nc:+.1f} | CD {row.elbo_cd:+.1f}, {fmt_p(row.p_elbo_perm)})"
        ax1.text(max(row.elbo_all, 0.0) + 0.8, y_i, txt, va="center", ha="left", fontsize=8.3, color="#0f172a",
                 fontweight="bold" if row.cat in ("Ours (OR)", "Combo") else "normal")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    for tick, cat in zip(ax1.get_yticklabels(), df_p["cat"]):
        if cat in ("Ours (OR)", "Combo"):
            tick.set_fontweight("bold")
    ax1.set_xlabel("Held-Out 5-Fold LODO EB-SuSiE ΔELBO (494 Prospective Loci, 29 Diseases)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Fine-Mapping ΔELBO (0 Mode Jumps)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Sequence-Only AUROC (324 / 18,389 prospective SNVs, 0 GWAS)
    ax2.barh(y_pos, df_p["roc_all"].values - 0.5, left=0.5, color=colors, edgecolor="#1e293b", linewidth=0.6, height=0.68)
    ax2.errorbar(df_p["roc_all"].values, y_pos, xerr=1.96 * df_p["roc_se"].values, fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.5)
    ax2.axvline(0.5, color="#0f172a", linewidth=0.9)
    ax2.axhline(y_pos[len(g_combos) - 1] - 0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax2.axhline(y_pos[len(g_combos) + len(g_ours) - 1] - 0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
    ax2.set_xlim(0.47, 0.725)

    # Map combo boost p-values for clean annotation
    h_map = df_h.set_index("comparison").to_dict("index")
    combo_p_key = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]": "Combo: AVI + OR       vs AVI (lin)",
        "PolyFun BLF + 20B Bayes-OR [PH]":     "Combo: PolyFun + OR   vs PolyFun BLF",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]":    "Combo: SNIFF + OR     vs Borzoi-SNIFF",
        "CADD v1.7 + 20B Bayes-OR [PH]":       "Combo: CADD + OR      vs CADD v1.7",
    }
    for y_i, row in zip(y_pos, df_p.itertuples()):
        if row.model in combo_p_key:
            hr = h_map[combo_p_key[row.model]]
            txt = f"{row.roc_all:.3f} (Δ{hr['dROC']:+.3f}, {fmt_p(hr['p_roc'])})"
        else:
            txt = f"{row.roc_all:.3f} (NC {row.roc_nc:.3f} | CD {row.roc_cd:.3f})"
        x_t = max(row.roc_all + 1.96 * row.roc_se, row.roc_all) + 0.004
        ax2.text(x_t, y_i, txt, va="center", ha="left", fontsize=8.2, color="#0f172a",
                 fontweight="bold" if row.cat in ("Ours (OR)", "Combo") else "normal")
    ax2.set_xlabel("Sequence-Only AUROC (324/18,389 Prospective SNVs, 95% Locus-Cluster Bootstrap CI)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Sequence-Only AUROC & Orthogonality Gain", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", alpha=0.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Evo 2 20B 61M SAE (Bayes-OR Two-Track) vs Published Baselines & Combinations — 494 Prospective Even-Chr Loci",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "* [POST-HOC combination of pre-registered coding (CDS Ph03) + non-coding (DHS*Ph+, FROZEN_PREREG line 35) subspaces; w_cd=0.05]. "
        "Panel A p-values = paired permutation vs Uniform SuSiE (494 loci). Panel B combo ΔROC p-values = 2,000-resample locus-cluster bootstrap vs baseline alone.",
        ha="center", fontsize=8.3, color="#334155",
    )
    plt.tight_layout(rect=[0.0, 0.035, 1.0, 0.94])
    chart_path = out_dir / "or_gate_prospective494_chart.png"
    fig.savefig(chart_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[chart] Saved {chart_path}", flush=True)
    print(f"Total Step 8D runtime: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
