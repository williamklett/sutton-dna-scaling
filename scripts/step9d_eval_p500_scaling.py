"""Step 9D (Local): Bit-Identical Prospective 494-Locus Disease Fine-Mapping Scaling Law Evaluator.

Compares every completed scaling model (Evo 2 1B_base, 7B_base, 7B, NT-v2 50M/100M/250M/500M)
against Evo 2 20B/40B and external baselines (AlphaGenome AVI, PolyFun BLF, Borzoi-SNIFF, CADD v1.7)
across BOTH:
  Part 1: Zero-Shot Sequence-Only Ranking (AUROC All / NC / DistNC / NC Ph<=0 / CD / Mis & AUPRC All)
          using 2,000-resample locus-cluster bootstrap.
  Part 2: Strict 5-Fold Disease-Disjoint LODO EB-SuSiE (Delta-ELBO All / Win5 / NC / CD)
          with bit-identical folds, tau grid, s_reg, and clipping to step8d_or_gate_master_p500.py!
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
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step8d_or_gate_master_p500 as s8d

MODEL_ORDER = [
    ("ntv2_50m",          "NT-v2 50M"),
    ("ntv2_100m",         "NT-v2 100M"),
    ("ntv2_250m",         "NT-v2 250M"),
    ("ntv2_500m",         "NT-v2 500M"),
    ("ntv1_2500m",        "NT-v1 2.5B"),
    ("ntv1_2500m_1000g",  "NT-v1 2.5B-1000g"),
    ("generator_1.2b",    "GENERator 1.2B"),
    ("generator_3b",      "GENERator 3B"),
    ("carbon_500m",       "Carbon 500M"),
    ("carbon_3b",         "Carbon 3B"),
    ("carbon_8b",         "Carbon 8B"),
    ("hyenadna_large_1m", "HyenaDNA-1M"),
    ("evo2_1b_base",      "Evo 2 1B_base"),
    ("evo2_7b_base",      "Evo 2 7B_base"),
    ("evo2_7b",           "Evo 2 7B"),
]


def boot_diff_clusters(sA, sB, y, boot_sets):
    d_roc = float(roc_auc_score(y, sA) - roc_auc_score(y, sB))
    d_pr = float(average_precision_score(y, sA) - average_precision_score(y, sB))
    b_roc = np.array([roc_auc_score(y[ii], sA[ii]) - roc_auc_score(y[ii], sB[ii]) for ii in boot_sets])
    b_pr = np.array([average_precision_score(y[ii], sA[ii]) - average_precision_score(y[ii], sB[ii]) for ii in boot_sets])
    p_roc = float(2.0 * min(np.mean(b_roc <= 0), np.mean(b_roc >= 0)))
    p_pr = float(2.0 * min(np.mean(b_pr <= 0), np.mean(b_pr >= 0)))
    return d_roc, p_roc, d_pr, p_pr


def main():
    t0 = time.time()
    p500 = BASE / "results/prospective_500"
    raw6e = BASE / "results/step6e_20b_raw"
    out_dir = BASE / "results/scaling_law"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval8 = p500 / "eval_prereg"

    # 1. Load prospective 494-locus manifest, annotations, baselines, and 20B/40B scores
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
        "m20b_dense_l2_w64": np.log1p(np.maximum(u_meta["dense_l2_w64"].values.astype(np.float64), 0.0)),
        "m20b_cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
        "m20b_nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + med_u), 0.0)),
    })
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv", "phylop447_p500.tsv", "cds_vep_alphamissense_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(p500 / fn, sep="\t"), on="variant_id", how="left")

    # Merge every available scaling model's p500_scores.tsv
    avail = []
    for tag, label in MODEL_ORDER:
        p_tsv = out_dir / tag / "p500_scores.tsv"
        if p_tsv.exists():
            dm = pd.read_csv(p_tsv, sep="\t")
            keep = ["variant_id", "cds_ph03", "nc_dhs_phpos_cdsLT15", "dense_l2_w64", "sae_ref_l0"]
            dm = dm[keep].rename(columns={c: f"{tag}_{c}" for c in keep if c != "variant_id"})
            u_sc = u_sc.merge(dm, on="variant_id", how="left")
            avail.append((tag, label))
            print(f"[loaded] {label} ({tag}): n={len(dm):,}, mean_L0={dm[f'{tag}_sae_ref_l0'].mean():.2f}", flush=True)

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")

    # 2. Load LD matrices & Uniform SuSiE (cached/fast)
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
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(s8d._fit_unif_one, unif_tasks):
            unif_res[lid] = res
    print(f"[unif] Uniform SuSiE across 494 loci ready in {time.time()-t0:.1f}s", flush=True)

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        pips = unif_res[lid]["pip"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    # 3. Run strict 5-fold LODO EB-SuSiE ONLY for priors not already cached in p500_scaling_lodo_per_locus.tsv
    cache_path = out_dir / "p500_scaling_lodo_per_locus.tsv"
    df_cached = pd.read_csv(cache_path, sep="\t") if cache_path.exists() else pd.DataFrame()
    cached_priors = set(df_cached["prior"].unique()) if len(df_cached) > 0 else set()

    specs = []
    for tag, label in avail:
        for pn, mode, pl in [
            (f"{label} — SUTTON (65K SAE)",         "bayes_or", (ch(f"{tag}_cds_ph03"), ch(f"{tag}_nc_dhs_phpos_cdsLT15"), 0.05)),
            (f"{label} — NC DHS*Ph+ (prereg SAE)",  "linear",   ([ch(f"{tag}_nc_dhs_phpos_cdsLT15")], [1.0])),
            (f"{label} — Linear-AND (SAE)",         "linear",   ([ch(f"{tag}_cds_ph03"), ch(f"{tag}_nc_dhs_phpos_cdsLT15")], [0.5, 0.5])),
            (f"{label} — Dense L2 (no SAE)",        "linear",   ([ch(f"{tag}_dense_l2_w64")], [1.0])),
        ]:
            if pn not in cached_priors:
                specs.append((pn, tag, mode, pl))

    if specs:
        t_l = time.time()
        tasks = [(pn, g, mode, pl, loci_meta, ld_map, unif_res) for pn, g, mode, pl in specs]
        new_rows = []
        with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
            for pn, lrows, _ in ex.map(s8d._eval_spec_lodo_p500, tasks):
                new_rows.extend(lrows)
                s_raw = sum(r["delta_elbo"] for r in lrows)
                s_win = sum(float(np.clip(r["delta_elbo"], -5.0, 5.0)) for r in lrows)
                print(f"  [lodo] {pn:42s} | raw={s_raw:+8.2f} | win5={s_win:+7.2f}", flush=True)
        print(f"[lodo] Done {len(specs)} new priors in {time.time()-t_l:.1f}s", flush=True)
        df_new = pd.concat([df_cached, pd.DataFrame(new_rows)], ignore_index=True) if len(df_cached) > 0 else pd.DataFrame(new_rows)
        df_new.to_csv(cache_path, sep="\t", index=False)
    else:
        df_new = df_cached
        print(f"[lodo] Reused cached LODO results for {len(cached_priors)} priors from {cache_path.name}", flush=True)

    # Merge saved 20B/40B + external baseline LODO results from step8c & step8d (bit-identical folds/unif!)
    df_8c = pd.read_csv(eval8 / "part2_p500_per_locus.tsv", sep="\t")
    df_8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    df_all = pd.concat([df_8c, df_8d, df_new], ignore_index=True)
    piv = df_all.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())

    # 4. Part 1 Sequence-Only Ranking (bit-identical subset & 2,000-resample locus-cluster bootstrap to step8d!)
    df_pip = pd.read_csv(eval8 / "unif_pip_p500.tsv", sep="\t")
    df_au = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    sub = df_au[
        ((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05))
        & df_au["polyfun_log_snpvar_mean5"].notna()
        & df_au["avi_phred"].notna()
        & df_au["cadd_v17_phred"].notna()
    ].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)

    # Build SUTTON & Linear-AND scores on sub (matching step8d L268-L271)
    for prefix in ["m20b"] + [tag for tag, _ in avail]:
        zc = zs(sub[f"{prefix}_cds_ph03"].values)
        zn = zs(sub[f"{prefix}_nc_dhs_phpos_cdsLT15"].values)
        sub[f"{prefix}_sutton"] = np.logaddexp(np.log(0.05) + np.clip(zc, -3.0, 8.0), np.log(0.95) + np.clip(zn, -3.0, 5.0))
        sub[f"{prefix}_lin_and"] = 0.5 * zc + 0.5 * zn

    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = ~m_cd
    m_dist_nc = m_nc & (sub["tss_dist"].fillna(0).abs().values > 10000)
    m_nc_ph0 = m_nc & (sub["phyloP447way"].fillna(99.0).values <= 0.0)
    m_mis = (sub["vep_consequence"] == "missense_variant").values

    lids_sub = sub["locus_id"].values
    uniq_l = np.unique(lids_sub)
    l_idx = [np.where(lids_sub == l)[0] for l in uniq_l]
    rng = np.random.default_rng(42)
    boot_sets = [np.concatenate([l_idx[k] for k in rng.integers(0, len(l_idx), size=len(l_idx))]) for _ in range(2000)]

    # Assemble summary rows
    model_rows_spec = []
    for tag, label in avail:
        model_rows_spec.extend([
            (f"{label} — SUTTON (65K SAE)",        f"{tag}_sutton",               f"{label} — SUTTON (65K SAE)"),
            (f"{label} — NC DHS*Ph+ (prereg SAE)", f"{tag}_nc_dhs_phpos_cdsLT15", f"{label} — NC DHS*Ph+ (prereg SAE)"),
            (f"{label} — Linear-AND (SAE)",        f"{tag}_lin_and",              f"{label} — Linear-AND (SAE)"),
            (f"{label} — Dense L2 (no SAE)",       f"{tag}_dense_l2_w64",         f"{label} — Dense L2 (no SAE)"),
        ])
    model_rows_spec.extend([
        ("Evo 2 20B/40B — SUTTON (65K SAE)",        "m20b_sutton",                "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]"),
        ("Evo 2 20B/40B — NC DHS*Ph+ (prereg SAE)", "m20b_nc_dhs_phpos_cdsLT15",  "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]"),
        ("Evo 2 20B/40B — Linear-AND (SAE)",        "m20b_lin_and",               "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]"),
        ("Evo 2 20B/40B — Dense L2 (no SAE)",       "m20b_dense_l2_w64",          "20B Dense L2 (no SAE)"),
        ("AlphaGenome AVI (Phred linear)",          "avi_phred",                  "AlphaGenome AVI (Phred linear)"),
        ("PolyFun Baseline-LF (187 ann)",           "polyfun_log_snpvar_mean5",   "PolyFun Baseline-LF (187 ann)"),
        ("Borzoi-SNIFF (BLF+Borzoi-102)",           "sniff_log_snpvar_mean5",     "Borzoi-SNIFF (BLF+Borzoi-102)"),
        ("CADD v1.7 PHRED (linear)",                "cadd_v17_phred",             "CADD v1.7 PHRED (linear)"),
    ])

    summary = []
    for disp, scol, lcol in model_rows_spec:
        v_el = piv.loc[all_lids, lcol].values
        rl = s7b.paired_perm_test(v_el, np.zeros(len(v_el)))
        v_sc = sub[scol].fillna(sub[scol].median()).values
        summary.append({
            "Model": disp,
            "ELBO_All": float(v_el.sum()),
            "ELBO_Win5": float(np.clip(v_el, -5.0, 5.0).sum()),
            "ELBO_NC": float(piv.loc[nc_lids, lcol].sum()),
            "ELBO_CD": float(piv.loc[cd_lids, lcol].sum()),
            "p_ELBO": rl["p_two"],
            "ROC_All": roc_auc_score(y, v_sc),
            "PR_All": average_precision_score(y, v_sc),
            "ROC_NC": roc_auc_score(y[m_nc], v_sc[m_nc]),
            "ROC_DistNC": roc_auc_score(y[m_dist_nc], v_sc[m_dist_nc]),
            "ROC_NC_Ph0": roc_auc_score(y[m_nc_ph0], v_sc[m_nc_ph0]),
            "ROC_CD": roc_auc_score(y[m_cd], v_sc[m_cd]),
            "ROC_Mis": roc_auc_score(y[m_mis], v_sc[m_mis]),
        })
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(out_dir / "p500_scaling_summary.tsv", sep="\t", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 260)
    print("\n=== PROSPECTIVE 494-LOCUS DISEASE FINE-MAPPING SCALING TABLE (0-SHOT EVEN CHR) ===")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) < 1 else f"{x:+.2f}"))

    # 5. Head-to-head paired tests: 20B/40B vs 1B_base + 1B SUTTON vs 1B Dense L2
    print("\n=== PAIRED HEAD-TO-HEAD SCALING TESTS (494 LOCI ELBO PERM + 2,000-BOOT ROC/PR) ===")
    if any(t == "evo2_1b_base" for t, _ in avail):
        pairs = [
            ("SUTTON (65K SAE): 20B/40B - 1B_base",        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",  "m20b_sutton",               "Evo 2 1B_base — SUTTON (65K SAE)",        "evo2_1b_base_sutton"),
            ("NC DHS*Ph+ (prereg): 20B/40B - 1B_base",     "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",    "m20b_nc_dhs_phpos_cdsLT15", "Evo 2 1B_base — NC DHS*Ph+ (prereg SAE)", "evo2_1b_base_nc_dhs_phpos_cdsLT15"),
            ("Linear-AND (SAE): 20B/40B - 1B_base",        "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]", "m20b_lin_and",              "Evo 2 1B_base — Linear-AND (SAE)",        "evo2_1b_base_lin_and"),
            ("Dense L2 (no SAE): 20B/40B - 1B_base",       "20B Dense L2 (no SAE)",                    "m20b_dense_l2_w64",         "Evo 2 1B_base — Dense L2 (no SAE)",       "evo2_1b_base_dense_l2_w64"),
            ("1B_base: SUTTON vs Dense L2 (no SAE)",       "Evo 2 1B_base — SUTTON (65K SAE)",         "evo2_1b_base_sutton",       "Evo 2 1B_base — Dense L2 (no SAE)",       "evo2_1b_base_dense_l2_w64"),
            ("20B/40B: SUTTON vs Dense L2 (no SAE)",       "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",  "m20b_sutton",               "20B Dense L2 (no SAE)",                   "m20b_dense_l2_w64"),
        ]
        for desc, la, ca, lb, cb in pairs:
            ea, eb = piv.loc[all_lids, la].values, piv.loc[all_lids, lb].values
            pe = s7b.paired_perm_test(ea, eb)
            d_roc, p_roc, d_pr, p_pr = boot_diff_clusters(sub[ca].values, sub[cb].values, y, boot_sets)
            d_nc_elbo = float(piv.loc[nc_lids, la].sum() - piv.loc[nc_lids, lb].sum())
            d_cd_elbo = float(piv.loc[cd_lids, la].sum() - piv.loc[cd_lids, lb].sum())
            print(
                f"  {desc:42s} | dELBO={pe['sum_diff']:+6.2f} (NC {d_nc_elbo:+6.2f}, CD {d_cd_elbo:+5.2f}, p={pe['p_two']:.4f}, {pe['wins']}W/{pe['losses']}L) "
                f"| dROC={d_roc:+.4f} (p={p_roc:.4f}) | dPR={d_pr:+.4f} (p={p_pr:.4f})"
            )


if __name__ == "__main__":
    main()
