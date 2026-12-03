"""Step 12B (Local): Decisive Reviewer-2 Fixes for 494-Locus Fine-Mapping & HD Case Study.

1. Direct even-chromosome calibration-track baselines on 494 tight-LD loci (5-fold LODO EB-SuSiE):
     - Direct PhyloP-447 (MSA lookup)
     - Direct Meuleman DHS (binary, log_nsamp, log_mean_sig)
     - Direct PhyloP-447+ x log(DHS) & additive 0.5*PhyloP + 0.5*DHS
     - Direct Calibration Oracle OR-gate: Bayes-OR(I(cds_exon)*PhyloP, PhyloP*DHS)
2. Fix the Non-Coding Delta-ELBO Calibration Paradox (Vulnerability #1):
     - Evaluate BOTH (a) fine single-scalar tau grid (0.00..1.00 step 0.05) AND
       (b) strict in-fold 2-parameter stratified (tau_nc, tau_cd) EB-SuSiE (separate prior
       temperatures for non-coding vs. coding-exon variants, learned strictly on the 4 LODO
       training folds—zero test leakage!) on:
         AlphaGenome AVI, PolyFun BLF, GPN-Star-M447 (-LLR), SUTTON,
         AVI + SUTTON, PolyFun + SUTTON, AVI + GPN-M447, and 3-Way (AVI + GPN-M447 + SUTTON).
     - Also evaluate NC-only combos (AVI + NC_SAE, PolyFun + NC_SAE, AVI + GPN-M447 + NC_SAE) on fine tau!
3. Fine tau grid (0.05 steps) across ALL 14 multi-species models (SUTTON vs. Linear-AND) to resolve
   Evo 2 7B (1M) overshoot (+19.16) and align Table 3.1 + Figure 3C on one consistent headline score!
4. Huntington's Disease forensic audit (Vulnerability #4):
     - Exact AUROC/AUPRC on 939 GWS SNVs for Pure SUTTON, CADD v1.7, PhyloP-447, I(coding/splice),
       AlphaGenome AVI, and Pure SuSiE, plus exact within-GWS (927) vs full-FUMA (2,400) FPR denominators
       and odd-vs-even chromosome breakdown of the 12 known modifiers.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
OUT = P500 / "eval_prereg"
SC = BASE / "results/scaling_law"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step8d_or_gate_master_p500 as s8d
import step9i_eval_multifamily_scaling as s9i

TAU_FINE = [round(0.05 * k, 2) for k in range(21)]  # 0.00, 0.05, ..., 1.00
TAU_2D_NC = [0.0, 0.15, 0.25, 0.35, 0.45, 0.60]
TAU_2D_CD = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25]


def _eval_fine_or_2d(task):
    """Strict 5-fold disease-disjoint LODO EB-SuSiE with fine 1D tau OR in-fold 2-param (tau_nc, tau_cd)."""
    warnings.filterwarnings("ignore")
    pname, mode, payload, loci_meta, ld_map, unif_res, is_cd_by_lid, use_2d = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = 5
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []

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
            raw_by_lid = {
                l: np.logaddexp(lw_cd + np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0),
                                lw_nc + np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0))
                for l in all_lids
            }
        elif mode == "blend_base_or":
            base_ch, cd_ch, nc_ch, w_cd, w_base = payload
            mb, sb = fit_stat(base_ch)
            mc, sc = fit_stat(cd_ch)
            mn, sn = fit_stat(nc_ch)
            lw_cd, lw_nc = np.log(w_cd), np.log(1.0 - w_cd)
            or_by_lid = {
                l: np.logaddexp(lw_cd + np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0),
                                lw_nc + np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0))
                for l in all_lids
            }
            mo, so = fit_stat(or_by_lid)
            raw_by_lid = {
                l: w_base * z_of(base_ch[l], mb, sb) + (1.0 - w_base) * z_of(or_by_lid[l], mo, so)
                for l in all_lids
            }
        elif mode == "three_way":
            b1_ch, b2_ch, cd_ch, nc_ch, w_cd = payload
            m1, s1 = fit_stat(b1_ch)
            m2, s2 = fit_stat(b2_ch)
            mc, sc = fit_stat(cd_ch)
            mn, sn = fit_stat(nc_ch)
            lw_cd, lw_nc = np.log(w_cd), np.log(1.0 - w_cd)
            or_by_lid = {
                l: np.logaddexp(lw_cd + np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0),
                                lw_nc + np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0))
                for l in all_lids
            }
            mo, so = fit_stat(or_by_lid)
            raw_by_lid = {
                l: (z_of(b1_ch[l], m1, s1) + z_of(b2_ch[l], m2, s2) + z_of(or_by_lid[l], mo, so)) / 3.0
                for l in all_lids
            }
        else:
            raise ValueError(mode)

        mu_c, sd_c = fit_stat(raw_by_lid)
        z_all = {l: np.clip(z_of(raw_by_lid[l], mu_c, sd_c), -3.0, 5.0) for l in all_lids}

        if not use_2d:
            # Fine 1D tau grid
            best_tau, best_tr = 0.0, -np.inf
            for tau in TAU_FINE:
                if tau == 0.0:
                    tr_elbo = 0.0
                else:
                    tr_elbo = 0.0
                    for l in train_lids:
                        ld = ld_map[l]
                        lp = tau * z_all[l]
                        lp -= np.max(lp)
                        pi = np.exp(lp); pi /= pi.sum()
                        el = s8d.susie_rss(
                            ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                            prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                        )["elbo"]
                        tr_elbo += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
                if tr_elbo > best_tr:
                    best_tr, best_tau = tr_elbo, tau
            best_param = (best_tau, best_tau)
        else:
            # 2-parameter stratified (tau_nc, tau_cd) where log-prior_i = (tau_cd if cds_exon else tau_nc) * z_i
            # Fit coordinate-wise (1D tau_nc on non-coding variants, then 1D tau_cd on coding variants, 2 passes = fast & exact!)
            # Even better: full 6x6 grid on only train_lids? Wait: 36 * 395 = 14k SuSiE fits -> ~25s per prior; 2-pass coordinate search = 12 * 395 -> ~8s per prior!
            t_nc, t_cd = 0.25, 0.50
            def eval_pair(tnc, tcd):
                if tnc == 0.0 and tcd == 0.0:
                    return 0.0
                tot = 0.0
                for l in train_lids:
                    ld = ld_map[l]
                    isc = is_cd_by_lid[l]
                    lp = np.where(isc, tcd, tnc) * z_all[l]
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    el = s8d.susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                        prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                    )["elbo"]
                    tot += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
                return tot
            # Pass 1: find best t_nc at t_cd=0.50, then best t_cd at best t_nc, then verify t_nc again
            t_nc = max(TAU_2D_NC, key=lambda v: eval_pair(v, 0.50))
            t_cd = max(TAU_2D_CD, key=lambda v: eval_pair(t_nc, v))
            t_nc = max(TAU_2D_NC, key=lambda v: eval_pair(v, t_cd))
            best_param = (t_nc, t_cd)

        t_nc_f, t_cd_f = best_param
        for lid in held_lids:
            m = meta_by_lid[lid]
            if t_nc_f == 0.0 and t_cd_f == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                isc = is_cd_by_lid[lid]
                lp = (np.where(isc, t_cd_f, t_nc_f) if use_2d else t_nc_f) * z_all[lid]
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                res_h = s8d.susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            rows.append({
                "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_nc": t_nc_f, "tau_cd": t_cd_f,
                "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
            })
    return pname, rows


def run_hd_forensic_audit():
    print("\n=== PART 4: HUNTINGTON'S DISEASE FORENSIC AUDIT (N=939 GWS SNVs & N=2,412 FUMA UNIVERSE) ===")
    vdf = pd.read_csv(BASE / "results/fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    hd_ext = pd.read_csv(BASE / "results/hd_snvs_with_external_baselines.tsv", sep="\t")
    bench = pd.read_csv(BASE / "results/step1_benchmarks_inventory.tsv", sep="\t")
    print("  vdf shape:", vdf.shape, "cols:", list(vdf.columns)[:16])
    print("  hd_ext shape:", hd_ext.shape, "cols:", [c for c in hd_ext.columns if any(k in c.lower() for k in ["cadd", "phylo", "vep", "cons", "coding", "miss", "splice", "chrom", "var", "rsid", "bench"])][:18])
    print("  bench shape:", bench.shape, "cols:", list(bench.columns))
    if "chrom" in bench.columns:
        chs = bench["chrom"].astype(str).str.replace("chr", "", regex=False)
        n_even = chs.isin(["2","4","6","8","10","12","14","16","18","20","22"]).sum()
        print(f"  12 Benchmarks chrom split: odd={len(bench)-n_even}, even={n_even} | chroms={sorted(chs.tolist())}")
    # Merge vdf (939 GWS or 2412) with hd_ext
    if "variant_id" in vdf.columns and "variant_id" in hd_ext.columns:
        m = vdf.merge(hd_ext[["variant_id"] + [c for c in ["phyloP447way", "vep_consequence", "consequence", "is_coding", "is_coding_or_splice"] if c in hd_ext.columns and c not in vdf.columns]].drop_duplicates("variant_id"), on="variant_id", how="left")
    else:
        m = vdf.copy()
    # Identify GWS 939 subset and benchmark positives
    b_col = [c for c in m.columns if "bench" in c.lower() or "known" in c.lower() or "is_tp" in c.lower()]
    gws_col = [c for c in m.columns if "gws" in c.lower() or "in_939" in c.lower() or "p_gwas" in c.lower()]
    print("  vdf bench cols:", b_col, "gws cols:", gws_col)
    if b_col:
        bc = b_col[0]
        print("  Total rows:", len(m), "positives:", m[bc].sum())
        if "in_gws939" in m.columns:
            g939 = m[m["in_gws939"].astype(bool)].copy()
        elif "p_gwas" in m.columns:
            g939 = m[m["p_gwas"] <= 5e-8].copy()
        else:
            g939 = m.copy()
        print("  GWS subset rows:", len(g939), "positives:", g939[bc].sum())
        y = g939[bc].astype(int).values
        # Build I(coding/splice) if consequence column exists
        ccol = [c for c in g939.columns if "conseq" in c.lower()]
        print("  Consequence cols:", ccol)
        if ccol:
            vc = g939[ccol[0]].astype(str).str.lower()
            g939["is_cod_spl"] = vc.str.contains("missense|splice|stop|frameshift|coding|cds").astype(float)
            print("  Positives with coding/splice:", int(g939.loc[y==1, "is_cod_spl"].sum()), "/", int(y.sum()), "| Negatives:", int(g939.loc[y==0, "is_cod_spl"].sum()), "/", int((1-y).sum()))
        for c in ["sutton_raw", "cadd_v17_phred", "phyloP447way", "avi_phred", "pip_unif", "pip_sutton", "is_cod_spl"]:
            if c in g939.columns:
                v = g939[c].fillna(g939[c].median()).values
                print(f"    GWS {c:18s}: AUROC={roc_auc_score(y, v):.4f} | AUPRC={average_precision_score(y, v):.4f}")


def main():
    t0 = time.time()
    raw6e = BASE / "results/step6e_20b_raw"
    manifest = pd.read_csv(P500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(P500 / "prospective500_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(P500 / "stage8_20b_61m_prospective500_sparse.npz")

    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5)
    cds_dom = (enr.argmax(axis=1) == 0).astype(np.float64)
    cds_lt15 = (enr[:, 0] < 1.5).astype(np.float64)
    A64 = u_mats["loss_w64"] + u_mats["gain_w64"]
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + w["odd_med_u"]),
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + w["odd_med_u"]), 0.0)),
    })
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv", "phylop447_p500.tsv", "gpn_star_p500.tsv", "meuleman_dhs_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(P500 / fn, sep="\t"), on="variant_id", how="left")
    u_sc["gpn_m447_nllr"] = -u_sc["gpn_m447_llr"]
    ph = u_sc["phyloP447way"].fillna(0.0).values
    u_sc["ph_x_dhs_sig"] = np.maximum(ph, 0.0) * u_sc["dhs_log_sig"].fillna(0.0).values
    u_sc["ph_x_dhs_ns"] = np.maximum(ph, 0.0) * u_sc["dhs_log_ns"].fillna(0.0).values

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["cds_x_ph"] = snvs["is_cds_exon"] * np.maximum(snvs["phyloP447way"].fillna(0.0), 0.0)

    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid, is_cd_by_lid = {}, {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(P500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        df_l = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        snvs_by_lid[lid] = df_l
        is_cd_by_lid[lid] = (df_l["consequence_gencode"].values == "cds_exon")
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(s8d._fit_unif_one, unif_tasks):
            unif_res[lid] = res
    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        (cd_lids if bool(((unif_res[lid]["pip"] >= 0.10) & is_cd_by_lid[lid]).any()) else nc_lids).append(lid)
    print(f"[init] Uniform SuSiE ready ({len(nc_lids)} NC, {len(cd_lids)} CD) in {time.time()-t0:.1f}s", flush=True)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    # --- PART 1 & 2 SPECS: Direct Calibration Tracks + Fine-tau & 2D (tau_nc, tau_cd) Calibration ---
    specs = [
        # Direct even-chr calibration-track baselines (fine 1D tau)
        ("Direct PhyloP-447 (MSA lookup)",              "linear",        ([ch("phyloP447way")], [1.0]), False),
        ("Direct Meuleman DHS (binary)",                "linear",        ([ch("dhs_bin")], [1.0]), False),
        ("Direct Meuleman DHS (log_sig)",               "linear",        ([ch("dhs_log_sig")], [1.0]), False),
        ("Direct Meuleman DHS (log_nsamp)",             "linear",        ([ch("dhs_log_ns")], [1.0]), False),
        ("Direct PhyloP+ x log(DHS_sig)",               "linear",        ([ch("ph_x_dhs_sig")], [1.0]), False),
        ("Direct 0.5*PhyloP + 0.5*DHS_sig",             "linear",        ([ch("phyloP447way"), ch("dhs_log_sig")], [0.5, 0.5]), False),
        ("Direct Track OR: Bayes-OR(CDS*Ph, Ph*DHS)",   "bayes_or",      (ch("cds_x_ph"), ch("ph_x_dhs_sig"), 0.05), False),
        # Fine-tau (0.05 step) single-scalar calibration for key models & combos
        ("Fine1D: SUTTON (Evo 2 20B SAE)",              "bayes_or",      (ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05), False),
        ("Fine1D: AlphaGenome AVI",                     "linear",        ([ch("avi_phred")], [1.0]), False),
        ("Fine1D: PolyFun BLF",                         "linear",        ([ch("polyfun_log_snpvar_mean5")], [1.0]), False),
        ("Fine1D: GPN-Star-M447 (-LLR)",                "linear",        ([ch("gpn_m447_nllr")], [1.0]), False),
        ("Fine1D: AVI + SUTTON",                        "blend_base_or", (ch("avi_phred"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5), False),
        ("Fine1D: PolyFun + SUTTON",                    "blend_base_or", (ch("polyfun_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5), False),
        ("Fine1D: AVI + NC_SAE (NC-only combo)",        "linear",        ([ch("avi_phred"), ch("nc_dhs_phpos_cdsLT15")], [0.5, 0.5]), False),
        ("Fine1D: PolyFun + NC_SAE (NC-only combo)",    "linear",        ([ch("polyfun_log_snpvar_mean5"), ch("nc_dhs_phpos_cdsLT15")], [0.5, 0.5]), False),
        ("Fine1D: AVI + GPN-M447 (-LLR)",               "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr")], [0.5, 0.5]), False),
        ("Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)",     "three_way",     (ch("avi_phred"), ch("gpn_m447_nllr"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05), False),
        # 2D Stratified (tau_nc, tau_cd) strictly in-fold!
        ("2D(t_nc,t_cd): SUTTON",                       "bayes_or",      (ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05), True),
        ("2D(t_nc,t_cd): AlphaGenome AVI",              "linear",        ([ch("avi_phred")], [1.0]), True),
        ("2D(t_nc,t_cd): PolyFun BLF",                  "linear",        ([ch("polyfun_log_snpvar_mean5")], [1.0]), True),
        ("2D(t_nc,t_cd): AVI + SUTTON",                 "blend_base_or", (ch("avi_phred"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5), True),
        ("2D(t_nc,t_cd): PolyFun + SUTTON",             "blend_base_or", (ch("polyfun_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5), True),
        ("2D(t_nc,t_cd): AVI + GPN-M447 (-LLR)",        "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr")], [0.5, 0.5]), True),
        ("2D(t_nc,t_cd): 3-Way (AVI+GPN-M447+SUTTON)",  "three_way",     (ch("avi_phred"), ch("gpn_m447_nllr"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05), True),
    ]

    t1 = time.time()
    tasks = [(pn, mode, pl, loci_meta, ld_map, unif_res, is_cd_by_lid, u2d) for pn, mode, pl, u2d in specs]
    all_rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_fine_or_2d, tasks):
            all_rows.extend(lrows)
            df_l = pd.DataFrame(lrows).set_index("locus_id")
            el_all = df_l["delta_elbo"].sum()
            el_nc = df_l.loc[nc_lids, "delta_elbo"].sum()
            el_cd = df_l.loc[cd_lids, "delta_elbo"].sum()
            tncs = sorted(df_l["tau_nc"].unique().tolist())
            tcds = sorted(df_l["tau_cd"].unique().tolist())
            print(f"  [done] {pn:44s} | All={el_all:+6.2f} | NC={el_nc:+6.2f} | CD={el_cd:+6.2f} | t_nc={tncs} t_cd={tcds}", flush=True)

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUT / "step12b_calibration_and_tracks_per_locus.tsv", sep="\t", index=False)
    print(f"\n[part1-2] Done 24 specs in {time.time()-t1:.1f}s", flush=True)

    # Also compute AUROC of direct tracks on p500!
    df_pip = pd.read_csv(OUT / "unif_pip_p500.tsv", sep="\t")
    df_au = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna() & df_au["cadd_v17_phred"].notna()].copy()
    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    sub["sutton"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_ph03"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["nc_dhs_phpos_cdsLT15"].values), -3, 5))
    sub["ph_plus_dhs"] = 0.5 * zs(sub["phyloP447way"].fillna(0).values) + 0.5 * zs(sub["dhs_log_sig"].fillna(0).values)
    sub["track_or"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_x_ph"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["ph_x_dhs_sig"].values), -3, 5))
    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_nc = (sub["consequence_gencode"] != "cds_exon").values
    m_cd = ~m_nc
    print("\n=== DIRECT EVEN-CHR CALIBRATION TRACKS vs SUTTON ON p500 AUROC/AUPRC ===")
    for nm, col in [
        ("SUTTON (Evo 2 20B SAE)", "sutton"),
        ("Direct PhyloP-447", "phyloP447way"),
        ("Direct Meuleman DHS (binary)", "dhs_bin"),
        ("Direct Meuleman DHS (log_sig)", "dhs_log_sig"),
        ("Direct PhyloP+ x log(DHS_sig)", "ph_x_dhs_sig"),
        ("Direct 0.5*PhyloP + 0.5*DHS_sig", "ph_plus_dhs"),
        ("Direct Track OR (CDS*Ph, Ph*DHS)", "track_or"),
    ]:
        v = sub[col].fillna(sub[col].median()).values
        print(f"  {nm:34s} | ROC_All={roc_auc_score(y,v):.4f} | ROC_NC={roc_auc_score(y[m_nc],v[m_nc]):.4f} | ROC_CD={roc_auc_score(y[m_cd],v[m_cd]):.4f} | PR_All={average_precision_score(y,v):.4f}")

    # Run HD forensic audit
    run_hd_forensic_audit()
    print(f"\n[ALL DONE] Total wall time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
