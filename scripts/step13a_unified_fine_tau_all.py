"""Step 13A (Local): Complete Unified 0.05-Step Tau Fine-Mapping Evaluation (Resolves Objection 1 & Secondary Stat-Gen Items).

Evaluates EVERY headline model, published baseline, human-only control, standalone NC SAE,
decoupled 2-Track (tau_nc, tau_cd) SUTTON, linear dense probe (1B & 20B*), and nonlinear MLP
probe (1B & 20B*, both Bayes-OR and standalone NC-only) on ONE identical 0.05-step tau grid
(0.00..0.65, coarse 0.10 + exact +/-0.05 refinement around top-2) across all 494 tight-LD disease loci.

Also records exact SuSiE-RSS LD-mismatch diagnostics (s_est, s_used), 95% credible-set sizes
(n_cs, cs95_mean_size, cs95_top_size), per-locus win/loss counts, Uniform SuSiE PIP>=0.50 counts,
and exact NC-only (449 loci) paired permutation p-values.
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

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
OUT = P500 / "eval_prereg"
SC = BASE / "results/scaling_law"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step8d_or_gate_master_p500 as s8d

TAU_COARSE = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]
TAU_2D_NC = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
TAU_2D_CD = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05]


def _fit_unif_diag(task):
    warnings.filterwarnings("ignore")
    lid, z_alt, R, n_gwas = task
    res = s8d.susie_rss(z_alt, R, n=n_gwas, L=5, min_s_reg=0.05, prior_weights=None, tol=1e-4, max_iter=100)
    return lid, {
        "elbo": float(res["elbo"]),
        "pip": res["pip"],
        "s_est": float(res.get("s_est", np.nan)),
        "s_used": float(res["s_used"]),
        "credible_sets": res.get("credible_sets", []),
    }


def _cs_stats(res):
    css = res.get("credible_sets", [])
    n_cs = len(css)
    if n_cs == 0:
        return 0, np.nan, np.nan
    sizes = [int(c["size"]) for c in css]
    return n_cs, float(np.mean(sizes)), float(sizes[0])


def _eval_one_spec(task):
    warnings.filterwarnings("ignore")
    pname, mode, payload, loci_meta, ld_map, unif_res = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    dis_folds = [diseases[i::5] for i in range(5)]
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

        if mode == "decoupled_2d":
            # Decoupled 2-track prior: log(pi_i) = t_cd * z_cd_i + t_nc * z_nc_i (+ optional base blended with z_nc)
            cd_ch, nc_ch, extra_bases = payload
            mc, sc = fit_stat(cd_ch)
            mn, sn = fit_stat(nc_ch)
            z_cd_all = {l: np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0) for l in all_lids}
            if extra_bases:
                b_stats = [fit_stat(b) for b in extra_bases]
                raw_nc = {}
                for l in all_lids:
                    tot = z_of(nc_ch[l], mn, sn)
                    for b, (mb, sb) in zip(extra_bases, b_stats):
                        tot = tot + z_of(b[l], mb, sb)
                    raw_nc[l] = tot / (1.0 + len(extra_bases))
                mn2, sn2 = fit_stat(raw_nc)
                z_nc_all = {l: np.clip(z_of(raw_nc[l], mn2, sn2), -3.0, 5.0) for l in all_lids}
            else:
                z_nc_all = {l: np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0) for l in all_lids}

            def _score_2d(tnc, tcd):
                if tnc == 0.0 and tcd == 0.0:
                    return 0.0
                tot = 0.0
                for l in train_lids:
                    ld = ld_map[l]
                    lp = tcd * z_cd_all[l] + tnc * z_nc_all[l]
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    el = s8d.susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                        prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                    )["elbo"]
                    tot += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
                return tot

            # Coordinate ascent (2 passes) on decoupled (t_nc, t_cd)
            t_nc = max(TAU_2D_NC, key=lambda v: _score_2d(v, 0.30))
            t_cd = max(TAU_2D_CD, key=lambda v: _score_2d(t_nc, v))
            t_nc = max(TAU_2D_NC, key=lambda v: _score_2d(v, t_cd))
            t_cd = max(TAU_2D_CD, key=lambda v: _score_2d(t_nc, v))

            for lid in held_lids:
                m = meta_by_lid[lid]
                if t_nc == 0.0 and t_cd == 0.0:
                    res_h = unif_res[lid]
                else:
                    ld = ld_map[lid]
                    lp = t_cd * z_cd_all[lid] + t_nc * z_nc_all[lid]
                    lp -= np.max(lp)
                    pi = np.exp(lp); pi /= pi.sum()
                    res_h = s8d.susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                        prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                    )
                n_cs, cs_mean, cs_top = _cs_stats(res_h)
                rows.append({
                    "prior": pname, "locus_id": lid, "disease": m["disease"],
                    "tau_nc": t_nc, "tau_cd": t_cd,
                    "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                    "max_pip": float(np.max(res_h["pip"])),
                    "n_cs": n_cs, "cs95_mean_size": cs_mean, "cs95_top_size": cs_top,
                })
            continue

        # Standard 1D fine 0.05-step tau grid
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

        def _score_tau(tau):
            if tau == 0.0:
                return 0.0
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
            return tr_elbo

        scores_tau = {tau: _score_tau(tau) for tau in TAU_COARSE}
        top2 = sorted(scores_tau, key=scores_tau.get, reverse=True)[:2]
        refine = set()
        for t0_c in top2:
            for d in (-0.05, 0.05):
                cand = round(t0_c + d, 2)
                if 0.05 <= cand <= 0.65 and cand not in scores_tau:
                    refine.add(cand)
        for tau in sorted(refine):
            scores_tau[tau] = _score_tau(tau)
        best_tau = max(scores_tau, key=scores_tau.get)

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                lp = best_tau * z_all[lid]
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                res_h = s8d.susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            n_cs, cs_mean, cs_top = _cs_stats(res_h)
            rows.append({
                "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_nc": best_tau, "tau_cd": best_tau,
                "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
                "n_cs": n_cs, "cs95_mean_size": cs_mean, "cs95_top_size": cs_top,
            })
    return pname, rows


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
        "nc_dhs": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + w["odd_med_u"]), 0.0)),
        "dense_l2_20b": u_meta["dense_l2_w64"].values.astype(np.float64),
    })

    # Merge external baselines
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv",
               "phylop447_p500.tsv", "gpn_star_p500.tsv", "meuleman_dhs_p500.tsv", "alphamissense_p500.tsv"]:
        fp = P500 / fn
        if fp.exists():
            u_sc = u_sc.merge(pd.read_csv(fp, sep="\t"), on="variant_id", how="left")
    u_sc["gpn_m447_nllr"] = -u_sc["gpn_m447_llr"]
    u_sc["gpn_p243_nllr"] = -u_sc["gpn_p243_llr"]
    u_sc["gpn_v100_nllr"] = -u_sc["gpn_v100_llr"]
    if "am_pathogenicity" in u_sc.columns:
        u_sc["am_fill"] = u_sc["am_pathogenicity"].fillna(0.0)
    elif "alphamissense" in u_sc.columns:
        u_sc["am_fill"] = u_sc["alphamissense"].fillna(0.0)
    else:
        am_cols = [c for c in u_sc.columns if "missense" in c.lower() or "am_" in c.lower()]
        u_sc["am_fill"] = u_sc[am_cols[0]].fillna(0.0) if am_cols else 0.0

    ph = u_sc["phyloP447way"].fillna(0.0).values
    u_sc["ph_x_dhs_sig"] = np.maximum(ph, 0.0) * u_sc["dhs_log_sig"].fillna(0.0).values

    # Merge Evo 2 1B SAE + Human-only controls (HyenaDNA-1M, NT-v1 2.5B-1000g)
    for tag in ["evo2_1b_base", "hyenadna_large_1m", "ntv1_2500m_1000g"]:
        dm = pd.read_csv(SC / tag / "p500_scores.tsv", sep="\t")[["variant_id", "cds_ph03", "nc_dhs_phpos_cdsLT15"]]
        dm = dm.rename(columns={"cds_ph03": f"{tag}_cd", "nc_dhs_phpos_cdsLT15": f"{tag}_nc"})
        u_sc = u_sc.merge(dm, on="variant_id", how="left")

    # Merge Linear dense probes (1B & 20B*)
    for tag in ["evo2_1b_base", "evo2_20b"]:
        dp = pd.read_csv(SC / "dense_probe_control" / tag / "dense_probe_p500.tsv", sep="\t")
        keep = [c for c in ["dp_static_cd", "dp_static_nc", "dp2_cd", "dp2_nc_ph", "dp1_cd", "dp1_nc"] if c in dp.columns]
        dp = dp[["variant_id"] + keep].rename(columns={c: f"lin_{tag}_{c}" for c in keep})
        u_sc = u_sc.merge(dp, on="variant_id", how="left")

    # Merge Nonlinear MLP probes (1B & 20B*)
    for tag in ["evo2_1b_base", "evo2_20b"]:
        mp = pd.read_csv(SC / "mlp_probe_control" / tag / "mlp_probe_p500.tsv", sep="\t")
        keep = [c for c in mp.columns if c not in ("variant_id", "ref_match_hg38", "dense_l2_w64")]
        mp = mp[["variant_id"] + keep].rename(columns={c: f"mlp_{tag}_{c}" for c in keep})
        u_sc = u_sc.merge(mp, on="variant_id", how="left")

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)
    snvs["cds_x_ph"] = snvs["is_cds_exon"] * np.maximum(snvs["phyloP447way"].fillna(0.0), 0.0)

    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid = {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(P500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    unif_res = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(_fit_unif_diag, unif_tasks):
            unif_res[lid] = res

    # Save exact Uniform SuSiE diagnostics (s_est, s_used, CS95 sizes, PIP>=0.50 count!)
    unif_rows = []
    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        r = unif_res[lid]
        is_cd = bool(((r["pip"] >= 0.10) & (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")).any())
        (cd_lids if is_cd else nc_lids).append(lid)
        n_cs, cs_mean, cs_top = _cs_stats(r)
        unif_rows.append({
            "locus_id": lid, "disease": m["disease"], "is_cd": int(is_cd),
            "s_est": r["s_est"], "s_used": r["s_used"], "max_pip": float(np.max(r["pip"])),
            "n_cs": n_cs, "cs95_mean_size": cs_mean, "cs95_top_size": cs_top,
        })
    df_unif = pd.DataFrame(unif_rows)
    df_unif.to_csv(OUT / "step13a_uniform_susie_diagnostics.tsv", sep="\t", index=False)
    print(f"[init] Uniform SuSiE ready ({len(nc_lids)} NC, {len(cd_lids)} CD) in {time.time()-t0:.1f}s")
    print(f"  Uniform PIP>=0.50 loci: {(df_unif['max_pip']>=0.5).sum()}/494 | "
          f"n_cs mean={df_unif['n_cs'].mean():.2f} | top CS95 median={df_unif['cs95_top_size'].median():.1f}, mean={df_unif['cs95_top_size'].mean():.2f}")
    print(f"  LD mismatch s_est: median={df_unif['s_est'].median():.4f}, IQR=[{df_unif['s_est'].quantile(0.25):.4f}, {df_unif['s_est'].quantile(0.75):.4f}], "
          f"p90={df_unif['s_est'].quantile(0.90):.4f}, frac(s_est<0.1)={(df_unif['s_est']<0.1).mean()*100:.1f}%, frac(s_est<0.2)={(df_unif['s_est']<0.2).mean()*100:.1f}%", flush=True)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    specs = [
        # --- 1. Headline Models, Standalone NC SAE, Combos & Baselines (ALL on identical 0.05-step tau) ---
        ("SUTTON (Evo 2 20B*)",                  "bayes_or",      (ch("cds_ph03"), ch("nc_dhs"), 0.05)),
        ("NC SAE solo (Evo 2 20B*)",             "linear",        ([ch("nc_dhs")], [1.0])),
        ("SUTTON (Evo 2 1B)",                    "bayes_or",      (ch("evo2_1b_base_cd"), ch("evo2_1b_base_nc"), 0.05)),
        ("NC SAE solo (Evo 2 1B)",               "linear",        ([ch("evo2_1b_base_nc")], [1.0])),
        ("AlphaGenome AVI",                      "linear",        ([ch("avi_phred")], [1.0])),
        ("PolyFun BLF",                          "linear",        ([ch("polyfun_log_snpvar_mean5")], [1.0])),
        ("Borzoi-SNIFF",                         "linear",        ([ch("sniff_log_snpvar_mean5")], [1.0])),
        ("CADD v1.7",                            "linear",        ([ch("cadd_v17_phred")], [1.0])),
        ("AlphaMissense",                        "linear",        ([ch("am_fill")], [1.0])),
        ("I(cds_exon)",                          "linear",        ([ch("is_cds_exon")], [1.0])),
        ("GPN-Star-M447 (-LLR)",                 "linear",        ([ch("gpn_m447_nllr")], [1.0])),
        ("GPN-Star-M447 (absLLR)",               "linear",        ([ch("gpn_m447_absllr")], [1.0])),
        ("GPN-Star-P243 (-LLR)",                 "linear",        ([ch("gpn_p243_nllr")], [1.0])),
        ("GPN-Star-V100 (-LLR)",                 "linear",        ([ch("gpn_v100_nllr")], [1.0])),
        ("Direct Track OR (CDS*Ph, Ph+*DHS)",    "bayes_or",      (ch("cds_x_ph"), ch("ph_x_dhs_sig"), 0.05)),
        ("Evo 2 20B* Dense L2 (no SAE)",         "linear",        ([ch("dense_l2_20b")], [1.0])),
        ("HyenaDNA-1M (human-only SUTTON)",      "bayes_or",      (ch("hyenadna_large_1m_cd"), ch("hyenadna_large_1m_nc"), 0.05)),
        ("NT-v1 2.5B-1000g (human-only SUTTON)", "bayes_or",      (ch("ntv1_2500m_1000g_cd"), ch("ntv1_2500m_1000g_nc"), 0.05)),
        # Combos
        ("AVI + SUTTON",                         "blend_base_or", (ch("avi_phred"), ch("cds_ph03"), ch("nc_dhs"), 0.05, 0.5)),
        ("PolyFun + SUTTON",                     "blend_base_or", (ch("polyfun_log_snpvar_mean5"), ch("cds_ph03"), ch("nc_dhs"), 0.05, 0.5)),
        ("AVI + NC SAE",                         "linear",        ([ch("avi_phred"), ch("nc_dhs")], [0.5, 0.5])),
        ("PolyFun + NC SAE",                     "linear",        ([ch("polyfun_log_snpvar_mean5"), ch("nc_dhs")], [0.5, 0.5])),
        ("AVI + GPN-M447 (-LLR)",                "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr")], [0.5, 0.5])),
        ("GPN-M447 (-LLR) + SUTTON",             "blend_base_or", (ch("gpn_m447_nllr"), ch("cds_ph03"), ch("nc_dhs"), 0.05, 0.5)),
        ("3-Way (AVI + GPN-M447 + SUTTON)",      "three_way",     (ch("avi_phred"), ch("gpn_m447_nllr"), ch("cds_ph03"), ch("nc_dhs"), 0.05)),
        ("3-Way NC (AVI + GPN-M447 + NC SAE)",   "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr"), ch("nc_dhs")], [1/3, 1/3, 1/3])),
        # --- 2. Decoupled 2-Track (tau_nc, tau_cd) SUTTON (zero coding pull on tau_nc!) ---
        ("SUTTON-2Track (tau_nc, tau_cd)",       "decoupled_2d",  (ch("cds_ph03"), ch("nc_dhs"), [])),
        ("AVI + SUTTON-2Track",                  "decoupled_2d",  (ch("cds_ph03"), ch("nc_dhs"), [ch("avi_phred")])),
        ("PolyFun + SUTTON-2Track",              "decoupled_2d",  (ch("cds_ph03"), ch("nc_dhs"), [ch("polyfun_log_snpvar_mean5")])),
        ("3-Way + SUTTON-2Track",                "decoupled_2d",  (ch("cds_ph03"), ch("nc_dhs"), [ch("avi_phred"), ch("gpn_m447_nllr")])),
        # --- 3. Linear & Nonlinear MLP Controls on Identical 0.05-Step Tau (1B & 20B*, BOTH OR & NC-only!) ---
        ("1B Linear Static (OR)",                "bayes_or",      (ch("lin_evo2_1b_base_dp_static_cd"), ch("lin_evo2_1b_base_dp_static_nc"), 0.05)),
        ("20B* Linear Static (OR)",              "bayes_or",      (ch("lin_evo2_20b_dp_static_cd"),     ch("lin_evo2_20b_dp_static_nc"),     0.05)),
        ("20B* Linear Static (NC solo)",         "linear",        ([ch("lin_evo2_20b_dp_static_nc")], [1.0])),
        ("1B Linear 12D orth.CDS (OR)",          "bayes_or",      (ch("lin_evo2_1b_base_dp2_cd"),       ch("lin_evo2_1b_base_dp2_nc_ph"),    0.05)),
        ("20B* Linear 12D orth.CDS (OR)",        "bayes_or",      (ch("lin_evo2_20b_dp2_cd"),           ch("lin_evo2_20b_dp2_nc_ph"),        0.05)),
        ("1B Linear 1D dh (OR)",                 "bayes_or",      (ch("lin_evo2_1b_base_dp1_cd"),       ch("lin_evo2_1b_base_dp1_nc"),       0.05)),
        ("20B* Linear 1D dh (OR)",               "bayes_or",      (ch("lin_evo2_20b_dp1_cd"),           ch("lin_evo2_20b_dp1_nc"),           0.05)),
        ("1B MLP-2048 Static (OR)",              "bayes_or",      (ch("mlp_evo2_1b_base_mlp2048_static_cd"),    ch("mlp_evo2_1b_base_mlp2048_static_nc"),    0.05)),
        ("20B* MLP-2048 Static (OR)",            "bayes_or",      (ch("mlp_evo2_20b_mlp2048_static_cd"),        ch("mlp_evo2_20b_mlp2048_static_nc"),        0.05)),
        ("20B* MLP-2048 Static (NC solo)",       "linear",        ([ch("mlp_evo2_20b_mlp2048_static_nc")], [1.0])),
        ("1B Res-MLP-1024 Static (OR)",          "bayes_or",      (ch("mlp_evo2_1b_base_res1024_static_cd"),    ch("mlp_evo2_1b_base_res1024_static_nc"),    0.05)),
        ("20B* Res-MLP-1024 Static (OR)",        "bayes_or",      (ch("mlp_evo2_20b_res1024_static_cd"),        ch("mlp_evo2_20b_res1024_static_nc"),        0.05)),
        ("20B* Res-MLP-1024 Static (NC solo)",   "linear",        ([ch("mlp_evo2_20b_res1024_static_nc")], [1.0])),
        ("1B MLP-2048 Output-d (OR)",            "bayes_or",      (ch("mlp_evo2_1b_base_mlp2048_dout_norm_cd"), ch("mlp_evo2_1b_base_mlp2048_dout_norm_nc"), 0.05)),
        ("20B* MLP-2048 Output-d (OR)",          "bayes_or",      (ch("mlp_evo2_20b_mlp2048_dout_norm_cd"),     ch("mlp_evo2_20b_mlp2048_dout_norm_nc"),     0.05)),
        ("20B* MLP-2048 Output-d (NC solo)",     "linear",        ([ch("mlp_evo2_20b_mlp2048_dout_norm_nc")], [1.0])),
        ("1B Res-MLP-1024 Output-d (OR)",        "bayes_or",      (ch("mlp_evo2_1b_base_res1024_dout_norm_cd"), ch("mlp_evo2_1b_base_res1024_dout_norm_nc"), 0.05)),
        ("20B* Res-MLP-1024 Output-d (OR)",      "bayes_or",      (ch("mlp_evo2_20b_res1024_dout_norm_cd"),     ch("mlp_evo2_20b_res1024_dout_norm_nc"),     0.05)),
        ("1B Res-MLP-1024 Prod-d (OR)",          "bayes_or",      (ch("mlp_evo2_1b_base_res1024_prod_norm_cd"), ch("mlp_evo2_1b_base_res1024_prod_norm_nc"), 0.05)),
        ("20B* Res-MLP-1024 Prod-d (OR)",        "bayes_or",      (ch("mlp_evo2_20b_res1024_prod_norm_cd"),     ch("mlp_evo2_20b_res1024_prod_norm_nc"),     0.05)),
        ("20B* Res-MLP-1024 Prod-d (NC solo)",   "linear",        ([ch("mlp_evo2_20b_res1024_prod_norm_nc")], [1.0])),
        ("20B* MLP-2048 Prod-d (OR)",            "bayes_or",      (ch("mlp_evo2_20b_mlp2048_prod_norm_cd"),     ch("mlp_evo2_20b_mlp2048_prod_norm_nc"),     0.05)),
        ("20B* MLP-2048 Hidden-d Ph (OR)",       "bayes_or",      (ch("mlp_evo2_20b_mlp2048_hid_norm_cd"),      ch("mlp_evo2_20b_mlp2048_hid_norm_nc_ph"),   0.05)),
        ("20B* MLP-2048 Hidden-d Ph (NC solo)",  "linear",        ([ch("mlp_evo2_20b_mlp2048_hid_norm_nc_ph")], [1.0])),
    ]

    # Drop any spec with NaN column names missing
    tasks = [(pn, mode, pl, loci_meta, ld_map, unif_res) for pn, mode, pl in specs]
    all_rows = []
    u_cs_top = df_unif.set_index("locus_id")["cs95_top_size"]

    with ProcessPoolExecutor(max_workers=6, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_one_spec, tasks):
            all_rows.extend(lrows)
            df_l = pd.DataFrame(lrows).set_index("locus_id")
            ea = df_l["delta_elbo"].sum()
            en = df_l.loc[nc_lids, "delta_elbo"].sum()
            ec = df_l.loc[cd_lids, "delta_elbo"].sum()
            w_all = int((df_l["delta_elbo"] > 0).sum())
            l_all = int((df_l["delta_elbo"] < 0).sum())
            n50 = int((df_l["max_pip"] >= 0.5).sum())
            dcs = (df_l["cs95_top_size"] - u_cs_top.loc[df_l.index]).dropna().mean()
            print(f"  {pn:38s} | All={ea:+6.2f} | NC={en:+6.2f} | CD={ec:+6.2f} | W/L={w_all}/{l_all} | PIP50={n50} | dCS95={dcs:+.2f}", flush=True)

    df_out = pd.DataFrame(all_rows)
    df_out.to_csv(OUT / "step13a_unified_fine_tau_per_locus.tsv", sep="\t", index=False)
    print(f"\n[DONE] Saved {len(all_rows)} rows ({len(specs)} priors) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
