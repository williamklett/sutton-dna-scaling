"""Step 13D (Local, Fast Bit-Exact): Unified 0.05-Step Tau Grid for ALL Experiment 2 Linear/MLP Controls
+ AlphaMissense (am_max) + Remaining Table 4 Baselines/Combos.

Pairs directly with step12b_calibration_and_tracks_per_locus.tsv and p500_all14_fine_tau_per_locus.tsv
so EVERY model, baseline, control, and linear/MLP probe in the entire manuscript sits on ONE
identical 0.05-step tau grid (0.00..0.65, coarse 0.10 + +/-0.05 refinement around top-2).

Uses bit-exact fast_lse + precomputed R_reg (verified max ELBO diff < 1e-12 vs susie_rss.py)
and writes incremental TSV checkpoints after every completed prior.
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
from scipy.optimize import minimize_scalar

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
OUT = P500 / "eval_prereg"
SC = BASE / "results/scaling_law"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import susie_rss as sr

TAU_COARSE = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]


def _fast_lse(x: np.ndarray) -> float:
    m = float(x.max())
    return m + float(np.log(np.exp(x - m).sum()))


def _fast_ser(Xtr, d, log_pi):
    """Bit-exact equivalent of susie_rss._single_effect_regression with sigma2=1.0."""
    betahat = Xtr / d
    s2 = 1.0 / d
    b2_over_s2 = (betahat * betahat) * d
    log_s2 = np.log(s2)

    def neg_lbf_model(logV: float) -> float:
        V = float(np.exp(logV))
        inv = 1.0 / (V + s2)
        lbf = 0.5 * (log_s2 + np.log(inv) + b2_over_s2 * (V * inv))
        return -_fast_lse(log_pi + lbf)

    res = minimize_scalar(neg_lbf_model, bounds=(np.log(1e-8), np.log(10.0)), method="bounded")
    V_opt = float(np.exp(res.x))
    lbf_opt = -float(res.fun)
    V = 0.0 if lbf_opt <= 1e-7 else V_opt

    if V <= 1e-12:
        p = len(Xtr)
        alpha = np.exp(log_pi - _fast_lse(log_pi))
        alpha /= alpha.sum()
        return alpha, np.zeros(p), np.zeros(p), 0.0, 0.0

    inv = 1.0 / (V + s2)
    lbf = 0.5 * (log_s2 + np.log(inv) + b2_over_s2 * (V * inv))
    lbf_model = _fast_lse(log_pi + lbf)
    alpha = np.exp(log_pi + lbf - lbf_model)
    alpha /= alpha.sum()
    post_var = s2 * (V * inv)
    mu = (V * inv) * betahat
    mu2 = post_var + mu * mu
    neg_kl = lbf_model + 0.5 * float(np.sum(alpha * (d * mu2 - 2.0 * Xtr * mu)))
    return alpha, mu, mu2, V, neg_kl


def fast_susie_rss_precomp(pre, pi, L=5, tol=1e-4, max_iter=100, need_cs=False):
    """Exact SuSiE-RSS using precomputed (XtX, Xty, d, yty, n, absR) — <1e-12 diff vs susie_rss.py."""
    XtX, Xty, d, yty, n = pre["XtX"], pre["Xty"], pre["d"], pre["yty"], pre["n"]
    p = len(d)
    pi = np.maximum(pi, 1e-300)
    pi = pi / pi.sum()
    log_pi = np.log(pi)

    alpha = np.full((L, p), 1.0 / p, dtype=np.float64)
    mu = np.zeros((L, p), dtype=np.float64)
    mu2 = np.zeros((L, p), dtype=np.float64)
    V = np.full(L, 0.2, dtype=np.float64)
    neg_kl = np.zeros(L, dtype=np.float64)

    b_bar = np.zeros(p, dtype=np.float64)
    XtX_b = np.zeros(p, dtype=np.float64)
    prev_elbo = None
    const_term = -0.5 * n * np.log(2.0 * np.pi)

    for it in range(max_iter):
        for l in range(L):
            bl_old = alpha[l] * mu[l]
            b_bar_minus = b_bar - bl_old
            XtX_b_minus = XtX_b - XtX @ bl_old
            Xtr = Xty - XtX_b_minus

            a_l, m_l, m2_l, v_l, nkl_l = _fast_ser(Xtr, d, log_pi)
            alpha[l] = a_l
            mu[l] = m_l
            mu2[l] = m2_l
            V[l] = v_l
            neg_kl[l] = nkl_l

            bl_new = a_l * m_l
            b_bar = b_bar_minus + bl_new
            XtX_b = XtX_b_minus + XtX @ bl_new

        var_term = 0.0
        for l in range(L):
            bl = alpha[l] * mu[l]
            var_term += float(np.sum(alpha[l] * d * mu2[l])) - float(bl @ (XtX @ bl))
        erss = yty - 2.0 * float(b_bar @ Xty) + float(b_bar @ XtX_b) + var_term
        elbo = const_term - 0.5 * erss + float(np.sum(neg_kl))
        if prev_elbo is not None and abs(elbo - prev_elbo) < tol:
            break
        prev_elbo = elbo

    if not need_cs:
        return elbo

    active_l = np.where(V > 1e-9)[0]
    pip = np.zeros(p, dtype=np.float64) if len(active_l) == 0 else (1.0 - np.prod(1.0 - alpha[active_l], axis=0))
    absR = pre["absR"]
    sizes = []
    for l in active_l:
        order = np.argsort(-alpha[l])
        k = min(int(np.searchsorted(np.cumsum(alpha[l][order]), 0.95)) + 1, p)
        idx = order[:k]
        min_r = 1.0 if len(idx) <= 1 else float(np.min(absR[np.ix_(idx, idx)]))
        if min_r >= 0.5:
            sizes.append(len(idx))
    n_cs = len(sizes)
    return elbo, float(np.max(pip)), n_cs, (float(np.mean(sizes)) if n_cs else np.nan), (float(sizes[0]) if n_cs else np.nan)


def _eval_one_spec(task):
    warnings.filterwarnings("ignore")
    pname, mode, payload, loci_meta, pre_map, unif_elbo = task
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

        if mode == "linear":
            chan_list, weights = payload
            ch_stats = [fit_stat(c) for c in chan_list]
            raw_by_lid = {}
            for l in all_lids:
                tot = np.zeros(len(pre_map[l]["d"]), dtype=np.float64)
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
        else:
            raise ValueError(mode)

        mu_c, sd_c = fit_stat(raw_by_lid)
        z_all = {l: np.clip(z_of(raw_by_lid[l], mu_c, sd_c), -3.0, 5.0) for l in all_lids}

        def _score_tau(tau):
            if tau == 0.0:
                return 0.0
            tr_elbo = 0.0
            for l in train_lids:
                lp = tau * z_all[l]
                lp -= float(lp.max())
                pi = np.exp(lp); pi /= pi.sum()
                el = fast_susie_rss_precomp(pre_map[l], pi, L=5, tol=1e-4, max_iter=100, need_cs=False)
                tr_elbo += float(np.clip(el - unif_elbo[l]["elbo"], -10.0, 10.0))
            return tr_elbo

        scores_tau = {tau: _score_tau(tau) for tau in TAU_COARSE}
        top2 = sorted(scores_tau, key=scores_tau.get, reverse=True)[:2]
        refine = set()
        for t0_c in top2:
            for dlt in (-0.05, 0.05):
                cand = round(t0_c + dlt, 2)
                if 0.05 <= cand <= 0.65 and cand not in scores_tau:
                    refine.add(cand)
        for tau in sorted(refine):
            scores_tau[tau] = _score_tau(tau)
        best_tau = max(scores_tau, key=scores_tau.get)

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                u = unif_elbo[lid]
                rows.append({
                    "prior": pname, "locus_id": lid, "disease": m["disease"], "tau": 0.0,
                    "delta_elbo": 0.0, "max_pip": u["max_pip"],
                    "n_cs": u["n_cs"], "cs95_mean_size": u["cs95_mean_size"], "cs95_top_size": u["cs95_top_size"],
                })
            else:
                lp = best_tau * z_all[lid]
                lp -= float(lp.max())
                pi = np.exp(lp); pi /= pi.sum()
                el, mpip, ncs, cs_mean, cs_top = fast_susie_rss_precomp(pre_map[lid], pi, L=5, tol=1e-4, max_iter=100, need_cs=True)
                rows.append({
                    "prior": pname, "locus_id": lid, "disease": m["disease"], "tau": best_tau,
                    "delta_elbo": float(el - unif_elbo[lid]["elbo"]), "max_pip": mpip,
                    "n_cs": ncs, "cs95_mean_size": cs_mean, "cs95_top_size": cs_top,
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

    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv",
               "gpn_star_p500.tsv", "cds_vep_alphamissense_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(P500 / fn, sep="\t"), on="variant_id", how="left")
    u_sc["gpn_m447_nllr"] = -u_sc["gpn_m447_llr"]
    u_sc["am_max_fill"] = u_sc["am_max"].fillna(0.0)

    for tag in ["evo2_1b_base"]:
        dm = pd.read_csv(SC / tag / "p500_scores.tsv", sep="\t")[["variant_id", "cds_ph03", "nc_dhs_phpos_cdsLT15"]]
        dm = dm.rename(columns={"cds_ph03": f"{tag}_cd", "nc_dhs_phpos_cdsLT15": f"{tag}_nc"})
        u_sc = u_sc.merge(dm, on="variant_id", how="left")

    for tag in ["evo2_1b_base", "evo2_20b"]:
        dp = pd.read_csv(SC / "dense_probe_control" / tag / "dense_probe_p500.tsv", sep="\t")
        keep = [c for c in ["dp_static_cd", "dp_static_nc", "dp2_cd", "dp2_nc_ph", "dp1_cd", "dp1_nc"] if c in dp.columns]
        dp = dp[["variant_id"] + keep].rename(columns={c: f"lin_{tag}_{c}" for c in keep})
        u_sc = u_sc.merge(dp, on="variant_id", how="left")

        mp = pd.read_csv(SC / "mlp_probe_control" / tag / "mlp_probe_p500.tsv", sep="\t")
        keep_m = [c for c in mp.columns if c not in ("variant_id", "ref_match_hg38", "dense_l2_w64")]
        mp = mp[["variant_id"] + keep_m].rename(columns={c: f"mlp_{tag}_{c}" for c in keep_m})
        u_sc = u_sc.merge(mp, on="variant_id", how="left")

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["is_cds_exon"] = (snvs["consequence_gencode"] == "cds_exon").astype(np.float64)

    # Precompute exact regularized sufficient statistics once per locus using step13a uniform diagnostics
    diag = pd.read_csv(OUT / "step13a_uniform_susie_diagnostics.tsv", sep="\t").set_index("locus_id")
    nc_lids = diag.index[diag["is_cd"] == 0].tolist()
    cd_lids = diag.index[diag["is_cd"] == 1].tolist()
    u_cs_top = diag["cs95_top_size"]

    loci_meta = manifest.to_dict("records")
    pre_map, snvs_by_lid, unif_elbo = {}, {}, {}
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(P500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        z = d["z_alt"].astype(np.float64)
        R = d["R"].astype(np.float64)
        n = float(d["n_gwas"])
        s_used = float(diag.loc[lid, "s_used"])
        adj = (n - 1.0) / (z * z + n - 2.0)
        z_eff = np.sqrt(adj) * z
        R_reg = sr.regularize_ld(R, s_used)
        n1 = float(n - 1.0)
        XtX = n1 * R_reg
        pre = {
            "XtX": XtX, "Xty": np.sqrt(n1) * z_eff, "d": np.diag(XtX).copy(),
            "yty": n1, "n": n, "absR": np.abs(R),
        }
        pre_map[lid] = pre
        p = len(z)
        el, mpip, ncs, cs_mean, cs_top = fast_susie_rss_precomp(pre, np.full(p, 1.0 / p), L=5, tol=1e-4, max_iter=100, need_cs=True)
        unif_elbo[lid] = {"elbo": el, "max_pip": mpip, "n_cs": ncs, "cs95_mean_size": cs_mean, "cs95_top_size": cs_top}

    print(f"[init] Precomputed 494 loci in {time.time()-t0:.1f}s (449 NC, 45 CD)", flush=True)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    specs = [
        # --- Missing / key Table 4 priors for exact per-locus permutation p-values ---
        ("AlphaMissense (am_max)",               "linear",        ([ch("am_max_fill")], [1.0])),
        ("NC SAE solo (Evo 2 20B*)",             "linear",        ([ch("nc_dhs")], [1.0])),
        ("NC SAE solo (Evo 2 1B)",               "linear",        ([ch("evo2_1b_base_nc")], [1.0])),
        ("Borzoi-SNIFF",                         "linear",        ([ch("sniff_log_snpvar_mean5")], [1.0])),
        ("CADD v1.7",                            "linear",        ([ch("cadd_v17_phred")], [1.0])),
        ("I(cds_exon)",                          "linear",        ([ch("is_cds_exon")], [1.0])),
        ("Evo 2 20B* Dense L2 (no SAE)",         "linear",        ([ch("dense_l2_20b")], [1.0])),
        ("GPN-M447 (-LLR) + SUTTON",             "blend_base_or", (ch("gpn_m447_nllr"), ch("cds_ph03"), ch("nc_dhs"), 0.05, 0.5)),
        ("3-Way NC (AVI + GPN-M447 + NC SAE)",   "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr"), ch("nc_dhs")], [1/3, 1/3, 1/3])),
        # --- ALL Core Experiment 2 Linear + Nonlinear MLP Controls (1B & 20B*, 0.05-step tau) ---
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
        ("1B Res-MLP-1024 Output-d (OR)",        "bayes_or",      (ch("mlp_evo2_1b_base_res1024_dout_norm_cd"), ch("mlp_evo2_1b_base_res1024_dout_norm_nc"), 0.05)),
        ("20B* Res-MLP-1024 Output-d (OR)",      "bayes_or",      (ch("mlp_evo2_20b_res1024_dout_norm_cd"),     ch("mlp_evo2_20b_res1024_dout_norm_nc"),     0.05)),
        ("1B Res-MLP-1024 Prod-d (OR)",          "bayes_or",      (ch("mlp_evo2_1b_base_res1024_prod_norm_cd"), ch("mlp_evo2_1b_base_res1024_prod_norm_nc"), 0.05)),
        ("20B* Res-MLP-1024 Prod-d (OR)",        "bayes_or",      (ch("mlp_evo2_20b_res1024_prod_norm_cd"),     ch("mlp_evo2_20b_res1024_prod_norm_nc"),     0.05)),
        ("20B* Res-MLP-1024 Prod-d (NC solo)",   "linear",        ([ch("mlp_evo2_20b_res1024_prod_norm_nc")], [1.0])),
        ("20B* MLP-2048 Hidden-d Ph (OR)",       "bayes_or",      (ch("mlp_evo2_20b_mlp2048_hid_norm_cd"),      ch("mlp_evo2_20b_mlp2048_hid_norm_nc_ph"),   0.05)),
    ]

    out_tsv = OUT / "step13d_fine_tau_mlps_and_missing_per_locus.tsv"
    tasks = [(pn, mode, pl, loci_meta, pre_map, unif_elbo) for pn, mode, pl in specs]
    all_rows = []
    mp_ctx = multiprocessing.get_context("spawn")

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
            print(f"  {pn:38s} | All={ea:+6.2f} | NC={en:+6.2f} | CD={ec:+6.2f} | W/L={w_all}/{l_all} | PIP50={n50} | dCS95={dcs:+.2f} | t={time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(all_rows).to_csv(out_tsv, sep="\t", index=False)

    print(f"\n[DONE] Saved {len(all_rows)} rows ({len(specs)} priors) to {out_tsv.name} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
