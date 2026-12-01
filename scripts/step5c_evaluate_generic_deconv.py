"""Step 5c (Local): Comprehensive Head-to-Head Evaluation of Principled Generic SAE Deconvolution
Methods (1: Purifying Selection, 2: Neutral-SNP Whitening + Spatial Sharpness, 3: Single-Target
PhyloP Conservation Projection) vs. v1 Hand-Picked Masks and ALL External Baselines on:
  - TraitGym Even-Chr UKBB Complex GWAS (n=1,510; 151 1:9 groups)
  - TraitGym Even-Chr Mendelian Non-Coding (n=740; 74 1:9 groups)
  - HD GWAS High-LD (r2 >= 0.8), Within-Coding (23 SNVs), Non-Coding (L03 PMS1, rs3512), and Bayesian SuSiE-RSS!

Note: Exploratory development comparison (not pre-registered); winning generic method will be locked
and validated on a fresh untouched held-out split next.
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss

RAW5 = BASE / "results/step5_colab_raw"
RES = BASE / "results"
TG_DATA = BASE / "data/traitgym"

CANONICAL_LOCUS_GENES = {
    "L03_chr2": "PMS1", "L05_chr3": "MLH1", "L07_chr5": "MSH3", "L10_chr7": "PMS2",
    "L11_chr8": "RRM2B", "L12_chr11": "CCDC82", "L13_chr15": "FAN1", "L14_chr19": "LIG1",
}


def load_sparse_bundle(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    mats = {}
    for name in ("loss_w64", "gain_w64", "loss_exp", "gain_exp"):
        mats[name] = sp.csr_matrix(
            (d[f"{name}_data"], d[f"{name}_indices"], d[f"{name}_indptr"]),
            shape=tuple(d[f"{name}_shape"]),
            dtype=np.float32,
        )
    meta = pd.read_csv(npz_path.with_suffix(".tsv"), sep="\t")
    return meta, mats


def log1p_csr(M: sp.csr_matrix) -> sp.csr_matrix:
    out = M.copy()
    out.data = np.log1p(np.maximum(out.data, 0.0))
    return out


def auprc_by_chrom_weighted(y, s, chroms):
    tot_w, acc = 0.0, 0.0
    for ch in np.unique(chroms):
        m = (chroms == ch) & np.isfinite(s)
        if m.sum() == 0 or y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        acc += float(m.sum()) * average_precision_score(y[m], s[m])
        tot_w += float(m.sum())
    return acc / tot_w if tot_w > 0 else np.nan


def group_rank_stats(y, s, groups):
    pcts, top1s = [], []
    for g in np.unique(groups):
        m = (groups == g)
        yg, sg = y[m], s[m]
        pi = np.where(yg == 1)[0]
        if len(pi) != 1 or not np.isfinite(sg[pi[0]]):
            continue
        t = sg[pi[0]]
        v = sg[np.isfinite(sg)]
        rk = np.sum(v > t) + 0.5 * (np.sum(v == t) + 1.0)
        pcts.append(1.0 - (rk - 1.0) / max(len(v) - 1.0, 1.0))
        top1s.append(1.0 if rk <= 1.001 else 0.0)
    return float(np.mean(pcts)), float(np.mean(top1s))


def compute_rank_pct(scores, target_idx):
    vals = np.asarray(scores, dtype=np.float64)
    t = vals[target_idx]
    v = vals[np.isfinite(vals)]
    if not np.isfinite(t) or len(v) <= 1:
        return np.nan, np.nan, np.nan
    rk = np.sum(v > t) + 0.5 * (np.sum(v == t) + 1.0)
    return float(rk), float(1.0 - (rk - 1.0) / (len(v) - 1.0)), float(1.0 / rk)


def fit_generic_deconv_scorers(st1: dict, cal_meta: pd.DataFrame, cal_mats: dict):
    """Build ALL generic, filter-free 32,768-dim weight vectors strictly from ODD chromosomes!"""
    D = 32768
    scorers = {}  # name -> (family, fn(mats_dict) -> np.ndarray[N])

    # Pre-extract odd-chr Stage 1 conservation & sharpness stats
    cnt = st1["feat_cnt"].astype(np.float64)
    run_cont = st1["feat_run_cont"].astype(np.float64)
    p_cont = np.where(cnt > 0, np.clip(run_cont / np.maximum(cnt, 1.0), 0.0, 0.999), 0.5)
    sharpness = 1.0 - p_cont  # high = sharp short spike (motif), low = long plateau (repeat/region)

    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_mean_g = float(st1["phylop_mean"])
    ph_raw_diff = np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - ph_mean_g, 0.0)
    # Empirical-Bayes shrunk PhyloP enrichment per feature
    w_phylop_eb = (ph_cnt / (ph_cnt + 50.0)) * ph_raw_diff
    w_phylop_pos = np.maximum(w_phylop_eb, 0.0)

    pc_cnt = st1["feat_phast_cnt"].astype(np.float64)
    pc_mean_g = float(st1["phast_mean"])
    pc_raw_diff = np.where(pc_cnt > 0, st1["feat_phast_bin_sum"] / np.maximum(pc_cnt, 1.0) - pc_mean_g, 0.0)
    w_phast_eb = (pc_cnt / (pc_cnt + 50.0)) * pc_raw_diff
    w_phast_pos = np.maximum(w_phast_eb, 0.0)

    # Best streaming multi-feature Ridge PhyloP vector (selected strictly by internal odd-chr R^2!)
    best_r_idx = int(np.argmax(st1["ridge_val_r2"]))
    w_ridge_ph = st1["w_ridge_phylop"][best_r_idx].astype(np.float64)
    w_ridge_ph_pos = np.maximum(w_ridge_ph, 0.0)
    # Closed-form diagonal-Ridge activation-weighted PhyloP slope (zero SGD noise!)
    f_sum = st1["feat_sum"].astype(np.float64)
    f_ssq = st1["feat_sum_sq"].astype(np.float64)
    w_phylop_diag_ridge = (st1["feat_phylop_w_sum"].astype(np.float64) - ph_mean_g * f_sum) / (f_ssq + 500.0)
    w_phylop_diag_pos = np.maximum(w_phylop_diag_ridge, 0.0)
    print(f"Stage 1 PhyloP447 Ridge best internal odd-chr R^2={st1['ridge_val_r2'][best_r_idx]:.4f} (wd={st1['ridge_lambdas'][best_r_idx]})")
    print(f"  PhyloP EB weight quantiles: {np.quantile(w_phylop_eb[cnt>=20], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3)}")
    print(f"  Sharpness (1-p_cont) quantiles: {np.quantile(sharpness[cnt>=20], [0.05, 0.25, 0.5, 0.75, 0.95]).round(3)}")

    # Extract odd-chr calibration subsets
    m_common = (cal_meta["role"] == "common_af05").values
    m_common_u = m_common & (cal_meta["pool"] == "uniform").values
    m_local = (cal_meta["role"] == "local_denovo").values
    m_local_u = m_local & (cal_meta["pool"] == "uniform").values
    m_global = (cal_meta["role"] == "global_denovo").values
    print(f"Stage 2 odd-chr calibration counts: common={m_common.sum()} (uniform={m_common_u.sum()}), local_denovo={m_local.sum()} (uniform={m_local_u.sum()}), global_denovo={m_global.sum()}")

    # --- METHOD 2: Neutral-SNP Whitening + Spatial Sharpness (ZERO labels, ZERO classifier!) ---
    for win_tag, lk, gk in [("exp", "loss_exp", "gain_exp"), ("w64", "loss_w64", "gain_w64")]:
        A_cal_c = cal_mats[lk][m_common] + cal_mats[gk][m_common]
        L_cal_c = cal_mats[lk][m_common]
        n_c = float(m_common.sum())

        # Neutral-SNP mean, sd, and document-frequency (IDF) on common AF>5% SNPs!
        mean_A = np.asarray(A_cal_c.mean(axis=0)).ravel()
        mean_A2 = np.asarray(A_cal_c.multiply(A_cal_c).mean(axis=0)).ravel()
        sd_A = np.sqrt(np.maximum(mean_A2 - mean_A ** 2, 0.0))

        mean_L = np.asarray(L_cal_c.mean(axis=0)).ravel()
        mean_L2 = np.asarray(L_cal_c.multiply(L_cal_c).mean(axis=0)).ravel()
        sd_L = np.sqrt(np.maximum(mean_L2 - mean_L ** 2, 0.0))

        # Neutral shift frequency (fraction of common AF>5% SNPs that perturb feature j!)
        df_A = np.asarray((A_cal_c > 0.1).sum(axis=0)).ravel().astype(np.float64)
        idf_A = np.log((n_c + 5.0) / (df_A + 5.0))  # smooth IDF: frequent neutral shifters -> near 0!
        idf_sq = idf_A ** 2

        # Floor sd at 25th percentile of active neutral features so unseen/dead features don't explode!
        pos_sds = sd_A[df_A >= 5]
        sd_floor = float(np.median(pos_sds)) if len(pos_sds) > 0 else 1.0
        inv_sd_A = 1.0 / (sd_A + sd_floor)
        inv_sd_L = 1.0 / (sd_L + sd_floor)

        # Active human filter? Keep completely generic: weight by neutral-IDF or inv_sd!
        # Also compute common-SNP shift-weighted baseline expectation for principled centering & scale-free ratios!
        mean_A_sum = float(mean_A.sum()) + 1e-12
        p_com = mean_A / mean_A_sum
        idf_centered = idf_A - float(np.dot(p_com, idf_A))
        w_idf_sharp = idf_A * sharpness

        scorers[f"M2_Neutral_Whitened_L1_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=inv_sd_A: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M2_Neutral_IDF_L1_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=idf_A: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M2_Neutral_IDF2_Loss_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, w=idf_sq: np.asarray(mats[lk] @ w).ravel(),
        )
        scorers[f"M2_Neutral_IDF_Centered_L1_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=idf_centered: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M2_Neutral_IDF_MeanPerShift_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=idf_A: np.asarray((mats[lk] + mats[gk]) @ w).ravel() / (np.asarray((mats[lk] + mats[gk]).sum(axis=1)).ravel() + 1.0),
        )
        scorers[f"M2_Neutral_IDF_x_Sharp_MeanPerShift_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=w_idf_sharp: np.asarray((mats[lk] + mats[gk]) @ w).ravel() / (np.asarray((mats[lk] + mats[gk]).sum(axis=1)).ravel() + 1.0),
        )
        scorers[f"M2_Neutral_Whitened_Sharp_L1_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, gk=gk, w=inv_sd_A * sharpness: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M2_Neutral_IDF_Sharp_Loss_{win_tag}"] = (
            "M2: Neutral-Whitened",
            lambda mats, lk=lk, w=idf_A * sharpness: np.asarray(mats[lk] @ w).ravel(),
        )

    # --- METHOD 1: Purifying-Selection SAE Deconvolution (100% Annotation-Free!) ---
    learned_weights = {}
    for win_tag, lk, gk in [("exp", "loss_exp", "gain_exp"), ("w64", "loss_w64", "gain_w64")]:
        L_log = log1p_csr(cal_mats[lk])
        G_log = log1p_csr(cal_mats[gk])
        X_lg = sp.hstack([L_log, G_log], format="csr")
        A_log = log1p_csr(cal_mats[lk] + cal_mats[gk])

        # Evaluate 4 selection contrast definitions:
        # (a) Local uniform only (100% uniform odd-chr sampling!)
        # (b) Local all pairs (uniform + panel)
        # (c) Global de novo vs Common AF>5% (CADD-style!)
        # (d) Combined (Local + Global de novo vs Common AF>5%)
        sel_configs = [
            ("LocalUnif", m_local_u, m_common_u),
            ("LocalAll", m_local, m_common),
            ("GlobalCADD", m_global, m_common),
            ("Combined", m_local | m_global, m_common),
        ]
        for stag, m_pos, m_neg in sel_configs:
            keep = m_pos | m_neg
            y_sel = m_pos[keep].astype(int)

            # 1a. Closed-form Empirical-Bayes log-ratio contrast (zero overfitting!)
            mu_pos = np.asarray(A_log[m_pos].mean(axis=0)).ravel()
            mu_neg = np.asarray(A_log[m_neg].mean(axis=0)).ravel()
            alpha = 0.02
            w_eb = np.log((mu_pos + alpha) / (mu_neg + alpha))
            w_eb_pos = np.maximum(w_eb, 0.0)
            scorers[f"M1_SelEB_{stag}_signed_{win_tag}"] = (
                "M1: Purifying-Selection",
                lambda mats, lk=lk, gk=gk, w=w_eb: np.asarray(log1p_csr(mats[lk] + mats[gk]) @ w).ravel(),
            )
            scorers[f"M1_SelEB_{stag}_pos_{win_tag}"] = (
                "M1: Purifying-Selection",
                lambda mats, lk=lk, gk=gk, w=w_eb_pos: np.asarray(log1p_csr(mats[lk] + mats[gk]) @ w).ravel(),
            )

            # 1b. L2-regularized Logistic Regression on [log1p(L), log1p(G)] (65,536 sparse dims!)
            clf = LogisticRegressionCV(
                Cs=np.logspace(-3.5, 0, 7), cv=5, penalty="l2", solver="liblinear",
                n_jobs=-1, max_iter=300, scoring="roc_auc", class_weight="balanced", random_state=42,
            )
            clf.fit(X_lg[keep], y_sel)
            w_lr = clf.coef_[0].astype(np.float64)
            w_l = w_lr[:D]
            w_g = w_lr[D:]
            if win_tag == "w64":
                learned_weights[f"M1_SelLR_{stag}"] = 0.5 * (w_l + w_g)
                learned_weights[f"M1_SelEB_{stag}"] = w_eb
                print(f"  M1_SelLR_{stag} (w64): best C={clf.C_[0]:.4g}, odd-chr CV AUROC={clf.scores_[1].mean(axis=0).max():.4f}", flush=True)

            scorers[f"M1_SelLR_{stag}_{win_tag}"] = (
                "M1: Purifying-Selection",
                lambda mats, lk=lk, gk=gk, wl=w_l, wg=w_g: np.asarray(log1p_csr(mats[lk]) @ wl + log1p_csr(mats[gk]) @ wg).ravel(),
            )

        # 1c. Exact Matched-Pair Conditional Logistic Regression (cancels ALL local GC/chromatin/repeat confounders!)
        for ptag, pool_filter in [("LocalUnif", cal_meta["pool"].values == "uniform"), ("LocalAll", np.ones(len(cal_meta), dtype=bool))]:
            sub_c = cal_meta[(cal_meta["role"] == "common_af05").values & pool_filter].sort_values("pair_id")
            sub_t = cal_meta[(cal_meta["role"] == "local_denovo").values & pool_filter].sort_values("pair_id")
            common_pids = np.intersect1d(sub_c["pair_id"].values, sub_t["pair_id"].values)
            row_c = cal_meta[(cal_meta["role"] == "common_af05") & (cal_meta["pair_id"].isin(common_pids))].sort_values("pair_id").index.values
            row_t = cal_meta[(cal_meta["role"] == "local_denovo") & (cal_meta["pair_id"].isin(common_pids))].sort_values("pair_id").index.values
            X_diff = X_lg[row_t] - X_lg[row_c]
            rng_p = np.random.default_rng(42)
            s_flip = rng_p.choice([-1.0, 1.0], size=len(row_c))
            X_cond = sp.diags(s_flip) @ X_diff
            y_cond = (s_flip > 0).astype(int)
            clf_cond = LogisticRegressionCV(
                Cs=np.logspace(-3.5, 0, 7), cv=5, penalty="l2", solver="liblinear",
                n_jobs=-1, fit_intercept=False, max_iter=300, scoring="roc_auc", random_state=42,
            )
            clf_cond.fit(X_cond, y_cond)
            wc = clf_cond.coef_[0].astype(np.float64)
            wcl, wcg = wc[:D], wc[D:]
            if win_tag == "w64":
                learned_weights[f"M1_CondLogit_{ptag}"] = 0.5 * (wcl + wcg)
                print(f"  M1_CondLogit_{ptag} (w64, pairs={len(row_c)}): best C={clf_cond.C_[0]:.4g}, pair-CV AUROC={clf_cond.scores_[1].mean(axis=0).max():.4f}", flush=True)
            scorers[f"M1_CondLogit_{ptag}_{win_tag}"] = (
                "M1: Purifying-Selection",
                lambda mats, lk=lk, gk=gk, wl=wcl, wg=wcg: np.asarray(log1p_csr(mats[lk]) @ wl + log1p_csr(mats[gk]) @ wg).ravel(),
            )

    # --- METHOD 3: Single-Target Conservation Projection (ZERO region masks, sequence-only at inference!) ---
    learned_weights["M3_PhyloP_EB"] = w_phylop_eb
    learned_weights["M3_PhyloP_Ridge"] = w_ridge_ph
    learned_weights["M2_Sharpness"] = sharpness
    # Neutral IDF on w64 for audit
    df_c64 = np.asarray(((cal_mats["loss_w64"][m_common] + cal_mats["gain_w64"][m_common]) > 0.1).sum(axis=0)).ravel().astype(np.float64)
    idf_c64 = np.log((float(m_common.sum()) + 5.0) / (df_c64 + 5.0))
    learned_weights["M2_Neutral_IDF"] = idf_c64
    learned_weights["M2_IDF_x_Sharp"] = idf_c64 * sharpness

    for win_tag, lk, gk in [("exp", "loss_exp", "gain_exp"), ("w64", "loss_w64", "gain_w64")]:
        A_com_w = cal_mats[lk][m_common] + cal_mats[gk][m_common]
        mean_com_w = np.asarray(A_com_w.mean(axis=0)).ravel()
        p_com_w = mean_com_w / (float(mean_com_w.sum()) + 1e-12)
        w_phylop_com_c = w_phylop_eb - float(np.dot(p_com_w, w_phylop_eb))
        w_phylop_neg = np.maximum(-w_phylop_eb, 0.0)

        # Signed & positive PhyloP-EB weights
        scorers[f"M3_Cons_PhyloP_EB_signed_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_eb: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_EB_ComCentered_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_com_c: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_EB_MeanPerShift_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_eb: np.asarray((mats[lk] + mats[gk]) @ w).ravel() / (np.asarray((mats[lk] + mats[gk]).sum(axis=1)).ravel() + 1.0),
        )
        scorers[f"M3_Cons_PhyloP_EB_PosOverNeg_LogRatio_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, wp=w_phylop_pos, wn=w_phylop_neg: np.log((np.asarray((mats[lk] + mats[gk]) @ wp).ravel() + 0.5) / (np.asarray((mats[lk] + mats[gk]) @ wn).ravel() + 0.5)),
        )
        scorers[f"M3_Cons_PhyloP_EB_pos_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_EB_pos_Loss_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, w=w_phylop_pos: np.asarray(mats[lk] @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_EB_log1p_signed_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_eb: np.asarray(log1p_csr(mats[lk] + mats[gk]) @ w).ravel(),
        )
        # Multi-feature Ridge conservation projection (automatically orthogonalizes against GC & repeats!)
        scorers[f"M3_Cons_PhyloP_Ridge_signed_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_ridge_ph: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_Ridge_pos_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_ridge_ph_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_Ridge_pos_Loss_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, w=w_ridge_ph_pos: np.asarray(mats[lk] @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_Ridge_NetDrop_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_ridge_ph: np.asarray((mats[lk] - mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_DiagRidge_signed_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_diag_ridge: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_DiagRidge_pos_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_diag_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhyloP_DiagRidge_log1p_signed_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phylop_diag_ridge: np.asarray(log1p_csr(mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhastCons_EB_signed_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phast_eb: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M3_Cons_PhastCons_EB_pos_L1_{win_tag}"] = (
            "M3: Conservation-Proj",
            lambda mats, lk=lk, gk=gk, w=w_phast_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )

    # --- METHOD 4: Generic Combinations (Neutral-Whitened x Conservation, Selection + Conservation) ---
    for win_tag, lk, gk in [("exp", "loss_exp", "gain_exp"), ("w64", "loss_w64", "gain_w64")]:
        A_cal_c = cal_mats[lk][m_common] + cal_mats[gk][m_common]
        df_A = np.asarray((A_cal_c > 0.1).sum(axis=0)).ravel().astype(np.float64)
        idf_A = np.log((float(m_common.sum()) + 5.0) / (df_A + 5.0))

        w_idf_ph_signed = idf_A * w_phylop_eb
        w_idf_ph_pos = idf_A * w_phylop_pos
        w_idf_ridge_signed = idf_A * w_ridge_ph
        w_idf_ridge_pos = idf_A * w_ridge_ph_pos
        w_sharp_ph_pos = sharpness * w_phylop_pos

        scorers[f"M4_NeutralIDF_x_PhyloP_signed_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, w=w_idf_ph_signed: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M4_NeutralIDF_x_PhyloP_pos_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, w=w_idf_ph_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M4_NeutralIDF_x_RidgePh_signed_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, w=w_idf_ridge_signed: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M4_NeutralIDF_x_RidgePh_pos_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, w=w_idf_ridge_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        scorers[f"M4_Sharp_x_PhyloP_pos_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, w=w_sharp_ph_pos: np.asarray((mats[lk] + mats[gk]) @ w).ravel(),
        )
        w_ph_neg = np.maximum(-w_phylop_eb, 0.0)
        scorers[f"M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_{win_tag}"] = (
            "M4: Generic Hybrid",
            lambda mats, lk=lk, gk=gk, wp=w_idf_ph_pos, wn=w_ph_neg: np.log((np.asarray((mats[lk] + mats[gk]) @ wp).ravel() + 0.5) / (np.asarray((mats[lk] + mats[gk]) @ wn).ravel() + 0.5)),
        )

    return scorers, learned_weights


def audit_learned_weights_vs_atlas(learned_weights: dict):
    """Post-hoc check: did annotation-free purifying selection / neutral-IDF / PhyloP automatically
    discover repeats vs coding vs dELS enhancers without ever seeing a BED track?"""
    a = np.load(RES / "colab_raw/sae_feature_atlas.npz", allow_pickle=True)
    tracks = [str(x) for x in a["track_names"]]
    tidx = {t: i for i, t in enumerate(tracks)}
    fa = a["discovery_feat_active"].astype(float)
    ft = a["discovery_feat_track_active"].astype(float)
    br = a["discovery_track_tokens"].astype(float) / float(a["discovery_total_tokens"])
    fold = np.where(fa[:, None] >= 20, (ft / np.maximum(fa[:, None], 1.0)) / np.maximum(br[None, :], 1e-12), 0.0)

    m_act = a["mask_active_human"].astype(bool)
    m_rep = a["mask_repeat"].astype(bool)
    m_cs = a["mask_coding_splice"].astype(bool)
    m_ru = a["mask_reg_utr"].astype(bool)
    m_dels = m_act & (~m_rep) & (fold[:, tidx["ccre_dELS"]] >= 2.0)
    m_pls = m_act & (~m_rep) & (fold[:, tidx["ccre_PLS"]] >= 2.0)
    m_unmap = m_act & (~m_rep) & (~a["mask_func_all"].astype(bool))
    m_gc = m_act & (~m_rep) & (fold[:, tidx["is_GC"]] >= 1.5)

    cats = [
        ("repeat_artifact", m_rep),
        ("unmapped_nonrep", m_unmap),
        ("gc_enriched_nr", m_gc),
        ("ccre_dELS", m_dels),
        ("ccre_PLS", m_pls),
        ("reg_utr", m_ru),
        ("coding_splice", m_cs),
    ]
    rows = []
    for wname, w in learned_weights.items():
        row = {"weight_method": wname}
        for cname, cm in cats:
            row[cname] = float(np.mean(w[cm]))
        # Mann-Whitney p-value: coding_splice vs repeat, and dELS vs repeat
        row["p_cs_vs_rep"] = float(stats.mannwhitneyu(w[m_cs], w[m_rep], alternative="greater").pvalue)
        row["p_dels_vs_rep"] = float(stats.mannwhitneyu(w[m_dels], w[m_rep], alternative="greater").pvalue)
        rows.append(row)
    df_aud = pd.DataFrame(rows)
    df_aud.to_csv(RES / "step5_learned_weights_mechanistic_audit.tsv", sep="\t", index=False)
    print("\n=== MECHANISTIC WEIGHT AUDIT (Did Generic Methods Automatically Discover Repeats vs Biology?) ===")
    print(df_aud.to_string(index=False))
    return df_aud


def evaluate_on_traitgym(scorers: dict, tg_meta: pd.DataFrame, tg_mats: dict):
    """Evaluate all generic methods head-to-head against v1 masks & official baselines on TraitGym."""
    tg_m_prev = pd.read_csv(RES / "traitgym_mendelian_merged_scores.tsv", sep="\t")
    tg_c_prev = pd.read_csv(RES / "traitgym_complex_merged_scores.tsv", sep="\t")

    out_rows = []
    score_store = {"mendelian": {}, "complex": {}}
    for ds, prev_df in [("mendelian", tg_m_prev), ("complex", tg_c_prev)]:
        sub_mask = (tg_meta["dataset"] == ds).values
        sub_meta = tg_meta[sub_mask].reset_index(drop=True)
        # Verify exact alignment with prev_df
        assert (sub_meta["var_uid"].values == prev_df["var_uid"].values).all(), f"UID mismatch on {ds}!"
        sub_mats = {k: v[sub_mask] for k, v in tg_mats.items()}
        y = prev_df["label"].values.astype(int)
        chroms = prev_df["chrom"].astype(str).values
        groups = prev_df["match_group"].astype(str).values

        # First include key reference benchmarks from v1 & official TraitGym
        refs = [
            ("v1_Unfilt_SAE", "v1 Reference", prev_df["sae_unfilt_l1_w64"].values),
            ("v1_HD_Func_SAE", "v1 Reference", prev_df["sae_func_l1_w64"].values),
            ("v1_cCRE_Enh_SAE", "v1 Reference", prev_df["sae_ccre_enh_l1_w64"].values),
            ("v1_Func_over_Rep", "v1 Reference", prev_df["sae_func_over_rep_w64"].values),
            ("v1_dELS_over_Rep_expl", "v1 Reference", prev_df["sae_dels_over_rep_w64"].values),
            ("Official_Evo2_7B_LLR", "External", prev_df["off_evo2_7b_LLR.minus.score"].values),
            ("Official_Evo2_40B_LLR", "External", prev_df["off_evo2_40b_LLR.minus.score"].values),
            ("Official_Borzoi_L2", "External", prev_df["off_Borzoi_L2_L2.plus.all"].values),
            ("Official_Enformer_L2", "External", prev_df["off_Enformer_L2_L2.plus.all"].values),
            ("Official_GPN_MSA_LLR", "External", prev_df["off_GPN-MSA_LLR.minus.score"].values),
            ("Official_PhyloP_241m", "External", prev_df["off_phyloP-241m.plus.score"].values),
            ("Official_CADD_Raw", "External", prev_df["off_CADD.plus.RawScore"].values),
        ]
        for name, fam, s in refs:
            ap_w = auprc_by_chrom_weighted(y, s, chroms)
            ap_g = float(average_precision_score(y[np.isfinite(s)], s[np.isfinite(s)]))
            auc_g = float(roc_auc_score(y[np.isfinite(s)], s[np.isfinite(s)]))
            gp, gt1 = group_rank_stats(y, s, groups)
            out_rows.append({"dataset": ds, "method": name, "family": fam, "auprc_chrom_w": ap_w, "auprc_global": ap_g, "auroc": auc_g, "grp_rank_pct": gp, "grp_top1": gt1})
            score_store[ds][name] = s

        # Now score every generic deconvolution method!
        for name, (fam, fn) in scorers.items():
            s = fn(sub_mats)
            score_store[ds][name] = s
            ap_w = auprc_by_chrom_weighted(y, s, chroms)
            ap_g = float(average_precision_score(y, s))
            auc_g = float(roc_auc_score(y, s))
            gp, gt1 = group_rank_stats(y, s, groups)
            out_rows.append({"dataset": ds, "method": name, "family": fam, "auprc_chrom_w": ap_w, "auprc_global": ap_g, "auroc": auc_g, "grp_rank_pct": gp, "grp_top1": gt1})

    res_tg = pd.DataFrame(out_rows)
    res_tg.to_csv(RES / "step5_traitgym_generic_deconv_summary.tsv", sep="\t", index=False)

    for ds in ("complex", "mendelian"):
        print(f"\n=== STEP 5 TRAITGYM {ds.upper()} — TOP GENERIC METHODS vs v1 & EXTERNAL ===")
        sub = res_tg[res_tg["dataset"] == ds].sort_values("auprc_chrom_w", ascending=False)
        print(sub.head(25).to_string(index=False))
        # Also print best of each family M1, M2, M3, M4!
        print(f"\n--- Best per family on {ds.upper()} ---")
        for fam in ["M1: Purifying-Selection", "M2: Neutral-Whitened", "M3: Conservation-Proj", "M4: Generic Hybrid"]:
            fsub = sub[sub["family"] == fam]
            if len(fsub) > 0:
                print(fsub.head(3).to_string(index=False))
    return res_tg, score_store


def evaluate_on_hd_and_susie(scorers: dict, hd_meta: pd.DataFrame, hd_mats: dict):
    """Evaluate all generic methods on HD High-LD (r2 >= 0.8), Within-Coding (23 SNVs),
    Non-Coding (L03 PMS1, rs3512), AND Bayesian SuSiE-RSS (tau=1.0) across all 8 loci!"""
    hd = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    benchmarks = pd.read_csv(RES / "step1_benchmarks_inventory.tsv", sep="\t")

    # Align hd_meta to hd row order by variant_id
    m_idx = {v: i for i, v in enumerate(hd_meta["variant_id"].values)}
    perm = np.array([m_idx[v] for v in hd["variant_id"].values], dtype=int)
    hd_mats_aligned = {k: v[perm] for k, v in hd_mats.items()}

    # Preload r2 maps for High-LD ranking
    ld_r2_cache = {}
    for lid in benchmarks["locus_id"].unique():
        d = np.load(BASE / f"data/ld_matrices/{lid}_eur_r2.npz", allow_pickle=True)
        ld_r2_cache[lid] = ({str(v): i for i, v in enumerate(d["variant_ids"])}, d["r2"])

    # Preload signed LD maps for SuSiE-RSS
    vid_to_row = {v: i for i, v in enumerate(hd["variant_id"].values)}
    signed_ld = {}
    for lid in sorted(CANONICAL_LOCUS_GENES.keys()):
        d = np.load(BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        signed_ld[lid] = {
            "vids": vids, "ridx": np.array([vid_to_row[v] for v in vids], dtype=int),
            "R": d["R"], "z_alt": d["z_alt"], "n_gwas": float(d["n_gwas"]),
        }

    # Evaluate Uniform SuSiE-RSS baseline ELBO
    unif_elbo = 0.0
    for lid, ld in signed_ld.items():
        unif_elbo += susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=None, min_s_reg=0.05)["elbo"]

    tier1_coding = {"rs150393409", "rs151322829", "rs145821638"}
    tier2_coding = set(benchmarks[benchmarks["tier"].str.contains("Tier2")]["rsid"])
    coding_mask = (hd["vclass"] == "CDS").values
    coding_t1_vs_non = coding_mask & (hd["rsid"].isin(tier1_coding).values | (~hd["rsid"].isin(tier1_coding | tier2_coding).values))
    y_coding = hd.loc[coding_t1_vs_non, "rsid"].isin(tier1_coding).astype(int).values

    # Build candidate score dict (v1 refs + CADD + all generic methods)
    cand_scores = {
        "v1_Unfilt_SAE": ("v1 Reference", hd["sae_l1_sum_w64"].values),
        "v1_HD_Func_SAE": ("v1 Reference", hd["sae_func_l1_sum_w64"].values),
        "External_CADD_v17": ("External", hd["cadd_v17_phred"].values),
        "External_PhyloP447": ("External", hd["phyloP447way"].values),
        "External_Evo2_abs_dLL": ("External", hd["abs_dll_full_mean"].values),
    }
    for name, (fam, fn) in scorers.items():
        cand_scores[name] = (fam, fn(hd_mats_aligned))
    # Also add Joint Generic M4 + CADD v1.7 (50/50 z-sum matching Step 4e Joint protocol!)
    m4_pos_hd = np.log1p(np.maximum(cand_scores["M4_NeutralIDF_x_PhyloP_pos_w64"][1], 0.0))
    cadd_hd = hd["cadd_v17_phred"].values.astype(np.float64)
    z_m4 = (m4_pos_hd - np.nanmean(m4_pos_hd)) / (np.nanstd(m4_pos_hd) + 1e-8)
    z_cd = (cadd_hd - np.nanmean(cadd_hd)) / (np.nanstd(cadd_hd) + 1e-8)
    cand_scores["Joint_M4_Generic_plus_CADD"] = ("M4: Generic Hybrid", 0.5 * (z_m4 + z_cd))

    rows = []
    for name, (fam, s_all) in cand_scores.items():
        # 1. High-LD r2 >= 0.8 & Full-locus ranking across 12 benchmarks
        pct08s, mrr08s, top1_08, pct_locs = [], [], 0, []
        rs3512_rk08 = np.nan
        for _, b in benchmarks.iterrows():
            lid = b["locus_id"]
            sub_loc = hd[hd["locus_id"] == lid].reset_index(drop=True)
            s_loc = s_all[hd["locus_id"].values == lid]
            t_loc = int(sub_loc.index[sub_loc["rsid"] == b["rsid"]][0])
            vid = sub_loc.loc[t_loc, "variant_id"]
            _, p_f, _ = compute_rank_pct(s_loc, t_loc)
            pct_locs.append(p_f)

            vmap, r2m = ld_r2_cache[lid]
            if vid in vmap:
                ib = vmap[vid]
                r2v = np.array([r2m[ib, vmap[v]] if v in vmap else 0.0 for v in sub_loc["variant_id"]])
            else:
                r2v = np.zeros(len(sub_loc))
                r2v[t_loc] = 1.0
            idx08 = np.where((r2v >= 0.8) | (np.arange(len(sub_loc)) == t_loc))[0]
            if len(idx08) >= 2:
                pos08 = int(np.where(idx08 == t_loc)[0][0])
                rk8, p8, m8 = compute_rank_pct(s_loc[idx08], pos08)
                pct08s.append(p8)
                mrr08s.append(m8)
                if rk8 <= 1.001:
                    top1_08 += 1
                if b["rsid"] == "rs3512":
                    rs3512_rk08 = rk8

        # 2. Within-coding AUROC (Tier 1 vs Non-Bench coding)
        auc_cod = float(roc_auc_score(y_coding, s_all[coding_t1_vs_non]))

        # 3. L03_chr2 (PMS1) top-1 gene
        l03_m = (hd["locus_id"] == "L03_chr2").values
        l03_top_gene = str(hd.loc[l03_m, "best_gene"].values[int(np.argmax(s_all[l03_m]))])

        # 4. Bayesian SuSiE-RSS (tau=1.0, global standardized score clipped [-3, +5])
        # Use linear z-score for signed scores & already-log-scaled scores (like CADD PHRED);
        # log1p only for heavy-tailed strictly non-negative raw L1 activation scores!
        if name != "External_CADD_v17" and np.nanmin(s_all) >= 0.0 and np.nanmax(s_all) > 20.0:
            s_tr = np.log1p(np.maximum(s_all, 0.0))
        else:
            s_tr = s_all.astype(np.float64)
        z_s = np.clip((s_tr - np.nanmean(s_tr)) / (np.nanstd(s_tr) + 1e-8), -3.0, 5.0)
        z_s = np.where(np.isfinite(z_s), z_s, 0.0)

        tot_elbo = 0.0
        pips_b = []
        rs3512_pip = np.nan
        for lid, ld in signed_ld.items():
            lp = 1.0 * z_s[ld["ridx"]]
            lp -= lp.max()
            pi = np.exp(lp)
            pi /= pi.sum()
            res = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)
            tot_elbo += res["elbo"]
            v2l = {v: i for i, v in enumerate(ld["vids"])}
            for _, b in benchmarks[benchmarks["locus_id"] == lid].iterrows():
                b_vid = hd.loc[hd["rsid"] == b["rsid"], "variant_id"].iloc[0]
                if b_vid in v2l:
                    bp = float(res["pip"][v2l[b_vid]])
                    pips_b.append(bp)
                    if b["rsid"] == "rs3512":
                        rs3512_pip = bp

        rows.append({
            "method": name, "family": fam,
            "hd_pct_08": float(np.mean(pct08s)), "hd_mrr_08": float(np.mean(mrr08s)), "hd_top1_08": int(top1_08),
            "hd_pct_loc": float(np.mean(pct_locs)), "coding_auroc": auc_cod,
            "l03_top_gene": l03_top_gene, "rs3512_rk08": rs3512_rk08, "rs3512_pip": rs3512_pip,
            "susie_mean_pip": float(np.mean(pips_b)), "susie_delta_elbo": float(tot_elbo - unif_elbo),
        })

    hd_res = pd.DataFrame(rows)
    hd_res.to_csv(RES / "step5_hd_generic_deconv_summary.tsv", sep="\t", index=False)
    print("\n=== STEP 5 HD GWAS + SuSiE-RSS — TOP GENERIC METHODS vs v1 & EXTERNAL ===")
    print(hd_res.sort_values("susie_delta_elbo", ascending=False).head(25).to_string(index=False))
    return hd_res


def main():
    st1 = dict(np.load(RAW5 / "stage1_odd_conservation_sharpness.npz", allow_pickle=True))
    cal_meta, cal_mats = load_sparse_bundle(RAW5 / "stage2_odd_selection_sparse.npz")
    hd_meta, hd_mats = load_sparse_bundle(RAW5 / "stage3_hd_940_sparse.npz")
    tg_meta, tg_mats = load_sparse_bundle(RAW5 / "stage3_traitgym_2250_sparse.npz")

    scorers, learned_weights = fit_generic_deconv_scorers(st1, cal_meta, cal_mats)
    audit_learned_weights_vs_atlas(learned_weights)
    res_tg, score_store = evaluate_on_traitgym(scorers, tg_meta, tg_mats)
    res_hd = evaluate_on_hd_and_susie(scorers, hd_meta, hd_mats)

    # Create unified cross-benchmark leaderboard (Complex AUPRC + Mendelian AUPRC + HD SuSiE Mean PIP + HD ΔELBO!)
    tg_c = res_tg[res_tg["dataset"] == "complex"][["method", "family", "auprc_chrom_w", "auprc_global", "grp_rank_pct", "grp_top1"]].rename(
        columns={"auprc_chrom_w": "complex_ap_w", "auprc_global": "complex_ap_g", "grp_rank_pct": "complex_grp_pct", "grp_top1": "complex_top1"}
    )
    tg_m = res_tg[res_tg["dataset"] == "mendelian"][["method", "auprc_chrom_w", "auprc_global", "grp_rank_pct", "grp_top1"]].rename(
        columns={"auprc_chrom_w": "mend_ap_w", "auprc_global": "mend_ap_g", "grp_rank_pct": "mend_grp_pct", "grp_top1": "mend_top1"}
    )
    uni = tg_c.merge(tg_m, on="method", how="inner").merge(
        res_hd[["method", "hd_pct_08", "coding_auroc", "susie_mean_pip", "susie_delta_elbo", "l03_top_gene", "rs3512_pip"]],
        on="method", how="left",
    )
    uni.to_csv(RES / "step5_unified_generic_leaderboard.tsv", sep="\t", index=False)
    print("\n=== UNIFIED CROSS-BENCHMARK LEADERBOARD (Complex GWAS + Mendelian + HD SuSiE-RSS) ===")
    print(uni.sort_values("complex_ap_w", ascending=False).head(30).to_string(index=False))

    # Paired cluster-bootstrap significance tests for TOP generic method of each family (M1..M4) on TraitGym!
    import statsmodels.api as sm
    from step4f_analyze_traitgym_significance import paired_cluster_bootstrap_auprc
    tg_m_prev = pd.read_csv(RES / "traitgym_mendelian_merged_scores.tsv", sep="\t")
    tg_c_prev = pd.read_csv(RES / "traitgym_complex_merged_scores.tsv", sep="\t")

    sig_rows = []
    lr_rows = []
    for ds, prev_df in [("complex", tg_c_prev), ("mendelian", tg_m_prev)]:
        y = prev_df["label"].values.astype(int)
        groups = prev_df["match_group"].astype(str).values
        sub_tg = res_tg[res_tg["dataset"] == ds]
        top_generic = []
        for fam in ["M1: Purifying-Selection", "M2: Neutral-Whitened", "M3: Conservation-Proj", "M4: Generic Hybrid"]:
            fs = sub_tg[sub_tg["family"] == fam].sort_values("auprc_chrom_w", ascending=False)
            if len(fs) > 0:
                top_generic.append(fs.iloc[0]["method"])

        comps = ["v1_Unfilt_SAE", "v1_HD_Func_SAE", "v1_dELS_over_Rep_expl", "Official_Evo2_7B_LLR", "Official_Evo2_40B_LLR", "Official_Borzoi_L2", "Official_GPN_MSA_LLR", "Official_CADD_Raw"]
        for gm in top_generic:
            sa = score_store[ds][gm]
            for cp in comps:
                sb = score_store[ds][cp]
                t = paired_cluster_bootstrap_auprc(y, sa, sb, groups, n_boot=2000, seed=42)
                sig_rows.append({"dataset": ds, "generic_method": gm, "comparator": cp, **t})

            # Incremental LR test adding this generic method on top of CADD, Borzoi, GPN-MSA, and All-3!
            for bname, bcols in [
                ("Evo2-7B LLR", ["off_evo2_7b_LLR.minus.score"]),
                ("Evo2-40B LLR", ["off_evo2_40b_LLR.minus.score"]),
                ("Borzoi L2", ["off_Borzoi_L2_L2.plus.all"]),
                ("GPN-MSA LLR", ["off_GPN-MSA_LLR.minus.score"]),
                ("CADD RawScore", ["off_CADD.plus.RawScore"]),
                ("CADD+GPN+Borzoi", ["off_CADD.plus.RawScore", "off_GPN-MSA_LLR.minus.score", "off_Borzoi_L2_L2.plus.all"]),
            ]:
                bx = prev_df[bcols].values
                gx = sa.reshape(-1, 1)
                valid = np.all(np.isfinite(bx), axis=1) & np.isfinite(sa)
                X0 = StandardScaler().fit_transform(bx[valid])
                X1 = np.hstack([X0, StandardScaler().fit_transform(gx[valid])])
                m0 = sm.Logit(y[valid], sm.add_constant(X0)).fit(disp=False)
                m1 = sm.Logit(y[valid], sm.add_constant(X1)).fit(disp=False)
                lr = float(2.0 * (m1.llf - m0.llf))
                plr = float(stats.chi2.sf(max(lr, 0.0), df=1))
                lr_rows.append({"dataset": ds, "generic_method": gm, "base_model": bname, "lr_chi2": lr, "lr_p": plr, "beta": float(m1.params[-1])})

    sig_df = pd.DataFrame(sig_rows)
    lr_df = pd.DataFrame(lr_rows)
    sig_df.to_csv(RES / "step5_traitgym_paired_significance.tsv", sep="\t", index=False)
    lr_df.to_csv(RES / "step5_traitgym_incremental_lr.tsv", sep="\t", index=False)
    print("\n=== STEP 5 PAIRED BOOTSTRAP SIGNIFICANCE (COMPLEX, TOP GENERIC vs KEY BASELINES) ===")
    sc = sig_df[(sig_df["dataset"] == "complex") & (sig_df["comparator"].isin(["v1_Unfilt_SAE", "Official_Evo2_7B_LLR", "Official_Evo2_40B_LLR", "Official_Borzoi_L2", "Official_CADD_Raw"]))]
    print(sc[["generic_method", "comparator", "ap_a", "ap_b", "diff_ap", "boot_p_ap", "diff_grp_pct", "wilc_p_grp_pct"]].to_string(index=False))
    print("\n=== STEP 5 INCREMENTAL LR TESTS ON TOP OF CADD / BORZOI / GPN-MSA ===")
    print(lr_df[lr_df["base_model"].isin(["Borzoi L2", "GPN-MSA LLR", "CADD RawScore", "CADD+GPN+Borzoi"])].to_string(index=False))


if __name__ == "__main__":
    main()
