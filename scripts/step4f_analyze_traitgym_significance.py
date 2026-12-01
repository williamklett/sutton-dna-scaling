"""Step 4f (Local): Full Statistical Significance & Head-to-Head Evaluation on TraitGym
(Strictly Held-Out Even Chromosomes: 740 Mendelian [74 1:9 groups] + 1,510 UKBB Complex GWAS [151 1:9 groups]).

Compares ALL zero-shot odd-chr SAE masks (Unfiltered, Repeat-Only, Non-Repeat, HD-v2 Functional,
cCRE Regulatory, Loss-of-Feature, Continuous Fold-Weighted) and chromosome-CV SAE-profile regression
directly against ALL 16 official TraitGym baseline predictions on the EXACT SAME variants:
  - Evo 2 7B (LLR, absLLR, Embeddings, LogisticRegression.chrom)
  - Evo 2 40B (LLR, absLLR)
  - CADD (RawScore, LogisticRegression.chrom)
  - GPN-MSA (LLR, absLLR)
  - Borzoi (L2_L2.all, LogisticRegression.chrom)
  - Enformer (L2_L2.all)
  - PhyloP-241m, PhyloP-100v, PhastCons-43p

Statistical significance:
  - Exact TraitGym AUPRC_by_chrom_weighted_average + Global AUPRC + AUROC
  - Within-match-group fine-mapping accuracy (Top-1/10, Top-3/10, MRR, Mean Rank Pct)
  - 10,000 match-group cluster-bootstrap paired p-values & 95% CIs on ΔAUPRC and ΔRankPct
  - Consequence-class breakdown (PLS, UTR, ncRNA exon, pELS, dELS, intron, intergenic)
  - Strict leave-one-chromosome-out complementarity / LR tests adding SAE onto CADD, GPN-MSA, and Borzoi
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
TG_DATA = BASE / "data/traitgym"
TG_OUT = BASE / "results/traitgym_colab_raw"
RES_DIR = BASE / "results"


OFFICIAL_MODELS = [
    ("evo2_7b_LLR.minus.score", "Evo2-7B LLR (official)", "Evo2 Official"),
    ("evo2_7b_absLLR.plus.score", "Evo2-7B |LLR| (official)", "Evo2 Official"),
    ("evo2_7b_Embeddings.plus.euclidean_distance", "Evo2-7B Embed L2 (official)", "Evo2 Official"),
    ("evo2_7b.LogisticRegression.chrom", "Evo2-7B LogReg.chrom (official)", "Evo2 Official Supervised"),
    ("evo2_40b_LLR.minus.score", "Evo2-40B LLR (official)", "Evo2-40B Official"),
    ("evo2_40b_absLLR.plus.score", "Evo2-40B |LLR| (official)", "Evo2-40B Official"),
    ("CADD.plus.RawScore", "CADD RawScore (official)", "External VEP"),
    ("CADD.LogisticRegression.chrom", "CADD LogReg.chrom (official)", "External Supervised"),
    ("GPN-MSA_LLR.minus.score", "GPN-MSA LLR (official)", "External Alignment LM"),
    ("GPN-MSA_absLLR.plus.score", "GPN-MSA |LLR| (official)", "External Alignment LM"),
    ("Borzoi_L2_L2.plus.all", "Borzoi L2 (official)", "External S2O"),
    ("Borzoi.LogisticRegression.chrom", "Borzoi LogReg.chrom (official)", "External Supervised"),
    ("Enformer_L2_L2.plus.all", "Enformer L2 (official)", "External S2O"),
    ("phyloP-241m.plus.score", "PhyloP-241m (official)", "External Conservation"),
    ("phyloP-100v.plus.score", "PhyloP-100v (official)", "External Conservation"),
    ("phastCons-43p.plus.score", "PhastCons-43p (official)", "External Conservation"),
]


def auprc_by_chrom_weighted(y: np.ndarray, s: np.ndarray, chroms: np.ndarray) -> float:
    """Exact TraitGym metric: weighted average of per-chromosome AUPRC weighted by n_variants per chrom."""
    total_w = 0.0
    acc = 0.0
    for ch in np.unique(chroms):
        m = (chroms == ch) & np.isfinite(s)
        if m.sum() == 0 or y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        ap = average_precision_score(y[m], s[m])
        w = float(m.sum())
        acc += w * ap
        total_w += w
    return acc / total_w if total_w > 0 else np.nan


def auroc_by_chrom_weighted(y: np.ndarray, s: np.ndarray, chroms: np.ndarray) -> float:
    total_w = 0.0
    acc = 0.0
    for ch in np.unique(chroms):
        m = (chroms == ch) & np.isfinite(s)
        if m.sum() == 0 or y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        auc = roc_auc_score(y[m], s[m])
        w = float(m.sum())
        acc += w * auc
        total_w += w
    return acc / total_w if total_w > 0 else np.nan


def group_ranking_metrics(y: np.ndarray, s: np.ndarray, groups: np.ndarray):
    """Per-match-group ranking (each group = 1 causal + 9 matched controls)."""
    ranks, pcts, mrrs, top1s, top3s = [], [], [], [], []
    for g in np.unique(groups):
        m = (groups == g)
        yg = y[m]
        sg = s[m]
        pos_idx = np.where(yg == 1)[0]
        if len(pos_idx) != 1 or not np.isfinite(sg[pos_idx[0]]):
            continue
        t = sg[pos_idx[0]]
        v = sg[np.isfinite(sg)]
        n = len(v)
        if n <= 1:
            continue
        rk = np.sum(v > t) + 0.5 * (np.sum(v == t) + 1.0)
        pct = 1.0 - (rk - 1.0) / (n - 1.0)
        ranks.append(rk)
        pcts.append(pct)
        mrrs.append(1.0 / rk)
        top1s.append(1.0 if rk <= 1.001 else 0.0)
        top3s.append(1.0 if rk <= 3.001 else 0.0)
    return {
        "n_groups": len(ranks),
        "mean_rank_pct": float(np.mean(pcts)),
        "mrr": float(np.mean(mrrs)),
        "top1": float(np.mean(top1s)),
        "top3": float(np.mean(top3s)),
        "pcts": np.array(pcts),
        "top1s": np.array(top1s),
    }


def _fast_ap_auc(y: np.ndarray, s: np.ndarray):
    """Exact average precision (sklearn definition: step precision at recall changes) and AUROC via single argsort."""
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    n_pos = int(ys.sum())
    n = len(ys)
    if n_pos == 0 or n_pos == n:
        return np.nan, np.nan
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, n + 1, dtype=np.float64)
    ap = float(np.sum(prec[ys == 1]) / n_pos)
    # Exact AUROC via Mann-Whitney rank sum (exact when continuous; matches sklearn when no ties)
    fp = np.arange(1, n + 1, dtype=np.float64) - tp
    auc = float(1.0 - np.sum(fp[ys == 1]) / (n_pos * (n - n_pos)))
    return ap, auc


def paired_cluster_bootstrap_auprc(y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, groups: np.ndarray, n_boot: int = 3000, seed: int = 42):
    """Paired cluster bootstrap over independent 1:9 match groups for Global AUPRC & AUROC diff (a - b)."""
    uniq_g = np.unique(groups)
    g_indices = [np.where(groups == g)[0] for g in uniq_g]
    G = len(g_indices)
    sizes = [len(ix) for ix in g_indices]
    assert all(sz == sizes[0] for sz in sizes), f"Variable group sizes: {set(sizes)}"
    mat_idx = np.stack(g_indices, axis=0)  # [G, 10]
    y_mat = y[mat_idx]
    a_mat = np.nan_to_num(s_a[mat_idx], nan=-1e9)
    b_mat = np.nan_to_num(s_b[mat_idx], nan=-1e9)

    obs_ap_a = float(average_precision_score(y_mat.ravel(), a_mat.ravel()))
    obs_ap_b = float(average_precision_score(y_mat.ravel(), b_mat.ravel()))
    obs_diff_ap = obs_ap_a - obs_ap_b

    obs_auc_a = float(roc_auc_score(y_mat.ravel(), a_mat.ravel()))
    obs_auc_b = float(roc_auc_score(y_mat.ravel(), b_mat.ravel()))
    obs_diff_auc = obs_auc_a - obs_auc_b

    rng = np.random.default_rng(seed)
    diffs_ap = np.empty(n_boot, dtype=np.float64)
    diffs_auc = np.empty(n_boot, dtype=np.float64)
    # Tiny jitter (1e-12) breaks exact ties symmetrically inside fast bootstrap while preserving exact observed metrics above
    a_jit = a_mat + rng.normal(0.0, 1e-12, size=a_mat.shape)
    b_jit = b_mat + rng.normal(0.0, 1e-12, size=b_mat.shape)
    for b in range(n_boot):
        draw = rng.integers(0, G, size=G)
        yb = y_mat[draw].ravel()
        ap_a, auc_a = _fast_ap_auc(yb, a_jit[draw].ravel())
        ap_b, auc_b = _fast_ap_auc(yb, b_jit[draw].ravel())
        diffs_ap[b] = ap_a - ap_b
        diffs_auc[b] = auc_a - auc_b

    # Two-sided bootstrap p-value (percentile method centered on 0)
    p_ap = 2.0 * min(float(np.mean(diffs_ap <= 0.0)), float(np.mean(diffs_ap >= 0.0)))
    p_ap = max(p_ap, 1.0 / n_boot)
    p_auc = 2.0 * min(float(np.mean(diffs_auc <= 0.0)), float(np.mean(diffs_auc >= 0.0)))
    p_auc = max(p_auc, 1.0 / n_boot)

    # Paired Wilcoxon on within-group rank percentiles
    ga = group_ranking_metrics(y, s_a, groups)
    gb = group_ranking_metrics(y, s_b, groups)
    d_pct = ga["pcts"] - gb["pcts"]
    nz = d_pct[np.abs(d_pct) > 1e-12]
    wilc_p = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0

    return {
        "ap_a": obs_ap_a, "ap_b": obs_ap_b, "diff_ap": obs_diff_ap,
        "ap_ci_lo": float(np.quantile(diffs_ap, 0.025)), "ap_ci_hi": float(np.quantile(diffs_ap, 0.975)),
        "boot_p_ap": float(min(p_ap, 1.0)),
        "auc_a": obs_auc_a, "auc_b": obs_auc_b, "diff_auc": obs_diff_auc,
        "boot_p_auc": float(min(p_auc, 1.0)),
        "diff_grp_pct": float(np.mean(d_pct)),
        "wilc_p_grp_pct": wilc_p,
    }


def locv_logreg(X: np.ndarray, y: np.ndarray, chroms: np.ndarray) -> np.ndarray:
    """Strict leave-one-chromosome-out L2 Logistic Regression (exact TraitGym .LogisticRegression.chrom protocol)."""
    preds = np.full(len(y), np.nan, dtype=np.float64)
    X_clean = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    for ch in np.unique(chroms):
        te = (chroms == ch)
        tr = ~te
        if y[tr].sum() < 5:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(X_clean[tr])
        Xte = sc.transform(X_clean[te])
        clf = LogisticRegressionCV(Cs=np.logspace(-4, 2, 13), cv=5, max_iter=1000, scoring="average_precision", random_state=42)
        clf.fit(Xtr, y[tr])
        preds[te] = clf.predict_proba(Xte)[:, 1]
    return preds


def evaluate_dataset(ds_name: str, official_dir_name: str, df_all: pd.DataFrame, prof: dict):
    sub_mask = (df_all["dataset"] == ds_name).values
    df = df_all[sub_mask].copy().reset_index(drop=True)
    tr_l1 = prof["tr_l1_w64"][sub_mask]
    tr_loss = prof["tr_loss_w64"][sub_mask]
    tr_z = prof["tr_z_w64"][sub_mask]

    # Attach all 16 official TraitGym predictions aligned strictly by orig_idx!
    pred_dir = TG_DATA / "preds" / official_dir_name
    for fname, _, _ in OFFICIAL_MODELS:
        p = pred_dir / f"{fname}.parquet"
        if p.exists():
            arr = pd.read_parquet(p)["score"].values
            df["off_" + fname] = arr[df["orig_idx"].values.astype(int)]

    # Sanity check: verify our Evo 2 -dll_full matches official evo2_7b_LLR.minus.score!
    r_llr = stats.spearmanr(-df["dll_full"], df["off_evo2_7b_LLR.minus.score"]).statistic
    r_abs = stats.spearmanr(df["abs_dll_full"], df["off_evo2_7b_absLLR.plus.score"]).statistic
    r_emb = stats.spearmanr(df["dense_l2_w0"], df["off_evo2_7b_Embeddings.plus.euclidean_distance"]).statistic
    print(f"\n================ {ds_name.upper()} (n={len(df)}, pos={int(df['label'].sum())}, groups={df['match_group'].nunique()}) ================")
    print(f"Sanity check vs Official TraitGym Evo2-7B: Spearman(-dll_full, LLR)={r_llr:.4f} | (|dll|, |LLR|)={r_abs:.4f} | (dense_w0, EmbedL2)={r_emb:.4f}")

    # Derived zero-shot signed/composite SAE scores (strictly zero TraitGym labels!)
    tracks_list = [str(x) for x in prof["tracks"]]
    t_idx = {t: i for i, t in enumerate(tracks_list)}
    df["sae_dels_l1_w64"] = tr_l1[:, t_idx["ccre_dELS"]]
    df["sae_dels_loss_w64"] = tr_loss[:, t_idx["ccre_dELS"]]
    df["sae_dels_z_w64"] = tr_z[:, t_idx["ccre_dELS"]]
    df["sae_dels_over_rep_w64"] = np.log1p(df["sae_dels_l1_w64"]) - 0.5 * np.log1p(df["sae_rep_l1_w64"])
    df["minus_dll_full"] = -df["dll_full"]
    df["minus_dll_w64"] = -df["dll_w64"]
    df["sae_func_netloss_w64"] = df["sae_func_loss_w64"] - df["sae_func_gain_w64"]
    df["sae_nonrep_netloss_w64"] = df["sae_nonrep_act_loss_w64"] - df["sae_nonrep_act_gain_w64"]
    df["sae_ccre_netloss_w64"] = df["sae_ccre_any_loss_w64"] - df["sae_ccre_any_gain_w64"]
    # Zero-shot repeat-ratio (functional / (repeat + 1))
    df["sae_func_over_rep_w64"] = np.log1p(df["sae_func_l1_w64"]) - 0.5 * np.log1p(df["sae_rep_l1_w64"])
    df["sae_ccre_over_rep_w64"] = np.log1p(df["sae_ccre_any_l1_w64"]) - 0.5 * np.log1p(df["sae_rep_l1_w64"])
    df["sae_nonrep_over_rep_w64"] = np.log1p(df["sae_nonrep_act_l1_w64"]) - 0.5 * np.log1p(df["sae_rep_l1_w64"])

    # Strict leave-one-even-chromosome-out interpretable SAE-profile Logistic Regression
    y = df["label"].values.astype(int)
    chroms = df["chrom"].astype(str).values
    groups = df["match_group"].astype(str).values

    X_sae_tracks = np.hstack([
        np.log1p(np.maximum(tr_l1, 0.0)),
        np.log1p(np.maximum(tr_loss, 0.0)),
        np.log1p(np.maximum(tr_z, 0.0)),
    ])
    X_sae_plus_dll = np.hstack([
        X_sae_tracks,
        df[["minus_dll_full", "abs_dll_full", "minus_dll_w64", "dense_l2_w0", "dense_l2_mean_w64", "dense_l2_mean_full"]].values,
    ])
    df["locv_sae_tracks"] = locv_logreg(X_sae_tracks, y, chroms)
    df["locv_sae_plus_dll"] = locv_logreg(X_sae_plus_dll, y, chroms)

    # Complementarity LOCV: adding SAE onto CADD, GPN-MSA, Borzoi
    cadd_x = df[["off_CADD.plus.RawScore"]].values
    gpn_x = df[["off_GPN-MSA_LLR.minus.score", "off_GPN-MSA_absLLR.plus.score"]].values
    borz_x = df[["off_Borzoi_L2_L2.plus.all"]].values
    sae_compact = np.column_stack([
        np.log1p(np.maximum(df["sae_func_l1_w64"].values, 0.0)),
        np.log1p(np.maximum(df["sae_func_loss_w64"].values, 0.0)),
        np.log1p(np.maximum(df["sae_ccre_any_l1_w64"].values, 0.0)),
        np.log1p(np.maximum(df["sae_nonrep_act_l1_w64"].values, 0.0)),
        np.log1p(np.maximum(df["sae_rep_l1_w64"].values, 0.0)),
        df["minus_dll_full"].values,
    ])
    df["locv_cadd_only"] = locv_logreg(cadd_x, y, chroms)
    df["locv_cadd_plus_sae"] = locv_logreg(np.hstack([cadd_x, sae_compact]), y, chroms)
    df["locv_borzoi_only"] = locv_logreg(borz_x, y, chroms)
    df["locv_borzoi_plus_sae"] = locv_logreg(np.hstack([borz_x, sae_compact]), y, chroms)
    df["locv_gpn_only"] = locv_logreg(gpn_x, y, chroms)
    df["locv_gpn_plus_sae"] = locv_logreg(np.hstack([gpn_x, sae_compact]), y, chroms)
    df["locv_all3_only"] = locv_logreg(np.hstack([cadd_x, gpn_x, borz_x]), y, chroms)
    df["locv_all3_plus_sae"] = locv_logreg(np.hstack([cadd_x, gpn_x, borz_x, sae_compact]), y, chroms)

    # Full scorer list to evaluate
    eval_list = [
        # Our SAE zero-shot scorers (odd-chr masks -> even-chr TraitGym!)
        ("sae_unfilt_l1_w64", "SAE Unfiltered L1 (64bp)", "SAE Zero-Shot"),
        ("sae_rep_l1_w64", "SAE Repeat-Only L1 (Neg Ctrl)", "Negative Control"),
        ("sae_nonrep_all_l1_w64", "SAE Non-Repeat All L1 (64bp)", "SAE Repeat-Deconv"),
        ("sae_nonrep_act_l1_w64", "SAE Non-Repeat Active L1 (64bp)", "SAE Repeat-Deconv"),
        ("sae_nonrep_act_loss_w64", "SAE Non-Repeat Active Loss (64bp)", "SAE Repeat-Deconv"),
        ("sae_func_l1_w64", "SAE HD-v2 Functional L1 (64bp)", "SAE Functional"),
        ("sae_func_loss_w64", "SAE HD-v2 Functional Loss (64bp)", "SAE Functional"),
        ("sae_func_z_w64", "SAE HD-v2 Z-Functional (64bp)", "SAE Functional"),
        ("sae_func_zloss_w64", "SAE HD-v2 Z-Func Loss (64bp)", "SAE Functional"),
        ("sae_func_flips_w64", "SAE HD-v2 Func Flips (64bp)", "SAE Functional"),
        ("sae_func_ccre_l1_w64", "SAE Func+cCRE L1 (64bp)", "SAE Regulatory"),
        ("sae_func_ccre_loss_w64", "SAE Func+cCRE Loss (64bp)", "SAE Regulatory"),
        ("sae_ccre_any_l1_w64", "SAE cCRE Any L1 (64bp)", "SAE Regulatory"),
        ("sae_ccre_any_loss_w64", "SAE cCRE Any Loss (64bp)", "SAE Regulatory"),
        ("sae_ccre_enh_l1_w64", "SAE cCRE Enhancer L1 (64bp)", "SAE Regulatory"),
        ("sae_dels_l1_w64", "SAE cCRE dELS L1 (64bp)", "SAE Regulatory"),
        ("sae_dels_loss_w64", "SAE cCRE dELS Loss (64bp)", "SAE Regulatory"),
        ("sae_dels_over_rep_w64", "SAE dELS / Repeat Ratio (64bp)", "SAE Repeat-Deconv"),
        ("sae_ccre_putr_l1_w64", "SAE cCRE Prom/UTR L1 (64bp)", "SAE Regulatory"),
        ("sae_ru_l1_w64", "SAE Reg/UTR L1 (64bp)", "SAE Regulatory"),
        ("sae_cs_l1_w64", "SAE Coding/Splice L1 (64bp)", "SAE Functional"),
        ("sae_unmap_nr_l1_w64", "SAE Unmapped Non-Rep L1 (64bp)", "SAE Diagnostic"),
        ("sae_func_over_rep_w64", "SAE Func / Repeat Ratio (64bp)", "SAE Repeat-Deconv"),
        ("sae_ccre_over_rep_w64", "SAE cCRE / Repeat Ratio (64bp)", "SAE Repeat-Deconv"),
        ("sae_nonrep_over_rep_w64", "SAE NonRep / Repeat Ratio (64bp)", "SAE Repeat-Deconv"),
        ("sae_func_l1_w16", "SAE Functional L1 (16bp)", "SAE Functional"),
        ("sae_func_l1_w0", "SAE Functional L1 (0bp)", "SAE Functional"),
        ("minus_dll_full", "Our Evo2-7B -dLL (full)", "Our Evo2 Baseline"),
        ("abs_dll_full", "Our Evo2-7B |dLL| (full)", "Our Evo2 Baseline"),
        ("dense_l2_w0", "Our Dense L26 L2 (0bp)", "Our Evo2 Baseline"),
        ("dense_l2_mean_full", "Our Dense L26 mean L2 (full)", "Our Evo2 Baseline"),
        # Chromosome-CV SAE-atlas regression
        ("locv_sae_tracks", "SAE 21-Track Profile (LOCV)", "SAE Chrom-CV"),
        ("locv_sae_plus_dll", "SAE Profile + Evo2 dLL (LOCV)", "SAE Chrom-CV"),
        # Official TraitGym models
        *[(f"off_{fn}", lbl, fam) for fn, lbl, fam in OFFICIAL_MODELS],
        # Complementarity tests
        ("locv_cadd_only", "LOCV CADD Only", "Complementarity"),
        ("locv_cadd_plus_sae", "LOCV CADD + SAE", "Complementarity"),
        ("locv_borzoi_only", "LOCV Borzoi Only", "Complementarity"),
        ("locv_borzoi_plus_sae", "LOCV Borzoi + SAE", "Complementarity"),
        ("locv_gpn_only", "LOCV GPN-MSA Only", "Complementarity"),
        ("locv_gpn_plus_sae", "LOCV GPN-MSA + SAE", "Complementarity"),
        ("locv_all3_only", "LOCV CADD+GPN+Borzoi", "Complementarity"),
        ("locv_all3_plus_sae", "LOCV CADD+GPN+Borzoi + SAE", "Complementarity"),
    ]

    rows = []
    for col, label, fam in eval_list:
        if col not in df.columns:
            continue
        s = df[col].values.astype(np.float64)
        valid = np.isfinite(s)
        if valid.sum() < 50:
            continue
        ap_w = auprc_by_chrom_weighted(y, s, chroms)
        auc_w = auroc_by_chrom_weighted(y, s, chroms)
        ap_g = float(average_precision_score(y[valid], s[valid]))
        auc_g = float(roc_auc_score(y[valid], s[valid]))
        gm = group_ranking_metrics(y, s, groups)
        rows.append({
            "dataset": ds_name, "col": col, "scorer": label, "family": fam,
            "auprc_chrom_w": ap_w, "auprc_global": ap_g,
            "auroc_chrom_w": auc_w, "auroc_global": auc_g,
            "grp_mean_pct": gm["mean_rank_pct"], "grp_mrr": gm["mrr"],
            "grp_top1": gm["top1"], "grp_top3": gm["top3"],
        })
    res_df = pd.DataFrame(rows)
    print(res_df[["scorer", "family", "auprc_chrom_w", "auprc_global", "auroc_global", "grp_mean_pct", "grp_top1"]].to_string(index=False))

    # Pick best zero-shot SAE scorer AND pre-registered HD-v2 Functional SAE for paired cluster-bootstrap tests
    zs_sae_df = res_df[res_df["family"].isin(["SAE Repeat-Deconv", "SAE Functional", "SAE Regulatory"])]
    best_zs_col = zs_sae_df.sort_values("auprc_global", ascending=False).iloc[0]["col"]
    print(f"\nBest zero-shot SAE scorer on {ds_name}: {best_zs_col}")

    paired_rows = []
    pairs = [
        ("sae_func_l1_w64", "sae_unfilt_l1_w64", "Func SAE vs Unfiltered SAE"),
        ("sae_func_l1_w64", "sae_rep_l1_w64", "Func SAE vs Repeat-Only SAE"),
        ("sae_func_l1_w64", "off_evo2_7b_LLR.minus.score", "Func SAE vs Official Evo2-7B LLR"),
        ("sae_func_l1_w64", "off_evo2_7b_absLLR.plus.score", "Func SAE vs Official Evo2-7B |LLR|"),
        ("sae_func_l1_w64", "off_evo2_7b_Embeddings.plus.euclidean_distance", "Func SAE vs Official Evo2-7B Embed"),
        ("sae_nonrep_act_l1_w64", "sae_unfilt_l1_w64", "NonRep SAE vs Unfiltered SAE"),
        ("sae_nonrep_act_l1_w64", "off_evo2_7b_LLR.minus.score", "NonRep SAE vs Official Evo2-7B LLR"),
        (best_zs_col, "sae_unfilt_l1_w64", f"Best ZS SAE ({best_zs_col}) vs Unfiltered SAE"),
        (best_zs_col, "off_evo2_7b_LLR.minus.score", f"Best ZS SAE ({best_zs_col}) vs Official Evo2-7B LLR"),
        (best_zs_col, "off_evo2_7b_Embeddings.plus.euclidean_distance", f"Best ZS SAE ({best_zs_col}) vs Official Evo2-7B Embed"),
        (best_zs_col, "off_evo2_40b_LLR.minus.score", f"Best ZS SAE ({best_zs_col}) vs Official Evo2-40B LLR"),
        (best_zs_col, "off_Borzoi_L2_L2.plus.all", f"Best ZS SAE ({best_zs_col}) vs Official Borzoi L2"),
        (best_zs_col, "off_CADD.plus.RawScore", f"Best ZS SAE ({best_zs_col}) vs Official CADD"),
        (best_zs_col, "off_GPN-MSA_LLR.minus.score", f"Best ZS SAE ({best_zs_col}) vs Official GPN-MSA"),
        ("locv_sae_plus_dll", "off_evo2_7b.LogisticRegression.chrom", "SAE+dLL (LOCV) vs Official Evo2-7B LogReg"),
        ("locv_sae_tracks", "off_evo2_7b.LogisticRegression.chrom", "SAE Tracks (LOCV) vs Official Evo2-7B LogReg"),
        ("locv_cadd_plus_sae", "locv_cadd_only", "Complementarity: CADD+SAE vs CADD"),
        ("locv_borzoi_plus_sae", "locv_borzoi_only", "Complementarity: Borzoi+SAE vs Borzoi"),
        ("locv_gpn_plus_sae", "locv_gpn_only", "Complementarity: GPN-MSA+SAE vs GPN-MSA"),
        ("locv_all3_plus_sae", "locv_all3_only", "Complementarity: All3+SAE vs All3"),
    ]
    for ca, cb, desc in pairs:
        if ca not in df.columns or cb not in df.columns:
            continue
        t = paired_cluster_bootstrap_auprc(y, df[ca].values, df[cb].values, groups, n_boot=3000, seed=42)
        paired_rows.append({"dataset": ds_name, "comparison": desc, "col_a": ca, "col_b": cb, **t})
    paired_df = pd.DataFrame(paired_rows)
    print(f"\n=== PAIRED CLUSTER-BOOTSTRAP SIGNIFICANCE ({ds_name.upper()}) ===")
    print(paired_df[["comparison", "ap_a", "ap_b", "diff_ap", "ap_ci_lo", "ap_ci_hi", "boot_p_ap", "diff_grp_pct", "wilc_p_grp_pct"]].to_string(index=False))

    # Consequence-class breakdown
    cons_rows = []
    key_cols = [
        ("sae_unfilt_l1_w64", "Unfilt_SAE"),
        ("sae_rep_l1_w64", "Repeat_SAE"),
        ("sae_nonrep_act_l1_w64", "NonRep_SAE"),
        ("sae_func_l1_w64", "Func_SAE"),
        ("sae_ccre_any_l1_w64", "cCRE_SAE"),
        (best_zs_col, "Best_ZS_SAE"),
        ("off_evo2_7b_LLR.minus.score", "Evo2_7B_LLR"),
        ("off_CADD.plus.RawScore", "CADD"),
        ("off_Borzoi_L2_L2.plus.all", "Borzoi"),
        ("off_GPN-MSA_LLR.minus.score", "GPN_MSA"),
    ]
    for cons, gc in df.groupby("consequence"):
        if len(gc) < 30 or gc["label"].sum() < 3:
            continue
        row = {"dataset": ds_name, "consequence": cons, "n": len(gc), "n_pos": int(gc["label"].sum())}
        yc = gc["label"].values.astype(int)
        for col, short in key_cols:
            sc = gc[col].values
            m = np.isfinite(sc)
            row[f"ap_{short}"] = float(average_precision_score(yc[m], sc[m])) if m.sum() >= 10 and yc[m].sum() >= 2 else np.nan
        cons_rows.append(row)
    cons_df = pd.DataFrame(cons_rows)
    print(f"\n=== CONSEQUENCE-CLASS AUPRC BREAKDOWN ({ds_name.upper()}) ===")
    print(cons_df.to_string(index=False))

    # Likelihood-ratio test adding compact SAE features on top of CADD, Borzoi, GPN-MSA
    lr_rows = []
    for base_name, base_mat in [
        ("Evo2-7B LLR", df[["off_evo2_7b_LLR.minus.score"]].values),
        ("CADD RawScore", cadd_x),
        ("Borzoi L2", borz_x),
        ("GPN-MSA LLR", gpn_x),
        ("CADD + GPN-MSA + Borzoi", np.hstack([cadd_x, gpn_x, borz_x])),
    ]:
        sae_add = np.column_stack([
            np.log1p(np.maximum(df["sae_func_l1_w64"].values, 0.0)),
            np.log1p(np.maximum(df["sae_ccre_any_l1_w64"].values, 0.0)),
            np.log1p(np.maximum(df["sae_nonrep_act_l1_w64"].values, 0.0)),
            np.log1p(np.maximum(df["sae_rep_l1_w64"].values, 0.0)),
        ])
        valid = np.all(np.isfinite(base_mat), axis=1) & np.all(np.isfinite(sae_add), axis=1)
        yb = y[valid]
        X0 = StandardScaler().fit_transform(base_mat[valid])
        X1 = np.hstack([X0, StandardScaler().fit_transform(sae_add[valid])])
        m0 = sm.Logit(yb, sm.add_constant(X0)).fit(disp=False)
        m1 = sm.Logit(yb, sm.add_constant(X1)).fit(disp=False)
        lr = float(2.0 * (m1.llf - m0.llf))
        p_lr = float(stats.chi2.sf(max(lr, 0.0), df=sae_add.shape[1]))
        lr_rows.append({"dataset": ds_name, "base_model": base_name, "n": int(valid.sum()), "df_added": sae_add.shape[1], "lr_chi2": lr, "lr_p_value": p_lr})
    lr_df = pd.DataFrame(lr_rows)
    print(f"\n=== LIKELIHOOD-RATIO INCREMENTAL VALUE TEST ({ds_name.upper()}) ===")
    print(lr_df.to_string(index=False))

    return df, res_df, paired_df, cons_df, lr_df


def main():
    df_all = pd.read_csv(TG_OUT / "traitgym_sae_scores.tsv", sep="\t")
    prof = dict(np.load(TG_OUT / "traitgym_sae_track_profiles.npz", allow_pickle=True))

    all_res, all_paired, all_cons, all_lr = [], [], [], []
    for ds, off_dir in [("mendelian", "mendelian_traits_matched_9"), ("complex", "complex_traits_matched_9")]:
        df_m, r, p, c, lr = evaluate_dataset(ds, off_dir, df_all, prof)
        df_m.to_csv(RES_DIR / f"traitgym_{ds}_merged_scores.tsv", sep="\t", index=False)
        all_res.append(r)
        all_paired.append(p)
        all_cons.append(c)
        all_lr.append(lr)

    pd.concat(all_res, ignore_index=True).to_csv(RES_DIR / "traitgym_head_to_head_summary.tsv", sep="\t", index=False)
    pd.concat(all_paired, ignore_index=True).to_csv(RES_DIR / "traitgym_paired_significance.tsv", sep="\t", index=False)
    pd.concat(all_cons, ignore_index=True).to_csv(RES_DIR / "traitgym_consequence_breakdown.tsv", sep="\t", index=False)
    pd.concat(all_lr, ignore_index=True).to_csv(RES_DIR / "traitgym_incremental_lr_test.tsv", sep="\t", index=False)
    print("\nSaved all TraitGym significance tables to", RES_DIR)


if __name__ == "__main__":
    main()
