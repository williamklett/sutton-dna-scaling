"""Step 6g (Local): Stage 3.1 Dev Calibration & One-Shot Stage 3.2 Sealed Prospective Evaluation
for our Trained Evo 2 20B blocks.19 65,536-Feature Human SAE.

Strict Scientific Hygiene:
  1. ALL feature weights, organ routers, TF/RBP motif weights, neutral-IDF weights, and
     conservation/sharpness projections are learned EXCLUSIVELY on ODD chromosomes
     (Stages 1-3: odd_ref_512, odd_dhs_12k, odd_common_snps_2952).
  2. Stage 3.1 evaluates ONLY on Dev benchmarks (HD 940, Dev TraitGym Complex 1,510,
     Dev TraitGym Mendelian 740) and exports:
       - `results/step6g_20b_feature_atlas.tsv` (top interpretable features per motif/organ/stratum)
       - `results/step6g_20b_hd_scores.tsv` (plug-in for `step6f_lolo_eb_susie_harness.py`)
       - `results/step6g_dev_tg_complex_summary.tsv` & `results/step6g_dev_tg_complex_strata.tsv`
       - `results/step6g_dev_tg_mendelian_summary.tsv`
  3. Stage 3.2 (Sealed 4,200 untouched even-chr UKBB Complex SNVs) is LOCKED behind explicit
     `--run-sealed-stage32 --frozen-config <json>` and NEVER touched during Stage 3.1!
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from step5k_phenotype_tissue_routing import ORGAN_AXES, TRAIT_TO_ORGANS


def load_sparse_6e(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    shape = tuple(int(x) for x in d["shape"])
    mats = {}
    for name in ("loss_w64", "gain_w64", "loss_w0", "gain_w0"):
        mats[name] = sp.csr_matrix(
            (d[f"{name}_data"], d[f"{name}_indices"], d[f"{name}_indptr"]),
            shape=shape,
            dtype=np.float32,
        )
    # Reconstruct top-128 ref-core CSR matrix (N x F) for pure sequence-only organ routing
    idx = d["ref_core_top128_idx"]
    val = d["ref_core_top128_val"].astype(np.float32)
    N, K = idx.shape
    rows = np.repeat(np.arange(N, dtype=np.int32), K)
    val_f = val.ravel()
    idx_f = idx.ravel()
    mask = val_f > 0
    mats["ref_core"] = sp.csr_matrix(
        (val_f[mask], (rows[mask], idx_f[mask])),
        shape=shape,
        dtype=np.float32,
    )
    meta = pd.read_csv(npz_path.with_suffix(".tsv"), sep="\t")
    return meta, mats


def top128_to_csr(indices: np.ndarray, values: np.ndarray, F_dim: int) -> sp.csr_matrix:
    N, K = indices.shape
    rows = np.repeat(np.arange(N, dtype=np.int32), K)
    v = values.astype(np.float32).ravel()
    idx = indices.ravel()
    mask = v > 0
    return sp.csr_matrix((v[mask], (rows[mask], idx[mask])), shape=(N, F_dim), dtype=np.float32)


def auprc_by_chrom_weighted(y, s, chroms):
    tot_w, acc = 0.0, 0.0
    for ch in np.unique(chroms):
        m = (chroms == ch) & np.isfinite(s)
        if m.sum() == 0 or y[m].sum() == 0 or y[m].sum() == m.sum():
            continue
        acc += float(m.sum()) * average_precision_score(y[m], s[m])
        tot_w += float(m.sum())
    return acc / tot_w if tot_w > 0 else np.nan


def eval_traitgym_metrics(df: pd.DataFrame, score: np.ndarray) -> dict:
    y = df["label"].values.astype(int)
    chroms = df["chrom"].astype(str).values
    groups = df["group_id"].values
    ok = np.isfinite(score)
    ap_cw = auprc_by_chrom_weighted(y, score, chroms)
    ap_gl = float(average_precision_score(y[ok], score[ok])) if y[ok].sum() > 0 else np.nan
    auroc = float(roc_auc_score(y[ok], score[ok])) if (y[ok].sum() > 0 and y[ok].sum() < ok.sum()) else np.nan

    pcts, mrrs, top1s, top3s = [], [], [], []
    for g in np.unique(groups):
        m = groups == g
        yg, sg = y[m], score[m]
        pi = np.where(yg == 1)[0]
        if len(pi) != 1 or not np.isfinite(sg[pi[0]]):
            continue
        t = sg[pi[0]]
        v = sg[np.isfinite(sg)]
        rk = float(np.sum(v > t) + 0.5 * (np.sum(v == t) + 1.0))
        pcts.append(1.0 - (rk - 1.0) / max(len(v) - 1.0, 1.0))
        mrrs.append(1.0 / rk)
        top1s.append(1.0 if rk <= 1.001 else 0.0)
        top3s.append(1.0 if rk <= 3.001 else 0.0)
    return {
        "n": int(len(df)),
        "n_groups": len(pcts),
        "ap_cw": ap_cw,
        "ap_gl": ap_gl,
        "auroc": auroc,
        "mean_pct": float(np.mean(pcts)) if pcts else np.nan,
        "mrr": float(np.mean(mrrs)) if mrrs else np.nan,
        "top1": int(np.sum(top1s)),
        "top3": int(np.sum(top3s)),
    }


def parse_trait_organs(trait_str: str) -> list:
    if pd.isna(trait_str) or not str(trait_str).strip():
        return []
    organs = []
    for tok in str(trait_str).replace(";", ",").split(","):
        tok = tok.strip()
        if tok in TRAIT_TO_ORGANS:
            for o in TRAIT_TO_ORGANS[tok]:
                if o not in organs:
                    organs.append(o)
    return organs


def fit_odd_chr_models(raw_dir: Path, bundle_dir: Path):
    """Fit ALL 65,536-dim weights and pure sequence-only 10-organ routers strictly on ODD chromosomes."""
    st1 = np.load(raw_dir / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    st2 = np.load(raw_dir / "stage2_20b_odd_dhs_12k_atlas.npz", allow_pickle=True)
    st3_path = raw_dir / "stage3_20b_odd_2952_sparse.npz"
    has_st3 = st3_path.exists()
    cal_meta, cal_mats = load_sparse_6e(st3_path) if has_st3 else (None, None)
    dhs_df = pd.read_csv(bundle_dir / "odd_dhs_12k.tsv", sep="\t")

    F_dim = int(st1["feat_cnt"].shape[0])
    total_tok = float(st1["total_tokens"])
    print(f"[odd-fit] Loaded 20B odd-chr atlas: F={F_dim:,}, Stage1 tokens={total_tok:,.0f}, Stage2 DHS={len(dhs_df):,}, Stage3 SNPs={len(cal_meta) if has_st3 else 0:,}")

    # 1. Sharpness (1 - run continuity)
    cnt = st1["feat_cnt"].astype(np.float64)
    run_cont = st1["feat_run_cont"].astype(np.float64)
    p_cont = np.where(cnt > 0, np.clip(run_cont / np.maximum(cnt, 1.0), 0.0, 0.999), 0.5)
    sharpness = 1.0 - p_cont

    # 2. Conservation enrichment (EB-shrunk PhyloP-447 & PhastCons-100)
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_diff = np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0)
    w_phylop_eb = (ph_cnt / (ph_cnt + 50.0)) * ph_diff
    w_phylop_pos = np.maximum(w_phylop_eb, 0.0)

    pc_cnt = st1["feat_phast_cnt"].astype(np.float64)
    pc_diff = np.where(pc_cnt > 0, st1["feat_phast_bin_sum"] / np.maximum(pc_cnt, 1.0) - float(st1["phast_mean"]), 0.0)
    w_phast_pos = np.maximum((pc_cnt / (pc_cnt + 50.0)) * pc_diff, 0.0)

    # 3. Neutral-SNP IDF & Purifying Selection (strictly odd-chr common AF>5% vs de-novo SNPs)
    if has_st3:
        m_common = (cal_meta["role"] == "common_af05").values
        m_denovo = (cal_meta["role"] != "common_af05").values
        n_c = float(m_common.sum())
        n_d = float(m_denovo.sum())
        A_cal64 = cal_mats["loss_w64"][m_common] + cal_mats["gain_w64"][m_common]
        A_den64 = cal_mats["loss_w64"][m_denovo] + cal_mats["gain_w64"][m_denovo]
        df_A64 = np.asarray((A_cal64 > 0.1).sum(axis=0)).ravel().astype(np.float64)
        df_D64 = np.asarray((A_den64 > 0.1).sum(axis=0)).ravel().astype(np.float64)
        idf_64 = np.log((n_c + 5.0) / (df_A64 + 5.0))
        # Purifying selection (zero-conservation): excess disruption on de-novo vs surviving common AF>5% SNPs
        p_den = (df_D64 + 2.0) / (n_d + 4.0)
        p_com = (df_A64 + 2.0) / (n_c + 4.0)
        w_purif_sel = np.maximum(np.log(p_den / p_com), 0.0)
        odd_med_unfilt = float(np.median(np.asarray(A_cal64.sum(axis=1)).ravel()))
    else:
        idf_64 = np.log((total_tok + 100.0) / (cnt + 100.0))
        w_purif_sel = np.zeros(F_dim, dtype=np.float64)
        odd_med_unfilt = 4500.0

    # 4. Conservation-Free 28-Motif TF+RBP Enrichment (combining Stage 1 + Stage 2)
    motif_names = [str(m) for m in st1["motif_names"]]
    motif_rate = (st1["motif_tok_cnt"].astype(np.float64) + 1.0) / (total_tok + 1.0)  # [M]
    f_motif_bin = st1["feat_motif_bin"].astype(np.float64)  # [F, M]
    obs_p = (f_motif_bin + 10.0 * motif_rate[None, :]) / (cnt[:, None] + 10.0)
    motif_log_enr = np.log(np.maximum(obs_p, 1e-8) / np.maximum(motif_rate[None, :], 1e-8))
    motif_enr_gated = np.maximum(motif_log_enr, 0.0) * (cnt[:, None] / (cnt[:, None] + 25.0))
    w_motif_max = motif_enr_gated.max(axis=1)
    w_motif_sharp = w_motif_max * sharpness

    # 5. Open-Chromatin / Regulatory DHS Enrichment + Organ-Conditioned Sharpness (Stage 2)
    n_org = st2["n_org_valid"].astype(np.float64)  # [10]
    n_bg = float(st2["n_bg_valid"])
    org_mean = st2["feat_org_sum"].astype(np.float64) / np.maximum(n_org[None, :], 1.0)  # [F, 10]
    bg_mean = st2["feat_bg_sum"].astype(np.float64) / max(n_bg, 1.0)  # [F]
    any_dhs_mean = org_mean.mean(axis=1)
    dhs_fc = (any_dhs_mean + 0.02) / (bg_mean + 0.02)
    w_dhs_enr = np.maximum(np.log(dhs_fc), 0.0)
    w_dhs_sharp = w_dhs_enr * sharpness

    # Organ-conditioned sharpness: sharpness(j | organ k) & sharpness(j | closed bg), EB-shrunk to global sharpness
    if "feat_org_tok_cnt" in st2.files:
        otc = st2["feat_org_tok_cnt"].astype(np.float64)
        orc = st2["feat_org_run_cont"].astype(np.float64)
        p_cont_org = (orc + 20.0 * p_cont[:, None]) / (otc + 20.0)
        sharp_org = 1.0 - np.clip(p_cont_org, 0.0, 0.999)
        btc = st2["feat_bg_tok_cnt"].astype(np.float64)
        brc = st2["feat_bg_run_cont"].astype(np.float64)
        sharp_bg = 1.0 - np.clip((brc + 20.0 * p_cont) / (btc + 20.0), 0.0, 0.999)
        # Non-repeat DHS gate: penalize features that are broad in closed bg AND not DHS-enriched
        w_bg_nonrep = np.clip(sharp_bg + np.minimum(w_dhs_enr / 1.5, 1.0), 0.0, 1.0)
    else:
        sharp_org = np.repeat(sharpness[:, None], len(ORGAN_AXES), axis=1)
        sharp_bg = sharpness.copy()
        w_bg_nonrep = sharpness.copy()

    # Organ-specificity weight per feature: organ k vs mean of other 9 organs + background
    org_spec = np.zeros((F_dim, len(ORGAN_AXES)), dtype=np.float64)
    for k in range(len(ORGAN_AXES)):
        other_mean = (org_mean.sum(axis=1) - org_mean[:, k]) / (len(ORGAN_AXES) - 1.0)
        denom = 0.5 * other_mean + 0.5 * bg_mean + 0.02
        org_spec[:, k] = np.maximum(np.log((org_mean[:, k] + 0.02) / denom), 0.0)

    # 6. High-SNR Pure Sequence-Only 10-Organ Routers (L2-LogReg on 12,000 x 65,536 odd-chr DHS summits!)
    valid_rows = st2["valid_rows"].astype(bool)
    X_dhs = top128_to_csr(st2["top128_indices"], st2["top128_values"], F_dim)
    X_dhs.data = np.log1p(np.maximum(X_dhs.data, 0.0))
    is_dhs = dhs_df["is_dhs"].values.astype(int)

    organ_clfs_vs_bg = {}
    organ_clfs_vs_other = {}
    print("[odd-fit] Training 10-organ pure sequence-only routers on 12,000 odd-chr DHS summits...")
    for k, ax in enumerate(ORGAN_AXES):
        y_org = dhs_df[f"org_{ax}"].values.astype(int)
        # (a) Organ open vs closed background
        m_a = valid_rows & ((y_org == 1) | (is_dhs == 0))
        clf_a = LogisticRegression(C=0.2, max_iter=300, solver="liblinear", class_weight="balanced", random_state=42)
        clf_a.fit(X_dhs[m_a], y_org[m_a])
        organ_clfs_vs_bg[ax] = clf_a

        # (b) Organ-specific: this organ vs other 9 open organs (controls for generic openness!)
        m_b = valid_rows & (is_dhs == 1)
        clf_b = LogisticRegression(C=0.2, max_iter=300, solver="liblinear", class_weight="balanced", random_state=42)
        clf_b.fit(X_dhs[m_b], y_org[m_b])
        organ_clfs_vs_other[ax] = clf_b

    # Export interpretable feature atlas (top 10 features per motif & per organ)
    atlas_rows = []
    for mi, mname in enumerate(motif_names):
        top_f = np.argsort(-motif_enr_gated[:, mi])[:10]
        for rank_i, fi in enumerate(top_f, 1):
            atlas_rows.append({
                "category": "motif", "label": mname, "rank": rank_i, "feature_id": int(fi),
                "enrichment": float(motif_enr_gated[fi, mi]), "sharpness": float(sharpness[fi]),
                "phylop_eb": float(w_phylop_eb[fi]), "stage1_cnt": float(cnt[fi]),
            })
    for k, ax in enumerate(ORGAN_AXES):
        top_f = np.argsort(-org_spec[:, k])[:10]
        for rank_i, fi in enumerate(top_f, 1):
            atlas_rows.append({
                "category": "organ", "label": ax, "rank": rank_i, "feature_id": int(fi),
                "enrichment": float(org_spec[fi, k]), "sharpness": float(sharpness[fi]),
                "phylop_eb": float(w_phylop_eb[fi]), "stage1_cnt": float(cnt[fi]),
            })
    atlas_df = pd.DataFrame(atlas_rows)

    return {
        "F_dim": F_dim,
        "sharpness": sharpness,
        "sharp_org": sharp_org,
        "sharp_bg": sharp_bg,
        "w_bg_nonrep": w_bg_nonrep,
        "idf_64": idf_64,
        "w_purif_sel": w_purif_sel,
        "odd_med_unfilt": odd_med_unfilt,
        "w_phylop_eb": w_phylop_eb,
        "w_phylop_pos": w_phylop_pos,
        "w_phylop_neg": np.maximum(-w_phylop_eb, 0.0),
        "w_phast_pos": w_phast_pos,
        "dhs_fc": dhs_fc,
        "w_motif_max": w_motif_max,
        "w_motif_sharp": w_motif_sharp,
        "w_dhs_enr": w_dhs_enr,
        "w_dhs_sharp": w_dhs_sharp,
        "org_spec": org_spec,
        "organ_clfs_vs_bg": organ_clfs_vs_bg,
        "organ_clfs_vs_other": organ_clfs_vs_other,
        "atlas_df": atlas_df,
    }


def compute_variant_scores(mats: dict, models: dict) -> dict:
    """Compute all odd-chr-calibrated 20B SAE variant scores + 10-organ pure-sequence probabilities."""
    L64, G64 = mats["loss_w64"], mats["gain_w64"]
    A64 = L64 + G64
    L0, G0 = mats["loss_w0"], mats["gain_w0"]
    A0 = L0 + G0
    unfilt_64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    med_u = float(models.get("odd_med_unfilt", 4500.0))

    w_m1 = models["w_purif_sel"] * models["sharpness"]
    w_m2 = models["idf_64"] * models["sharpness"]
    w_m2_bg = models["idf_64"] * models["w_bg_nonrep"]
    w_m4 = models["w_phylop_pos"] * models["sharpness"]
    w_idf_ph_pos = models["idf_64"] * models["w_phylop_pos"]
    w_ph_neg = models["w_phylop_neg"]
    w_ph03 = (models["w_phylop_eb"] > 0.3).astype(np.float64)
    w_ph03_dhs3 = ((models["w_phylop_eb"] > 0.3) | (models["dhs_fc"] >= 3.0)).astype(np.float64)
    w_dhs = models["w_dhs_enr"]
    w_dhs_s = models["w_dhs_sharp"]
    w_mot = models["w_motif_sharp"]

    dhs_l1_64 = np.asarray(A64 @ w_dhs).ravel()
    dhs_loss_64 = np.asarray(L64 @ w_dhs).ravel()
    m1_l1_64 = np.asarray(A64 @ w_m1).ravel()
    m2_l1_64 = np.asarray(A64 @ w_m2).ravel()
    m2_bg_l1_64 = np.asarray(A64 @ w_m2_bg).ravel()
    m4_l1_64 = np.asarray(A64 @ w_m4).ravel()
    m4_loss_64 = np.asarray(L64 @ w_m4).ravel()
    mot_l1_64 = np.asarray(A64 @ w_mot).ravel()
    mot_loss_64 = np.asarray(L64 @ w_mot).ravel()
    ph03_l1_64 = np.asarray(A64 @ w_ph03).ravel()
    comb_l1_64 = np.asarray(A64 @ w_ph03_dhs3).ravel()
    m4_ratio_64 = np.log(
        (np.asarray(A64 @ w_idf_ph_pos).ravel() + 0.05 * med_u)
        / (np.asarray(A64 @ w_ph_neg).ravel() + 0.05 * med_u)
    )

    scores = {
        "sae20b_unfilt_l1_w64": unfilt_64,
        "sae20b_m1_purif_sel_share_w64": m1_l1_64 / (unfilt_64 + med_u),
        "sae20b_m2_idf_sharp_loss_w64": np.asarray(L64 @ w_m2).ravel(),
        "sae20b_m2_idf_sharp_l1_w64": m2_l1_64,
        "sae20b_m2_idf_sharp_share_w64": m2_l1_64 / (unfilt_64 + med_u),
        "sae20b_m2_idf_bgnonrep_share_w64": m2_bg_l1_64 / (unfilt_64 + med_u),
        "sae20b_m4_cons_sharp_loss_w64": m4_loss_64,
        "sae20b_m4_cons_sharp_l1_w64": m4_l1_64,
        "sae20b_m4_cons_sharp_share_w64": m4_l1_64 / (unfilt_64 + med_u),
        "sae20b_m4_ratio_w64": m4_ratio_64,
        "sae20b_m4_cons_sharp_loss_w0": np.asarray(L0 @ w_m4).ravel(),
        "sae20b_ph03_share_w64": ph03_l1_64 / (unfilt_64 + med_u),
        "sae20b_ph03_or_dhs3_share_w64": comb_l1_64 / (unfilt_64 + med_u),
        "sae20b_dhs_loss_w64": dhs_loss_64,
        "sae20b_dhs_l1_w64": dhs_l1_64,
        "sae20b_dhs_share_w64": dhs_l1_64 / (unfilt_64 + med_u),
        "sae20b_dhs_sharp_share_w64": np.asarray(A64 @ w_dhs_s).ravel() / (unfilt_64 + med_u),
        "sae20b_motif28_sharp_l1_w64": mot_l1_64,
        "sae20b_motif28_sharp_loss_w64": mot_loss_64,
        "sae20b_motif28_share_w64": mot_l1_64 / (unfilt_64 + med_u),
        "sae20b_motif28_loss_w0": np.asarray(L0 @ w_mot).ravel(),
        "sae20b_unified_share_w64": (
            (m4_l1_64 / (np.std(m4_l1_64) + 1e-8)
             + dhs_l1_64 / (np.std(dhs_l1_64) + 1e-8)
             + 0.5 * mot_l1_64 / (np.std(mot_l1_64) + 1e-8))
            / (unfilt_64 / (med_u + 1e-8) + 1.0)
        ),
    }

    # Pure sequence-only 10-organ probabilities from ref_core top-128 + organ-specific delta-f
    X_ref = mats["ref_core"].copy()
    X_ref.data = np.log1p(np.maximum(X_ref.data, 0.0))
    org_p_bg = np.zeros((X_ref.shape[0], len(ORGAN_AXES)), dtype=np.float64)
    org_p_spec = np.zeros((X_ref.shape[0], len(ORGAN_AXES)), dtype=np.float64)
    org_df_spec = np.asarray(A64 @ models["org_spec"]).astype(np.float64)  # [N, 10]
    for k, ax in enumerate(ORGAN_AXES):
        org_p_bg[:, k] = models["organ_clfs_vs_bg"][ax].predict_proba(X_ref)[:, 1]
        org_p_spec[:, k] = models["organ_clfs_vs_other"][ax].predict_proba(X_ref)[:, 1]

    scores["_org_p_bg"] = org_p_bg
    scores["_org_p_spec"] = org_p_spec
    scores["_org_df_spec"] = org_df_spec
    return scores


def route_phenotype_score(base_score: np.ndarray, traits: list, org_p_bg: np.ndarray, org_p_spec: np.ndarray, org_df_spec: np.ndarray, alpha_spec: float = 0.6, alpha_bg: float = 0.4, alpha_df: float = 0.2) -> np.ndarray:
    """Pure sequence-only phenotype-routed score (0 test-time assays!)."""
    ax_to_i = {a: i for i, a in enumerate(ORGAN_AXES)}
    N = len(base_score)
    gate = np.zeros(N, dtype=np.float64)
    # Standardize organ_df_spec per organ globally across batch for clean scaling
    df_z = (org_df_spec - org_df_spec.mean(axis=0, keepdims=True)) / (org_df_spec.std(axis=0, keepdims=True) + 1e-8)
    for i in range(N):
        orgs = parse_trait_organs(traits[i])
        if not orgs:
            continue
        idxs = [ax_to_i[o] for o in orgs if o in ax_to_i]
        if not idxs:
            continue
        p_sp = float(np.max(org_p_spec[i, idxs])) - 0.5
        p_bg = float(np.max(org_p_bg[i, idxs])) - 0.5
        d_sp = float(np.max(df_z[i, idxs]))
        gate[i] = alpha_spec * p_sp + alpha_bg * p_bg + alpha_df * np.clip(d_sp, -2.0, 3.0)
    return base_score * np.exp(np.clip(gate, -1.5, 1.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=str, default=str(BASE / "results/step6e_20b_raw"))
    ap.add_argument("--bundle-dir", type=str, default=str(BASE / "data/step6e_bundle"))
    ap.add_argument("--out-dir", type=str, default=str(BASE / "results"))
    ap.add_argument("--run-sealed-stage32", action="store_true", help="ONLY pass once Stage 3.1 weights are frozen!")
    ap.add_argument("--frozen-config", type=str, default=None)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    bundle_dir = Path(args.bundle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = fit_odd_chr_models(raw_dir, bundle_dir)
    models["atlas_df"].to_csv(out_dir / "step6g_20b_feature_atlas.tsv", sep="\t", index=False)
    print(f"[atlas] Saved interpretable 20B feature atlas -> {out_dir / 'step6g_20b_feature_atlas.tsv'}")

    # 1. Score HD 940 and export TSV for step6f LOLO EB-SuSiE harness (if Stage 4 present)
    hd_npz = raw_dir / "stage4_20b_hd_940_sparse.npz"
    if hd_npz.exists():
        hd_meta, hd_mats = load_sparse_6e(hd_npz)
        hd_scores = compute_variant_scores(hd_mats, models)
        hd_out = pd.DataFrame({"variant_id": hd_meta["variant_id"].astype(str).values})
        for k, v in hd_scores.items():
            if not k.startswith("_"):
                hd_out[k] = v
        hd_out["sae20b_brain_routed_m4"] = route_phenotype_score(
            hd_scores["sae20b_m4_cons_sharp_loss_w64"], ["Alzheimer_LTFH"] * len(hd_meta),
            hd_scores["_org_p_bg"], hd_scores["_org_p_spec"], hd_scores["_org_df_spec"]
        )
        hd_out["sae20b_dense_l2_w64"] = hd_meta["dense_l2_w64"].values
        hd_out.to_csv(out_dir / "step6g_20b_hd_scores.tsv", sep="\t", index=False)
        print(f"[hd] Exported {len(hd_out)} HD 20B scores -> {out_dir / 'step6g_20b_hd_scores.tsv'}")
    else:
        print("[hd] stage4_20b_hd_940_sparse.npz not present (skipping HD export).")

    # 2. Evaluate Dev TraitGym (1,510 Complex + 740 Mendelian) if Stage 5 present
    dev_npz = raw_dir / "stage5_20b_dev_tg_2250_sparse.npz"
    if not dev_npz.exists():
        print("[dev-tg] stage5_20b_dev_tg_2250_sparse.npz not present yet (skipping Dev TraitGym evaluation).")
        return
    dev_meta, dev_mats = load_sparse_6e(dev_npz)
    dev_scores = compute_variant_scores(dev_mats, models)
    dev_scores["sae20b_dense_l2_w64"] = dev_meta["dense_l2_w64"].values.astype(np.float64)
    dev_scores["sae20b_dense_l2_w0"] = dev_meta["dense_l2_w0"].values.astype(np.float64)
    dev_meta["row_i"] = np.arange(len(dev_meta))

    # Merge true Dev labels, traits, and match_group from traitgym_even_eval_manifest.tsv on var_uid!
    tg_man = pd.read_csv(BASE / "data/traitgym/traitgym_even_eval_manifest.tsv", sep="\t")
    dev_meta = dev_meta.merge(
        tg_man[["var_uid", "label", "trait", "tss_dist", "pip", "maf"]],
        on="var_uid", how="left"
    )
    dev_meta["group_id"] = dev_meta["chrom"].astype(str) + "_" + dev_meta["match_group"].astype(str)

    # Merge existing TraitGym Complex external baselines (Borzoi, Enformer, CADD, GPN-MSA, Evo2-40B, 7B SAE!)
    tg_c_base = pd.read_csv(BASE / "results/traitgym_complex_merged_scores.tsv", sep="\t")
    tg_c_base["key"] = (
        tg_c_base["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + tg_c_base["pos"].astype(str) + ":" + tg_c_base["ref"].astype(str) + ":" + tg_c_base["alt"].astype(str)
    )
    dev_meta["key"] = (
        dev_meta["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + dev_meta["pos"].astype(str) + ":" + dev_meta["ref"].astype(str) + ":" + dev_meta["alt"].astype(str)
    )
    drop_dup = [c for c in ("chrom", "pos", "ref", "alt", "label", "group_id", "trait", "consequence", "match_group", "var_uid", "dataset", "orig_idx", "tss_dist", "pip", "maf") if c in tg_c_base.columns]
    c_dev = dev_meta[dev_meta["dataset"] == "complex"].merge(
        tg_c_base.drop(columns=drop_dup), on="key", how="left"
    )
    ridx_c = c_dev["row_i"].values
    # CRITICAL ZERO-LEAKAGE BROADCAST: in TraitGym manifest, `trait` is populated only on the
    # causal row of each 1:9 group; broadcast the group's GWAS trait identically to ALL 10 variants
    # in the group (positive + 9 controls) so routing uses ONLY the group-level GWAS phenotype!
    grp_trait_map = {}
    for g, sub_g in c_dev.groupby("group_id"):
        non_null = [str(t) for t in sub_g["trait"].dropna().values if str(t).strip() and str(t) != "None"]
        grp_trait_map[g] = non_null[0] if non_null else ""
    c_traits = np.array([grp_trait_map[g] for g in c_dev["group_id"].values], dtype=object)
    # Hard invariant check: every group must have identical trait string across all variants in group!
    for g, sub_g in c_dev.groupby("group_id"):
        m_g = (c_dev["group_id"].values == g)
        assert len(set(c_traits[m_g])) == 1, f"Trait leakage detected in group {g}!"
    assert np.all(c_traits != ""), "Missing broadcast group trait!"

    c_rows = []
    for sname, vals in dev_scores.items():
        if sname.startswith("_"):
            continue
        m = eval_traitgym_metrics(c_dev, vals[ridx_c])
        c_rows.append({"scorer": sname, "routed": "no", **m})

    # Add Pure Sequence-Only Phenotype-Routed 20B SAE + 50-seed Shuffled-Trait Causal Control!
    for base_name in ("sae20b_dhs_share_w64", "sae20b_dhs_sharp_share_w64", "sae20b_m4_cons_sharp_share_w64", "sae20b_unified_share_w64"):
        bvec = dev_scores[base_name][ridx_c]
        routed = route_phenotype_score(
            bvec, c_traits,
            dev_scores["_org_p_bg"][ridx_c],
            dev_scores["_org_p_spec"][ridx_c],
            dev_scores["_org_df_spec"][ridx_c],
        )
        mr = eval_traitgym_metrics(c_dev, routed)
        rng = np.random.default_rng(42)
        uniq_g = np.unique(c_dev["group_id"].values)
        g_trait = {g: c_traits[c_dev["group_id"].values == g][0] for g in uniq_g}
        g_vals = np.array([g_trait[g] for g in uniq_g], dtype=object)
        shuf_aps = []
        for _ in range(50):
            perm_t = rng.permutation(g_vals)
            pmap = dict(zip(uniq_g, perm_t))
            st_vec = [pmap[g] for g in c_dev["group_id"].values]
            rs = route_phenotype_score(
                bvec, st_vec,
                dev_scores["_org_p_bg"][ridx_c],
                dev_scores["_org_p_spec"][ridx_c],
                dev_scores["_org_df_spec"][ridx_c],
            )
            shuf_aps.append(eval_traitgym_metrics(c_dev, rs)["ap_cw"])
        perm_p = float((np.sum(np.array(shuf_aps) >= mr["ap_cw"]) + 1) / 51.0)
        c_rows.append({
            "scorer": f"{base_name}_SEQ_ROUTED", "routed": "yes (0-assay)",
            "shuf_mean_ap_cw": float(np.mean(shuf_aps)), "shuf_perm_p": perm_p, **mr,
        })

    c_df = pd.DataFrame(c_rows).sort_values("ap_cw", ascending=False)
    c_df.to_csv(out_dir / "step6g_dev_tg_complex_summary.tsv", sep="\t", index=False)
    print("\n=== STAGE 3.1 DEV TRAITGYM COMPLEX (1,510 even-chr SNVs, 151 groups) ===")
    print(c_df[["scorer", "ap_cw", "ap_gl", "auroc", "mean_pct", "top1", "top3", "shuf_mean_ap_cw", "shuf_perm_p"]].head(16).to_string(index=False))

    # Dev TraitGym Mendelian (740 SNVs, 74 groups) + 5'/3' UTR breakdown!
    m_dev = dev_meta[dev_meta["dataset"] == "mendelian"].copy()
    ridx_m = m_dev["row_i"].values
    m_rows = []
    utr_mask = m_dev["consequence"].astype(str).str.contains("UTR", case=False, na=False).values
    for sname, vals in dev_scores.items():
        if sname.startswith("_"):
            continue
        sv = vals[ridx_m]
        row = {"scorer": sname, **eval_traitgym_metrics(m_dev, sv)}
        if utr_mask.sum() > 0 and m_dev["label"].values[utr_mask].sum() > 0:
            row["utr_auroc"] = float(roc_auc_score(m_dev["label"].values[utr_mask], sv[utr_mask]))
            row["utr_ap"] = float(average_precision_score(m_dev["label"].values[utr_mask], sv[utr_mask]))
        m_rows.append(row)
    m_df = pd.DataFrame(m_rows).sort_values("ap_cw", ascending=False)
    m_df.to_csv(out_dir / "step6g_dev_tg_mendelian_summary.tsv", sep="\t", index=False)
    print("\n=== STAGE 3.1 DEV TRAITGYM MENDELIAN (740 even-chr SNVs, 74 groups) ===")
    print(m_df[["scorer", "ap_cw", "ap_gl", "auroc", "mean_pct", "top1", "top3", "utr_auroc", "utr_ap"]].head(12).to_string(index=False))

    if args.run_sealed_stage32:
        print("\n[STAGE 3.2] Sealed holdout flag detected — run via dedicated frozen evaluator once Stage 3.1 is locked.")
    else:
        print("\n[SEALED GUARD] stage6_20b_sealed_tg_4200_sparse.npz was NOT touched (strict Stage 3.1 hygiene).")


if __name__ == "__main__":
    main()
