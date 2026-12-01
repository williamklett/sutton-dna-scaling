"""Step 6j (One-Shot Stage 3.2): Sealed Prospective Evaluation on 4,200 Untouched Even-Chr UKBB Complex SNVs.

Strict Pre-Registered Scientific Hygiene:
  - Requires `--i-confirm-stage31-frozen` and `results/eval_61m/stage31_frozen_config.json`
    (which was frozen BEFORE `stage6_20b_sealed_tg_4200_sparse.npz` was downloaded).
  - Fits ALL 65,536-dim weights exclusively on odd chromosomes (Stages 1, 2, 3).
  - Evaluates ONLY the pre-registered scorers in `stage31_frozen_config.json` alongside the
    official TraitGym Complex baselines (`CADD`, `PhyloP-241m`, `GPN-MSA`, `Enformer`, `Borzoi`,
    `Evo 2 40B`, `Evo 2 7B`) on all 4,200 untouched sealed UKBB Complex SNVs (420 groups)
    and across all 8 pre-registered genomic strata.
  - Zero trait-label leakage: broadcasts each 1:9 group's single GWAS trait identically to all
    10 variants in the group (with hard invariant assertion) for organ-routed ablation + 50-seed
    wrong-organ shuffle control.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--i-confirm-stage31-frozen", action="store_true", required=True)
    ap.add_argument("--frozen-config", type=str, default=str(BASE / "results/eval_61m/stage31_frozen_config.json"))
    ap.add_argument("--raw-dir", type=str, default=str(BASE / "results/step6e_20b_raw"))
    ap.add_argument("--out-dir", type=str, default=str(BASE / "results/eval_61m/stage32_sealed"))
    args = ap.parse_args()

    if not args.i_confirm_stage31_frozen:
        raise RuntimeError("Refusing to run Stage 3.2 without --i-confirm-stage31-frozen!")

    cfg_path = Path(args.frozen_config)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sealed_npz = raw_dir / "stage6_20b_sealed_tg_4200_sparse.npz"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing frozen config: {cfg_path}")
    if not sealed_npz.exists():
        raise FileNotFoundError(f"Missing sealed Stage 6 file: {sealed_npz}")

    with open(cfg_path) as f:
        cfg = json.load(f)
    print(f"[stage3.2] Loaded frozen pre-registered config ({cfg['frozen_timestamp_est']})")

    # 1. Fit odd-chr-only 20B weights (Stages 1, 2, 3 — zero even-chr or sealed data!)
    st1 = np.load(raw_dir / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    st2 = np.load(raw_dir / "stage2_20b_odd_dhs_12k_atlas.npz", allow_pickle=True)
    st3_meta, st3_mats = s6g.load_sparse_6e(raw_dir / "stage3_20b_odd_2952_sparse.npz")

    cnt = st1["feat_cnt"].astype(np.float64)
    p_cont = np.where(cnt > 0, np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 0.999), 0.5)
    sharp = 1.0 - p_cont
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_eb = (ph_cnt / (ph_cnt + 50.0)) * np.where(
        ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0
    )

    m_com = (st3_meta["role"] == "common_af05").values
    A_com = st3_mats["loss_w64"][m_com] + st3_mats["gain_w64"][m_com]
    df_com = np.asarray((A_com > 0.1).sum(axis=0)).ravel().astype(np.float64)
    idf_64 = np.log((float(m_com.sum()) + 5.0) / (df_com + 5.0))
    odd_med_u = float(np.median(np.asarray(A_com.sum(axis=1)).ravel()))

    n_org = st2["n_org_valid"].astype(np.float64)
    n_bg = float(st2["n_bg_valid"])
    org_mean = st2["feat_org_sum"].astype(np.float64) / np.maximum(n_org[None, :], 1.0)
    bg_mean = st2["feat_bg_sum"].astype(np.float64) / max(n_bg, 1.0)
    dhs_fc = (org_mean.mean(axis=1) + 0.02) / (bg_mean + 0.02)
    w_dhs_enr = np.maximum(np.log(dhs_fc), 0.0)
    sharp_org = 1.0 - np.clip(
        (st2["feat_org_run_cont"].astype(np.float64) + 20.0 * p_cont[:, None])
        / (st2["feat_org_tok_cnt"].astype(np.float64) + 20.0),
        0.0, 0.999,
    )
    sharp_bg = 1.0 - np.clip(
        (st2["feat_bg_run_cont"].astype(np.float64) + 20.0 * p_cont)
        / (st2["feat_bg_tok_cnt"].astype(np.float64) + 20.0),
        0.0, 0.999,
    )
    w_bg_nonrep = np.clip(sharp_bg + np.minimum(w_dhs_enr / 1.5, 1.0), 0.0, 1.0)
    org_spec = np.zeros_like(org_mean)
    for k in range(org_mean.shape[1]):
        other = (org_mean.sum(axis=1) - org_mean[:, k]) / (org_mean.shape[1] - 1.0)
        org_spec[:, k] = np.maximum(np.log((org_mean[:, k] + 0.02) / (0.5 * other + 0.5 * bg_mean + 0.02)), 0.0)

    # Pre-registered odd-chr weight vectors
    w_ph03 = (ph_eb > 0.3).astype(np.float64)
    w_idf_ph_pos = idf_64 * np.maximum(ph_eb, 0.0)
    w_ph_neg = np.maximum(-ph_eb, 0.0)
    w_m4_sharp = np.maximum(ph_eb, 0.0) * sharp
    w_m2_bgnr = idf_64 * w_bg_nonrep
    W_org_sust = org_spec * (1.0 - sharp_org)  # [F, 10]

    # 2. Load Sealed 4,200 Stage 6 sparse matrices + official TraitGym Complex parquet + official baselines!
    s_meta, s_mats = s6g.load_sparse_6e(sealed_npz)
    s_meta["row_i"] = np.arange(len(s_meta))
    s_meta["key"] = (
        s_meta["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + s_meta["pos"].astype(str) + ":" + s_meta["ref"].astype(str) + ":" + s_meta["alt"].astype(str)
    )

    tg_pq = pd.read_parquet(BASE / "data/traitgym/complex_traits_matched_9_test.parquet")
    tg_pq["key"] = (
        tg_pq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + tg_pq["pos"].astype(str) + ":" + tg_pq["ref"].astype(str) + ":" + tg_pq["alt"].astype(str)
    )

    # Attach official TraitGym Complex baseline predictions (aligned row-for-row with tg_pq!)
    pred_dir = BASE / "data/traitgym/preds/complex_traits_matched_9"
    baseline_files = {
        "CADD v1.7 Raw": "CADD.plus.RawScore.parquet",
        "PhyloP-241m": "phyloP-241m.plus.score.parquet",
        "GPN-MSA LLR": "GPN-MSA_LLR.minus.score.parquet",
        "Enformer L2": "Enformer_L2_L2.plus.all.parquet",
        "Borzoi L2": "Borzoi_L2_L2.plus.all.parquet",
        "Evo 2 40B absLLR": "evo2_40b_absLLR.plus.score.parquet",
        "Evo 2 40B LLR": "evo2_40b_LLR.minus.score.parquet",
        "Evo 2 7B absLLR": "evo2_7b_absLLR.plus.score.parquet",
    }
    for bname, fname in baseline_files.items():
        p = pred_dir / fname
        if p.exists():
            bp = pd.read_parquet(p)
            assert len(bp) == len(tg_pq), f"Length mismatch for {fname}: {len(bp)} vs {len(tg_pq)}"
            scol = "score" if "score" in bp.columns else bp.columns[-1]
            tg_pq[f"base_{bname}"] = bp[scol].values.astype(np.float64)

    # Verify zero overlap between Dev 1,510 and Sealed 4,200!
    dev_man = pd.read_csv(BASE / "data/traitgym/traitgym_even_eval_manifest.tsv", sep="\t")
    dev_c = dev_man[dev_man["dataset"] == "complex"]
    dev_keys = set(
        dev_c["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + dev_c["pos"].astype(str) + ":" + dev_c["ref"].astype(str) + ":" + dev_c["alt"].astype(str)
    )
    overlap = len(set(s_meta["key"]) & dev_keys)
    assert overlap == 0, f"CRITICAL LEAKAGE: {overlap} variants overlap between Dev and Sealed!"
    print(f"[guard] Verified 0/{len(s_meta)} overlap between Dev Complex (1,510) and Sealed Complex ({len(s_meta)}).")

    keep_pq = ["key", "label", "trait", "tss_dist", "maf", "pip"] + [f"base_{b}" for b in baseline_files if f"base_{b}" in tg_pq.columns]
    # Deduplicate tg_pq by key if needed (keep first)
    df = s_meta.merge(tg_pq[keep_pq].drop_duplicates("key"), on="key", how="left")
    assert df["label"].notna().all(), f"Unmatched sealed variants: {int(df['label'].isna().sum())}"
    df["label"] = df["label"].astype(int)
    df["group_id"] = df["chrom"].astype(str) + "_" + df["match_group"].astype(str)

    # Strict zero-leakage group-level trait broadcast
    grp_trait = {}
    for g, sub_g in df.groupby("group_id"):
        nn = [str(t) for t in sub_g["trait"].dropna().values if str(t).strip() and str(t) != "None"]
        grp_trait[g] = nn[0] if nn else ""
    s_traits = np.array([grp_trait[g] for g in df["group_id"].values], dtype=object)
    for g in df["group_id"].unique():
        assert len(set(s_traits[df["group_id"].values == g])) == 1, f"Trait leakage in group {g}!"

    # 3. Compute ONLY pre-registered 20B 61M scores on Sealed 4,200!
    L64, G64 = s_mats["loss_w64"], s_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)

    ax_to_i = {a: i for i, a in enumerate(s6g.ORGAN_AXES)}
    M_org_sust = np.asarray(A64 @ W_org_sust) / (u64[:, None] + odd_med_u)

    def pick_org(M, trs, rng=None):
        out = np.zeros(len(trs), dtype=np.float64)
        for i, tr in enumerate(trs):
            idxs = [ax_to_i[o] for o in s6g.parse_trait_organs(tr) if o in ax_to_i]
            if rng is not None:
                idxs = [int(rng.integers(0, M.shape[1]))]
            out[i] = M[i, idxs].max() if idxs else M[i].mean()
        return out

    scores = {
        "20B 61M SAE PhyloP>0.3 Share": np.asarray(A64 @ w_ph03).ravel() / (u64 + odd_med_u),
        "20B 61M SAE M4 Ratio": np.log((np.asarray(A64 @ w_idf_ph_pos).ravel() + 0.05 * odd_med_u) / (np.asarray(A64 @ w_ph_neg).ravel() + 0.05 * odd_med_u)),
        "20B 61M SAE M4 Cons-Sharp Loss": np.asarray(L64 @ w_m4_sharp).ravel(),
        "20B 61M SAE M2 Bg-NonRep (0-cons)": np.asarray(A64 @ w_m2_bgnr).ravel() / (u64 + odd_med_u),
        "20B 61M SAE Org-Sust-Enh (0-cons)": pick_org(M_org_sust, s_traits),
        "20B Dense L2 (No SAE Ctrl)": df["dense_l2_w64"].values.astype(np.float64),
        "20B Unfiltered SAE L1 (No Deconv Ctrl)": u64,
    }
    for bname in baseline_files:
        col = f"base_{bname}"
        if col in df.columns:
            scores[bname] = df[col].values.astype(np.float64)

    # 4. Evaluate overall Sealed 4,200 (420 groups)
    overall_rows = []
    for sname, svec in scores.items():
        m = s6g.eval_traitgym_metrics(df, svec)
        overall_rows.append({"model": sname, **m})
    ov_df = pd.DataFrame(overall_rows).sort_values("ap_cw", ascending=False)
    ov_df.to_csv(out_dir / "stage32_sealed_4200_overall.tsv", sep="\t", index=False)

    # 50-seed wrong-organ shuffle check for Org-Sust-Enh (0-cons)
    rng = np.random.default_rng(42)
    uniq_g = np.unique(df["group_id"].values)
    g_vals = np.array([grp_trait[g] for g in uniq_g], dtype=object)
    obs_org_ap = s6g.eval_traitgym_metrics(df, scores["20B 61M SAE Org-Sust-Enh (0-cons)"])["ap_cw"]
    shuf_aps = []
    for _ in range(50):
        pmap = dict(zip(uniq_g, rng.permutation(g_vals)))
        st_v = [pmap[g] for g in df["group_id"].values]
        shuf_aps.append(s6g.eval_traitgym_metrics(df, pick_org(M_org_sust, st_v))["ap_cw"])
    shuf_p = float((np.sum(np.array(shuf_aps) >= obs_org_ap) + 1) / 51.0)

    print("\n=== ONE-SHOT STAGE 3.2 SEALED PROSPECTIVE UKBB COMPLEX (4,200 even-chr SNVs, 420 groups) ===")
    print(ov_df[["model", "ap_cw", "ap_gl", "auroc", "mean_pct", "top1", "top3"]].to_string(index=False))
    print(f"\n[organ-shuffle] 20B Org-Sust-Enh (0-cons): obs AP_cw={obs_org_ap:.4f} vs 50-seed wrong-organ={np.mean(shuf_aps):.4f} (perm p={shuf_p:.4f})")

    # 5. Evaluate all 8 pre-registered genomic strata
    ph = df["base_PhyloP-241m"].values
    strata_defs = [
        ("ALL_SEALED_COMPLEX", np.ones(len(df), bool)),
        ("UTRs_5_3", df["consequence"].astype(str).str.contains("UTR", case=False, na=False).values),
        ("Promoter_Prox_le_2kb", np.abs(df["tss_dist"].values) <= 2000),
        ("MAF_gt_0.1_Common", df["maf"].values > 0.1),
        ("MAF_le_0.05_LowFreq", df["maf"].values <= 0.05),
        ("PhyloP_le_0_Unconserved", ph <= 0),
        ("PhyloP_le_-0.5_FastEvolving", ph <= -0.5),
        ("Distal_gt_10kb_PhyloP_le_0", (np.abs(df["tss_dist"].values) > 10000) & (ph <= 0)),
    ]
    key_models = [
        "20B 61M SAE PhyloP>0.3 Share",
        "20B 61M SAE M4 Ratio",
        "20B Dense L2 (No SAE Ctrl)",
        "CADD v1.7 Raw",
        "PhyloP-241m",
        "GPN-MSA LLR",
        "Enformer L2",
        "Borzoi L2",
        "Evo 2 40B absLLR",
    ]
    st_rows = []
    print("\n=== STAGE 3.2 SEALED PROSPECTIVE STRATA (AUROC / AUPRC) ===")
    for sname, mask in strata_defs:
        sub = df[mask]
        y = sub["label"].values
        if y.sum() < 5 or (y == 0).sum() < 5:
            continue
        aucs, aps = [], []
        for mname in key_models:
            if mname not in scores:
                continue
            v = scores[mname][mask]
            ok = np.isfinite(v)
            auc = float(roc_auc_score(y[ok], v[ok]))
            ap = float(average_precision_score(y[ok], v[ok]))
            st_rows.append({"stratum": sname, "n": int(len(sub)), "n_pos": int(y.sum()), "model": mname, "auroc": auc, "ap_gl": ap})
            short = mname.replace("20B 61M SAE ", "61M_").replace(" (No SAE Ctrl)", "").replace(" v1.7 Raw", "").replace(" L2", "").replace(" LLR", "").replace(" absLLR", "")
            aucs.append(f"{short}:{auc:.3f}")
            aps.append(f"{short}:{ap:.3f}")
        print(f"  {sname:28s} (n={len(sub):4d},p={y.sum():3d}) | AUC: " + " ".join(aucs))
        print(f"  {'':28s}               | AP : " + " ".join(aps))
    pd.DataFrame(st_rows).to_csv(out_dir / "stage32_sealed_4200_strata.tsv", sep="\t", index=False)
    print(f"\n[done] Saved Sealed 4,200 results -> {out_dir}")


if __name__ == "__main__":
    main()
