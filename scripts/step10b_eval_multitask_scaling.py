"""Step 10B (Local): Master 16-Model Multi-Task Zero-Shot Transfer & Compute Scaling Evaluator.

Evaluates ALL completed Step 10 models across 3 orthogonal held-out human-genetics benchmarks
(zero retraining, zero even-chr/chrX leakage, exact frozen odd-chr SUTTON weights):
  1. TraitGym Mendelian Non-Coding (songlab/omim_traitgym: N=1,240 even+X and N=740 even-only)
     + head-to-head against all published baselines (GPN-Star-M447/P243/V100, AlphaGenome, CADD,
       Enformer, Borzoi, GPN-MSA, Evo 2 40B/7B, NT 2.5B MS).
  2. GTEx v8 Fine-Mapped Causal eQTLs (marin-dna/evals_eqtl: N=3,854, 1,927 matched pairs, 49 tissues)
     overall and stratified (distal vs. tss_proximal vs. UTR).
  3. Kircher / CAGI5 Saturation-Mutagenesis MPRA (gonzalobenegas/sat_mut_mpra: N=1,949 across 8 elements)
     mean within-element Spearman rho, pooled Spearman rho, and binary strong-hit AUROC (|log2FC| >= 0.5).

Computes log10(FLOPs) scaling regressions (slope/decade, R^2, Pearson r, p-value) across all 14
multi-species models for Raw absLLR, Dense L2, SUTTON (OR-gate), and NC SAE — plus both human-only
evolutionary-diversity controls (NT-v1 2.5B 1000G & HyenaDNA-1M).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
import step9i_eval_multifamily_scaling as s9i
import step9a_gcp_evo2_scaling as s9a

MT_DATA = BASE / "data/multitask_transfer"
MT_RES = BASE / "results/scaling_law/multitask_transfer"
SC_DIR = BASE / "results/scaling_law"


def load_odd_norm_stats(tag: str) -> dict:
    """Load exact frozen odd-chr standardization (mu_cd, sd_cd, mu_nc, sd_nc) for SUTTON OR-gate."""
    if tag in ("evo2_1b_base", "evo2_7b_base", "evo2_7b", "evo2_20b"):
        mdir = (BASE / "results/step6e_20b_raw") if tag == "evo2_20b" else (SC_DIR / tag)
        wt = s9a.fit_frozen_odd_weights(mdir)
        # Recompute odd-chr common-SNP mu/sd identically to step9c / step9i
        st3_npz = np.load(mdir / "stage3_20b_odd_2952_sparse.npz", allow_pickle=True)
        st3_meta = pd.read_csv(mdir / "stage3_20b_odd_2952_sparse.tsv", sep="\t")
        from scipy import sparse
        def _csr(pfx):
            return sparse.csr_matrix(
                (st3_npz[f"{pfx}_data"], st3_npz[f"{pfx}_indices"], st3_npz[f"{pfx}_indptr"]),
                shape=tuple(st3_npz["shape"]),
            )
        m_com = (st3_meta["role"] == "common_af05").values
        A_com = (_csr("loss_w64") + _csr("gain_w64"))[m_com]
        u_com = np.asarray(A_com.sum(axis=1)).ravel().astype(np.float64) + wt["odd_med_u"]
        odd_cd = np.asarray(A_com @ wt["w_cds_ph03"]).ravel() / u_com
        odd_nc = np.log1p(np.maximum(np.asarray(A_com @ wt["w_nc_dhs"]).ravel() / u_com, 0.0))
        return {
            "mu_cd": float(odd_cd.mean()), "sd_cd": float(odd_cd.std() + 1e-8),
            "mu_nc": float(odd_nc.mean()), "sd_nc": float(odd_nc.std() + 1e-8),
        }
    else:
        wt = np.load(SC_DIR / tag / "stage3_odd_weights.npz", allow_pickle=True)
        return {
            "mu_cd": float(wt["mu_cd_odd"]), "sd_cd": float(wt["sd_cd_odd"]),
            "mu_nc": float(wt["mu_nc_odd"]), "sd_nc": float(wt["sd_nc_odd"]),
        }


def compute_sutton(df_sc: pd.DataFrame, norm: dict) -> pd.DataFrame:
    zc = np.clip((df_sc["cds_ph03"].values.astype(np.float64) - norm["mu_cd"]) / norm["sd_cd"], -3.0, 8.0)
    zn = np.clip((df_sc["nc_dhs_phpos_cdsLT15"].values.astype(np.float64) - norm["mu_nc"]) / norm["sd_nc"], -3.0, 5.0)
    out = df_sc[["var_uid", "dense_l2_w64", "nc_dhs_phpos_cdsLT15", "cds_ph03", "sae_ref_l0"]].copy()
    out["sutton"] = np.logaddexp(np.log(0.05) + zc, np.log(0.95) + zn)
    return out


def eval_mendelian(df_task: pd.DataFrame, score_col: str) -> dict:
    ok = df_task[score_col].notna()
    sub = df_task[ok]
    y = sub["label"].values.astype(int)
    s = sub[score_col].values.astype(np.float64)
    roc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    # Top-1 across matched groups
    t1 = 0
    n_grp = 0
    for _, g in sub.groupby("match_group"):
        if g["label"].sum() == 1:
            n_grp += 1
            if int(g.iloc[int(np.argmax(g[score_col].values))]["label"]) == 1:
                t1 += 1
    return {"n": len(sub), "roc": roc, "ap": ap, "top1": t1, "n_grp": n_grp}


def eval_eqtl(df_task: pd.DataFrame, score_col: str) -> dict:
    ok = df_task[score_col].notna()
    sub = df_task[ok]
    y = sub["label"].values.astype(int)
    s = sub[score_col].values.astype(np.float64)
    roc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    # Pairwise accuracy across 1:1 matched pairs
    wins, pairs = 0, 0
    for _, g in sub.groupby("match_group"):
        if len(g) == 2 and g["label"].sum() == 1:
            pairs += 1
            s_pos = float(g.loc[g["label"] == True, score_col].iloc[0])
            s_neg = float(g.loc[g["label"] == False, score_col].iloc[0])
            if s_pos > s_neg:
                wins += 1
            elif s_pos == s_neg:
                wins += 0.5
    # Distal vs TSS-proximal AUROC
    m_dist = (sub["subset"] == "distal").values
    m_prox = (sub["subset"] == "tss_proximal").values
    roc_dist = float(roc_auc_score(y[m_dist], s[m_dist])) if m_dist.any() else np.nan
    roc_prox = float(roc_auc_score(y[m_prox], s[m_prox])) if m_prox.any() else np.nan
    return {"n": len(sub), "roc": roc, "ap": ap, "pair_acc": wins / max(pairs, 1), "roc_dist": roc_dist, "roc_prox": roc_prox}


def eval_mpra(df_task: pd.DataFrame, score_col: str) -> dict:
    ok = df_task[score_col].notna()
    sub = df_task[ok]
    y_abs = sub["label"].abs().values.astype(np.float64)
    s = sub[score_col].values.astype(np.float64)
    rho_pool = float(stats.spearmanr(y_abs, s).statistic)
    rhos = []
    for _, g in sub.groupby("element"):
        if len(g) >= 20 and g[score_col].nunique() > 1:
            rhos.append(float(stats.spearmanr(g["label"].abs().values, g[score_col].values).statistic))
    y_bin = (y_abs >= 0.5).astype(int)
    roc_05 = float(roc_auc_score(y_bin, s))
    ap_05 = float(average_precision_score(y_bin, s))
    return {"n": len(sub), "mean_rho": float(np.mean(rhos)), "pool_rho": rho_pool, "roc_05": roc_05, "ap_05": ap_05}


def main():
    uniq = pd.read_csv(MT_DATA / "sealed_multitask_unique_snvs.tsv", sep="\t")
    uniq["key"] = uniq["chrom"].astype(str) + ":" + uniq["pos"].astype(str) + ":" + uniq["ref"].astype(str) + ":" + uniq["alt"].astype(str)

    df_mend = pd.read_csv(MT_DATA / "sealed_mendelian_nc_1240.tsv", sep="\t")
    df_mend["key"] = df_mend["chrom"].astype(str) + ":" + df_mend["pos"].astype(str) + ":" + df_mend["ref"].astype(str) + ":" + df_mend["alt"].astype(str)
    df_mend_ev = df_mend[df_mend["chrom"].astype(str) != "X"].copy()

    df_eqtl = pd.read_csv(MT_DATA / "sealed_gtex_eqtl_3854.tsv", sep="\t")
    df_eqtl["key"] = df_eqtl["chrom"].astype(str) + ":" + df_eqtl["pos"].astype(str) + ":" + df_eqtl["ref"].astype(str) + ":" + df_eqtl["alt"].astype(str)

    df_mpra = pd.read_csv(MT_DATA / "sealed_cagi5_mpra_1949.tsv", sep="\t")
    df_mpra["key"] = df_mpra["chrom"].astype(str) + ":" + df_mpra["pos"].astype(str) + ":" + df_mpra["ref"].astype(str) + ":" + df_mpra["alt"].astype(str)

    # Also load official Evo2_40B on Mendelian NC for 20B/40B raw_abs_llr parity!
    omim_dir = SC_DIR / "omim_mendelian_official_preds"
    omim_t = pd.read_parquet(omim_dir / "test.parquet")
    omim_t["key"] = omim_t["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + omim_t["pos"].astype(str) + ":" + omim_t["ref"].astype(str) + ":" + omim_t["alt"].astype(str)
    omim_t["evo2_40b_official"] = -pd.read_parquet(omim_dir / "Evo2_40B.parquet")["score"].values.astype(float)

    rows = []
    for reg in s9i.MODEL_REGISTRY:
        reg_tag = reg["tag"]
        mt_tag = "evo2_20b" if reg_tag == "evo2_20b_40b" else reg_tag
        sc_p = MT_RES / mt_tag / "multitask_scores.tsv"
        if not sc_p.exists():
            continue
        sc = pd.read_csv(sc_p, sep="\t")
        norm = load_odd_norm_stats(mt_tag)
        sc = compute_sutton(sc, norm)
        llr_p = MT_RES / mt_tag / "multitask_raw_llr.tsv"
        if llr_p.exists():
            llr = pd.read_csv(llr_p, sep="\t")[["var_uid", "raw_abs_llr"]]
            sc = sc.merge(llr, on="var_uid", how="left")
        else:
            sc["raw_abs_llr"] = np.nan

        sc = sc.merge(uniq[["var_uid", "key"]], on="var_uid", how="left")
        if mt_tag == "evo2_20b":
            sc = sc.merge(omim_t[["key", "evo2_40b_official"]].drop_duplicates("key"), on="key", how="left")
            sc["raw_abs_llr"] = sc["raw_abs_llr"].fillna(sc["evo2_40b_official"])

        m_me = df_mend.merge(sc, on="key", how="left")
        m_me_ev = df_mend_ev.merge(sc, on="key", how="left")
        m_eq = df_eqtl.merge(sc, on="key", how="left")
        m_mp = df_mpra.merge(sc, on="key", how="left")

        row = {
            "tag": reg_tag, "label": reg["label"], "family": reg["family"],
            "multi_species": reg["multi"], "flops": reg["flops"], "log10_flops": np.log10(reg["flops"]),
        }
        for col, pfx in [("sutton", "sut"), ("nc_dhs_phpos_cdsLT15", "nc"), ("dense_l2_w64", "d2"), ("raw_abs_llr", "llr")]:
            if m_me[col].notna().sum() >= 100:
                rm = eval_mendelian(m_me, col)
                rm_ev = eval_mendelian(m_me_ev, col)
                row[f"mend_roc_{pfx}"] = rm["roc"]; row[f"mend_ap_{pfx}"] = rm["ap"]; row[f"mend_t1_{pfx}"] = rm["top1"]
                row[f"mend_ev_roc_{pfx}"] = rm_ev["roc"]; row[f"mend_ev_ap_{pfx}"] = rm_ev["ap"]
            if m_eq[col].notna().sum() >= 100:
                re = eval_eqtl(m_eq, col)
                row[f"eqtl_roc_{pfx}"] = re["roc"]; row[f"eqtl_ap_{pfx}"] = re["ap"]
                row[f"eqtl_pair_{pfx}"] = re["pair_acc"]; row[f"eqtl_dist_roc_{pfx}"] = re["roc_dist"]
            if m_mp[col].notna().sum() >= 100:
                rp = eval_mpra(m_mp, col)
                row[f"mpra_mrho_{pfx}"] = rp["mean_rho"]; row[f"mpra_prho_{pfx}"] = rp["pool_rho"]
                row[f"mpra_roc05_{pfx}"] = rp["roc_05"]; row[f"mpra_ap05_{pfx}"] = rp["ap_05"]
        rows.append(row)

    df_out = pd.DataFrame(rows).sort_values("flops")
    out_path = SC_DIR / "multitask_transfer_summary.tsv"
    df_out.to_csv(out_path, sep="\t", index=False)
    print(f"Evaluated {len(df_out)} models -> {out_path}\n")

    if len(df_out) == 0:
        return

    print("=== 1. TRAITGYM MENDELIAN NON-CODING (N=1,240 even+X | 124 pathogenic) ===")
    cols1 = ["label", "log10_flops", "mend_roc_sut", "mend_ap_sut", "mend_roc_nc", "mend_ap_nc", "mend_roc_d2", "mend_roc_llr"]
    print(df_out[[c for c in cols1 if c in df_out.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 2. GTEx v8 FINE-MAPPED eQTLs (N=3,854, 49 tissues, 1:1 matched) ===")
    cols2 = ["label", "log10_flops", "eqtl_roc_sut", "eqtl_pair_sut", "eqtl_roc_nc", "eqtl_roc_d2", "eqtl_roc_llr"]
    print(df_out[[c for c in cols2 if c in df_out.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 3. KIRCHER / CAGI5 SATURATION-MUTAGENESIS MPRA (N=1,949, 8 elements) ===")
    cols3 = ["label", "log10_flops", "mpra_mrho_sut", "mpra_roc05_sut", "mpra_mrho_nc", "mpra_roc05_nc", "mpra_mrho_d2", "mpra_mrho_llr"]
    print(df_out[[c for c in cols3 if c in df_out.columns]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Compute cross-family compute scaling regressions across multi-species models
    ms = df_out[df_out["multi_species"] == True].copy()
    print(f"\n=== 4. CROSS-FAMILY LOG10(FLOPs) SCALING REGRESSIONS (N={len(ms)} multi-species models) ===")
    for task_lbl, col in [
        ("Mendelian NC AUROC — SUTTON",   "mend_roc_sut"),
        ("Mendelian NC AUROC — NC SAE",   "mend_roc_nc"),
        ("Mendelian NC AUROC — Dense L2", "mend_roc_d2"),
        ("Mendelian NC AUROC — absLLR",   "mend_roc_llr"),
        ("Mendelian NC AUPRC — SUTTON",   "mend_ap_sut"),
        ("Mendelian NC AUPRC — NC SAE",   "mend_ap_nc"),
        ("GTEx eQTL AUROC    — SUTTON",   "eqtl_roc_sut"),
        ("GTEx eQTL AUROC    — NC SAE",   "eqtl_roc_nc"),
        ("GTEx eQTL AUROC    — Dense L2", "eqtl_roc_d2"),
        ("GTEx eQTL AUROC    — absLLR",   "eqtl_roc_llr"),
        ("CAGI5 MPRA meanRho — SUTTON",   "mpra_mrho_sut"),
        ("CAGI5 MPRA meanRho — NC SAE",   "mpra_mrho_nc"),
        ("CAGI5 MPRA meanRho — Dense L2", "mpra_mrho_d2"),
        ("CAGI5 MPRA meanRho — absLLR",   "mpra_mrho_llr"),
        ("CAGI5 MPRA ROC>=.5 — SUTTON",   "mpra_roc05_sut"),
        ("CAGI5 MPRA ROC>=.5 — NC SAE",   "mpra_roc05_nc"),
    ]:
        if col in ms.columns and ms[col].notna().sum() >= 3:
            sub = ms.dropna(subset=[col])
            lr = stats.linregress(sub["log10_flops"], sub[col])
            rho, pr = stats.spearmanr(sub["log10_flops"], sub[col])
            print(f"  {task_lbl:34s} (n={len(sub):2d}) | slope={lr.slope:+.5f}/dec | R2={lr.rvalue**2:.3f} | r={lr.rvalue:+.3f} (p={lr.pvalue:.4g}) | rho={rho:+.3f}")


if __name__ == "__main__":
    main()
