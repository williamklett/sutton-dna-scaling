"""Step 13C: Build verified, publication-ready Extended Data Tables 1–3 for NMI.

Outputs (under results/scaling_law/):
  1. extended_data_table1_all16_models.tsv
     Full architecture, layer selection, SAE hyperparameters (d, F, F/d, val_R2, L0, dead%),
     odd-chr PhyloP AUROC, TraitGym (ALL/Enh), and unified 0.05-step tau 494-locus fine-mapping.
  2. extended_data_table2_unified_4task_sutton_vs_saemag.tsv
     Unified 4-task scaling comparison (TraitGym, Mendelian, CAGI5 MPRA, GTEx eQTL — both
     unstratified and Ti/Tv-stratified) across SUTTON, NC SAE (norm), NC SAE-Mag (exact Track 2
     unnormalized), RegDom-Mag (unnormalized regulatory-dominant), Dense L2, and Raw LLR.
  3. extended_data_table3_scaling_sensitivity_regressions.tsv
     Robustness & confounding regressions: OLS, Spearman rho, family fixed-effects,
     leave-one-family-out, drop-Evo2-20B*, drop-both-endpoints, pure-16K non-Evo2,
     and multiple regressions controlling for val_var_exp, log2(F/d), and I(F=65K).
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
SC = BASE / "results/scaling_law"
MT_DATA = BASE / "data/multitask_transfer"
MT_RES = SC / "multitask_transfer"
sys.path.insert(0, str(BASE / "scripts"))
import step9i_eval_multifamily_scaling as s9i

# Exact verified total layer counts from HuggingFace config.json / Evo 2 runtime logs
MODEL_ARCH = {
    "ntv2_50m":          {"n_layers": 12, "layer": 10, "d_in": 512,  "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "ntv2_100m":         {"n_layers": 22, "layer": 11, "d_in": 512,  "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "ntv2_250m":         {"n_layers": 24, "layer": 15, "d_in": 768,  "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "carbon_500m":       {"n_layers": 28, "layer": 26, "d_in": 1024, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "ntv2_500m":         {"n_layers": 29, "layer": 23, "d_in": 1024, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "generator_1.2b":    {"n_layers": 26, "layer": 24, "d_in": 2048, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "ntv1_2500m":        {"n_layers": 32, "layer": 28, "d_in": 2560, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "evo2_1b_base":      {"n_layers": 25, "layer": 17, "d_in": 1920, "F": 65536, "k": 64, "tok_type": "1-bp",  "notes": ""},
    "generator_3b":      {"n_layers": 30, "layer": 27, "d_in": 3072, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "carbon_3b":         {"n_layers": 30, "layer": 15, "d_in": 3072, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "carbon_8b":         {"n_layers": 32, "layer": 30, "d_in": 4096, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": ""},
    "evo2_7b_base":      {"n_layers": 32, "layer": 26, "d_in": 4096, "F": 65536, "k": 64, "tok_type": "1-bp",  "notes": ""},
    "evo2_7b":           {"n_layers": 32, "layer": 26, "d_in": 4096, "F": 65536, "k": 64, "tok_type": "1-bp",  "notes": "1M context"},
    "evo2_20b_40b":      {"n_layers": 24, "layer": 19, "d_in": 8192, "F": 65536, "k": 64, "tok_type": "1-bp",  "notes": "24 active of 50 (blocks 24-49 weight-decayed); blocks 20-22 scanned (rank collapse at b21)"},
    "hyenadna_large_1m": {"n_layers": 8,  "layer": 8,  "d_in": 256,  "F": 16384, "k": 32, "tok_type": "1-bp",  "notes": "Human-only (hg38)"},
    "ntv1_2500m_1000g":  {"n_layers": 32, "layer": 18, "d_in": 2560, "F": 16384, "k": 64, "tok_type": "6-mer", "notes": "Human-only (1000G)"},
}


def parse_sae_training_metrics():
    """Parse exact final val_var_exp, val_L0, dead_pct for all 16 models."""
    metrics = {}
    # 1. Evo 2 20B* from local train_metrics.jsonl
    tm20 = (BASE / "results/step6_20b_sae_b19/train_metrics.jsonl").read_text().strip().splitlines()
    last20 = json.loads(tm20[-1])
    metrics["evo2_20b_40b"] = {
        "val_var_exp": float(last20["val_var_exp_jumprelu"]),
        "val_l0": float(last20["val_l0_jumprelu"]),
        "dead_pct": float(last20["dead_pct"]),
    }

    # 2. All other 15 models from cached GCS scale log
    log_path = Path("/tmp/wkgd_scale.log")
    if not log_path.exists():
        raise FileNotFoundError("/tmp/wkgd_scale.log missing; download runner_mig-evo2-scale-wkgd log first")
    txt = log_path.read_text()
    pat1 = re.compile(r'\[(?:nt-)?sae:([^\]]+)\].*?(?:val_)?R2=([0-9.]+)\s*\|\s*L0=([0-9.]+)\s*\|\s*dead=([0-9.]+)%')
    for m in pat1.finditer(txt):
        metrics[m.group(1)] = {
            "val_var_exp": float(m.group(2)),
            "val_l0": float(m.group(3)),
            "dead_pct": float(m.group(4)),
        }
    assert len(metrics) == 16, f"Expected 16 models, got {len(metrics)}: {sorted(metrics)}"
    return metrics


def build_table1(sae_metrics):
    mf = pd.read_csv(SC / "multifamily_scaling_summary.tsv", sep="\t")
    fine14 = pd.read_csv(SC / "p500_all14_fine_tau_summary.tsv", sep="\t").set_index("tag")
    enh = pd.read_csv(SC / "enhancers_vs_easy_scaling_summary.tsv", sep="\t").set_index("tag")

    rows = []
    for _, r in mf.iterrows():
        tag = r["tag"]
        arch = MODEL_ARCH[tag]
        sm = sae_metrics[tag]
        f_row = fine14.loc[tag] if tag in fine14.index else None
        e_row = enh.loc[tag] if tag in enh.index else None
        rows.append({
            "tag": tag,
            "label": r["label"],
            "family": r["family"],
            "multi_species": bool(r["multi_species"]),
            "tok_type": arch["tok_type"],
            "log10_flops": float(r["log10_flops"]),
            "selected_layer": arch["layer"],
            "total_layers": arch["n_layers"],
            "depth_pct": round(100.0 * arch["layer"] / arch["n_layers"], 1),
            "d_in": arch["d_in"],
            "F": arch["F"],
            "F_over_d": round(arch["F"] / arch["d_in"], 2),
            "k": arch["k"],
            "val_var_exp": sm["val_var_exp"],
            "val_l0": sm["val_l0"],
            "dead_pct": sm["dead_pct"],
            "odd_phylop_auroc": float(r["pilot_auroc"]) if pd.notna(r["pilot_auroc"]) else np.nan,
            "tg_all_auroc": float(r["sut_roc"]),
            "tg_all_auprc": float(r["sut_pr"]),
            "tg_enh_auroc": float(e_row["tg_enh_sae"]) if e_row is not None else np.nan,
            "tg_d2_auroc": float(r["d2_roc"]),
            "p500_all494_fine": float(f_row["sutton_all"]) if f_row is not None else np.nan,
            "p500_nc449_fine": float(f_row["sutton_nc"]) if f_row is not None else np.nan,
            "p500_cd45_fine": float(f_row["sutton_cd"]) if f_row is not None else np.nan,
            "p500_clean493_fine": float(f_row["sutton_clean"]) if f_row is not None else np.nan,
            "p500_win5_fine": float(f_row["sutton_win5"]) if f_row is not None else np.nan,
            "p500_linand_all_fine": float(f_row["linand_all"]) if f_row is not None else np.nan,
            "notes": arch["notes"],
        })
    df1 = pd.DataFrame(rows)
    df1.to_csv(SC / "extended_data_table1_all16_models.tsv", sep="\t", index=False)
    print(f"[Table 1] Saved {len(df1)} models -> extended_data_table1_all16_models.tsv")
    print(df1[["label", "selected_layer", "total_layers", "d_in", "F", "F_over_d", "val_var_exp", "val_l0", "odd_phylop_auroc", "tg_enh_auroc", "p500_all494_fine"]].to_string(index=False))
    return df1


def build_table2():
    """Unified 4-task comparison: SUTTON, NC SAE (norm), NC SAE-Mag (same weights unnorm), RegDom-Mag (pure log1p unnorm), Dense L2, Raw LLR."""
    uniq = pd.read_csv(MT_DATA / "sealed_multitask_unique_snvs.tsv", sep="\t")
    uniq["key"] = uniq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + uniq["pos"].astype(int).astype(str) + ":" + uniq["ref"].str.upper() + ":" + uniq["alt"].str.upper()
    u2k = dict(zip(uniq["var_uid"], uniq["key"]))

    def is_ti(df):
        pair = df["ref"].str.upper() + df["alt"].str.upper()
        return pair.isin(["AG", "GA", "CT", "TC"]).values

    mend = pd.read_csv(MT_DATA / "sealed_mendelian_nc_1240.tsv", sep="\t")
    mend["key"] = mend["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + mend["pos"].astype(int).astype(str) + ":" + mend["ref"].str.upper() + ":" + mend["alt"].str.upper()
    y_me = mend["label"].astype(int).values
    m_me_enh = mend["consequence"].isin(["dELS", "pELS", "pELS_flank", "intron_variant", "intergenic_variant"]).values
    m_me_easy = ~m_me_enh

    mpra = pd.read_csv(MT_DATA / "sealed_cagi5_mpra_1949.tsv", sep="\t")
    mpra["key"] = mpra["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + mpra["pos"].astype(int).astype(str) + ":" + mpra["ref"].str.upper() + ":" + mpra["alt"].str.upper()
    mpra["is_ti"] = is_ti(mpra)
    prom_els = ["MSMB", "GP1BA", "F9", "HNF4A"]
    enh_els = ["IRF4", "ZFAND3", "TCF7L2", "MYCrs6983267"]

    gtex = pd.read_csv(MT_DATA / "sealed_gtex_eqtl_3854.tsv", sep="\t")
    gtex["key"] = gtex["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + gtex["pos"].astype(int).astype(str) + ":" + gtex["ref"].str.upper() + ":" + gtex["alt"].str.upper()
    gtex["is_ti"] = is_ti(gtex)
    y_gx = gtex["label"].astype(int).values
    m_gx_prom = (gtex["subset"] == "tss_proximal").values
    m_gx_enh = gtex["consequence_final"].isin(["dELS", "pELS"]).values
    m_gx_enh_tv = m_gx_enh & (~gtex["is_ti"].values)
    m_gx_enh_ti = m_gx_enh & (gtex["is_ti"].values)

    # Also load TraitGym for completeness
    tg_enh_df = pd.read_csv(SC / "enhancers_vs_easy_scaling_summary.tsv", sep="\t").set_index("tag")
    mf = pd.read_csv(SC / "multifamily_scaling_summary.tsv", sep="\t").set_index("tag")

    ms_specs = sorted([s for s in s9i.MODEL_REGISTRY if s["multi"]], key=lambda s: s["flops"])
    per_model = []
    for spec in ms_specs:
        tag = spec["tag"]
        dtag = "evo2_20b" if tag == "evo2_20b_40b" else tag
        dm = pd.read_csv(MT_RES / dtag / "multitask_scores.tsv", sep="\t")
        dm["key"] = dm["var_uid"].map(u2k)
        dm = dm.drop_duplicates("key").set_index("key")
        med_u = float(dm["u64"].median())

        def zc(v):
            return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)

        dm["sutton_or"] = np.logaddexp(
            np.log(0.05) + np.clip(zc(dm["cds_ph03"].values), -3, 8),
            np.log(0.95) + np.clip(zc(dm["nc_dhs_phpos_cdsLT15"].values), -3, 5),
        )
        dm["nc_sae"] = dm["nc_dhs_phpos_cdsLT15"]
        # Pure mathematically exact unnormalized Track 2 (identical weights to SUTTON NC SAE, no / (u64 + med_u))
        dm["nc_dhs_mag"] = np.log1p(np.expm1(dm["nc_dhs_phpos_cdsLT15"]) * (dm["u64"] + med_u))
        # Pure mathematically exact unnormalized RegDom (no spurious expm1 since nc_ph03_regDom was not log1p-transformed!)
        dm["regDom_mag_pure"] = np.log1p(np.maximum(dm["nc_ph03_regDom"] * (dm["u64"] + med_u), 0.0))
        dm["dense_l2"] = dm["dense_l2_w64"]

        row = {"tag": tag, "label": spec["label"], "lx": np.log10(spec["flops"])}
        row["tg_all_sutton"] = float(mf.loc[tag, "sut_roc"])
        row["tg_all_d2"] = float(mf.loc[tag, "d2_roc"])
        row["tg_enh_sutton"] = float(tg_enh_df.loc[tag, "tg_enh_sae"])
        row["tg_enh_d2"] = float(tg_enh_df.loc[tag, "tg_enh_d2"])
        row["tg_prom_sutton"] = float(tg_enh_df.loc[tag, "tg_prom_sae"])
        row["tg_prom_d2"] = float(tg_enh_df.loc[tag, "tg_prom_d2"])

        for cname in ["sutton_or", "nc_sae", "nc_dhs_mag", "regDom_mag_pure", "dense_l2"]:
            row[f"me_all_{cname}"] = roc_auc_score(y_me, dm.loc[mend["key"], cname])
            row[f"me_easy_{cname}"] = roc_auc_score(y_me[m_me_easy], dm.loc[mend.loc[m_me_easy, "key"], cname])
            row[f"me_enh_{cname}"] = roc_auc_score(y_me[m_me_enh], dm.loc[mend.loc[m_me_enh, "key"], cname])

            row[f"mp_prom_{cname}"] = float(np.mean([stats.spearmanr(np.abs(mpra[mpra["element"] == e]["label"]), dm.loc[mpra[mpra["element"] == e]["key"], cname]).statistic for e in prom_els]))
            row[f"mp_enh_{cname}"] = float(np.mean([stats.spearmanr(np.abs(mpra[mpra["element"] == e]["label"]), dm.loc[mpra[mpra["element"] == e]["key"], cname]).statistic for e in enh_els]))
            row[f"mp_enh_ti_{cname}"] = float(np.mean([stats.spearmanr(np.abs(mpra[(mpra["element"] == e) & mpra["is_ti"]]["label"]), dm.loc[mpra[(mpra["element"] == e) & mpra["is_ti"]]["key"], cname]).statistic for e in enh_els]))
            row[f"mp_enh_tv_{cname}"] = float(np.mean([stats.spearmanr(np.abs(mpra[(mpra["element"] == e) & (~mpra["is_ti"])]["label"]), dm.loc[mpra[(mpra["element"] == e) & (~mpra["is_ti"])]["key"], cname]).statistic for e in enh_els]))

            row[f"gx_prom_{cname}"] = roc_auc_score(y_gx[m_gx_prom], dm.loc[gtex.loc[m_gx_prom, "key"], cname])
            row[f"gx_enh_{cname}"] = roc_auc_score(y_gx[m_gx_enh], dm.loc[gtex.loc[m_gx_enh, "key"], cname])
            row[f"gx_enh_tv_{cname}"] = roc_auc_score(y_gx[m_gx_enh_tv], dm.loc[gtex.loc[m_gx_enh_tv, "key"], cname])
            row[f"gx_enh_ti_{cname}"] = roc_auc_score(y_gx[m_gx_enh_ti], dm.loc[gtex.loc[m_gx_enh_ti, "key"], cname])
        per_model.append(row)

    df_pm = pd.DataFrame(per_model)
    df_pm.to_csv(SC / "extended_data_table2_per_model_4task.tsv", sep="\t", index=False)

    # Summarize 14-model scaling R2, p, Spearman rho, 1B, 20B* across every (task, readout)
    x = df_pm["lx"].values
    sum_rows = []
    tasks = [
        ("me_all",    "Mendelian Non-Coding ALL (N=1,240; 110 pos)", "AUROC"),
        ("me_easy",   "Mendelian Promoters/Splice/UTR (N=1,090)",    "AUROC"),
        ("me_enh",    "Mendelian Enhancers+Intronic (N=150; 15 pos)","AUROC"),
        ("mp_prom",   "CAGI5 MPRA Promoters (4 elem, N=782)",        "Spearman |log2FC|"),
        ("mp_enh",    "CAGI5 MPRA Enhancers ALL (4 elem, N=1,167)",  "Spearman |log2FC|"),
        ("mp_enh_ti", "CAGI5 MPRA Enhancers Transitions (Ti)",       "Spearman |log2FC|"),
        ("mp_enh_tv", "CAGI5 MPRA Enhancers Transversions (Tv)",     "Spearman |log2FC|"),
        ("gx_prom",   "GTEx eQTL Promoters (N=392)",                 "AUROC"),
        ("gx_enh",    "GTEx eQTL Enhancers ALL (N=1,116)",           "AUROC"),
        ("gx_enh_tv", "GTEx eQTL Enhancers Transversions (Tv)",      "AUROC"),
        ("gx_enh_ti", "GTEx eQTL Enhancers Transitions (Ti)",        "AUROC"),
    ]
    print("\n[Table 2] Unified 4-Task Benchmark (SUTTON vs NC_SAE vs NC_DHS_Mag vs RegDom_Mag_Pure vs Dense_L2):")
    for pfx, tlbl, metric in tasks:
        print(f"  --- {tlbl} ({metric}) ---")
        for cname in ["sutton_or", "nc_sae", "nc_dhs_mag", "regDom_mag_pure", "dense_l2"]:
            v = df_pm[f"{pfx}_{cname}"].values
            lr = stats.linregress(x, v)
            rho = stats.spearmanr(x, v)
            v1b = float(df_pm.loc[df_pm["tag"] == "evo2_1b_base", f"{pfx}_{cname}"].iloc[0])
            v20 = float(df_pm.loc[df_pm["tag"] == "evo2_20b_40b", f"{pfx}_{cname}"].iloc[0])
            sum_rows.append({
                "task": tlbl, "metric": metric, "readout": cname,
                "R2_14": round(lr.rvalue**2, 4), "slope_per_dec": round(lr.slope, 4),
                "p_ols": float(lr.pvalue), "spearman_rho": round(float(rho.statistic), 4),
                "p_spearman": float(rho.pvalue), "evo2_1b": round(v1b, 4), "evo2_20b": round(v20, 4),
            })
            print(f"    {cname:16s} | R2={lr.rvalue**2:.3f} (p={lr.pvalue:.3g}) | rho={rho.statistic:+.3f} | 1B={v1b:.3f} -> 20B*={v20:.3f}")
    df2 = pd.DataFrame(sum_rows)
    df2.to_csv(SC / "extended_data_table2_unified_4task_sutton_vs_saemag.tsv", sep="\t", index=False)
    return df2


def _ols_multi(X, y):
    """OLS with exact t-stats and two-sided p-values (no statsmodels needed)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    df_res = n - k
    s2 = float(resid @ resid) / df_res
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=df_res)
    r2 = 1.0 - float(resid @ resid) / float(np.sum((y - y.mean()) ** 2))
    return beta, se, tvals, pvals, r2, df_res


def build_table3(df1):
    d14 = df1[df1["multi_species"]].copy().reset_index(drop=True)
    d14["log2_fd"] = np.log2(d14["F_over_d"])
    d14["is_65k"] = (d14["F"] == 65536).astype(float)

    outcomes = [
        ("tg_enh_auroc",       "TraitGym Enhancers AUROC"),
        ("tg_all_auroc",       "TraitGym ALL AUROC"),
        ("tg_all_auprc",       "TraitGym ALL AUPRC"),
        ("p500_all494_fine",   "494-Locus Fine-Mapping All (0.05-step tau)"),
        ("p500_clean493_fine", "493-Locus Clean Fine-Mapping (0.05-step tau)"),
        ("p500_win5_fine",     "494-Locus Winsorized +/-5 Fine-Mapping"),
        ("p500_nc449_fine",    "449-Locus Non-Coding Fine-Mapping"),
    ]

    rows = []
    for col, olbl in outcomes:
        x = d14["log10_flops"].values
        y = d14[col].values

        # 1. Full 14-model OLS + Spearman
        lr = stats.linregress(x, y)
        sp = stats.spearmanr(x, y)
        rows.append({"outcome": olbl, "spec": "All 14 multi-species (OLS)", "n": 14, "beta_logC": lr.slope, "p_logC": lr.pvalue, "R2": lr.rvalue**2, "cov_name": "", "beta_cov": np.nan, "p_cov": np.nan})
        rows.append({"outcome": olbl, "spec": "All 14 multi-species (Spearman rank)", "n": 14, "beta_logC": sp.statistic, "p_logC": sp.pvalue, "R2": sp.statistic**2, "cov_name": "", "beta_cov": np.nan, "p_cov": np.nan})

        # 2. Family fixed effects: y ~ 1 + log10(C) + family_dummies
        fams = sorted(d14["family"].unique())
        X_fe = np.column_stack([np.ones(len(d14)), x] + [(d14["family"] == f).astype(float).values for f in fams[1:]])
        b, se, tv, pv, r2, _ = _ols_multi(X_fe, y)
        rows.append({"outcome": olbl, "spec": "Family fixed effects (~ log10 C + family)", "n": 14, "beta_logC": b[1], "p_logC": pv[1], "R2": r2, "cov_name": "3 family FE", "beta_cov": np.nan, "p_cov": np.nan})

        # 3. Drop high-leverage endpoints
        for sname, mask in [
            ("Drop Evo 2 40B/20B* (N=13)", d14["tag"] != "evo2_20b_40b"),
            ("Drop both endpoints (NT-v2 50M & Evo 2 20B*, N=12)", ~d14["tag"].isin(["ntv2_50m", "evo2_20b_40b"])),
            ("Pure 16K-SAE models only (drop all Evo 2, N=10)", d14["F"] == 16384),
            ("Leave-one-family-out: drop NT (N=9)", d14["family"] != "NT (Masked 6-mer)"),
            ("Leave-one-family-out: drop Carbon (N=11)", d14["family"] != "Carbon (Causal 6-mer)"),
            ("Leave-one-family-out: drop GENERator (N=12)", d14["family"] != "GENERator (Causal 6-mer)"),
        ]:
            sub = d14[mask]
            lr_s = stats.linregress(sub["log10_flops"].values, sub[col].values)
            rows.append({"outcome": olbl, "spec": sname, "n": len(sub), "beta_logC": lr_s.slope, "p_logC": lr_s.pvalue, "R2": lr_s.rvalue**2, "cov_name": "", "beta_cov": np.nan, "p_cov": np.nan})

        # 4. Multiple regressions controlling for SAE capacity / reconstruction covariates
        for cname, clbl in [("val_var_exp", "SAE val_var_exp"), ("log2_fd", "log2(F/d)"), ("is_65k", "I(F=65K)")]:
            X_c = np.column_stack([np.ones(len(d14)), x, d14[cname].values])
            b, se, tv, pv, r2, _ = _ols_multi(X_c, y)
            rows.append({"outcome": olbl, "spec": f"Control for {clbl}", "n": 14, "beta_logC": b[1], "p_logC": pv[1], "R2": r2, "cov_name": clbl, "beta_cov": b[2], "p_cov": pv[2]})

    df3 = pd.DataFrame(rows)
    df3.to_csv(SC / "extended_data_table3_scaling_sensitivity_regressions.tsv", sep="\t", index=False)
    print(f"\n[Table 3] Saved {len(df3)} sensitivity regressions -> extended_data_table3_scaling_sensitivity_regressions.tsv")
    for olbl in ["TraitGym Enhancers AUROC", "494-Locus Fine-Mapping All (0.05-step tau)", "493-Locus Clean Fine-Mapping (0.05-step tau)"]:
        print(f"\n  === {olbl} ===")
        sub = df3[df3["outcome"] == olbl]
        for _, rr in sub.iterrows():
            cov_str = f" | {rr['cov_name']}: b={rr['beta_cov']:+.3f} (p={rr['p_cov']:.3f})" if rr["cov_name"] and pd.notna(rr["p_cov"]) else ""
            print(f"    {rr['spec']:52s} | n={int(rr['n']):2d} | b/rho={rr['beta_logC']:+.4f} | p={rr['p_logC']:.4g} | R2={rr['R2']:.3f}{cov_str}")
    return df3


if __name__ == "__main__":
    sae_m = parse_sae_training_metrics()
    df1 = build_table1(sae_m)
    build_table2()
    build_table3(df1)
