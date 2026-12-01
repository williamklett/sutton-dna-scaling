"""Step 4e (Local): Complete External Baseline Comparison, Bayesian SuSiE-RSS + Functionally-Informed
SuSiE-RSS Fine-Mapping, and Formal Statistical Significance Audit on All 14 HD GWAS Loci.

Compares Repeat-Deconvolved Evo 2 Layer-26 SAE head-to-head against:
  - Evo 2 internal baselines (|dLL|, Dense L26, Unfiltered SAE, Repeat-Only SAE)
  - Gold-standard external VEPs (CADD v1.7, PhyloP447way, PhyloP100way, PhastCons100way,
    AlphaMissense, ESM1b, REVEL, PrimateAI, PolyPhen2, SIFT)
  - Marginal GWAS |Z| (-log10 P)
  - Bayesian Statistical Fine-Mapping (Uniform SuSiE-RSS)
  - Functionally-Informed SuSiE-RSS (SuSiE + Functional SAE vs Non-Repeat SAE vs CADD vs PhyloP vs |dLL| vs Joint SAE+CADD)
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
import statsmodels.api as sm

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss


CANONICAL_LOCUS_GENES = {
    "L03_chr2": "PMS1",
    "L05_chr3": "MLH1",
    "L07_chr5": "MSH3",
    "L10_chr7": "PMS2",
    "L11_chr8": "RRM2B",
    "L12_chr11": "CCDC82",
    "L13_chr15": "FAN1",
    "L14_chr19": "LIG1",
}


def compute_rank_pct(scores: np.ndarray, target_idx: int) -> tuple:
    """Return (1-based rank, rank_pct in [0,1], mrr) using average-rank tie breaking."""
    vals = np.asarray(scores, dtype=np.float64)
    t = vals[target_idx]
    if not np.isfinite(t):
        return np.nan, np.nan, np.nan
    valid = np.isfinite(vals)
    v = vals[valid]
    n = len(v)
    if n <= 1:
        return 1.0, 1.0, 1.0
    n_greater = np.sum(v > t)
    n_equal = np.sum(v == t)
    rank = n_greater + 0.5 * (n_equal + 1.0)  # 1 = best, n = worst
    pct = 1.0 - (rank - 1.0) / (n - 1.0)
    return float(rank), float(pct), float(1.0 / rank)


def paired_sig_tests(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 42) -> dict:
    """Paired Wilcoxon signed-rank, exact sign-flip permutation p-value, and bootstrap 95% CI on (a - b)."""
    mask = np.isfinite(a) & np.isfinite(b)
    x = a[mask] - b[mask]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean_diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "wilcoxon_p": np.nan, "perm_p_two": np.nan, "perm_p_one": np.nan}
    obs = float(np.mean(x))
    # Wilcoxon
    nz = x[np.abs(x) > 1e-12]
    if len(nz) >= 1:
        try:
            wilc_p = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            wilc_p = np.nan
    else:
        wilc_p = 1.0
    # Exact/MC sign-flip permutation test
    rng = np.random.default_rng(seed)
    if n <= 14:
        # Exact enumeration over all 2^n sign flips!
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = (bits * x[None, :]).mean(axis=1)
        perm_p_two = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-12))
        perm_p_one = float(np.mean(perm_means >= obs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        perm_means = (signs * x[None, :]).mean(axis=1)
        perm_p_two = float((np.sum(np.abs(perm_means) >= abs(obs) - 1e-12) + 1) / (n_perm + 1))
        perm_p_one = float((np.sum(perm_means >= obs - 1e-12) + 1) / (n_perm + 1))
    # Paired bootstrap 95% CI
    idx = rng.integers(0, n, size=(n_perm, n))
    boot = x[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": int(n),
        "mean_diff": obs,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "wilcoxon_p": wilc_p,
        "perm_p_two": perm_p_two,
        "perm_p_one": perm_p_one,
    }


def map_vclass(conseq: str) -> str:
    c = str(conseq)
    if any(w in c for w in ["missense", "synonymous", "stop_", "start_lost", "coding_sequence"]):
        return "CDS"
    if "splice" in c:
        return "splice"
    if "UTR" in c or "utr" in c:
        return "UTR"
    return "genic_nonexonic"


def load_merged_hd_and_controls():
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    ext_hd = pd.read_csv(BASE / "results/external_baselines_hd_snvs.tsv", sep="\t")
    ctrl_scores = pd.read_csv(BASE / "results/colab_raw/scores_matched_controls.tsv", sep="\t")
    ext_ctrl = pd.read_csv(BASE / "results/external_baselines_matched_controls.tsv", sep="\t")

    # Merge external baselines onto HD SNVs
    ext_cols = [c for c in ext_hd.columns if c not in ("rsid", "chrom", "pos1", "ref", "alt")]
    hd = hd.merge(ext_hd[ext_cols], on="variant_id", how="left")

    # Derive pure repeat-subtracted SAE scores (zero functional labels!)
    hd["sae_nonrep_all_l1_w64"] = np.maximum(0.0, hd["sae_l1_sum_w64"] - hd["sae_rep_l1_sum_w64"])
    hd["sae_nonrep_act_l1_w64"] = np.maximum(0.0, hd["sae_active_l1_sum_w64"] - hd["sae_rep_l1_sum_w64"])
    hd["gwas_abs_z"] = np.abs(hd["beta"] / hd["se"])
    hd["gwas_neglog10p"] = -np.log10(np.maximum(hd["p_value"].values, 1e-300))
    hd["vclass"] = hd["most_severe_consequence"].apply(map_vclass)

    # Also merge external baselines onto matched controls
    ctrl_id_col = "control_id" if "control_id" in ctrl_scores.columns else ctrl_scores.columns[0]
    ext_c_cols = [c for c in ext_ctrl.columns if c not in ("chrom", "pos1", "ref", "alt", "target_class")]
    ctrl = ctrl_scores.merge(ext_ctrl[ext_c_cols], left_on=ctrl_id_col, right_on="control_id", how="left")
    ctrl["sae_nonrep_all_l1_w64"] = np.maximum(0.0, ctrl["sae_l1_sum_w64"] - ctrl["sae_rep_l1_sum_w64"])
    ctrl["sae_nonrep_act_l1_w64"] = np.maximum(0.0, ctrl["sae_active_l1_sum_w64"] - ctrl["sae_rep_l1_sum_w64"])

    # Attach control class from matched_controls.jsonl if needed
    if "target_class" not in ctrl.columns:
        cmap = {}
        with open(BASE / "data/gpu_bundle/matched_controls.jsonl") as f:
            for line in f:
                r = json.loads(line)
                cmap[r["control_id"]] = r["target_class"]
        ctrl["target_class"] = ctrl["control_id"].map(cmap)
    # Harmonize control class names to match hd["vclass"]
    def norm_ctrl_class(c):
        c = str(c)
        if "CDS" in c: return "CDS"
        if "splice" in c: return "splice"
        if "UTR" in c: return "UTR"
        return "genic_nonexonic"
    ctrl["vclass"] = ctrl["target_class"].apply(norm_ctrl_class)

    # Compute same-class control z-scores (log1p for positive skewed SAE / |dLL|; linear for CADD / PhyloP / PhastCons)
    class_resid_specs = [
        ("sae_func_l1_sum_w64", True),
        ("sae_z_func_sum_w64", True),
        ("sae_nonrep_act_l1_w64", True),
        ("abs_dll_full_mean", True),
        ("cadd_v17_phred", False),
        ("phyloP447way", False),
        ("phyloP100way", False),
        ("phastCons100way", False),
    ]
    for col, use_log in class_resid_specs:
        z_arr = np.full(len(hd), np.nan)
        for vc in ["CDS", "splice", "UTR", "genic_nonexonic"]:
            cvals = ctrl.loc[ctrl["vclass"] == vc, col].dropna().values
            if use_log:
                cvals = np.log1p(np.maximum(cvals, 0.0))
            mu, sd = float(np.mean(cvals)), float(np.std(cvals) + 1e-6)
            mask = (hd["vclass"] == vc) & hd[col].notna()
            hvals = hd.loc[mask, col].values
            if use_log:
                hvals = np.log1p(np.maximum(hvals, 0.0))
            z_arr[mask.values] = (hvals - mu) / sd
        hd[f"cresid_{col}"] = z_arr

    # Also build standardized joint SAE + CADD score (simple 50/50 rank/z combination, zero labels!)
    def _z(arr):
        v = np.asarray(arr, dtype=np.float64)
        return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)

    hd["joint_sae_cadd"] = 0.5 * _z(np.log1p(np.maximum(hd["sae_func_l1_sum_w64"], 0.0))) + 0.5 * _z(hd["cadd_v17_phred"])
    hd["cresid_joint_sae_cadd"] = 0.5 * hd["cresid_sae_func_l1_sum_w64"] + 0.5 * hd["cresid_cadd_v17_phred"]

    return hd, ctrl


def load_ld_r2_map(locus_id: str):
    p = BASE / f"data/ld_matrices/{locus_id}_eur_r2.npz"
    if not p.exists():
        return {}, np.zeros((0, 0))
    d = np.load(p, allow_pickle=True)
    vids = [str(v) for v in d["variant_ids"]]
    return {v: i for i, v in enumerate(vids)}, d["r2"]


def evaluate_ranking_head_to_head(hd: pd.DataFrame, benchmarks: pd.DataFrame):
    scorers = [
        ("sae_z_func_sum_w64", "SAE Z-Functional (64bp)", "Functional SAE"),
        ("sae_func_l1_sum_w64", "SAE Functional L1 (64bp)", "Functional SAE"),
        ("sae_cs_l1_sum_w64", "SAE Coding/Splice L1 (64bp)", "Functional SAE"),
        ("sae_nonrep_act_l1_w64", "SAE Non-Repeat Active (64bp)", "Repeat-Deconv Only"),
        ("sae_nonrep_all_l1_w64", "SAE Non-Repeat All (64bp)", "Repeat-Deconv Only"),
        ("cadd_v17_phred", "CADD v1.7 PHRED", "External VEP"),
        ("phyloP447way", "PhyloP 447-mammal", "External Conservation"),
        ("phyloP100way", "PhyloP 100-vertebrate", "External Conservation"),
        ("phastCons100way", "PhastCons 100-vertebrate", "External Conservation"),
        ("joint_sae_cadd", "Joint Func SAE + CADD v1.7", "Hybrid"),
        ("gwas_abs_z", "Marginal GWAS |Z|", "GWAS Stat Only"),
        ("abs_dll_full_mean", "Evo 2 |dLL| full", "Evo 2 Baseline"),
        ("dense_mean_l2_full", "Dense L26 mean L2 full", "Evo 2 Baseline"),
        ("sae_l1_sum_w64", "Unfiltered SAE L1 (64bp)", "Evo 2 Baseline"),
        ("sae_rep_l1_sum_w64", "Repeat-Only SAE (64bp)", "Negative Control"),
        ("cresid_sae_func_l1_sum_w64", "Class-Resid Func SAE L1", "Class-Residualized"),
        ("cresid_sae_z_func_sum_w64", "Class-Resid Z-Func SAE", "Class-Residualized"),
        ("cresid_sae_nonrep_act_l1_w64", "Class-Resid Non-Rep SAE", "Class-Residualized"),
        ("cresid_cadd_v17_phred", "Class-Resid CADD v1.7", "Class-Residualized"),
        ("cresid_phyloP447way", "Class-Resid PhyloP447", "Class-Residualized"),
        ("cresid_abs_dll_full_mean", "Class-Resid Evo 2 |dLL|", "Class-Residualized"),
        ("cresid_joint_sae_cadd", "Class-Resid Func SAE+CADD", "Class-Residualized"),
    ]

    ld_cache = {}
    per_bench = []
    for _, b in benchmarks.iterrows():
        rsid = b["rsid"]
        lid = b["locus_id"]
        sub_loc = hd[hd["locus_id"] == lid].reset_index(drop=True)
        hit = sub_loc.index[sub_loc["rsid"] == rsid].tolist()
        if not hit:
            continue
        t_loc = hit[0]
        vid = sub_loc.loc[t_loc, "variant_id"]
        if lid not in ld_cache:
            ld_cache[lid] = load_ld_r2_map(lid)
        vmap, r2mat = ld_cache[lid]

        # Build High-LD (r2 >= 0.8) & LD-clump (r2 >= 0.2) partner sets
        if vid in vmap:
            i_b = vmap[vid]
            r2_vals = np.array([r2mat[i_b, vmap[v]] if v in vmap else 0.0 for v in sub_loc["variant_id"]])
        else:
            r2_vals = np.zeros(len(sub_loc))
            r2_vals[t_loc] = 1.0
        idx_08 = np.where((r2_vals >= 0.8) | (np.arange(len(sub_loc)) == t_loc))[0]
        idx_02 = np.where((r2_vals >= 0.2) | (np.arange(len(sub_loc)) == t_loc))[0]

        for col, label, family in scorers:
            # Full locus
            r_f, p_f, m_f = compute_rank_pct(sub_loc[col].values, t_loc)
            # High-LD r2 >= 0.8 (only if >= 2 variants)
            if len(idx_08) >= 2:
                pos_08 = int(np.where(idx_08 == t_loc)[0][0])
                r_8, p_8, m_8 = compute_rank_pct(sub_loc[col].values[idx_08], pos_08)
            else:
                r_8, p_8, m_8 = np.nan, np.nan, np.nan
            if len(idx_02) >= 2:
                pos_02 = int(np.where(idx_02 == t_loc)[0][0])
                r_2, p_2, m_2 = compute_rank_pct(sub_loc[col].values[idx_02], pos_02)
            else:
                r_2, p_2, m_2 = np.nan, np.nan, np.nan
            per_bench.append({
                "rsid": rsid, "gene": b["gene"], "tier": b["tier"], "locus_id": lid,
                "scorer_col": col, "scorer": label, "family": family,
                "n_08": len(idx_08), "rank_08": r_8, "pct_08": p_8, "mrr_08": m_8,
                "n_02": len(idx_02), "rank_02": r_2, "pct_02": p_2, "mrr_02": m_2,
                "n_loc": len(sub_loc), "rank_loc": r_f, "pct_loc": p_f, "mrr_loc": m_f,
            })

    pb = pd.DataFrame(per_bench)
    summary_rows = []
    for col, label, family in scorers:
        s = pb[pb["scorer_col"] == col]
        s08 = s[s["pct_08"].notna()]
        s02 = s[s["pct_02"].notna()]
        summary_rows.append({
            "scorer_col": col, "scorer": label, "family": family,
            "n_08": len(s08),
            "mean_pct_08": s08["pct_08"].mean(),
            "mrr_08": s08["mrr_08"].mean(),
            "top1_08": int((s08["rank_08"] <= 1.001).sum()),
            "top3_08": int((s08["rank_08"] <= 3.001).sum()),
            "mean_pct_02": s02["pct_02"].mean(),
            "mrr_02": s02["mrr_02"].mean(),
            "top1_02": int((s02["rank_02"] <= 1.001).sum()),
            "n_loc": len(s),
            "mean_pct_loc": s["pct_loc"].mean(),
            "mrr_loc": s["mrr_loc"].mean(),
            "top1_loc": int((s["rank_loc"] <= 1.001).sum()),
        })
    summ = pd.DataFrame(summary_rows)

    # Formal paired statistical significance tests: SAE Functional L1 & SAE Z-Func vs every other baseline
    sig_rows = []
    ref_cols = ["sae_z_func_sum_w64", "sae_func_l1_sum_w64", "cresid_sae_func_l1_sum_w64"]
    for ref_c in ref_cols:
        ref_df = pb[pb["scorer_col"] == ref_c].sort_values("rsid")
        for col, label, family in scorers:
            if col == ref_c:
                continue
            oth_df = pb[pb["scorer_col"] == col].sort_values("rsid")
            for metric_name, mcol in [("LD_r2_08_pct", "pct_08"), ("LD_r2_08_mrr", "mrr_08"), ("Full_locus_pct", "pct_loc")]:
                t = paired_sig_tests(ref_df[mcol].values, oth_df[mcol].values)
                sig_rows.append({
                    "primary_scorer": ref_c,
                    "comparator_col": col,
                    "comparator": label,
                    "metric": metric_name,
                    **t,
                })
    sig_df = pd.DataFrame(sig_rows)
    return pb, summ, sig_df


def evaluate_within_coding(hd: pd.DataFrame, benchmarks: pd.DataFrame):
    """Comprehensive audit of ALL 23 coding HD SNVs and ALL 10 missense HD SNVs."""
    tier1_coding = {"rs150393409", "rs151322829", "rs145821638"}
    tier2_coding = set(benchmarks[benchmarks["tier"].str.contains("Tier2")]["rsid"])
    coding = hd[hd["vclass"] == "CDS"].copy().reset_index(drop=True)
    coding["is_tier1_causal"] = coding["rsid"].isin(tier1_coding).astype(int)
    coding["is_any_bench_coding"] = coding["rsid"].isin(tier1_coding | tier2_coding).astype(int)
    coding["is_missense"] = coding["most_severe_consequence"].str.contains("missense", na=False).astype(int)

    cols_to_eval = [
        ("sae_func_l1_sum_w64", "SAE Functional L1 (64bp)"),
        ("sae_z_func_sum_w64", "SAE Z-Functional (64bp)"),
        ("sae_nonrep_act_l1_w64", "SAE Non-Repeat Active (64bp)"),
        ("abs_dll_full_mean", "Evo 2 |dLL| full"),
        ("dense_mean_l2_full", "Dense L26 mean L2 full"),
        ("sae_l1_sum_w64", "Unfiltered SAE L1 (64bp)"),
        ("cadd_v17_phred", "CADD v1.7 PHRED"),
        ("phyloP447way", "PhyloP 447-mammal"),
        ("phyloP100way", "PhyloP 100-vertebrate"),
        ("phastCons100way", "PhastCons 100-vertebrate"),
        ("alphamissense_score", "AlphaMissense"),
        ("esm1b_pathogenic", "ESM1b (-score)"),
        ("revel_score", "REVEL"),
        ("primateai_score", "PrimateAI"),
        ("polyphen2_hdiv", "PolyPhen2 HDIV"),
        ("joint_sae_cadd", "Joint Func SAE + CADD v1.7"),
    ]

    # Evaluation subsets:
    # (1) Tier-1 causal missense (n=3) vs all non-benchmark coding SNVs (n=13) [excluding Tier-2 uncertain]
    # (2) Tier-1 causal missense (n=3) vs ALL other coding SNVs (n=20)
    # (3) Tier-1 causal missense (n=3) vs all other MISSENSE SNVs (n=7) [pure missense-only competition!]
    # (4) All benchmark coding (Tier1+Tier2, n=10) vs non-benchmark coding (n=13)
    subsets = [
        ("Tier1(3)_vs_NonBench(13)_Coding", coding[(coding["is_tier1_causal"] == 1) | (coding["is_any_bench_coding"] == 0)], "is_tier1_causal"),
        ("Tier1(3)_vs_AllOther(20)_Coding", coding, "is_tier1_causal"),
        ("Tier1(3)_vs_OtherMissense(7)", coding[coding["is_missense"] == 1], "is_tier1_causal"),
        ("AllBench(10)_vs_NonBench(13)_Coding", coding, "is_any_bench_coding"),
    ]
    rows = []
    for sub_name, sub_df, ycol in subsets:
        for col, label in cols_to_eval:
            valid = sub_df[[ycol, col]].dropna()
            y = valid[ycol].values
            s = valid[col].values
            n_pos = int(y.sum())
            n_neg = int((y == 0).sum())
            if n_pos < 2 or n_neg < 2:
                continue
            auc = float(roc_auc_score(y, s))
            ap = float(average_precision_score(y, s))
            mw_p = float(stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="greater").pvalue)
            rows.append({
                "subset": sub_name, "scorer_col": col, "scorer": label,
                "n_pos": n_pos, "n_neg": n_neg, "auroc": auc, "auprc": ap, "mw_p_one_sided": mw_p,
            })
    return coding, pd.DataFrame(rows)


def run_susie_rss_benchmark(hd: pd.DataFrame, benchmarks: pd.DataFrame):
    """Run exact Bayesian SuSiE-RSS across all 8 multi-variant non-HTT HD loci under uniform & functional priors."""
    loci = sorted(CANONICAL_LOCUS_GENES.keys())

    # Standardize functional prior features across all 940 HD SNVs (global standardization, zero per-locus leakage!)
    def make_std(series, log1p=False):
        v = series.values.astype(np.float64)
        if log1p:
            v = np.log1p(np.maximum(v, 0.0))
        mu = np.nanmean(v)
        sd = np.nanstd(v) + 1e-8
        z = (v - mu) / sd
        z = np.where(np.isfinite(z), z, 0.0)
        return np.clip(z, -3.0, 5.0)

    prior_features = {
        "Uniform": None,
        "Func_SAE_L1": make_std(hd["sae_func_l1_sum_w64"], log1p=True),
        "Func_SAE_Z": make_std(hd["sae_z_func_sum_w64"], log1p=True),
        "NonRep_SAE": make_std(hd["sae_nonrep_act_l1_w64"], log1p=True),
        "CADD_v17": make_std(hd["cadd_v17_phred"], log1p=False),
        "PhyloP447": make_std(hd["phyloP447way"], log1p=False),
        "Evo2_abs_dLL": make_std(hd["abs_dll_full_mean"], log1p=True),
        "Unfilt_SAE": make_std(hd["sae_l1_sum_w64"], log1p=True),
        "Joint_SAE_CADD": 0.5 * make_std(hd["sae_func_l1_sum_w64"], log1p=True) + 0.5 * make_std(hd["cadd_v17_phred"], log1p=False),
    }
    vid_to_row = {v: i for i, v in enumerate(hd["variant_id"].values)}

    # Preload signed LD loci
    locus_data = {}
    for lid in loci:
        p = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        d = np.load(p, allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        locus_data[lid] = {
            "vids": vids,
            "row_idx": np.array([vid_to_row[v] for v in vids], dtype=int),
            "R": d["R"],
            "z_alt": d["z_alt"],
            "n_gwas": float(d["n_gwas"]),
        }

    # Evaluate across tau grid {0.5, 1.0, 1.5, 2.0} (primary pre-registered tau = 1.0, plus EB tau maximizing total GWAS ELBO!)
    all_pip_records = []
    locus_summary_rows = []
    tau_sweep_rows = []

    for tau in [0.5, 1.0, 1.5, 2.0]:
        for pname, feat_arr in prior_features.items():
            if pname == "Uniform" and tau != 1.0:
                continue
            tot_elbo = 0.0
            bench_pips = []
            bench_cs_sizes = []
            bench_in_cs = 0
            bench_top1_ld = 0
            bench_top1_loc = 0
            n_bench_total = 0
            n_canon_genes = 0

            for lid in loci:
                ld = locus_data[lid]
                vids = ld["vids"]
                ridx = ld["row_idx"]
                if feat_arr is None:
                    pi = None
                else:
                    s = feat_arr[ridx]
                    log_pi = tau * s
                    log_pi -= np.max(log_pi)
                    pi = np.exp(log_pi)
                    pi /= pi.sum()

                res = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)
                tot_elbo += res["elbo"]
                pip = res["pip"]

                # Locus top-PIP gene
                top_i = int(np.argmax(pip))
                top_vid = vids[top_i]
                top_gene = str(hd.loc[vid_to_row[top_vid], "best_gene"])
                top_rsid = str(hd.loc[vid_to_row[top_vid], "rsid"])
                if top_gene == CANONICAL_LOCUS_GENES[lid]:
                    n_canon_genes += 1

                if tau == 1.0:
                    locus_summary_rows.append({
                        "locus_id": lid, "canonical_gene": CANONICAL_LOCUS_GENES[lid],
                        "prior": pname, "n_snvs": len(vids), "s_est": res["s_est"], "s_used": res["s_used"],
                        "n_cs": len(res["credible_sets"]),
                        "mean_cs_size": float(np.mean([c["size"] for c in res["credible_sets"]])) if res["credible_sets"] else np.nan,
                        "elbo": res["elbo"],
                        "top_pip_rsid": top_rsid, "top_pip_gene": top_gene,
                        "top_pip": float(pip[top_i]),
                        "matches_canonical": int(top_gene == CANONICAL_LOCUS_GENES[lid]),
                    })

                # Evaluate benchmarks in this locus
                loc_b = benchmarks[benchmarks["locus_id"] == lid]
                vid_to_loc = {v: i for i, v in enumerate(vids)}
                for _, b in loc_b.iterrows():
                    b_rows = hd[hd["rsid"] == b["rsid"]]
                    if len(b_rows) == 0:
                        continue
                    b_vid = b_rows["variant_id"].iloc[0]
                    if b_vid not in vid_to_loc:
                        continue
                    bi = vid_to_loc[b_vid]
                    b_pip = float(pip[bi])
                    n_bench_total += 1
                    bench_pips.append(b_pip)

                    # Find smallest credible set containing bi (if any)
                    cs_hits = [c["size"] for c in res["credible_sets"] if bi in c["variants"]]
                    in_cs = len(cs_hits) > 0
                    cs_size = min(cs_hits) if in_cs else len(vids)
                    if in_cs:
                        bench_in_cs += 1
                    bench_cs_sizes.append(cs_size)

                    # Rank in strict r2 >= 0.8 block & full locus by PIP
                    r2_row = ld["R"][bi] ** 2
                    idx08 = np.where(r2_row >= 0.8)[0]
                    rk_loc, pct_loc, _ = compute_rank_pct(pip, bi)
                    if len(idx08) >= 2:
                        pos08 = int(np.where(idx08 == bi)[0][0])
                        rk_08, pct_08, _ = compute_rank_pct(pip[idx08], pos08)
                        if rk_08 <= 1.001:
                            bench_top1_ld += 1
                    else:
                        rk_08, pct_08 = np.nan, np.nan
                    if rk_loc <= 1.001:
                        bench_top1_loc += 1

                    if tau == 1.0:
                        all_pip_records.append({
                            "rsid": b["rsid"], "gene": b["gene"], "tier": b["tier"], "locus_id": lid,
                            "prior": pname, "pip": b_pip, "in_95cs": int(in_cs), "cs_size": cs_size,
                            "rank_pip_08": rk_08, "pct_pip_08": pct_08, "rank_pip_loc": rk_loc, "pct_pip_loc": pct_loc,
                            "z_alt": float(ld["z_alt"][bi]), "max_loc_abs_z": float(np.max(np.abs(ld["z_alt"]))),
                        })

            pips_arr = np.array(bench_pips, dtype=np.float64)
            tau_sweep_rows.append({
                "tau": tau, "prior": pname, "n_bench": n_bench_total,
                "mean_pip": float(np.mean(pips_arr)),
                "median_pip": float(np.median(pips_arr)),
                "n_pip_gt_05": int((pips_arr > 0.5).sum()),
                "n_pip_gt_02": int((pips_arr > 0.2).sum()),
                "n_pip_gt_01": int((pips_arr > 0.1).sum()),
                "n_in_95cs": int(bench_in_cs),
                "mean_cs_size": float(np.mean(bench_cs_sizes)),
                "top1_ld08": int(bench_top1_ld),
                "top1_locus": int(bench_top1_loc),
                "canon_genes_8": int(n_canon_genes),
                "total_gwas_elbo": float(tot_elbo),
            })

    pip_df = pd.DataFrame(all_pip_records)
    loc_df = pd.DataFrame(locus_summary_rows)
    sweep_df = pd.DataFrame(tau_sweep_rows)

    # Compute delta_elbo vs Uniform SuSiE-RSS (zero-label Bayesian model evidence!)
    unif_elbo = float(sweep_df.loc[sweep_df["prior"] == "Uniform", "total_gwas_elbo"].iloc[0])
    sweep_df["delta_elbo_vs_uniform"] = sweep_df["total_gwas_elbo"] - unif_elbo

    # Paired significance on PIPs at primary pre-registered tau = 1.0
    pip_sig_rows = []
    for primary in ["Func_SAE_L1", "Func_SAE_Z", "Joint_SAE_CADD"]:
        p_sub = pip_df[pip_df["prior"] == primary].sort_values("rsid")
        for comp in ["Uniform", "Evo2_abs_dLL", "Unfilt_SAE", "CADD_v17", "PhyloP447", "NonRep_SAE"]:
            c_sub = pip_df[pip_df["prior"] == comp].sort_values("rsid")
            t_pip = paired_sig_tests(p_sub["pip"].values, c_sub["pip"].values)
            t_pct = paired_sig_tests(p_sub["pct_pip_08"].values, c_sub["pct_pip_08"].values)
            pip_sig_rows.append({"primary": primary, "comparator": comp, "metric": "PIP", **t_pip})
            pip_sig_rows.append({"primary": primary, "comparator": comp, "metric": "PIP_rank_pct_LD08", **t_pct})
    return pip_df, loc_df, sweep_df, pd.DataFrame(pip_sig_rows)


def incremental_likelihood_ratio_test(hd: pd.DataFrame, benchmarks: pd.DataFrame):
    """Test whether Functional SAE adds statistically significant predictive power for HD causality
    AFTER controlling for GWAS |Z|, CADD v1.7 PHRED, and PhyloP447way (and VEP class!).
    """
    bench_set = set(benchmarks["rsid"])
    df = hd[hd["locus_id"] != "L06_chr4"].copy()
    df["y"] = df["rsid"].isin(bench_set).astype(int)
    df["log_sae_func"] = np.log1p(np.maximum(df["sae_func_l1_sum_w64"], 0.0))
    df["log_dll"] = np.log1p(np.maximum(df["abs_dll_full_mean"], 0.0))
    df["is_coding_or_splice"] = df["vclass"].isin(["CDS", "splice"]).astype(float)

    sub = df[["y", "gwas_abs_z", "cadd_v17_phred", "phyloP447way", "log_sae_func", "log_dll", "is_coding_or_splice"]].dropna()
    for c in ["gwas_abs_z", "cadd_v17_phred", "phyloP447way", "log_sae_func", "log_dll"]:
        sub[c] = (sub[c] - sub[c].mean()) / (sub[c].std() + 1e-8)

    results = []
    comparisons = [
        ("GWAS |Z| + Evo2 |dLL|", ["gwas_abs_z", "log_dll"], ["gwas_abs_z", "log_dll", "log_sae_func"]),
        ("GWAS |Z| + PhyloP447", ["gwas_abs_z", "phyloP447way"], ["gwas_abs_z", "phyloP447way", "log_sae_func"]),
        ("GWAS |Z| + CADD v1.7", ["gwas_abs_z", "cadd_v17_phred"], ["gwas_abs_z", "cadd_v17_phred", "log_sae_func"]),
        ("GWAS |Z| + CADD + PhyloP447", ["gwas_abs_z", "cadd_v17_phred", "phyloP447way"], ["gwas_abs_z", "cadd_v17_phred", "phyloP447way", "log_sae_func"]),
        ("GWAS |Z| + CADD + PhyloP447 + VEP_class", ["gwas_abs_z", "cadd_v17_phred", "phyloP447way", "is_coding_or_splice"], ["gwas_abs_z", "cadd_v17_phred", "phyloP447way", "is_coding_or_splice", "log_sae_func"]),
    ]
    for name, base_cols, full_cols in comparisons:
        m0 = sm.Logit(sub["y"], sm.add_constant(sub[base_cols])).fit(disp=False)
        m1 = sm.Logit(sub["y"], sm.add_constant(sub[full_cols])).fit(disp=False)
        lr_stat = float(2.0 * (m1.llf - m0.llf))
        lr_p = float(stats.chi2.sf(max(lr_stat, 0.0), df=1))
        beta_sae = float(m1.params["log_sae_func"])
        wald_p = float(m1.pvalues["log_sae_func"])
        results.append({
            "base_model": name, "n": len(sub), "n_pos": int(sub["y"].sum()),
            "ll_base": float(m0.llf), "ll_plus_sae": float(m1.llf),
            "lr_chi2": lr_stat, "lr_p_value": lr_p, "beta_log_sae": beta_sae, "wald_p": wald_p,
        })
    return pd.DataFrame(results)


def main():
    hd, ctrl = load_merged_hd_and_controls()
    benchmarks = pd.read_csv(BASE / "results/step1_benchmarks_inventory.tsv", sep="\t")
    print(f"Loaded {len(hd)} HD SNVs, {len(ctrl)} controls, {len(benchmarks)} benchmarks.")
    print(f"Coverage check: CADD={hd['cadd_v17_phred'].notna().sum()}/940, PhyloP447={hd['phyloP447way'].notna().sum()}/940, PhyloP100={hd['phyloP100way'].notna().sum()}/940\n")

    # Save enriched full table
    hd.to_csv(BASE / "results/hd_snvs_with_external_baselines.tsv", sep="\t", index=False)

    # A & B: Ranking head-to-head + paired significance
    pb, summ, sig_df = evaluate_ranking_head_to_head(hd, benchmarks)
    pb.to_csv(BASE / "results/hd_external_per_benchmark.tsv", sep="\t", index=False)
    summ.to_csv(BASE / "results/hd_external_head_to_head_summary.tsv", sep="\t", index=False)
    sig_df.to_csv(BASE / "results/hd_external_paired_significance.tsv", sep="\t", index=False)

    print("=== PART A & B: HEAD-TO-HEAD RANKING ON HD BENCHMARKS ===")
    print(summ[["scorer", "family", "mean_pct_08", "mrr_08", "top1_08", "top3_08", "mean_pct_loc", "top1_loc"]].to_string(index=False))

    print("\n=== PAIRED SIGNIFICANCE: SAE Functional L1 vs Comparators (LD r2 >= 0.8) ===")
    s_show = sig_df[(sig_df["primary_scorer"] == "sae_func_l1_sum_w64") & (sig_df["metric"] == "LD_r2_08_pct")]
    print(s_show[["comparator", "mean_diff", "ci_lo", "ci_hi", "wilcoxon_p", "perm_p_two", "perm_p_one"]].to_string(index=False))

    # C: Within-coding & Missense-only deep audit
    coding_df, coding_res = evaluate_within_coding(hd, benchmarks)
    coding_df.to_csv(BASE / "results/hd_within_coding_23_with_external.tsv", sep="\t", index=False)
    coding_res.to_csv(BASE / "results/hd_within_coding_external_auroc.tsv", sep="\t", index=False)

    print("\n=== PART C: WITHIN-CODING (23 SNVs) & MISSENSE-ONLY (10 SNVs) AUDIT ===")
    print(coding_res[coding_res["subset"].isin(["Tier1(3)_vs_NonBench(13)_Coding", "Tier1(3)_vs_OtherMissense(7)"])].sort_values(["subset", "auroc"], ascending=[True, False]).to_string(index=False))

    print("\n=== ALL 10 HD MISSENSE SNVs SIDE-BY-SIDE ===")
    miss_cols = ["rsid", "best_gene", "best_hgvsp", "is_tier1_causal", "is_any_bench_coding",
                 "sae_func_l1_sum_w64", "abs_dll_full_mean", "cadd_v17_phred", "phyloP447way",
                 "alphamissense_score", "esm1b_pathogenic", "revel_score", "primateai_score"]
    print(coding_df[coding_df["is_missense"] == 1][miss_cols].sort_values("sae_func_l1_sum_w64", ascending=False).to_string(index=False))

    # D: Non-coding spotlights (L03_chr2 PMS1 + rs3512 FAN1 3'UTR)
    print("\n=== PART D: NON-CODING SPOTLIGHTS ===")
    l03 = hd[hd["locus_id"] == "L03_chr2"]
    print("L03_chr2 (54 noncoding SNVs; true gene = PMS1) Top-1 variant by scorer:")
    for col, name in [("gwas_abs_z", "GWAS |Z|"), ("abs_dll_full_mean", "Evo 2 |dLL|"),
                      ("cadd_v17_phred", "CADD v1.7"), ("phyloP447way", "PhyloP447"),
                      ("sae_nonrep_act_l1_w64", "Non-Rep SAE"), ("sae_func_l1_sum_w64", "Func SAE")]:
        top = l03.sort_values(col, ascending=False).iloc[0]
        print(f"  {name:15s}: {top['rsid']:12s} gene={top['best_gene']:10s} conseq={top['most_severe_consequence']:25s} val={top[col]:.3f}")
    print("\nrs3512 (FAN1 3' UTR miR-124-3p) ranks:")
    r3512 = pb[pb["rsid"] == "rs3512"][["scorer", "rank_08", "n_08", "pct_08", "rank_loc", "n_loc", "pct_loc"]]
    print(r3512.sort_values("pct_08", ascending=False).to_string(index=False))

    # E: Exact Bayesian SuSiE-RSS + Functionally-Informed SuSiE-RSS
    pip_df, loc_df, sweep_df, pip_sig = run_susie_rss_benchmark(hd, benchmarks)
    pip_df.to_csv(BASE / "results/hd_susie_rss_benchmark_pips.tsv", sep="\t", index=False)
    loc_df.to_csv(BASE / "results/hd_susie_rss_locus_summary.tsv", sep="\t", index=False)
    sweep_df.to_csv(BASE / "results/hd_susie_rss_tau_sweep.tsv", sep="\t", index=False)
    pip_sig.to_csv(BASE / "results/hd_susie_rss_pip_significance.tsv", sep="\t", index=False)

    print("\n=== PART E: BAYESIAN SuSiE-RSS + FUNCTIONALLY-INFORMED SuSiE-RSS (PRIMARY tau=1.0) ===")
    print(sweep_df[sweep_df["tau"] == 1.0].sort_values("mean_pip", ascending=False).to_string(index=False))

    print("\n=== SuSiE-RSS TAU SENSITIVITY (Func_SAE_L1 vs CADD_v17 vs Evo2_abs_dLL) ===")
    print(sweep_df[sweep_df["prior"].isin(["Uniform", "Func_SAE_L1", "NonRep_SAE", "CADD_v17", "Evo2_abs_dLL", "Joint_SAE_CADD"])][
        ["tau", "prior", "mean_pip", "n_pip_gt_05", "n_pip_gt_02", "mean_cs_size", "top1_ld08", "canon_genes_8", "delta_elbo_vs_uniform"]
    ].to_string(index=False))

    print("\n=== SuSiE-RSS PAIRED PIP SIGNIFICANCE (tau=1.0) ===")
    print(pip_sig[pip_sig["metric"] == "PIP"].to_string(index=False))

    # F: Incremental likelihood-ratio test (does SAE add signal given GWAS + CADD + PhyloP?)
    lr_df = incremental_likelihood_ratio_test(hd, benchmarks)
    lr_df.to_csv(BASE / "results/hd_incremental_lr_test.tsv", sep="\t", index=False)
    print("\n=== PART F: INCREMENTAL LIKELIHOOD-RATIO TEST (ADDING Func SAE ON TOP OF BASELINES) ===")
    print(lr_df.to_string(index=False))


if __name__ == "__main__":
    main()
