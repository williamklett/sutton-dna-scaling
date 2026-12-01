"""Step 9I (Local): Master Multi-Family Model-Agnostic Compute-Performance Scaling Evaluator & Plotter.

Evaluates ALL completed DNA language models across 4 independent multi-species architectures
(Evo 2 1-bp StripedHyena2, NT-v2/v1 6-mer Masked Encoder, GENERator 6-mer Causal Llama,
Carbon 6-mer Causal Llama+FNS) + 2 human-only evolutionary-diversity controls
(NT-v1 2.5B-1000g iso-FLOPs control & HyenaDNA-large-1m) on:
  1. Sealed TraitGym (N=4,200, 100% NC, 0-Shot Even Chr): AUROC, AUPRC, Top-1/420, Dense L2, Raw absLLR.
  2. Prospective 494 Tight-LD Disease Loci (5-Fold LODO EB-SuSiE Delta-ELBO, pulled from p500 cache).
  3. Cross-family log-linear compute-scaling regression (R^2, slope/decade, p-value) + iso-FLOPs tests.
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
sys.path.insert(0, str(BASE / "scripts"))
import step9c_eval_sealed_tg_scaling as s9c

# Verified pretraining compute C = 6 * N * D (FLOPs) from primary model cards & papers
MODEL_REGISTRY = [
    # Family 1: Nucleotide Transformer (Masked 6-mer Encoder, 850 multi-species)
    {"tag": "ntv2_50m",         "label": "NT-v2 50M",       "family": "NT (Masked 6-mer)",      "flops": 6 * 50e6   * 300e9,  "multi": True,  "kind": "tsv", "p500_col": "NT-v2 50M — SUTTON (65K SAE)"},
    {"tag": "ntv2_100m",        "label": "NT-v2 100M",      "family": "NT (Masked 6-mer)",      "flops": 6 * 100e6  * 300e9,  "multi": True,  "kind": "tsv", "p500_col": "NT-v2 100M — SUTTON (65K SAE)"},
    {"tag": "ntv2_250m",        "label": "NT-v2 250M",      "family": "NT (Masked 6-mer)",      "flops": 6 * 250e6  * 300e9,  "multi": True,  "kind": "tsv", "p500_col": "NT-v2 250M — SUTTON (65K SAE)"},
    {"tag": "ntv2_500m",        "label": "NT-v2 500M",      "family": "NT (Masked 6-mer)",      "flops": 6 * 500e6  * 900e9,  "multi": True,  "kind": "tsv", "p500_col": "NT-v2 500M — SUTTON (65K SAE)"},
    {"tag": "ntv1_2500m",       "label": "NT-v1 2.5B",      "family": "NT (Masked 6-mer)",      "flops": 6 * 2.5e9  * 300e9,  "multi": True,  "kind": "tsv", "p500_col": "NT-v1 2.5B — SUTTON (65K SAE)"},
    # Family 2: GENERator (Causal 6-mer Llama, 386B bp Eukaryotes x 6 epochs = 386B 6-mer tokens)
    {"tag": "generator_1.2b",   "label": "GENERator 1.2B",  "family": "GENERator (Causal 6-mer)","flops": 6 * 1.2e9 * 386e9,  "multi": True,  "kind": "tsv", "p500_col": "GENERator 1.2B — SUTTON (65K SAE)"},
    {"tag": "generator_3b",     "label": "GENERator 3B",    "family": "GENERator (Causal 6-mer)","flops": 6 * 3.0e9 * 386e9,  "multi": True,  "kind": "tsv", "p500_col": "GENERator 3B — SUTTON (65K SAE)"},
    # Family 3: Carbon (Causal 6-mer Llama + FNS, HF Bio 2026)
    {"tag": "carbon_500m",      "label": "Carbon 500M",     "family": "Carbon (Causal 6-mer)",  "flops": 6 * 0.5e9  * 600e9,  "multi": True,  "kind": "tsv", "p500_col": "Carbon 500M — SUTTON (65K SAE)"},
    {"tag": "carbon_3b",        "label": "Carbon 3B",       "family": "Carbon (Causal 6-mer)",  "flops": 6 * 3.0e9  * 1.05e12,"multi": True,  "kind": "tsv", "p500_col": "Carbon 3B — SUTTON (65K SAE)"},
    {"tag": "carbon_8b",        "label": "Carbon 8B",       "family": "Carbon (Causal 6-mer)",  "flops": 6 * 8.0e9  * 1.05e12,"multi": True,  "kind": "tsv", "p500_col": "Carbon 8B — SUTTON (65K SAE)"},
    # Family 4: Evo 2 (Causal 1-bp StripedHyena2, OpenGenome2)
    {"tag": "evo2_1b_base",     "label": "Evo 2 1B_base",   "family": "Evo 2 (Causal 1-bp)",    "flops": 6 * 1.0e9  * 1.0e12, "multi": True,  "kind": "evo2","p500_col": "Evo 2 1B_base — SUTTON (65K SAE)"},
    {"tag": "evo2_7b_base",     "label": "Evo 2 7B_base",   "family": "Evo 2 (Causal 1-bp)",    "flops": 6 * 7.0e9  * 2.4e12, "multi": True,  "kind": "evo2","p500_col": "Evo 2 7B_base — SUTTON (65K SAE)"},
    {"tag": "evo2_7b",          "label": "Evo 2 7B (1M)",   "family": "Evo 2 (Causal 1-bp)",    "flops": 6 * 7.0e9  * 4.0e12, "multi": True,  "kind": "evo2","p500_col": "Evo 2 7B — SUTTON (65K SAE)"},
    {"tag": "evo2_20b_40b",     "label": "Evo 2 40B/20B",   "family": "Evo 2 (Causal 1-bp)",    "flops": 6 * 40.0e9 * 9.3e12, "multi": True,  "kind": "evo2","p500_col": "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]"},
    # Human-only Evolutionary-Diversity Controls (excluded from multi-species compute regression!)
    {"tag": "ntv1_2500m_1000g", "label": "NT-v1 2.5B (1000G Human)","family": "Human-Only Control","flops": 6 * 2.5e9 * 300e9,"multi": False, "kind": "tsv", "p500_col": "NT-v1 2.5B-1000g — SUTTON (65K SAE)"},
    {"tag": "hyenadna_large_1m","label": "HyenaDNA-1M (hg38)","family": "Human-Only Control",   "flops": 6 * 6.6e6  * 3.2e9,  "multi": False, "kind": "tsv", "p500_col": "HyenaDNA-1M — SUTTON (65K SAE)"},
]

FAMILY_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": "#0F4C81", "marker": "o", "ms": 9.5},
    "NT (Masked 6-mer)":        {"color": "#0D9488", "marker": "s", "ms": 8.0},
    "GENERator (Causal 6-mer)": {"color": "#7C3AED", "marker": "D", "ms": 8.2},
    "Carbon (Causal 6-mer)":    {"color": "#EA580C", "marker": "P", "ms": 9.5},
    "Human-Only Control":       {"color": "#64748B", "marker": "X", "ms": 9.0},
}


def cluster_boot_se(y, s, g_to_idx, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    nG = len(g_to_idx)
    rocs, prs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, nG, size=nG)
        idx = np.concatenate([g_to_idx[i] for i in pick])
        rocs[b] = roc_auc_score(y[idx], s[idx])
        prs[b] = average_precision_score(y[idx], s[idx])
    t1 = sum(int(y[idx[np.argmax(s[idx])]]) for idx in g_to_idx)
    return float(roc_auc_score(y, s)), float(rocs.std()), float(average_precision_score(y, s)), float(prs.std()), int(t1)


def load_tsv_model_tg(mdir: Path, tg_map: pd.DataFrame) -> pd.DataFrame:
    sc = pd.read_csv(mdir / "sealed_tg_scores.tsv", sep="\t")
    wt = np.load(mdir / "stage3_odd_weights.npz", allow_pickle=True)
    mc, sc_sd = float(wt["mu_cd_odd"]), float(wt["sd_cd_odd"])
    mn, sn_sd = float(wt["mu_nc_odd"]), float(wt["sd_nc_odd"])
    z_cd = np.clip((sc["cds_ph03"].values.astype(np.float64) - mc) / sc_sd, -3.0, 8.0)
    z_nc = np.clip((sc["nc_dhs_phpos_cdsLT15"].values.astype(np.float64) - mn) / sn_sd, -3.0, 5.0)
    out = pd.DataFrame({
        "var_uid": sc["var_uid"].astype(str).values,
        "sutton": np.logaddexp(np.log(0.05) + z_cd, np.log(0.95) + z_nc),
        "nc_dhs_phpos": sc["nc_dhs_phpos_cdsLT15"].values.astype(np.float64),
        "linear_and": 0.5 * z_cd + 0.5 * z_nc,
        "dense_l2": sc["dense_l2_w64"].values.astype(np.float64),
        "mean_l0": sc["sae_ref_l0"].values.astype(np.float64),
    })
    llr_p = mdir / "sealed_tg_raw_llr.tsv"
    if llr_p.exists():
        llr = pd.read_csv(llr_p, sep="\t")
        llr["var_uid"] = llr["var_uid"].astype(str)
        out = out.merge(llr[["var_uid", "raw_abs_llr"]], on="var_uid", how="left")
    out = tg_map.merge(out, on="var_uid", how="left")
    return out


def main():
    sc_dir = BASE / "results/scaling_law"
    eval8 = BASE / "results/prospective_500/eval_prereg"

    # Build canonical Sealed TraitGym 4,200 reference table (100% identical to step9c/step9f)
    tg_pq = pd.read_parquet(BASE / "data/traitgym/complex_traits_matched_9_test.parquet")
    tg_pq["key"] = (
        tg_pq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + tg_pq["pos"].astype(str) + ":" + tg_pq["ref"].astype(str) + ":" + tg_pq["alt"].astype(str)
    )
    pred_dir = BASE / "data/traitgym/preds/complex_traits_matched_9"
    for nm, fn in [
        ("evo2_40b_absllr", "evo2_40b_absLLR.plus.score.parquet"),
        ("evo2_7b_absllr",  "evo2_7b_absLLR.plus.score.parquet"),
        ("evo2_7b_logreg",  "evo2_7b.LogisticRegression.chrom.parquet"),
        ("cadd",            "CADD.plus.RawScore.parquet"),
    ]:
        bp = pd.read_parquet(pred_dir / fn)
        tg_pq[nm] = bp[bp.columns[-1]].values.astype(np.float64)

    s_meta20 = pd.read_csv(BASE / "results/step6e_20b_raw/stage6_20b_sealed_tg_4200_sparse.tsv", sep="\t")
    s_meta20["key"] = (
        s_meta20["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + s_meta20["pos"].astype(str) + ":" + s_meta20["ref"].astype(str) + ":" + s_meta20["alt"].astype(str)
    )
    tg_bundle = pd.read_csv(BASE / "results/step6e_20b_raw/sealed_tg_4200.tsv", sep="\t") if (BASE / "results/step6e_20b_raw/sealed_tg_4200.tsv").exists() else None
    if tg_bundle is not None:
        tg_bundle["key"] = (
            tg_bundle["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
            + tg_bundle["pos"].astype(str) + ":" + tg_bundle["ref"].astype(str) + ":" + tg_bundle["alt"].astype(str)
        )
        tg_map = tg_bundle[["key", "var_uid"]].copy()
        tg_map["var_uid"] = tg_map["var_uid"].astype(str)
    else:
        tg_map = pd.DataFrame({
            "key": s_meta20["key"].values,
            "var_uid": s_meta20["var_uid"].astype(str).values if "var_uid" in s_meta20.columns else ("chr" + s_meta20["key"].values),
        })

    base_df = s_meta20[["key", "chrom", "match_group"]].merge(
        tg_pq[["key", "label", "evo2_40b_absllr", "evo2_7b_absllr", "evo2_7b_logreg", "cadd"]].drop_duplicates("key"),
        on="key", how="left",
    )
    base_df["group_id"] = base_df["chrom"].astype(str) + "_" + base_df["match_group"].astype(str)
    y = base_df["label"].astype(int).values
    gids = base_df["group_id"].values
    g_to_idx = [np.where(gids == g)[0] for g in np.unique(gids)]

    cadd_roc = float(roc_auc_score(y, base_df["cadd"].values))
    lr7_roc = float(roc_auc_score(y, base_df["evo2_7b_logreg"].values))
    lr7_pr = float(average_precision_score(y, base_df["evo2_7b_logreg"].values))

    # Load 494-locus prospective LODO cache if present
    d8c = pd.read_csv(eval8 / "part2_p500_per_locus.tsv", sep="\t")
    d8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    dsc = pd.read_csv(sc_dir / "p500_scaling_lodo_per_locus.tsv", sep="\t") if (sc_dir / "p500_scaling_lodo_per_locus.tsv").exists() else pd.DataFrame()
    piv = pd.concat([d8c, d8d, dsc], ignore_index=True).pivot(index="locus_id", columns="prior", values="delta_elbo")
    lids = sorted(piv.index.tolist())
    mel = "Melanoma_P3_chr20_35102k"
    lids_nm = [l for l in lids if l != mel]

    rows = []
    scores_cache = {}
    for spec in MODEL_REGISTRY:
        tag = spec["tag"]
        if tag == "evo2_20b_40b":
            mdir = BASE / "results/step6e_20b_raw"
            npz_fn = "stage6_20b_sealed_tg_4200_sparse.npz"
            mt = s9c.score_model_dir(mdir, npz_fn, None)
            base_llr_col = "evo2_40b_absllr"
            pilot_au = np.nan
        elif spec["kind"] == "evo2":
            mdir = sc_dir / tag
            npz_fn = "stage6_sealed_tg_4200_sparse.npz"
            if not (mdir / npz_fn).exists():
                continue
            llr_p = mdir / "sealed_tg_raw_llr.tsv"
            mt = s9c.score_model_dir(mdir, npz_fn, llr_p if llr_p.exists() else None)
            base_llr_col = "evo2_7b_absllr" if tag == "evo2_7b" else None
            pp = mdir / "odd_layer_pilot.json"
            pilot_au = float(json.loads(pp.read_text())["best_auroc"]) if pp.exists() else np.nan
        else:
            mdir = sc_dir / tag
            if not (mdir / "sealed_tg_scores.tsv").exists() or not (mdir / "stage3_odd_weights.npz").exists():
                continue
            mt = load_tsv_model_tg(mdir, tg_map)
            base_llr_col = None
            pp = mdir / "odd_layer_pilot.json"
            pilot_au = float(json.loads(pp.read_text())["best_auroc"]) if pp.exists() else np.nan

        mm = base_df[["key", "label"]].merge(mt, on="key", how="left")
        if mm["sutton"].isna().any():
            print(f"[warn] {tag} has {mm['sutton'].isna().sum()} NaN matches on Sealed TG; skipping!", flush=True)
            continue
        scores_cache[tag] = mm
        sut_r, sut_rse, sut_p, sut_pse, sut_t1 = cluster_boot_se(y, mm["sutton"].values, g_to_idx)
        nc_r,  nc_rse,  nc_p,  nc_pse,  nc_t1  = cluster_boot_se(y, mm["nc_dhs_phpos"].values, g_to_idx)
        d2_r,  d2_rse,  d2_p,  d2_pse,  _      = cluster_boot_se(y, mm["dense_l2"].values, g_to_idx)
        if "raw_abs_llr" in mm.columns and mm["raw_abs_llr"].notna().all():
            llr_v = mm["raw_abs_llr"].values
        elif base_llr_col is not None:
            llr_v = base_df[base_llr_col].values
        else:
            llr_v = None
        ll_r, ll_p = (float(roc_auc_score(y, llr_v)), float(average_precision_score(y, llr_v))) if llr_v is not None else (np.nan, np.nan)

        el_all, el_se, el_nm = np.nan, np.nan, np.nan
        if spec["p500_col"] in piv.columns:
            vv = piv.loc[lids, spec["p500_col"]].values.astype(float)
            el_all = float(vv.sum())
            el_se = float(np.sqrt(len(vv)) * np.std(vv, ddof=1))
            el_nm = float(piv.loc[lids_nm, spec["p500_col"]].sum())

        rows.append({
            "tag": tag, "label": spec["label"], "family": spec["family"],
            "multi_species": spec["multi"], "flops": spec["flops"], "log10_flops": np.log10(spec["flops"]),
            "pilot_auroc": pilot_au, "mean_l0": float(mm["mean_l0"].mean()),
            "sut_roc": sut_r, "sut_rse": sut_rse, "sut_pr": sut_p, "sut_pse": sut_pse, "sut_top1": sut_t1,
            "nc_roc": nc_r, "nc_rse": nc_rse, "nc_pr": nc_p, "nc_pse": nc_pse, "nc_top1": nc_t1,
            "d2_roc": d2_r, "d2_rse": d2_rse, "d2_pr": d2_p,
            "llr_roc": ll_r, "llr_pr": ll_p,
            "p500_elbo": el_all, "p500_elbo_se": el_se, "p500_elbo_excl_mel": el_nm,
        })

    df = pd.DataFrame(rows).sort_values(["multi_species", "flops"], ascending=[False, True]).reset_index(drop=True)
    out_tsv = sc_dir / "multifamily_scaling_summary.tsv"
    df.to_csv(out_tsv, sep="\t", index=False)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 260)
    print("\n=== MULTI-FAMILY MODEL-AGNOSTIC SCALING SUMMARY (SEALED TRAITGYM 4,200 + 494 LOCI) ===")
    cols_show = ["label", "family", "log10_flops", "pilot_auroc", "sut_roc", "sut_pr", "sut_top1", "nc_roc", "nc_pr", "d2_roc", "llr_roc", "p500_elbo", "p500_elbo_excl_mel"]
    print(df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) < 10 else f"{x:.2f}"))

    # Cross-family regression across ALL multi-species models!
    ms = df[df["multi_species"]].copy()
    print(f"\n=== CROSS-FAMILY COMPUTE SCALING REGRESSIONS (N = {len(ms)} MULTI-SPECIES CHECKPOINTS) ===")
    for nm, col in [("SUTTON AUROC", "sut_roc"), ("SUTTON AUPRC", "sut_pr"), ("NC DHS*Ph+ AUROC", "nc_roc"),
                    ("NC DHS*Ph+ AUPRC", "nc_pr"), ("Dense L2 AUROC (no SAE)", "d2_roc"), ("Raw LM absLLR AUROC", "llr_roc")]:
        sub_m = ms.dropna(subset=[col])
        if len(sub_m) < 3:
            continue
        res = stats.linregress(sub_m["log10_flops"].values, sub_m[col].values)
        sp_r, sp_p = stats.spearmanr(sub_m["log10_flops"].values, sub_m[col].values)
        print(f"  {nm:26s} | n={len(sub_m):2d} | R2={res.rvalue**2:.4f} | r={res.rvalue:+.4f} (p={res.pvalue:.2e}) | slope/dec={res.slope:+.4f} | Spearman={sp_r:+.4f} (p={sp_p:.2e})")

    # Per-family regressions
    print("\n=== WITHIN-FAMILY REGRESSIONS (SUTTON AUROC & AUPRC) ===")
    for fam, grp in ms.groupby("family"):
        if len(grp) >= 2:
            if len(grp) >= 3:
                rr = stats.linregress(grp["log10_flops"], grp["sut_roc"])
                rp = stats.linregress(grp["log10_flops"], grp["sut_pr"])
                print(f"  {fam:26s} (n={len(grp)}): AUROC R2={rr.rvalue**2:.4f} (sl={rr.slope:+.4f}) | AUPRC R2={rp.rvalue**2:.4f} (sl={rp.slope:+.4f})")
            else:
                g2 = grp.sort_values("flops")
                print(f"  {fam:26s} (n=2): AUROC {g2['sut_roc'].iloc[0]:.4f} -> {g2['sut_roc'].iloc[1]:.4f} | AUPRC {g2['sut_pr'].iloc[0]:.4f} -> {g2['sut_pr'].iloc[1]:.4f}")

    # Exact Iso-FLOPs Evolutionary-Diversity Control: NT-v1 2.5B-multi vs NT-v1 2.5B-1000g
    if "ntv1_2500m" in scores_cache and "ntv1_2500m_1000g" in scores_cache:
        d_r, p_r, d_p, p_p = s9c.boot_diff(
            scores_cache["ntv1_2500m"]["sutton"].values,
            scores_cache["ntv1_2500m_1000g"]["sutton"].values, y, gids, n_boot=2000
        )
        print(f"\n=== EXACT ISO-FLOPs EVOLUTIONARY CONTROL (4.5e21 FLOPs): NT-v1 2.5B-multi vs NT-v1 2.5B-1000g (Human-Only) ===")
        print(f"  SUTTON: dAUROC = {d_r:+.4f} (p = {p_r:.4f}) | dAUPRC = {d_p:+.4f} (p = {p_p:.4f})")

    # =========================================================================
    # PLOT: Multi-Family Model-Agnostic Compute-Performance Scaling Figure
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
    })
    has_p500 = ms["p500_elbo"].notna().sum() >= 4
    ncols = 3 if has_p500 else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.8 * ncols, 6.2))
    fig.patch.set_facecolor("white")
    if ncols == 2:
        ax1, ax2 = axes
        ax3 = None
    else:
        ax1, ax2, ax3 = axes

    xmin = ms["flops"].min() * 0.45
    xmax = ms["flops"].max() * 4.5
    x_fit = np.logspace(np.log10(ms["flops"].min()), np.log10(ms["flops"].max()), 150)

    def plot_panel(ax, ycol, yse_col, d2_col, llr_col, ylabel, title, ylim, ref_lines=None):
        ax.set_xscale("log"); ax.set_xlim(xmin, xmax); ax.set_ylim(*ylim)
        ax.grid(True, which="major", axis="y", alpha=0.16, color="#64748B")
        ax.grid(True, which="major", axis="x", ls=":", alpha=0.20, color="#64748B")
        if ref_lines:
            for r_val, r_lbl, r_col, r_ls, r_va in ref_lines:
                ax.axhline(r_val, color=r_col, ls=r_ls, lw=1.2, alpha=0.72, zorder=2)
                is_left = ("Chance" in r_lbl) or ("Random" in r_lbl) or ("Uniform" in r_lbl)
                rx = xmin * 1.15 if is_left else xmax * 0.85
                rha = "left" if is_left else "right"
                ax.text(rx, r_val + (0.0025 if r_va == "bottom" else -0.0025), r_lbl,
                        ha=rha, va=r_va, fontsize=7.9, color=r_col, fontweight="semibold",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

        # Global multi-species regression line (SUTTON)
        sub_m = ms.dropna(subset=[ycol])
        res = stats.linregress(sub_m["log10_flops"].values, sub_m[ycol].values)
        ax.plot(x_fit, res.intercept + res.slope * np.log10(x_fit), color="#0F172A", lw=2.2, ls="--", alpha=0.82,
                label=f"Global fit (n={len(sub_m)}, R²={res.rvalue**2:.3f})", zorder=4)

        # Dense L2 & Raw absLLR muted curves across multi-species models
        if d2_col is not None:
            sub_d = ms.dropna(subset=[d2_col]).sort_values("flops")
            ax.plot(sub_d["flops"], sub_d[d2_col], color="#DC2626", lw=1.4, ls=":", marker="x", markersize=5.5, alpha=0.75,
                    label="Dense L2 (no SAE)", zorder=3)
        if llr_col is not None:
            sub_l = ms.dropna(subset=[llr_col]).sort_values("flops")
            ax.plot(sub_l["flops"], sub_l[llr_col], color="#94A3B8", lw=1.3, ls=":", marker="^", markersize=5.0, alpha=0.75,
                    label="Raw LM absLLR", zorder=3)

        # Plot each multi-species family with distinct marker + color
        for fam in ["NT (Masked 6-mer)", "GENERator (Causal 6-mer)", "Carbon (Causal 6-mer)", "Evo 2 (Causal 1-bp)"]:
            sub_f = sub_m[sub_m["family"] == fam].sort_values("flops")
            if len(sub_f) == 0:
                continue
            st = FAMILY_STYLE[fam]
            yerr = sub_f[yse_col].values if (yse_col and yse_col in sub_f.columns) else None
            ax.errorbar(sub_f["flops"], sub_f[ycol], yerr=yerr, fmt=st["marker"], color=st["color"],
                        markersize=st["ms"], markeredgecolor="white", markeredgewidth=1.0,
                        capsize=3.0, elinewidth=1.1, label=fam, zorder=7)

        # Plot Human-Only Controls (hollow / distinct red-gray X)
        ctrl = df[~df["multi_species"]].dropna(subset=[ycol])
        if len(ctrl) > 0:
            ax.scatter(ctrl["flops"], ctrl[ycol], s=90, facecolors="white", edgecolors="#DC2626",
                       marker="D", linewidths=1.8, label="Human-Only Control (excl. fit)", zorder=8)
            for _, cr in ctrl.iterrows():
                ax.annotate(cr["label"].replace(" (1000G Human)", "\n(1000G Human)"),
                            xy=(cr["flops"], cr[ycol]), xytext=(cr["flops"] * 0.25, cr[ycol] - 0.020 * (ylim[1]-ylim[0]) / 0.22),
                            fontsize=7.6, color="#B91C1C", fontweight="semibold", ha="center",
                            arrowprops=dict(arrowstyle="->", color="#DC2626", lw=0.9),
                            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7), zorder=9)

        ax.text(0.03, 0.96, f"All {len(sub_m)} Multi-Species Checkpoints:\nR² = {res.rvalue**2:.3f} (r = {res.rvalue:+.3f}, p = {res.pvalue:.1e})",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.3, fontweight="bold", color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#3B82F6", lw=0.9), zorder=10)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Pretraining Compute C ≈ 6·N·D (FLOPs)", fontsize=9.6, fontweight="semibold")
        ax.set_ylabel(ylabel, fontsize=9.6, fontweight="semibold")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=7))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)

    plot_panel(
        ax1, "sut_roc", "sut_rse", "d2_roc", "llr_roc",
        "Sealed TraitGym AUROC (100% NC)",
        "A. Multi-Family Compute Scaling — AUROC\nSealed TraitGym (N=4,200, 0-Shot Even Chr)",
        (0.44, 0.665),
        ref_lines=[
            (0.50, "Chance (0.50)", "#94A3B8", "-", "top"),
            (cadd_roc, f"CADD v1.7 ({cadd_roc:.3f})", "#B45309", ":", "bottom"),
            (lr7_roc, f"7B Sup. LogReg ({lr7_roc:.3f})", "#4B5563", "--", "top"),
        ],
    )
    plot_panel(
        ax2, "sut_pr", "sut_pse", "d2_pr", "llr_pr",
        "Sealed TraitGym AUPRC (Random = 0.100)",
        "B. Multi-Family Compute Scaling — AUPRC\nSealed TraitGym (N=4,200, 0-Shot Even Chr)",
        (0.075, 0.195),
        ref_lines=[
            (0.10, "Random (0.100)", "#94A3B8", "-", "top"),
            (lr7_pr, f"7B Sup. LogReg ({lr7_pr:.3f})", "#4B5563", "--", "bottom"),
        ],
    )
    if ax3 is not None:
        plot_panel(
            ax3, "p500_elbo", "p500_elbo_se", None, None,
            "494-Locus LODO ΔELBO vs. Uniform SuSiE (nats)",
            "C. Multi-Family Scaling — 494 Disease Loci\n5-Fold LODO EB-SuSiE (0 GWAS Labels)",
            (-5.0, 56.0),
            ref_lines=[
                (0.0, "Uniform SuSiE / Dense L2 (0.0)", "#94A3B8", "-", "bottom"),
                (44.00, "AlphaGenome AVI (+44.0)", "#6B7280", "--", "bottom"),
                (42.59, "PolyFun BLF (+42.6)", "#374151", ":", "top"),
            ],
        )

    fig.text(
        0.5, 0.008,
        "Model-Agnostic Compute Scaling under SUTTON (strictly odd-chr SAE + odd-chr functional subspace readout, 0 GWAS labels, 0-shot even chromosomes). "
        "Multi-species architectures span 4.5 orders of magnitude (NT 6-mer MLM, GENERator/Carbon 6-mer Causal Llama, Evo 2 1-bp StripedHyena2). Error bars = ±1 SE.",
        ha="center", va="bottom", fontsize=8.2, color="#475569", style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    out_png = sc_dir / "fig_multifamily_scaling.png"
    art_png = ART_DIR / "fig_multifamily_scaling.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    shutil.copy2(out_png, art_png)
    print(f"\n[saved] {out_png}")
    print(f"[saved] {art_png}")


if __name__ == "__main__":
    main()
