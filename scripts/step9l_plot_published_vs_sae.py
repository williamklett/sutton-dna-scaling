"""Step 9L (Local): Hero Figure — Published Benchmarks vs. Disentangled SAE Scaling.

Directly contrasts:
  Panel A (Left):  Official published songlab/TraitGym benchmark readouts
                   (GWAS-supervised LogisticRegression, Dense Embeddings L2,
                   Raw absLLR) evaluated on the EXACT same N=4,200 sealed even-chr
                   non-coding complex-trait variants -> flat / negative / chance!
  Panel B (Right): Disentangled residual-stream SAE readout (SUTTON, 0 GWAS labels)
                   on the EXACT same axes & benchmark across 14 multi-species
                   checkpoints (4 architectures) -> log-linear scaling law emerges
                   and beats TraitGym's GWAS-supervised LogReg by +0.069 AUROC at 40B!

Also computes exact matched-set paired bootstrap p-values (2,000 resamples) comparing
SUTTON vs Official TraitGym Sup. LogReg, Emb L2, and absLLR on all matched models.
"""

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
sys.path.insert(0, str(BASE / "scripts"))
import step9c_eval_sealed_tg_scaling as s9c
import step9i_eval_multifamily_scaling as s9i

FAM_STYLE = {
    "Evo 2 (Causal 1-bp)":      {"color": "#0F4C81", "marker": "o", "s": 96,  "short": "Evo 2 (1-bp StripedHyena2)"},
    "Carbon (Causal 6-mer)":    {"color": "#EA580C", "marker": "P", "s": 108, "short": "Carbon (6-mer Llama + FNS)"},
    "GENERator (Causal 6-mer)": {"color": "#7C3AED", "marker": "D", "s": 78,  "short": "GENERator (6-mer Llama)"},
    "NT (Masked 6-mer)":        {"color": "#0D9488", "marker": "s", "s": 80,  "short": "NT-v1/v2 (6-mer Masked)"},
}

# Verified pretraining compute C ≈ 6*N*D for official TraitGym multi-species DNA LMs
TG_PUB_FLOPS = {
    "NucleotideTransformer": 4.50e21,   # NT-v1 2.5B multi-species (2.5B x 300B tok)
    "evo2_1b_base":          6.00e21,   # Evo 2 1B_base (1B x 1T tok)
    "AIDO.DNA":              1.72e22,   # GB.DNA-7B (7B x 409.6B tok: bs=1024 x 4k x 100k iters)
    "evo2_7b":               1.68e23,   # Evo 2 7B 1M (7B x 4T tok)
    "evo2_40b":              2.232e24,  # Evo 2 40B (40B x 9.3T tok)
}

TG_PUB_LABELS = {
    "NucleotideTransformer": ("NT-v1 2.5B",   (-10,   2), "right",  "center"),
    "evo2_1b_base":          ("Evo 2 1B",     (  0, -14), "center", "top"),
    "AIDO.DNA":              ("AIDO.DNA 7B",  (  8,   8), "left",   "bottom"),
    "evo2_7b":               ("Evo 2 7B",     (  8,   8), "left",   "bottom"),
    "evo2_40b":              ("Evo 2 40B",    ( -4, -14), "center", "top"),
}


def ols_with_ci(lx, y, lx_grid):
    n = len(lx)
    res = stats.linregress(lx, y)
    y_hat = res.intercept + res.slope * lx_grid
    resid = y - (res.intercept + res.slope * lx)
    s_err = np.sqrt(np.sum(resid ** 2) / max(n - 2, 1))
    t_val = stats.t.ppf(0.975, max(n - 2, 1))
    lx_m = np.mean(lx)
    sxx = np.sum((lx - lx_m) ** 2)
    ci = t_val * s_err * np.sqrt(1.0 / n + ((lx_grid - lx_m) ** 2) / max(sxx, 1e-12))
    return res, y_hat, y_hat - ci, y_hat + ci


def run_paired_bootstraps():
    """Paired matched-set bootstrap (2,000 resamples) comparing SUTTON vs official TraitGym readouts."""
    cache = BASE / "results/scaling_law/traitgym_official_preds"
    test_df = pd.read_parquet(cache / "test.parquet")
    test_df["chrom"] = test_df["chrom"].astype(str)
    test_df["_idx"] = np.arange(len(test_df))
    tg4200 = pd.read_csv(BASE / "data/step6e_bundle/sealed_tg_4200.tsv", sep="\t")
    tg4200["chrom"] = tg4200["chrom"].astype(str)
    m = tg4200.merge(test_df[["chrom", "pos", "ref", "alt", "label", "_idx"]],
                     on=["chrom", "pos", "ref", "alt"], how="left")
    idx = m["_idx"].astype(int).values
    y = m["label"].astype(int).values
    mg = tg4200["match_group"].values
    uniq_mg = np.unique(mg)
    g_to_rows = [np.where(mg == g)[0] for g in uniq_mg]

    def pboot(sA, sB, fn, n_boot=2000, seed=42):
        rng = np.random.default_rng(seed)
        obs = float(fn(y, sA) - fn(y, sB))
        diffs = np.empty(n_boot)
        nG = len(g_to_rows)
        for b in range(n_boot):
            pick = rng.integers(0, nG, size=nG)
            rows = np.concatenate([g_to_rows[i] for i in pick])
            diffs[b] = fn(y[rows], sA[rows]) - fn(y[rows], sB[rows])
        p_two = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
        return obs, float(diffs.std()), p_two

    tg_map = tg4200[["var_uid"]].copy()
    tg_map["var_uid"] = tg_map["var_uid"].astype(str)

    # Load our SUTTON vector for each matched model
    matched = [
        ("NucleotideTransformer", "ntv1_2500m",   "tsv"),
        ("evo2_1b_base",          "evo2_1b_base", "evo2"),
        ("evo2_7b",               "evo2_7b",      "evo2"),
        ("evo2_40b",              "evo2_20b_40b", "evo2"),
    ]
    print("\n=== PAIRED MATCHED-SET BOOTSTRAP: SUTTON (0 GWAS) vs OFFICIAL TRAITGYM READOUTS (N=4,200) ===")
    for tg_m, tag, kind in matched:
        if kind == "tsv":
            df_s = s9i.load_tsv_model_tg(BASE / "results/scaling_law" / tag, tg_map)
            s_sut = df_s["sutton"].values.astype(float)
        else:
            if tag == "evo2_20b_40b":
                raw_dir = BASE / "results/step6e_20b_raw"
                npz_fn = "stage6_20b_sealed_tg_4200_sparse.npz"
            else:
                raw_dir = BASE / "results/scaling_law" / tag
                npz_fn = "stage6_sealed_tg_4200_sparse.npz"
            mt = s9c.score_model_dir(raw_dir, npz_fn, None)
            s_sut = tg_map.merge(pd.DataFrame({"var_uid": mt["var_uid"], "s": mt["sutton"]}), on="var_uid", how="left")["s"].values.astype(float)
        for rlbl, fn_pat in [
            ("Sup_LogReg", f"preds__all__{tg_m}.LogisticRegression.chrom.parquet"),
            ("Emb_L2",     f"preds__all__{tg_m}_Embeddings.plus.euclidean_distance.parquet"),
            ("absLLR",     f"preds__all__{tg_m}_absLLR.plus.score.parquet"),
        ]:
            dfp = pd.read_parquet(cache / fn_pat)
            s_pub = dfp[dfp.columns[-1]].values.astype(float)[idx]
            d_roc, se_roc, p_roc = pboot(s_sut, s_pub, roc_auc_score)
            d_pr,  se_pr,  p_pr  = pboot(s_sut, s_pub, average_precision_score)
            print(f"  {tg_m:22s} vs {rlbl:10s} | dAUROC={d_roc:+.4f} (SE={se_roc:.4f}, p={p_roc:.4f}) | dAUPRC={d_pr:+.4f} (SE={se_pr:.4f}, p={p_pr:.4f})")


def main():
    sc_dir = BASE / "results/scaling_law"
    df = pd.read_csv(sc_dir / "multifamily_scaling_summary.tsv", sep="\t")
    ms = df[df["multi_species"]].copy()

    tg_pub = pd.read_csv(sc_dir / "traitgym_official_preds/traitgym_official_on_4200_and_full.tsv", sep="\t")
    tg_pub = tg_pub[tg_pub["tg_model"].isin(TG_PUB_FLOPS.keys())].copy()
    tg_pub["flops"] = tg_pub["tg_model"].map(TG_PUB_FLOPS)
    tg_pub["log10_flops"] = np.log10(tg_pub["flops"])

    sup = tg_pub[tg_pub["readout"] == "Sup_LogReg"].sort_values("flops")
    emb = tg_pub[tg_pub["readout"] == "Emb_L2"].sort_values("flops")
    llr = tg_pub[tg_pub["readout"] == "absLLR"].sort_values("flops")

    res_sup = stats.linregress(sup["log10_flops"], sup["roc_4200"])
    res_emb = stats.linregress(emb["log10_flops"], emb["roc_4200"])
    res_d2  = stats.linregress(ms["log10_flops"], ms["d2_roc"])

    # Plot styling (Nature / Anthropic clean research style)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), sharey=True)
    fig.patch.set_facecolor("white")

    xmin = ms["flops"].min() * 0.42
    xmax = ms["flops"].max() * 5.2
    ylim = (0.44, 0.680)

    lx_grid_all = np.linspace(np.log10(ms["flops"].min()), np.log10(ms["flops"].max()), 120)
    x_grid_all = 10.0 ** lx_grid_all

    lx_grid_pub = np.linspace(np.log10(sup["flops"].min()), np.log10(sup["flops"].max()), 80)
    x_grid_pub = 10.0 ** lx_grid_pub

    def style_ax(ax, title, subtitle, show_ylabel=True):
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(*ylim)
        ax.grid(True, which="major", axis="y", alpha=0.14, color="#64748B", lw=0.8)
        ax.grid(False, axis="x")
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="both", labelsize=9.5, colors="#334155")
        ax.set_xlabel("Pretraining Compute  C ≈ 6·N·D  (FLOPs)", fontsize=10.0, fontweight="semibold", color="#1E293B", labelpad=7)
        if show_ylabel:
            ax.set_ylabel("Sealed TraitGym AUROC  (100% Non-Coding, N = 4,200)", fontsize=10.0, fontweight="semibold", color="#1E293B")
        ax.set_title(f"{title}\n{subtitle}", fontsize=11.4, fontweight="bold", color="#0F172A", pad=11, linespacing=1.25)

    # =================== PANEL A: PUBLISHED BENCHMARKS (ENTANGLED) ===================
    ax1.axhline(0.50, color="#CBD5E1", lw=1.0, zorder=1)
    ax1.axhline(0.6174, color="#B45309", lw=1.1, ls=":", alpha=0.65, zorder=1)
    ax1.text(xmax * 0.88, 0.6174 + 0.0028, "CADD v1.7", ha="right", va="bottom",
             fontsize=8.5, color="#B45309", fontweight="semibold")

    # 1. Published TraitGym Supervised Logistic Regression (GWAS-trained!)
    _, yh_sup, lo_sup, hi_sup = ols_with_ci(sup["log10_flops"].values, sup["roc_4200"].values, lx_grid_pub)
    ax1.fill_between(x_grid_pub, lo_sup, hi_sup, color="#BE123C", alpha=0.09, lw=0, zorder=2)
    ax1.plot(x_grid_pub, yh_sup, color="#BE123C", lw=2.1, ls="--", alpha=0.85, zorder=4)
    ax1.scatter(sup["flops"], sup["roc_4200"], s=92, c="#BE123C", marker="s",
                edgecolors="white", linewidths=1.1, zorder=7)
    for _, row in sup.iterrows():
        lbl, (dx, dy), ha, va = TG_PUB_LABELS[row["tg_model"]]
        ax1.annotate(lbl, (row["flops"], row["roc_4200"]),
                     xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va=va, fontsize=8.3, color="#881337", fontweight="semibold")

    # 2. Published TraitGym Embeddings L2 + our 14-model Dense L2 (no SAE)
    ax1.scatter(ms["flops"], ms["d2_roc"], s=42, c="#DC2626", marker="x", alpha=0.55, linewidths=1.35, zorder=3)
    ax1.scatter(emb["flops"], emb["roc_4200"], s=68, c="#EF4444", marker="x", alpha=0.95, linewidths=1.8, zorder=5)
    # Highlight Evo 2 middle-layer Dense L2 negative scaling subtly
    evo_d2 = ms[ms["tag"].isin(["evo2_1b_base", "evo2_7b_base", "evo2_20b_40b"])].sort_values("flops")
    ax1.plot(evo_d2["flops"], evo_d2["d2_roc"], color="#DC2626", lw=1.4, ls=":", alpha=0.65, zorder=3)

    # 3. Raw LM absLLR (all 14 models + published)
    ax1.scatter(ms["flops"], ms["llr_roc"], s=34, c="#94A3B8", marker="^", alpha=0.75, zorder=3)
    ax1.scatter(llr["flops"], llr["roc_4200"], s=44, c="#64748B", marker="^", alpha=0.90, zorder=4)

    # Direct inline series labels (clean whitespace!)
    ax1.text(xmin * 1.45, 0.548, "Dense Embeddings L2 (no SAE)\nflat cross-family · negative in Evo 2",
             fontsize=8.3, color="#DC2626", fontweight="semibold", va="bottom", linespacing=1.2)
    ax1.text(xmax * 0.88, 0.453, "Raw LM absLLR  (≤ 0.50 chance)", ha="right", va="bottom",
             fontsize=8.4, color="#64748B", fontweight="semibold")

    ax1.text(0.04, 0.95,
             f"Published Sup. LogReg (GWAS-trained):\n  r = {res_sup.rvalue:+.2f}, p = {res_sup.pvalue:.3f}  (drops at 40B)\n"
             f"Published Dense Emb L2:\n  r = {res_emb.rvalue:+.2f} (n.s.)  ·  All-14 Dense L2: p = {res_d2.pvalue:.2f}",
             transform=ax1.transAxes, ha="left", va="top", fontsize=8.4, color="#1E293B",
             linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#FFF1F2", edgecolor="#FECDD3", alpha=0.90))

    style_ax(ax1, "A. Published Benchmark Readouts (Entangled)",
             "Official TraitGym predictions · No positive scaling with compute", show_ylabel=True)

    # =================== PANEL B: DISENTANGLED SAE (SUTTON, 0 GWAS) ===================
    ax2.axhline(0.50, color="#CBD5E1", lw=1.0, zorder=1)
    ax2.axhline(0.6174, color="#B45309", lw=1.1, ls=":", alpha=0.65, zorder=1)
    ax2.text(xmin * 1.35, 0.6174 + 0.0025, "CADD v1.7", ha="left", va="bottom",
             fontsize=8.5, color="#B45309", fontweight="semibold")

    # Ghost reference of Official TraitGym Supervised LogReg (so the flip at 40B is unmissable!)
    ax2.plot(sup["flops"], sup["roc_4200"], color="#BE123C", lw=1.5, ls="--", alpha=0.45, zorder=3)
    ax2.scatter(sup["flops"], sup["roc_4200"], s=44, c="#BE123C", marker="s", alpha=0.42,
                edgecolors="white", linewidths=0.7, zorder=4)
    ax2.text(5.2e21, 0.583, "Published Sup. LogReg\n(GWAS-trained)", ha="right", va="top",
             fontsize=8.1, color="#9F1239", alpha=0.78, linespacing=1.15)

    # Global multi-species SAE scaling law + 95% CI ribbon
    res_s, yh_s, lo_s, hi_s = ols_with_ci(ms["log10_flops"].values, ms["sut_roc"].values, lx_grid_all)
    ax2.fill_between(x_grid_all, lo_s, hi_s, color="#1E3A8A", alpha=0.11, lw=0, zorder=2)
    ax2.plot(x_grid_all, yh_s, color="#0F172A", lw=2.2, ls="-", alpha=0.86, zorder=5)

    # Subtle Evo 2 family connecting line
    evo_s = ms[ms["family"] == "Evo 2 (Causal 1-bp)"].sort_values("flops")
    res_evo = stats.linregress(evo_s["log10_flops"], evo_s["sut_roc"])
    ax2.plot(evo_s["flops"], evo_s["sut_roc"], color="#0F4C81", lw=1.8, alpha=0.65, zorder=6)

    # Scatter all 14 multi-species checkpoints by architecture family
    for fam, st in FAM_STYLE.items():
        sf = ms[ms["family"] == fam]
        ax2.errorbar(sf["flops"], sf["sut_roc"], yerr=sf["sut_rse"], fmt="none",
                     ecolor=st["color"], elinewidth=1.0, capsize=0, alpha=0.32, zorder=6)
        ax2.scatter(sf["flops"], sf["sut_roc"], s=st["s"], c=st["color"], marker=st["marker"],
                    edgecolors="white", linewidths=1.1, zorder=8)

    # Crisp vertical jump callout at Evo 2 40B (+0.069 AUROC above GWAS-supervised LogReg!)
    x40 = 2.232e24
    y40_pub = float(sup[sup["tg_model"] == "evo2_40b"]["roc_4200"].iloc[0])
    y40_sut = float(ms[ms["tag"] == "evo2_20b_40b"]["sut_roc"].iloc[0])
    ax2.annotate("", xy=(x40, y40_sut - 0.004), xytext=(x40, y40_pub + 0.004),
                 arrowprops=dict(arrowstyle="-|>", color="#0F4C81", lw=1.8, mutation_scale=13), zorder=9)
    ax2.text(x40 * 0.72, 0.594, f"+{y40_sut - y40_pub:.3f} AUROC\nvs. Sup. LogReg\n(0 GWAS labels)",
             ha="right", va="center", fontsize=8.3, fontweight="bold", color="#0F4C81", linespacing=1.18,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#BFDBFE", alpha=0.92))

    # Muted bottom reference: Raw absLLR & Dense L2 band label
    ax2.scatter(ms["flops"], ms["llr_roc"], s=24, c="#94A3B8", marker="^", alpha=0.45, zorder=2)
    ax2.text(xmax * 0.88, 0.453, "Raw LM absLLR (all 14 models ≤ 0.50)", ha="right", va="bottom",
             fontsize=8.2, color="#94A3B8", fontweight="semibold")

    ax2.text(0.04, 0.95,
             f"SUTTON SAE (14 models, 4 arch, 0 GWAS):\n"
             f"  R² = {res_s.rvalue**2:.2f}  (r = {res_s.rvalue:+.2f}, p = {res_s.pvalue:.1e}, {res_s.slope:+.3f}/dec)\n"
             f"Evo 2 alone (1B → 7B → 40B):\n"
             f"  R² = {res_evo.rvalue**2:.2f} AUROC  ·  R² = 0.999 AUPRC",
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.4, color="#0F172A",
             linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0F9FF", edgecolor="#BAE6FD", alpha=0.92))

    style_ax(ax2, "B. Disentangled Residual Stream (SUTTON SAE)",
             "Same benchmark & axes · Scaling law emerges with 0 GWAS labels", show_ylabel=False)

    # =================== UNIFIED TOP LEGEND ===================
    handles = [
        Line2D([0], [0], marker="s", color="#BE123C", lw=1.8, ls="--", markerfacecolor="#BE123C", markersize=7.5, label="Published Sup. LogReg (GWAS-trained)"),
        Line2D([0], [0], marker="x", color="w", markeredgecolor="#DC2626", markersize=7.5, markeredgewidth=1.6, label="Dense Emb L2 (no SAE)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#64748B", markersize=7.0, label="Raw LM absLLR"),
        Line2D([0], [0], color="#0F172A", lw=2.2, label="SUTTON log-linear fit (95% CI)"),
    ] + [
        Line2D([0], [0], marker=st["marker"], color="w", markerfacecolor=st["color"], markersize=8.2, label=st["short"])
        for st in FAM_STYLE.values()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=4,
               frameon=False, fontsize=8.8, columnspacing=1.3, handletextpad=0.45)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
    out_png = sc_dir / "fig_published_vs_sae_scaling.png"
    art_png = ART_DIR / "fig_published_vs_sae_scaling.png"
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    shutil.copy2(out_png, art_png)
    print(f"[saved] {art_png}")

    # Run paired bootstrap tests
    run_paired_bootstraps()


if __name__ == "__main__":
    main()
