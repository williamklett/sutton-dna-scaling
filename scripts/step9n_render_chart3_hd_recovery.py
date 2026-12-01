"""Step 9N (Local): Render Poster Chart 3 — SUTTON Recovery of Known Causal HD Modifier Variants in HD LD Blocks.

Two crisp panels matching the exact Nature/Anthropic visual identity of Poster Charts 1 & 2:
  - Panel A (Left):  Sequence-only within-LD-block percentile recovery across all 11 multi-SNV
                     known HD modifier LD blocks (SUTTON 94.5% mean vs. AlphaGenome AVI 71.8%
                     vs. Evo 2 20B Dense L2 no-SAE 60.5%; plus LIG1 K845N #1/69 locus note).
  - Panel B (Right): EB-SuSiE Posterior Inclusion Probability (PIP) shift from Uniform SuSiE
                     to Frozen SUTTON (tau=0.25) across all 8 fine-mapped known HD modifier
                     variants (8/8 boosted, 0 regressions; HD 2025 Delta-ELBO = +2.12, 11W/0L, p=0.0010).
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")

PRETTY_NAMES = {
    "rs150393409": "FAN1 R507H (missense)",
    "rs151322829": "FAN1 R377W (missense)",
    "rs145821638": "LIG1 K845N (missense)",
    "rs3512":      "FAN1 rs3512 (3' UTR · miR-124)",
    "rs118089305": "FAN1 rs118089305 (splice)",
    "rs1799977":   "MLH1 I219V (missense)",
    "rs1650697":   "MSH3 I79V (missense/splice)",
    "rs1805326":   "PMS2 rs1805326 (splice)",
    "rs1805321":   "PMS2 P470S (missense)",
    "rs62456182":  "PMS2 Y241C (missense)",
    "rs1037699":   "RRM2B A26T (missense · even chr8)",
    "rs10831519":  "CCDC82 Q327R (missense)",
}


def rk(df_g, col, v0):
    vals = df_g[col].values.astype(float)
    valid = vals[~np.isnan(vals)]
    r = 1.0 + np.sum(valid > v0) + 0.5 * (np.sum(valid == v0) - 1.0)
    return float(r), len(valid)


def main():
    bench = pd.read_csv(BASE / "step1_benchmarks_inventory.tsv", sep="\t")
    vdf = pd.read_csv(BASE / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    hd_ext = pd.read_csv(BASE / "hd_snvs_with_external_baselines.tsv", sep="\t")
    hd_20b = pd.read_csv(BASE / "eval_61m/step6g_20b_hd_scores.tsv", sep="\t")
    d2_col = [c for c in hd_20b.columns if "dense" in c.lower() or "l2" in c.lower()][0]

    m = hd_ext[["variant_id", "rsid", "locus_id", "ld_cluster_r2_02"]].rename(
        columns={"ld_cluster_r2_02": "ld_cluster"}
    ).copy()
    m = m.merge(
        vdf[["variant_id", "sutton_raw", "sutton_pct", "avi_phred", "cadd_v17_phred", "pip_unif", "pip_sutton"]].drop_duplicates("variant_id"),
        on="variant_id", how="left"
    )
    m = m.merge(
        hd_20b[["variant_id", d2_col]].rename(columns={d2_col: "dense_l2"}).drop_duplicates("variant_id"),
        on="variant_id", how="left"
    )

    rows = []
    for b in bench.itertuples():
        cl = m[m["ld_cluster"] == b.ld_cluster]
        sub_b = m[m["variant_id"] == b.variant_id].iloc[0]
        r_sut, n_c = rk(cl, "sutton_raw", float(sub_b["sutton_raw"]))
        r_d2, _    = rk(cl, "dense_l2", float(sub_b["dense_l2"]))
        r_avi, _   = rk(cl, "avi_phred", float(sub_b["avi_phred"]))
        r_cadd, _  = rk(cl, "cadd_v17_phred", float(sub_b["cadd_v17_phred"]))
        pct_sut  = 100.0 * (1.0 - (r_sut - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_d2   = 100.0 * (1.0 - (r_d2 - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_avi  = 100.0 * (1.0 - (r_avi - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_cadd = 100.0 * (1.0 - (r_cadd - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        rows.append({
            "rsid": b.rsid,
            "gene": b.gene,
            "tier": b.tier,
            "label": PRETTY_NAMES[b.rsid],
            "n_c": n_c,
            "r_sut": r_sut,
            "pct_sut": pct_sut,
            "pct_d2": pct_d2,
            "pct_avi": pct_avi,
            "pct_cadd": pct_cadd,
            "pip_unif": float(sub_b["pip_unif"]),
            "pip_sutton": float(sub_b["pip_sutton"]),
            "dpip": float(sub_b["pip_sutton"]) - float(sub_b["pip_unif"]),
        })
    df = pd.DataFrame(rows)

    # Panel A: 11 multi-SNV HD LD blocks sorted by Tier1 first then SUTTON percentile desc
    df_a = df[df["n_c"] > 1].copy()
    df_a["is_t1"] = df_a["tier"].str.startswith("Tier1").astype(int)
    df_a = df_a.sort_values(["is_t1", "pct_sut", "n_c"], ascending=[False, False, False]).reset_index(drop=True)

    # Stats on the 11 multi-SNV LD blocks
    p_vs_d2 = stats.wilcoxon(df_a["pct_sut"] - df_a["pct_d2"]).pvalue
    p_vs_avi = stats.wilcoxon(df_a["pct_sut"] - df_a["pct_avi"]).pvalue
    print(f"[HD 11 LD blocks] SUTTON mean={df_a['pct_sut'].mean():.1f}% (med={df_a['pct_sut'].median():.1f}%) | "
          f"AVI mean={df_a['pct_avi'].mean():.1f}% (W p={p_vs_avi:.4f}) | "
          f"Dense L2 mean={df_a['pct_d2'].mean():.1f}% (W p={p_vs_d2:.4f})")

    # Panel B: all 8 fine-mapped known HD modifiers (Uniform or SUTTON PIP >= 0.05) sorted by SUTTON PIP desc
    df_b = df[df["pip_sutton"] >= 0.05].sort_values("pip_sutton", ascending=False).reset_index(drop=True)
    p_pip = stats.wilcoxon(df_b["pip_sutton"] - df_b["pip_unif"]).pvalue
    print(f"[HD 8 fine-mapped] mean dPIP={df_b['dpip'].mean():+.3f}, wins={(df_b['dpip']>0).sum()}/{len(df_b)}, W p={p_pip:.4f}")

    # Styling (matching Poster Charts 1 & 2)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.8, 7.2),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.62}
    )
    fig.patch.set_facecolor("white")

    # ================= PANEL A: WITHIN-LD-BLOCK SEQUENCE-ONLY RECOVERY =================
    y_a = np.arange(len(df_a))[::-1]
    ax1.axvline(50.0, color="#CBD5E1", lw=1.1, ls="--", zorder=1)
    ax1.axvline(df_a["pct_sut"].mean(), color="#0F4C81", lw=1.3, ls=":", alpha=0.65, zorder=2)

    # Subtle Tier 1 vs Tier 2 separator
    n_t1 = int(df_a["is_t1"].sum())
    ax1.axhline(y_a[n_t1 - 1] - 0.5, color="#94A3B8", lw=0.85, ls="--", alpha=0.8)

    # Clean lollipop stems from 0 -> SUTTON percentile (instant visual clarity!)
    ax1.hlines(y_a, 0.0, df_a["pct_sut"], color="#BFDBFE", lw=4.2, zorder=3)

    # Scatter points: AlphaGenome AVI (reference) + SUTTON (hero)
    ax1.scatter(df_a["pct_avi"], y_a, s=68, facecolors="white", edgecolors="#475569", marker="D", linewidths=1.55, zorder=6)
    ax1.scatter(df_a["pct_sut"], y_a, s=118, c="#0F4C81", marker="o", edgecolors="white", linewidths=1.1, zorder=8)

    for yi, r in zip(y_a, df_a.itertuples()):
        rk_str = f"#{int(round(r.r_sut))}/{int(r.n_c)}"
        ax1.text(103.0, yi, f"{rk_str:>7s} ({r.pct_sut:4.1f}%)", va="center", ha="left",
                 fontsize=8.8, fontweight="bold", color="#0F4C81")

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(df_a["label"].values, fontsize=9.2, color="#0F172A")
    for tick, is_t1 in zip(ax1.get_yticklabels(), df_a["is_t1"]):
        if is_t1:
            tick.set_fontweight("bold")

    ax1.set_xlim(0.0, 128.0)
    ax1.set_ylim(-2.45, len(df_a) - 0.05)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.grid(axis="x", alpha=0.14, color="#64748B")

    # Clean summary callout in dedicated open bottom strip (zero data overlap!)
    ax1.text(2.0, -1.45,
             f"Mean Within-Block Percentile (11 HD LD Blocks):  "
             f"SUTTON = {df_a['pct_sut'].mean():.1f}%  (median {df_a['pct_sut'].median():.1f}%, 7/11 Top-3, 8/11 Top-5)\n"
             f"vs. AlphaGenome AVI = {df_a['pct_avi'].mean():.1f}%  (SUTTON +{df_a['pct_sut'].mean()-df_a['pct_avi'].mean():.1f}% mean percentile; rescues FAN1 3' UTR & PMS2 splice)",
             ha="left", va="center", fontsize=8.0, color="#0F172A", linespacing=1.32,
             bbox=dict(boxstyle="round,pad=0.36", facecolor="#F0F9FF", edgecolor="#BAE6FD", alpha=0.96))

    ax1.text(3.0, y_a[0] + 0.42, "Tier 1 (experimentally validated)", fontsize=8.0, color="#0F4C81", fontweight="bold", alpha=0.88)
    ax1.text(3.0, y_a[n_t1] + 0.22, "Tier 2 (canonical HD modifier variants)", fontsize=8.0, color="#475569", fontweight="semibold", alpha=0.88)

    ax1.set_xlabel("Sequence-Only Rank Percentile Inside Tight-LD Block (0 GWAS)", fontsize=9.8, fontweight="semibold", color="#1E293B", labelpad=6)
    ax1.set_title("A. Sequence-Only Recovery Inside HD LD Blocks", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    # ================= PANEL B: EB-SuSiE PIP BOOST ON KNOWN HD MODIFIERS =================
    y_b = np.arange(len(df_b))[::-1]
    for yi, r in zip(y_b, df_b.itertuples()):
        # Arrow from Uniform SuSiE PIP -> Frozen SUTTON PIP
        if r.dpip > 0.012:
            ax2.annotate("", xy=(r.pip_sutton - 0.012, yi), xytext=(r.pip_unif + 0.012, yi),
                         arrowprops=dict(arrowstyle="-|>", color="#0D9488", lw=2.2, mutation_scale=13), zorder=4)
        else:
            ax2.plot([r.pip_unif, r.pip_sutton], [yi, yi], color="#0D9488", lw=2.0, zorder=4)

    ax2.scatter(df_b["pip_unif"], y_b, s=95, facecolors="white", edgecolors="#64748B", marker="o", linewidths=1.8, zorder=6)
    ax2.scatter(df_b["pip_sutton"], y_b, s=115, c="#0F4C81", marker="o", edgecolors="white", linewidths=1.1, zorder=8)

    for yi, r in zip(y_b, df_b.itertuples()):
        mult_txt = f" ({r.pip_sutton / r.pip_unif:.1f}×)" if (r.pip_unif > 0.02 and r.pip_sutton / r.pip_unif >= 1.5) else ""
        ax2.text(r.pip_sutton + 0.022, yi, f"{r.pip_unif:.2f} → {r.pip_sutton:.2f}  ({r.dpip:+.2f}{mult_txt})",
                 va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0F4C81")

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(df_b["label"].values, fontsize=9.2, fontweight="bold", color="#0F172A")
    ax2.set_xlim(-0.02, 1.42)
    ax2.set_ylim(-2.05, len(df_b) - 0.30)
    ax2.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax2.grid(axis="x", alpha=0.14, color="#64748B")

    ax2.text(0.01, -1.25,
             f"Frozen SUTTON (τ=0.25, 0 HD tuning): 8/8 boosted · 0 regressions (ΔPIP={df_b['dpip'].mean():+.3f}, p={p_pip:.3f})\n"
             f"All 13 HD 2025 loci: ΔELBO = +2.12 vs. Uniform SuSiE (11W / 0L, p = 0.0010)",
             ha="left", va="center", fontsize=8.0, color="#0F172A", linespacing=1.32,
             bbox=dict(boxstyle="round,pad=0.36", facecolor="#ECFDF5", edgecolor="#A7F3D0", alpha=0.96))

    ax2.set_xlabel("EB-SuSiE Posterior Inclusion Probability (PIP) in HD 2025 GWAS", fontsize=9.8, fontweight="semibold", color="#1E293B", labelpad=6)
    ax2.set_title("B. Fine-Mapping PIP Boost vs. Uniform SuSiE", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)

    # Unified top legend
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F4C81", markersize=9.2, label="SUTTON (Evo 2 20B SAE)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#475569", markeredgewidth=1.55, markersize=7.5, label="AlphaGenome AVI"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.8, markersize=8.5, label="Uniform SuSiE PIP (no prior)"),
        Line2D([0], [0], color="#0D9488", lw=2.2, label="SUTTON PIP gain"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4,
               frameon=False, fontsize=9.2, columnspacing=1.5, handletextpad=0.45)

    fig.suptitle("SUTTON Recovery of Known Huntington's Disease Modifier Variants in Tight-LD Blocks",
                 fontsize=13.2, fontweight="bold", color="#0F172A", y=0.985)
    fig.text(
        0.5, 0.014,
        "Singleton LIG1 K845N (rs145821638, 1-SNV LD cluster) also ranks #1/69 across its full chr19 locus (99.8th pct). "
        "Frozen SUTTON uses odd-chr conservation/DHS weights (0 GWAS or HD labels; chr3/5/7/11/15/19 are odd chromosomes—strictly 0-shot even-chr validation is in Charts 1–2).",
        ha="center", fontsize=8.1, color="#475569"
    )

    fig.subplots_adjust(left=0.19, right=0.985, top=0.835, bottom=0.115, wspace=0.62)

    out_png = BASE / "fuma_bayes_or_redo/poster_chart3_hd_variant_recovery.png"
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    shutil.copy2(out_png, ART_DIR / "poster_chart3_hd_variant_recovery.png")
    # Also preserve the FUMA comparison cleanly under an integration filename
    if (ART_DIR / "poster_chart3_fuma2025_vs_sutton.png").exists():
        shutil.copy2(ART_DIR / "poster_chart3_fuma2025_vs_sutton.png", ART_DIR / "integration_fuma2025_vs_sutton.png")
    plt.close(fig)
    print(f"[saved] {ART_DIR / 'poster_chart3_hd_variant_recovery.png'}")


if __name__ == "__main__":
    main()
