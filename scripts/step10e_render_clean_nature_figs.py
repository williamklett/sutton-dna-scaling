"""Step 10E (Local): Ultra-Clean Nature / Tufte Editorial Figures.

Renders two stripped-down, high-signal, zero-clutter publication figures:
  1. fig_enhancers_vs_easy_scaling.png (4x2 — ALL FOUR TASKS):
       Row 1: TraitGym Complex GWAS — Promoters (Easy) vs. Enhancers (Hard)
       Row 2: TraitGym Mendelian NC — Transcribed/Proximal (Easy) vs. Distal Enhancers+Introns (Hard)
       Row 3: CAGI5 Wet-Lab MPRA    — 4 Promoters (Easy) vs. 4 Enhancers (Hard)
       Row 4: GTEx v8 eQTL          — TSS-Proximal Promoters (Easy) vs. Enhancers dELS+pELS (Hard · Boundary Task)
       Design: One signature Navy for SAE/SUTTON (shape = model family), one Coral for primary standard
       readout, soft Grey for secondary readout. Zero stat boxes, zero boxed pills, direct end-of-line labels.
  2. fig_dense_probe_interference_20b.png (1x2):
       Panel A: 449 Non-Coding Disease Loci (90.9% of GWAS) — SUTTON doubles while every dense probe stalls/collapses
       Panel B: 45 Coding Disease Loci (9.1% · Positive Control) — Dense probes match SUTTON (p = 0.29–0.75)
       Design: Clean 1B -> 20B slopegraph, zero wordy text boxes, crisp direct labels, generous whitespace.
"""

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
SC_DIR = BASE / "results/scaling_law"
MT_DATA = BASE / "data/multitask_transfer"
MT_RES = SC_DIR / "multitask_transfer"
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
FIG_OUT = BASE / "results/poster_charts"
FIG_OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(BASE / "scripts"))
import step9i_eval_multifamily_scaling as s9i

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.85,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "text.color": "#0f172a",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

NAVY = "#0F4C81"
CORAL = "#D9483B"
AMBER = "#C26A1B"
SLATE = "#64748B"
LIGHT_GREY = "#94A3B8"

FAM_MARKERS = {
    "Evo 2 (Causal 1-bp)":      ("o", 62, "Evo 2 (1-bp)"),
    "NT (Masked 6-mer)":        ("s", 40, "NT-v1/v2 (6-mer)"),
    "GENERator (Causal 6-mer)": ("D", 40, "GENERator (6-mer)"),
    "Carbon (Causal 6-mer)":    ("^", 48, "Carbon (6-mer)"),
}


def fit_ols_ci(x, y, xg):
    r = stats.linregress(x, y)
    yh = r.intercept + r.slope * xg
    n = len(x)
    s_err = np.sqrt(np.sum((y - (r.intercept + r.slope * x)) ** 2) / max(n - 2, 1))
    xm = x.mean()
    sxx = np.sum((x - xm) ** 2)
    ci = stats.t.ppf(0.975, max(n - 2, 1)) * s_err * np.sqrt(1.0 / n + (xg - xm) ** 2 / max(sxx, 1e-12))
    return r, yh, ci


def ensure_gtex_columns(df):
    if "gx_enh_sae" in df.columns:
        return df
    uniq = pd.read_csv(MT_DATA / "sealed_multitask_unique_snvs.tsv", sep="\t")
    uniq["key"] = (
        uniq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + uniq["pos"].astype(int).astype(str) + ":"
        + uniq["ref"].astype(str).str.upper() + ":" + uniq["alt"].astype(str).str.upper()
    )
    u2k = dict(zip(uniq["var_uid"], uniq["key"]))
    gtex = pd.read_csv(MT_DATA / "sealed_gtex_eqtl_3854.tsv", sep="\t")
    gtex["key"] = (
        gtex["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + gtex["pos"].astype(int).astype(str) + ":"
        + gtex["ref"].astype(str).str.upper() + ":" + gtex["alt"].astype(str).str.upper()
    )
    y = gtex["label"].astype(int).values
    m_prom = (gtex["subset"] == "tss_proximal").values
    m_enh = gtex["consequence_final"].isin(["dELS", "pELS"]).values

    gx_rows = []
    for tag in df["tag"].values:
        dtag = "evo2_20b" if tag == "evo2_20b_40b" else tag
        dm = pd.read_csv(MT_RES / dtag / "multitask_scores.tsv", sep="\t")
        dm["key"] = dm["var_uid"].map(u2k)
        dm = dm.drop_duplicates("key").set_index("key")
        med_u = float(dm["u64"].median())
        dm["regDom_mag"] = np.log1p(np.expm1(dm["nc_ph03_regDom"]) * (dm["u64"] + med_u))
        sae = dm.loc[gtex["key"].values, "regDom_mag"].values
        d2 = dm.loc[gtex["key"].values, "dense_l2_w64"].values
        p_ml = MT_RES / dtag / "multitask_raw_llr.tsv"
        if p_ml.exists():
            dl = pd.read_csv(p_ml, sep="\t")
            dl["key"] = dl["var_uid"].map(u2k)
            dl = dl.drop_duplicates("key").set_index("key")
            c_abs = [c for c in dl.columns if "abs" in c.lower()][0]
            llr = dl.loc[gtex["key"].values, c_abs].values
            lp, le = roc_auc_score(y[m_prom], llr[m_prom]), roc_auc_score(y[m_enh], llr[m_enh])
        else:
            lp, le = np.nan, np.nan
        gx_rows.append({
            "gx_prom_sae": roc_auc_score(y[m_prom], sae[m_prom]),
            "gx_prom_d2":  roc_auc_score(y[m_prom], d2[m_prom]),
            "gx_prom_llr": lp,
            "gx_enh_sae":  roc_auc_score(y[m_enh], sae[m_enh]),
            "gx_enh_d2":   roc_auc_score(y[m_enh], d2[m_enh]),
            "gx_enh_llr":  le,
        })
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(gx_rows)], axis=1)
    df.to_csv(SC_DIR / "enhancers_vs_easy_scaling_summary.tsv", sep="\t", index=False)
    return df


def render_clean_enhancers_vs_easy():
    df = pd.read_csv(SC_DIR / "enhancers_vs_easy_scaling_summary.tsv", sep="\t")
    df = ensure_gtex_columns(df)
    x = df["log10_flops"].values
    xg = np.linspace(19.85, 24.45, 120)

    fig, axes = plt.subplots(4, 2, figsize=(13.4, 15.6), dpi=230)
    fig.subplots_adjust(left=0.072, right=0.862, top=0.878, bottom=0.052, wspace=0.40, hspace=0.44)

    fig.text(
        0.072, 0.968,
        "Standard gLM readouts scale on promoters and exons—but collapse on disease enhancers",
        fontfamily="Georgia", fontsize=15.5, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.072, 0.946,
        "All 4 zero-shot genomic benchmarks across 14 multi-species DNA LMs (4 architectures, 10²⁰–10²⁴ FLOPs) on held-out chromosomes.",
        fontsize=9.5, color="#475569",
    )

    # Compact minimal legend
    leg_handles = [
        plt.Line2D([0], [0], color=NAVY, lw=2.4, marker="o", markersize=6.5, markeredgecolor="white", label="SUTTON / Frozen SAE (0 task labels)"),
        plt.Line2D([0], [0], color=CORAL, lw=1.8, ls="--", marker="o", markersize=4.5, markerfacecolor="white", label="Primary standard readout"),
        plt.Line2D([0], [0], color=LIGHT_GREY, lw=0, marker="o", markersize=4.2, alpha=0.65, label="Secondary standard readout"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.067, 0.940),
               ncol=3, frameon=False, fontsize=8.4, columnspacing=1.8, handletextpad=0.6)

    # Clean minimal column headers (plain typography, crisp breathing room below legend)
    fig.text(0.072, 0.908, "EASY REGIME · Promoters & Transcribed DNA",
             fontsize=9.3, fontweight="bold", color="#475569")
    fig.text(0.515, 0.908, "HARD REGIME · Distal & Proximal Enhancers",
             fontsize=9.3, fontweight="bold", color=NAVY)

    def draw_clean_panel(ax, col_sae, col_std1, col_std2, title, subtitle, ylabel, ylim,
                         sae_name, std1_name, std2_name, ref_gpn=None, ref_enf=None,
                         gpn_right=False, sae_yoff=0.0, std1_yoff=0.0, std2_yoff=0.0,
                         highlight_ev40_drop=False):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#eef2f6", lw=0.8, zorder=0)
        ax.set_axisbelow(True)

        # Secondary standard readout (very quiet background dots + faint dotted line; NaN-safe)
        y2_all = df[col_std2].values.astype(float)
        m2 = np.isfinite(y2_all)
        r2 = stats.linregress(x[m2], y2_all[m2])
        ax.scatter(x[m2], y2_all[m2], color=LIGHT_GREY, marker="o", s=18, alpha=0.45, edgecolors="none", zorder=2)
        ax.plot(xg, r2.intercept + r2.slope * xg, color=LIGHT_GREY, lw=1.1, ls=":", alpha=0.65, zorder=2)

        # Primary standard readout (clean coral dashed line + open circles; NaN-safe)
        y1_all = df[col_std1].values.astype(float)
        m1 = np.isfinite(y1_all)
        r1 = stats.linregress(x[m1], y1_all[m1])
        yh1 = r1.intercept + r1.slope * xg
        ax.plot(xg, yh1, color=CORAL, lw=1.9, ls="--", alpha=0.90, zorder=3)
        ax.scatter(x[m1], y1_all[m1], facecolors="white", edgecolors=CORAL, marker="o", s=28, linewidths=1.25, alpha=0.90, zorder=4)

        # SUTTON / Frozen SAE (bold signature navy line + soft CI + shape-coded navy points)
        ys = df[col_sae].values.astype(float)
        rs, yhs, cis = fit_ols_ci(x, ys, xg)
        ax.fill_between(xg, yhs - cis, yhs + cis, color=NAVY, alpha=0.10, zorder=2)
        ax.plot(xg, yhs, color=NAVY, lw=2.6, zorder=5)

        for fam, (mk, sz, _) in FAM_MARKERS.items():
            sub = df[df["family"] == fam]
            is_ev = "Evo 2" in fam
            ax.scatter(
                sub["log10_flops"], sub[col_sae],
                color=NAVY if is_ev else "#3b76ad",
                marker=mk, s=sz if is_ev else sz * 0.85,
                edgecolors="white", linewidths=0.8, alpha=0.98 if is_ev else 0.78, zorder=6 if is_ev else 5,
            )

        # Optional crisp GPN-Star / Enformer reference rule
        if ref_gpn is not None:
            ax.axhline(ref_gpn, color=AMBER, lw=1.0, ls=":", alpha=0.75, zorder=1)
            ax.text(24.16 if gpn_right else 19.82, ref_gpn + 0.014 * (ylim[1] - ylim[0]),
                    f"GPN-Star-M447 ({ref_gpn:.3f}, 447-mammal alignment)",
                    fontsize=7.3, color=AMBER, fontweight="bold",
                    ha="right" if gpn_right else "left", va="bottom")
        if ref_enf is not None:
            ax.axhline(ref_enf, color=SLATE, lw=0.9, ls=":", alpha=0.65, zorder=1)
            ax.text(24.44, ref_enf + 0.014 * (ylim[1] - ylim[0]),
                    f"Enformer ({ref_enf:.3f}, supervised assays)",
                    fontsize=7.2, color=SLATE, ha="right", va="bottom")

        # Highlight Evo 2 40B -LLR crash in Panel D
        if highlight_ev40_drop:
            ev = df[df["tag"] == "evo2_20b_40b"].iloc[0]
            ax.scatter([ev["log10_flops"]], [ev[col_std1]], color=CORAL, marker="o", s=46, edgecolors="white", linewidths=0.9, zorder=7)
            ax.annotate("Evo 2 40B −LLR\ncrashes (0.572)", xy=(ev["log10_flops"], ev[col_std1]),
                        xytext=(ev["log10_flops"] - 1.05, ev[col_std1] - 0.115),
                        fontsize=7.4, fontweight="bold", color=CORAL, ha="center",
                        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))

        ev20_val = float(df[df["tag"] == "evo2_20b_40b"][col_sae].iloc[0])

        def fmt_p(p):
            if p < 1e-3: return f"p={p:.1e}"
            if p < 0.05: return f"p={p:.3f}"
            return "n.s."

        x_lbl = 24.58
        ax.text(
            x_lbl, yhs[-1] + sae_yoff,
            f"{sae_name}\nR²={rs.rvalue**2:.2f} ({fmt_p(rs.pvalue)})\nEvo 2 20B={ev20_val:.3f}",
            fontsize=7.7, fontweight="bold", color=NAVY, ha="left", va="center", linespacing=1.20,
        )
        ax.text(
            x_lbl, yh1[-1] + std1_yoff,
            f"{std1_name}\nR²={r1.rvalue**2:.2f} ({fmt_p(r1.pvalue)})",
            fontsize=7.5, fontweight="bold", color=CORAL, ha="left", va="center", linespacing=1.18,
        )
        ax.text(
            x_lbl, (r2.intercept + r2.slope * xg[-1]) + std2_yoff,
            f"{std2_name}\nR²={r2.rvalue**2:.2f} ({fmt_p(r2.pvalue)})",
            fontsize=7.2, color=SLATE, ha="left", va="center", linespacing=1.16,
        )

        ax.set_xlim(19.72, 24.52)
        ax.set_ylim(*ylim)
        ax.set_xticks([20, 21, 22, 23, 24])
        ax.set_xticklabels([r"$10^{20}$", r"$10^{21}$", r"$10^{22}$", r"$10^{23}$", r"$10^{24}$"], fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.7, fontweight="bold", color="#334155")
        ax.set_title(title, loc="left", fontsize=10.4, fontweight="bold", pad=13, color="#0f172a")
        ax.text(0.0, 1.022, subtitle, transform=ax.transAxes, fontsize=8.1, color="#64748b")

    # Row 1: TraitGym Complex GWAS
    draw_clean_panel(
        axes[0, 0], "tg_prom_sae", "tg_prom_d2", "tg_prom_llr",
        title="A. TraitGym Complex · Promoters (N = 130)",
        subtitle="Dense L2 already scales steeply alongside SUTTON",
        ylabel="AUROC", ylim=(0.42, 0.86),
        sae_name="SUTTON (SAE)", std1_name="Dense L2", std2_name="Raw absLLR",
        ref_gpn=0.775, gpn_right=True, sae_yoff=0.036, std1_yoff=-0.048, std2_yoff=-0.025,
    )
    draw_clean_panel(
        axes[0, 1], "tg_enh_sae", "tg_enh_d2", "tg_enh_llr",
        title="B. TraitGym Complex · Enhancers (N = 1,500)",
        subtitle="Dense L2 & absLLR stay flat at chance; SUTTON scales cleanly",
        ylabel="AUROC", ylim=(0.42, 0.74),
        sae_name="SUTTON (SAE)", std1_name="Dense L2", std2_name="Raw absLLR",
        ref_gpn=0.694, sae_yoff=-0.008, std1_yoff=0.012, std2_yoff=-0.012,
    )

    # Row 2: TraitGym Mendelian NC
    draw_clean_panel(
        axes[1, 0], "me_easy_sae", "me_easy_llr", "me_easy_d2",
        title="C. TraitGym Mendelian · Transcribed & Proximal (N = 1,090)",
        subtitle="UTRs, promoters, ncRNA exons: Signed −LLR already scales to 0.86",
        ylabel="AUROC", ylim=(0.38, 0.96),
        sae_name="SAE-Mag (unnorm.)", std1_name="Signed −LLR", std2_name="Dense L2",
        ref_gpn=0.911, sae_yoff=-0.036, std1_yoff=0.052, std2_yoff=-0.072,
    )
    draw_clean_panel(
        axes[1, 1], "me_enh_sae", "me_enh_llr", "me_enh_d2",
        title="D. TraitGym Mendelian · Distal Enhancers & Introns (N = 150)",
        subtitle="Evo 2 40B −LLR drops to 0.57; 20B SAE-Mag hits 0.874 (SUTTON 0.788)",
        ylabel="AUROC", ylim=(0.38, 0.96),
        sae_name="SAE-Mag (unnorm.)", std1_name="Signed −LLR", std2_name="Dense L2",
        ref_gpn=0.899, ref_enf=0.673, sae_yoff=0.005, std1_yoff=-0.032, std2_yoff=0.032,
        highlight_ev40_drop=True,
    )

    # Row 3: CAGI5 Wet-Lab MPRA
    draw_clean_panel(
        axes[2, 0], "mp_prom_sae", "mp_prom_d2", "mp_prom_llr",
        title="E. CAGI5 Wet-Lab MPRA · 4 Promoters (N = 782)",
        subtitle="Known active promoters: Dense L2 scales alongside SAE-Mag & SUTTON",
        ylabel="Mean Spearman ρ", ylim=(-0.09, 0.39),
        sae_name="SAE-Mag (unnorm.)", std1_name="Dense L2", std2_name="Raw absLLR",
        sae_yoff=-0.038, std1_yoff=0.036, std2_yoff=0.00,
    )
    draw_clean_panel(
        axes[2, 1], "mp_enh_sae", "mp_enh_d2", "mp_enh_llr",
        title="F. CAGI5 Wet-Lab MPRA · 4 Enhancers (N = 1,167)",
        subtitle="Within active tiles: Dense L2 loses scaling; SAE-Mag scales (R² = 0.63)",
        ylabel="Mean Spearman ρ", ylim=(-0.09, 0.39),
        sae_name="SAE-Mag (unnorm.)", std1_name="Dense L2", std2_name="Raw absLLR",
        sae_yoff=0.038, std1_yoff=-0.038, std2_yoff=0.00,
    )

    # Row 4: GTEx v8 Fine-Mapped eQTLs (Honest Boundary Task)
    draw_clean_panel(
        axes[3, 0], "gx_prom_sae", "gx_prom_d2", "gx_prom_llr",
        title="G. GTEx v8 eQTL · TSS-Proximal Promoters (N = 392)",
        subtitle="Common eQTL boundary: Evo 2 SAE-Mag 0.554 / SUTTON 0.539; Dense L2 0.51",
        ylabel="AUROC", ylim=(0.43, 0.63),
        sae_name="SAE-Mag (unnorm.)", std1_name="Dense L2", std2_name="Raw absLLR",
        sae_yoff=0.014, std1_yoff=0.015, std2_yoff=-0.018,
    )
    draw_clean_panel(
        axes[3, 1], "gx_enh_sae", "gx_enh_d2", "gx_enh_llr",
        title="H. GTEx v8 eQTL · Enhancers dELS + pELS (N = 1,116)",
        subtitle="Both SAE-Mag (0.575) & Dense L2 (0.580) hit ~0.58 evolutionary ceiling",
        ylabel="AUROC", ylim=(0.43, 0.63),
        sae_name="SAE-Mag (unnorm.)", std1_name="Dense L2", std2_name="Raw absLLR",
        sae_yoff=0.016, std1_yoff=-0.018, std2_yoff=-0.004,
    )

    axes[3, 0].set_xlabel("Pretraining compute, C ≈ 6ND (FLOPs)", fontsize=9.2, fontweight="bold", color="#334155")
    axes[3, 1].set_xlabel("Pretraining compute, C ≈ 6ND (FLOPs)", fontsize=9.2, fontweight="bold", color="#334155")

    fig.text(
        0.072, 0.008,
        "Marker shapes (SAE): circle = Evo 2 (1-bp, dark navy) · square = NT-v1/v2 · diamond = GENERator · triangle = Carbon.  Shaded bands = 95% OLS CI across 14 multi-species models.\n"
        "MPRA/GTEx LLR: n = 13 (Evo 2 40B block 19 truncates before LM head; TraitGym uses official 40B LLR).  Exact normalized SUTTON also scales on Mendelian Enh+Int (R²=0.34, p=0.027), MPRA Prom (R²=0.49), & GTEx Prom (R²=0.35).",
        fontsize=7.35, color="#64748b", linespacing=1.35,
    )

    out1 = ART_DIR / "fig_enhancers_vs_easy_scaling.png"
    out2 = FIG_OUT / "fig_enhancers_vs_easy_scaling.png"
    fig.savefig(out1, dpi=230)
    shutil.copy2(out1, out2)
    plt.close(fig)
    print("Saved clean 4x2:", out1)


def render_clean_dense_probe_slopegraph():
    df_p500 = pd.read_csv(SC_DIR / "dense_probe_control/dense_probe_p500_summary.tsv", sep="\t")
    lu = df_p500.set_index("prior")
    df_mlp = pd.read_csv(SC_DIR / "mlp_probe_control/mlp_probe_p500_summary.tsv", sep="\t")
    lm = df_mlp.set_index("prior")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.9), dpi=240)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.775, bottom=0.14, wspace=0.16)

    fig.text(
        0.075, 0.922,
        "Linear and nonlinear dense probes match SAEs on coding exons—but stall or collapse on non-coding GWAS",
        fontfamily="Georgia", fontsize=13.5, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.075, 0.872,
        "494 prospective tight-LD disease loci (29 diseases, 5-fold LODO EB-SuSiE, Evo 2 1B to 20B). Identical odd-chr supervision; zero GWAS labels.",
        fontsize=9.1, color="#475569",
    )

    # 7 clean methods: SUTTON + 2 best nonlinear MLPs (Static + Perturb) + 3 linear probes + Dense L2
    series = [
        ("SUTTON (65K SAE)",       lu, "Evo 2 1B — SUTTON (65K SAE)",       "Evo 2 20B — SUTTON (65K SAE)",       "elbo_nc",  "elbo_cd",  NAVY,      3.4, "o", "-",  8.5, 8),
        ("MLP-2048 Static (Ref)",  lm, "Evo 2 1B — mlp2048 static (OR)",    "Evo 2 20B — mlp2048 static (OR)",    "elbo_nc449","elbo_cd45","#7c3aed",2.1, "P", "--", 6.5, 6),
        ("Linear Static (Ref)",    lu, "Evo 2 1B — DP_static (OR-gate)",    "Evo 2 20B — DP_static (OR-gate)",    "elbo_nc",  "elbo_cd",  "#475569", 1.9, "s", "-",  5.8, 4),
        ("MLP-2048 Δout (Ref–Alt)",lm, "Evo 2 1B — mlp2048 dout_norm (OR)", "Evo 2 20B — mlp2048 dout_norm (OR)", "elbo_nc449","elbo_cd45","#0284c7",2.1, "v", "--", 6.2, 6),
        ("Linear 12D (orth. CDS)", lu, "Evo 2 1B — DP2_sub12_ph (OR-gate)", "Evo 2 20B — DP2_sub12_ph (OR-gate)", "elbo_nc",  "elbo_cd",  AMBER,     1.9, "D", "-",  5.8, 4),
        ("Linear 1D (Δh)",         lu, "Evo 2 1B — DP1_lin (OR-gate)",      "Evo 2 20B — DP1_lin (OR-gate)",      "elbo_nc",  "elbo_cd",  CORAL,     2.1, "^", "-",  6.2, 5),
        ("Dense L2 (no probe)",    lu, "Evo 2 1B — Dense L2 (no probe)",    "Evo 2 20B — Dense L2 (no probe)",    "elbo_nc",  "elbo_cd",  LIGHT_GREY,1.2, "o", ":",  4.0, 2),
    ]

    # --- Panel A: 449 Non-Coding Loci ---
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#eef2f6", lw=0.8, zorder=0)
    ax1.axhline(0, color="#94a3b8", lw=0.9, zorder=1)
    ax1.axhspan(-6.5, 0, color="#fef2f2", alpha=0.50, zorder=0)

    ax1.axhline(19.26, color="#0f766e", lw=0.95, ls=":", alpha=0.75, zorder=1)
    ax1.text(-0.20, 19.9, "PolyFun BLF NC (+19.3)", fontsize=7.4, color="#0f766e", fontweight="bold", ha="left")
    ax1.axhline(16.47, color="#9333ea", lw=0.90, ls=":", alpha=0.55, zorder=1)
    ax1.text(-0.20, 17.0, "AlphaGenome AVI NC (+16.5)", fontsize=7.4, color="#9333ea", ha="left")

    nc_labels = {
        "SUTTON (65K SAE)":        ("SUTTON (65K SAE)  +19.5", 19.6),
        "MLP-2048 Static (Ref)":   ("MLP-2048 Static  +14.2  (p = 0.069)", 14.3),
        "Linear Static (Ref)":     ("Linear Static  +9.4  (p = 0.003)", 10.6),
        "MLP-2048 Δout (Ref–Alt)": ("MLP-2048 Δout  +8.7  (p = 6e-4)", 7.7),
        "Linear 12D (orth. CDS)":  ("Linear 12D (orth. CDS)  +3.4  (p = 2e-4)", 3.5),
        "Dense L2 (no probe)":     ("Dense L2  0.0  (p = 0.003)", 0.4),
        "Linear 1D (Δh)":          ("Linear 1D (Δh)  −3.6  (p < 1e-4)", -3.6),
    }
    nc_ly = {
        "MLP-2048 Static (Ref)": 11.7,
        "SUTTON (65K SAE)": 9.6,
        "Linear Static (Ref)": 7.6,
        "Linear 12D (orth. CDS)": 5.2,
        "Linear 1D (Δh)": 2.1,
        "Dense L2 (no probe)": -0.2,
        "MLP-2048 Δout (Ref–Alt)": -2.4,
    }

    for name, tbl, k1, k2, cnc, ccd, col, lw, mk, ls, ms, zo in series:
        y1, y2 = float(tbl.loc[k1, cnc]), float(tbl.loc[k2, cnc])
        ax1.plot([0, 1], [y1, y2], color=col, lw=lw, ls=ls, marker=mk, markersize=ms,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=zo)
        tcol = SLATE if "Dense L2" in name else col
        ax1.text(-0.05, nc_ly[name], f"{y1:+.1f}", ha="right", va="center",
                 fontsize=7.9, fontweight="bold" if "SUTTON" in name else "normal", color=tcol)
        rtxt, ry = nc_labels[name]
        if abs(ry - y2) > 0.7 and "Dense L2" not in name:
            ax1.plot([1.02, 1.05], [y2, ry], color=col, lw=0.65, alpha=0.55)
        ax1.text(1.06, ry, rtxt, ha="left", va="center",
                 fontsize=8.2 if "SUTTON" in name else 7.6,
                 fontweight="bold" if name in ("SUTTON (65K SAE)", "Linear 1D (Δh)", "MLP-2048 Δout (Ref–Alt)") else "normal",
                 color=tcol,
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88) if "SUTTON" in name else None,
                 zorder=9)

    ax1.set_xlim(-0.24, 2.26)
    ax1.set_ylim(-6.5, 22.8)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Evo 2 1B\n(d = 1,920)", "Evo 2 20B*\n(d = 8,192)"], fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("5-Fold LODO EB-SuSiE ΔELBO (nats)", fontsize=9.4, fontweight="bold", color="#334155")
    ax1.set_title("A. 449 Non-Coding Loci (90.9% of GWAS)", loc="left", fontsize=11.0, fontweight="bold", pad=14)
    ax1.text(0.0, 1.02, "SUTTON doubles (+9.2 to +19.5); dense linear & MLP probes stall or drop", transform=ax1.transAxes, fontsize=8.0, color="#64748b")

    # --- Panel B: 45 Coding Loci (Positive Control) ---
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#eef2f6", lw=0.8, zorder=0)
    ax2.axhline(0, color="#94a3b8", lw=0.9, zorder=1)

    ax2.axhline(27.53, color="#9333ea", lw=0.90, ls=":", alpha=0.55, zorder=1)
    ax2.text(-0.20, 28.05, "AlphaGenome AVI CD (+27.5)", fontsize=7.4, color="#9333ea", ha="left")
    ax2.axhline(23.33, color="#0f766e", lw=0.95, ls=":", alpha=0.70, zorder=1)
    ax2.text(-0.20, 23.95, "PolyFun BLF CD (+23.3)", fontsize=7.4, color="#0f766e", fontweight="bold", ha="left")

    cd_labels = {
        "Linear 12D (orth. CDS)":  ("Linear 12D  +24.2  (n.s.)", 27.1),
        "Linear Static (Ref)":     ("Linear Static  +24.0  (n.s.)", 24.8),
        "Linear 1D (Δh)":          ("Linear 1D  +23.3  (n.s.)", 22.5),
        "MLP-2048 Δout (Ref–Alt)": ("MLP-2048 Δout  +23.3  (n.s.)", 20.2),
        "SUTTON (65K SAE)":        ("SUTTON (65K SAE)  +22.9", 17.8),
        "MLP-2048 Static (Ref)":   ("MLP-2048 Static  +22.2  (n.s.)", 15.5),
        "Dense L2 (no probe)":     ("Dense L2  0.0", 0.65),
    }
    cd_ly = {
        "Linear Static (Ref)": 22.4,
        "MLP-2048 Static (Ref)": 20.6,
        "Linear 12D (orth. CDS)": 18.8,
        "Linear 1D (Δh)": 16.9,
        "SUTTON (65K SAE)": 14.9,
        "MLP-2048 Δout (Ref–Alt)": 12.6,
        "Dense L2 (no probe)": 0.4,
    }

    for name, tbl, k1, k2, cnc, ccd, col, lw, mk, ls, ms, zo in series:
        y1, y2 = float(tbl.loc[k1, ccd]), float(tbl.loc[k2, ccd])
        ax2.plot([0, 1], [y1, y2], color=col, lw=lw, ls=ls, marker=mk, markersize=ms,
                 markeredgecolor="white", markeredgewidth=0.9, zorder=zo)
        tcol = SLATE if "Dense L2" in name else col
        ax2.text(-0.05, cd_ly[name], f"{y1:+.1f}", ha="right", va="center",
                 fontsize=7.9, fontweight="bold" if "SUTTON" in name else "normal", color=tcol)
        rtxt, ry = cd_labels[name]
        if abs(ry - y2) > 0.7 and "Dense L2" not in name:
            ax2.plot([1.02, 1.05], [y2, ry], color=col, lw=0.65, alpha=0.55)
        ax2.text(1.06, ry, rtxt, ha="left", va="center",
                 fontsize=8.2 if "SUTTON" in name else 7.6,
                 fontweight="bold" if "SUTTON" in name else "normal", color=tcol,
                 zorder=9)

    ax2.set_xlim(-0.24, 2.22)
    ax2.set_ylim(-2.5, 30.2)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Evo 2 1B\n(d = 1,920)", "Evo 2 20B*\n(d = 8,192)"], fontsize=9.2, fontweight="bold")
    ax2.set_title("B. 45 Coding Loci (9.1% · Positive Control)", loc="left", fontsize=11.0, fontweight="bold", pad=14)
    ax2.text(0.0, 1.02, "Every linear & nonlinear probe scales cleanly & ties SUTTON (all n.s.)", transform=ax2.transAxes, fontsize=8.0, color="#64748b")

    fig.text(
        0.075, 0.012,
        "*Evo 2 20B = block 19 half-depth trunk of Evo 2 40B.  All probes use matched odd-chr supervision + background-shift normalization.\n"
        "At 20B, SUTTON beats all 14/14 nonlinear MLP variants on 449 non-coding loci (Res-MLP Static: +11.6 to +11.7, p = 0.011; MLP-2048 Δout: p = 6e-4).",
        fontsize=7.35, color="#64748b", linespacing=1.35,
    )

    out1 = ART_DIR / "fig_dense_probe_interference_20b.png"
    out2 = FIG_OUT / "fig_dense_probe_interference_20b.png"
    fig.savefig(out1, dpi=240)
    shutil.copy2(out1, out2)
    plt.close(fig)
    print("Saved clean slopegraph:", out1)


if __name__ == "__main__":
    render_clean_enhancers_vs_easy()
    render_clean_dense_probe_slopegraph()
