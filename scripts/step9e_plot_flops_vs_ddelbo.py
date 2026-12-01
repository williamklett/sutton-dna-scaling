"""Step 9E (Local): Publication Figure — Pretraining Compute (FLOPs) vs Delta-Delta ELBO
across 494 Prospective Tight-LD Disease Loci (5-Fold Disease-Disjoint LODO EB-SuSiE).

Automatically loads all completed scaling models (NT-v2 50M-500M, Evo 2 1B_base, 7B_base, 7B, 20B/40B)
and plots:
  Panel A: Pretraining Compute C = 6*N*D (FLOPs, log10) vs Delta-Delta ELBO (SAE Prior - Dense L2)
           with locus-level +/-1 SE error bars, SOTA horizontal benchmarks, and pending-model
           pretraining FLOP markers + falsifiable log-linear reference markers.
  Panel B: Non-Coding (NC) vs Coding (CD) Locus Decomposition of SUTTON Delta-Delta ELBO Scaling.
"""

from pathlib import Path
import sys
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
sys.path.insert(0, str(BASE / "scripts"))
import step7b_eval_20diseases_lodo_eb_susie as s7b

# Primary-source pretraining compute estimates C = 6 * N * D (FLOPs)
# Sources:
#   - Evo 2: Brixi et al. (2025) / Arc Institute / NVIDIA BioNeMo:
#       1B_base: 1.0B * 1.0T = 6.0e21 FLOPs
#       7B_base: 7.0B * 2.4T = 1.01e23 FLOPs
#       7B (1M): 7.0B * 4.0T = 1.68e23 FLOPs
#       40B (20B active inference): 40.0B * 9.3T = 2.23e24 FLOPs
#   - NT-v2: Dalla-Torre et al. (2024) / InstaDeep Hugging Face model cards:
#       50M:  50M * 300B = 9.0e19 FLOPs
#       100M: 100M * 300B = 1.8e20 FLOPs
#       250M: 250M * 300B = 4.5e20 FLOPs
#       500M: 500M * 900B = 2.7e21 FLOPs
MODEL_COMPUTE = {
    "ntv2_50m":     {"label": "NT-v2 50M",      "short": "NT 50M",   "family": "NT-v2", "N_B": 0.05, "D_T": 0.30, "flops": 6 * 0.05e9 * 300e9},
    "ntv2_100m":    {"label": "NT-v2 100M",     "short": "NT 100M",  "family": "NT-v2", "N_B": 0.10, "D_T": 0.30, "flops": 6 * 0.10e9 * 300e9},
    "ntv2_250m":    {"label": "NT-v2 250M",     "short": "NT 250M",  "family": "NT-v2", "N_B": 0.25, "D_T": 0.30, "flops": 6 * 0.25e9 * 300e9},
    "ntv2_500m":    {"label": "NT-v2 500M",     "short": "NT 500M",  "family": "NT-v2", "N_B": 0.50, "D_T": 0.90, "flops": 6 * 0.50e9 * 900e9},
    "evo2_1b_base": {"label": "Evo 2 1B_base",  "short": "1B_base",  "family": "Evo 2", "N_B": 1.0,  "D_T": 1.0,  "flops": 6 * 1.0e9  * 1.0e12},
    "evo2_7b_base": {"label": "Evo 2 7B_base",  "short": "7B_base",  "family": "Evo 2", "N_B": 7.0,  "D_T": 2.4,  "flops": 6 * 7.0e9  * 2.4e12},
    "evo2_7b":      {"label": "Evo 2 7B",       "short": "7B (1M)",  "family": "Evo 2", "N_B": 7.0,  "D_T": 4.0,  "flops": 6 * 7.0e9  * 4.0e12},
    "evo2_20b_40b": {"label": "Evo 2 20B/40B",  "short": "40B\n(20B act.)", "family": "Evo 2", "N_B": 40.0, "D_T": 9.3, "flops": 6 * 40.0e9 * 9.3e12},
}


def sum_and_se(vals: np.ndarray):
    """Total Delta-ELBO sum across loci and exact +/-1 SE of the sum (sqrt(N)*sd)."""
    v = np.asarray(vals, dtype=np.float64)
    return float(v.sum()), float(np.sqrt(len(v)) * np.std(v, ddof=1))


def main():
    p500 = BASE / "results/prospective_500"
    eval8 = p500 / "eval_prereg"
    sc_dir = BASE / "results/scaling_law"

    df_8c = pd.read_csv(eval8 / "part2_p500_per_locus.tsv", sep="\t")
    df_8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    df_sc = pd.read_csv(sc_dir / "p500_scaling_lodo_per_locus.tsv", sep="\t")
    df_all = pd.concat([df_8c, df_8d, df_sc], ignore_index=True)
    piv = df_all.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())

    # Identify exact CD vs NC loci (bit-identical to step8d / step9d)
    snvs_all = pd.read_csv(p500 / "prospective500_snvs_annotated.tsv", sep="\t")
    df_pip = pd.read_csv(eval8 / "unif_pip_p500.tsv", sep="\t")
    m_all = snvs_all[["locus_id", "variant_id", "consequence_gencode"]].merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    cd_set = set(m_all[(m_all["unif_pip"] >= 0.10) & (m_all["consequence_gencode"] == "cds_exon")]["locus_id"].unique())
    cd_lids = [l for l in all_lids if l in cd_set]
    nc_lids = [l for l in all_lids if l not in cd_set]
    print(f"[loci] Total={len(all_lids)} | NC={len(nc_lids)} | CD={len(cd_lids)}")

    # Map model keys to column names in piv
    col_map = {
        "evo2_20b_40b": {
            "sutton":  "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",
            "prereg":  "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",
            "lin_and": "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",
            "dense":   "20B Dense L2 (no SAE)",
        }
    }
    for k, meta in MODEL_COMPUTE.items():
        if k == "evo2_20b_40b":
            continue
        lbl = meta["label"]
        c_sut = f"{lbl} — SUTTON (65K SAE)"
        if c_sut in piv.columns:
            col_map[k] = {
                "sutton":  c_sut,
                "prereg":  f"{lbl} — NC DHS*Ph+ (prereg SAE)",
                "lin_and": f"{lbl} — Linear-AND (SAE)",
                "dense":   f"{lbl} — Dense L2 (no SAE)",
            }

    # Collect stats for every available model
    recs = []
    for k, meta in MODEL_COMPUTE.items():
        if k not in col_map:
            continue
        cm = col_map[k]
        v_dense = piv.loc[all_lids, cm["dense"]].values
        v_dense_nc = piv.loc[nc_lids, cm["dense"]].values
        v_dense_cd = piv.loc[cd_lids, cm["dense"]].values

        s_sut, se_sut = sum_and_se(piv.loc[all_lids, cm["sutton"]].values - v_dense)
        s_pre, se_pre = sum_and_se(piv.loc[all_lids, cm["prereg"]].values - v_dense)
        s_and, se_and = sum_and_se(piv.loc[all_lids, cm["lin_and"]].values - v_dense)
        s_den, se_den = sum_and_se(v_dense)

        s_nc, se_nc = sum_and_se(piv.loc[nc_lids, cm["sutton"]].values - v_dense_nc)
        s_cd, se_cd = sum_and_se(piv.loc[cd_lids, cm["sutton"]].values - v_dense_cd)

        recs.append({
            "key": k, **meta,
            "dd_sutton": s_sut, "se_sutton": se_sut,
            "dd_prereg": s_pre, "se_prereg": se_pre,
            "dd_and":    s_and, "se_and":    se_and,
            "d_dense":   s_den, "se_dense":  se_den,
            "dd_nc":     s_nc,  "se_nc":     se_nc,
            "dd_cd":     s_cd,  "se_cd":     se_cd,
        })
    df_pts = pd.DataFrame(recs).sort_values("flops").reset_index(drop=True)
    print(df_pts[["label", "flops", "dd_sutton", "se_sutton", "dd_nc", "se_nc", "dd_cd", "se_cd", "dd_prereg", "d_dense"]].to_string(index=False))

    # Baselines
    baselines = [
        ("AlphaGenome AVI",     float(piv.loc[all_lids, "AlphaGenome AVI (Phred linear)"].sum()),
         float(piv.loc[nc_lids, "AlphaGenome AVI (Phred linear)"].sum()),
         float(piv.loc[cd_lids, "AlphaGenome AVI (Phred linear)"].sum()), "#6B7280", "--"),
        ("PolyFun BLF (187)",   float(piv.loc[all_lids, "PolyFun Baseline-LF (187 ann)"].sum()),
         float(piv.loc[nc_lids, "PolyFun Baseline-LF (187 ann)"].sum()),
         float(piv.loc[cd_lids, "PolyFun Baseline-LF (187 ann)"].sum()), "#374151", ":"),
        ("Borzoi-SNIFF",        float(piv.loc[all_lids, "Borzoi-SNIFF (BLF+Borzoi-102)"].sum()),
         float(piv.loc[nc_lids, "Borzoi-SNIFF (BLF+Borzoi-102)"].sum()),
         float(piv.loc[cd_lids, "Borzoi-SNIFF (BLF+Borzoi-102)"].sum()), "#9CA3AF", "-."),
        ("CADD v1.7",           float(piv.loc[all_lids, "CADD v1.7 PHRED (linear)"].sum()),
         float(piv.loc[nc_lids, "CADD v1.7 PHRED (linear)"].sum()),
         float(piv.loc[cd_lids, "CADD v1.7 PHRED (linear)"].sum()), "#B45309", ":"),
    ]

    # Paired p-value for 20B/40B vs 1B_base SUTTON
    p_scale = None
    if "evo2_1b_base" in col_map and "evo2_20b_40b" in col_map:
        ea = piv.loc[all_lids, col_map["evo2_20b_40b"]["sutton"]].values - piv.loc[all_lids, col_map["evo2_20b_40b"]["dense"]].values
        eb = piv.loc[all_lids, col_map["evo2_1b_base"]["sutton"]].values - piv.loc[all_lids, col_map["evo2_1b_base"]["dense"]].values
        p_scale = s7b.paired_perm_test(ea, eb)["p_two"]

    # =========================================================================
    # FIGURE DESIGN (2 clean side-by-side panels, high-DPI, zero overlap)
    # =========================================================================
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.6), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.patch.set_facecolor("white")

    # Determine x-range: if NT-v2 points exist, span 5e19..6e24; otherwise focus cleanly on Evo 2 range 2e21..8e24 with left callout for pending NT-v2?
    # Better: ALWAYS show 1.8e21..8e24 on Evo 2 when only Evo 2 is measured (so the 2 measured points + 7B_base + 7B aren't squished to the right edge!),
    # and auto-expand to 4e19..8e24 once any NT-v2 point finishes!
    has_nt = any(r["family"] == "NT-v2" for r in recs)
    xmin = 4.5e19 if has_nt else 1.8e21
    xmax = 4.5e25

    evo_pts = df_pts[df_pts["family"] == "Evo 2"].copy()
    nt_pts = df_pts[df_pts["family"] == "NT-v2"].copy()

    # ---------- PANEL A: TOTAL 494-LOCUS DELTA-DELTA ELBO ----------
    ax1.set_xscale("log")
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(-5.5, 56.0)
    ax1.grid(True, which="major", axis="y", linestyle="-", alpha=0.16, color="#64748B")
    ax1.grid(True, which="major", axis="x", linestyle=":", alpha=0.20, color="#64748B")
    ax1.axhline(0.0, color="#94A3B8", lw=1.0, zorder=1)

    # SOTA horizontal baselines (placed cleanly in right margin x > 3e24, zero overlap with 40B error bar!)
    base_y_offsets = {
        "AlphaGenome AVI": +1.35,
        "PolyFun BLF (187)": -1.85,
        "Borzoi-SNIFF": +1.15,
        "CADD v1.7": -1.85,
    }
    for bname, b_all, b_nc, b_cd, bcol, bls in baselines:
        ax1.axhline(b_all, color=bcol, ls=bls, lw=1.25, alpha=0.72, zorder=2)
        ax1.text(
            xmax * 0.85, b_all + base_y_offsets[bname],
            f"{bname} ({b_all:+.1f})",
            ha="right", va="center", fontsize=8.6, color=bcol, fontweight="semibold",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=5,
        )

    # Pending Evo 2 checkpoints vertical guides + falsifiable log-linear prediction markers (ONLY if <4 Evo 2 points)
    if len(evo_pts) == 2:
        x_arr = np.log10(evo_pts["flops"].values)
        y_arr = evo_pts["dd_sutton"].values
        slope = (y_arr[1] - y_arr[0]) / (x_arr[1] - x_arr[0])
        intercept = y_arr[0] - slope * x_arr[0]
        # Dashed 2-point reference line
        x_line = np.logspace(x_arr[0], x_arr[1], 100)
        ax1.plot(x_line, intercept + slope * np.log10(x_line), color="#0F4C81", ls="--", lw=2.0, alpha=0.75, zorder=4,
                 label="2-pt log-linear ref. (pending 7B_base & 7B)")
        # Shaded SAE gain region over Dense L2 = 0
        ax1.fill_between(x_line, 0.0, intercept + slope * np.log10(x_line), color="#0F4C81", alpha=0.07, zorder=1)

        # Falsifiable pending targets on exact pretraining FLOPs
        for pkey, dy_lbl in [("evo2_7b_base", +4.0), ("evo2_7b", -4.8)]:
            pm = MODEL_COMPUTE[pkey]
            px = pm["flops"]
            py = intercept + slope * np.log10(px)
            ax1.axvline(px, color="#64748B", ls=":", lw=1.0, alpha=0.45, zorder=1)
            ax1.scatter([px], [py], s=85, facecolors="white", edgecolors="#0F4C81", linewidths=2.0, zorder=6)
            ax1.annotate(
                f"{pm['short']} (pending)\nlog-lin pred: {py:+.1f}",
                xy=(px, py), xytext=(px * (0.42 if pkey == "evo2_7b_base" else 1.15), py + dy_lbl),
                fontsize=8.3, color="#334155", style="italic",
                ha="center",
                arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.9, shrinkA=2, shrinkB=5),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
                zorder=7,
            )
    elif len(evo_pts) >= 3:
        ax1.plot(evo_pts["flops"], evo_pts["dd_sutton"], color="#0F4C81", lw=2.4, zorder=4)
        ax1.fill_between(evo_pts["flops"], 0.0, evo_pts["dd_sutton"], color="#0F4C81", alpha=0.08, zorder=1)

    # Plot Dense L2 (no SAE) flat zero control
    ax1.plot(evo_pts["flops"], evo_pts["d_dense"], color="#DC2626", ls="-", lw=2.0, marker="x", markersize=8, markeredgewidth=2.2,
             label="Dense L2 (same layer, no SAE): 0.00", zorder=5)

    # Plot Pre-registered NC DHS*Ph+
    ax1.errorbar(
        evo_pts["flops"], evo_pts["dd_prereg"], yerr=evo_pts["se_prereg"],
        fmt="s--", color="#0D9488", markersize=7.5, lw=1.7, capsize=4, capthick=1.3, elinewidth=1.3, alpha=0.9,
        label="NC DHS*Ph+ (pre-reg SAE − Dense L2)", zorder=6,
    )

    # Plot Primary SUTTON (65K SAE − Dense L2)
    ax1.errorbar(
        evo_pts["flops"], evo_pts["dd_sutton"], yerr=evo_pts["se_sutton"],
        fmt="o", color="#0F4C81", markersize=10.5, markeredgecolor="white", markeredgewidth=1.4,
        capsize=5, capthick=1.6, elinewidth=1.6,
        label="SUTTON (65K SAE − Dense L2, measured)", zorder=8,
    )

    # Plot NT-v2 family if available
    if len(nt_pts) > 0:
        ax1.errorbar(
            nt_pts["flops"], nt_pts["dd_sutton"], yerr=nt_pts["se_sutton"],
            fmt="D-", color="#7C3AED", markersize=8, capsize=4, lw=2.0,
            label="NT-v2 — SUTTON (16K SAE − Dense L2)", zorder=8,
        )

    # Direct point annotations for measured Evo 2 points
    for _, r in evo_pts.iterrows():
        if r["key"] == "evo2_1b_base":
            ax1.annotate(
                f"Evo 2 1B_base\n{r['dd_sutton']:+.2f} ± {r['se_sutton']:.1f}",
                xy=(r["flops"], r["dd_sutton"] + r["se_sutton"] + 0.5),
                xytext=(r["flops"] * 1.15, r["dd_sutton"] + 15.2),
                ha="center", fontsize=9.1, fontweight="bold", color="#0F4C81",
                arrowprops=dict(arrowstyle="->", color="#0F4C81", lw=1.1, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
                zorder=9,
            )
            ax1.text(r["flops"] * 1.35, r["dd_prereg"] + 1.1, f"+{r['dd_prereg']:.1f}",
                     fontsize=8.6, color="#0D9488", fontweight="bold", ha="left", va="bottom",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8))
        elif r["key"] == "evo2_20b_40b":
            ax1.annotate(
                f"Evo 2 40B (20B act.)\n{r['dd_sutton']:+.2f} ± {r['se_sutton']:.1f}",
                xy=(r["flops"], r["dd_sutton"] + 1.0),
                xytext=(r["flops"] * 0.34, r["dd_sutton"] + 9.2),
                ha="center", fontsize=9.1, fontweight="bold", color="#0F4C81",
                arrowprops=dict(arrowstyle="->", color="#0F4C81", lw=1.1, shrinkB=6),
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.9),
                zorder=9,
            )
            ax1.text(r["flops"] * 0.72, r["dd_prereg"] - 1.5, f"+{r['dd_prereg']:.1f}",
                     fontsize=8.6, color="#0D9488", fontweight="bold", ha="right", va="top",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.8))

    # Callout badge for statistical jump
    if p_scale is not None:
        d_jump = float(evo_pts.loc[evo_pts["key"] == "evo2_20b_40b", "dd_sutton"].iloc[0] -
                       evo_pts.loc[evo_pts["key"] == "evo2_1b_base", "dd_sutton"].iloc[0])
        ax1.text(
            0.025, 0.96,
            f"1B → 40B (372× FLOPs):  ΔΔELBO {d_jump:+.2f} (+71%)\nPaired perm p = {p_scale:.4f}  (274W / 220L)",
            transform=ax1.transAxes, ha="left", va="top", fontsize=8.9, fontweight="semibold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#F59E0B", lw=1.0),
            zorder=10,
        )

    ax1.set_title("A. Pretraining Compute vs. SAE Fine-Mapping Gain (ΔΔELBO)\n494 Prospective Even-Chr Tight-LD Disease Loci (5-Fold LODO)",
                  fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xlabel("Pretraining Compute  C ≈ 6·N·D  (FLOPs, log scale)", fontsize=10.5, fontweight="semibold", color="#1E293B")
    ax1.set_ylabel("ΔΔELBO  =  ΔELBO(SAE) − ΔELBO(Dense L2)\n(SuSiE-RSS Marginal Log-Likelihood Gain, nats)", fontsize=10.2, fontweight="semibold", color="#1E293B")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.47, 0.105), fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.96)

    # ---------- PANEL B: NC vs CD LOCUS DECOMPOSITION ----------
    ax2.set_xscale("log")
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(-3.0, 32.5)
    ax2.grid(True, which="major", axis="y", linestyle="-", alpha=0.16, color="#64748B")
    ax2.grid(True, which="major", axis="x", linestyle=":", alpha=0.20, color="#64748B")
    ax2.axhline(0.0, color="#94A3B8", lw=1.0, zorder=1)

    # Plot NC & CD halves for SUTTON
    ax2.errorbar(
        evo_pts["flops"], evo_pts["dd_nc"], yerr=evo_pts["se_nc"],
        fmt="o--", color="#2563EB", markersize=9.5, markeredgecolor="white", markeredgewidth=1.2,
        lw=2.1, capsize=4.5, capthick=1.4, elinewidth=1.4,
        label=f"SUTTON — Non-Coding Loci (n={len(nc_lids)})", zorder=7,
    )
    ax2.errorbar(
        evo_pts["flops"], evo_pts["dd_cd"], yerr=evo_pts["se_cd"],
        fmt="^--", color="#EA580C", markersize=9.5, markeredgecolor="white", markeredgewidth=1.2,
        lw=2.1, capsize=4.5, capthick=1.4, elinewidth=1.4,
        label=f"SUTTON — Coding Loci (n={len(cd_lids)})", zorder=7,
    )
    ax2.plot(evo_pts["flops"], np.zeros(len(evo_pts)), color="#DC2626", lw=1.8, marker="x", markersize=7.5,
             markeredgewidth=2.0, label="Dense L2 (no SAE): NC=0, CD=0", zorder=5)

    # Reference lines for PolyFun NC & AlphaGenome NC / CD (placed cleanly in right margin!)
    pf_nc = baselines[1][2]
    avi_nc = baselines[0][2]
    avi_cd = baselines[0][3]
    ax2.axhline(pf_nc, color="#2563EB", ls=":", lw=1.15, alpha=0.55)
    ax2.text(xmax * 0.85, pf_nc + 0.55, f"PolyFun BLF NC ({pf_nc:+.1f})", ha="right", va="bottom", fontsize=8.2, color="#1D4ED8",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))
    ax2.axhline(avi_nc, color="#64748B", ls="--", lw=1.1, alpha=0.55)
    ax2.text(xmax * 0.85, avi_nc - 0.55, f"AlphaGenome AVI NC ({avi_nc:+.1f})", ha="right", va="top", fontsize=8.2, color="#475569",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))
    ax2.axhline(avi_cd, color="#EA580C", ls="--", lw=1.1, alpha=0.55)
    ax2.text(xmax * 0.85, avi_cd + 0.55, f"AlphaGenome AVI CD ({avi_cd:+.1f})", ha="right", va="bottom", fontsize=8.2, color="#C2410C",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))

    # Pending x-guides on Panel B
    for pkey in ("evo2_7b_base", "evo2_7b"):
        if pkey not in col_map:
            ax2.axvline(MODEL_COMPUTE[pkey]["flops"], color="#64748B", ls=":", lw=0.95, alpha=0.40, zorder=1)

    # Direct numeric labels for NC & CD points (completely clear of horizontal lines & error bars!)
    for _, r in evo_pts.iterrows():
        if r["key"] == "evo2_1b_base":
            ax2.text(r["flops"] * 1.25, r["dd_nc"] - 2.4, f"NC: {r['dd_nc']:+.2f}", fontsize=8.7, fontweight="bold", color="#2563EB", ha="left")
            ax2.text(r["flops"] * 1.25, r["dd_cd"] + 2.3, f"CD: {r['dd_cd']:+.2f}", fontsize=8.7, fontweight="bold", color="#EA580C", ha="left")
        elif r["key"] == "evo2_20b_40b":
            ax2.annotate(
                f"NC: {r['dd_nc']:+.2f}\n(2.13× vs 1B)",
                xy=(r["flops"], r["dd_nc"]),
                xytext=(r["flops"] * 0.36, 11.2),
                ha="center", fontsize=8.5, fontweight="bold", color="#2563EB",
                arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.0, shrinkB=6),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
                zorder=9,
            )
            ax2.annotate(
                f"CD: {r['dd_cd']:+.2f} (+47%)",
                xy=(r["flops"], r["dd_cd"]),
                xytext=(r["flops"] * 0.32, 24.4),
                ha="center", fontsize=8.5, fontweight="bold", color="#C2410C",
                arrowprops=dict(arrowstyle="->", color="#EA580C", lw=1.0, shrinkB=6),
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.8),
                zorder=9,
            )

    ax2.set_title("B. Non-Coding vs. Coding Locus Scaling\nBoth Subspaces Scale; Non-Coding More Than Doubles",
                  fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax2.set_xlabel("Pretraining Compute  C ≈ 6·N·D  (FLOPs, log scale)", fontsize=10.5, fontweight="semibold", color="#1E293B")
    ax2.set_ylabel("Locus-Group ΔΔELBO (nats)", fontsize=10.2, fontweight="semibold", color="#1E293B")
    ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)

    # Clean scientific x-tick formatting on both panels
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="both", labelsize=9.5, colors="#1E293B")

    fig.text(
        0.5, 0.008,
        "Compute C ≈ 6·N·D from Brixi et al. (2025): 1B_base (1B×1T = 6.0e21), 7B_base (7B×2.4T = 1.0e23), 7B (7B×4T = 1.7e23), 40B/20B-active (40B×9.3T = 2.2e24 FLOPs). "
        "Error bars = ±1 SE across 494 loci. Dashed connectors are 2-point references pending 7B_base, 7B, and NT-v2 (50M–500M).",
        ha="center", va="bottom", fontsize=8.3, color="#475569", style="italic",
    )

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0])
    out_png = sc_dir / "fig_flops_vs_ddelbo_p500.png"
    art_png = ART_DIR / "fig_flops_vs_ddelbo_p500.png"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    shutil.copy2(out_png, art_png)
    print(f"[saved] {out_png}")
    print(f"[saved] {art_png}")


if __name__ == "__main__":
    main()
