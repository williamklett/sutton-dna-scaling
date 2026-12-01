"""Step 9O (Local): Render Integration Section Chart — FPR & FNR Error Analysis on HD 2025.

Two side-by-side panels on the EXACT same known HD modifier variant discovery task
(12 known HD causal/benchmark variants across N = 2,412 candidate HD LD-block SNVs):
  - Panel A (Left):  FUMA 2022, FUMA 2025, and Intersections with SUTTON-SuSiE.
  - Panel B (Right): Component Ablation — Pure SuSiE vs. Pure SUTTON (0 GWAS) vs.
                     SUTTON + SuSiE across matched call budgets (Top-1/locus n=13,
                     PIP≥0.10 / Top-33, and 95% CS / Top-175).
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")


def compute_metrics(name, S, U, P):
    N = U - P
    Su = S & U
    tp = len(Su & P)
    fn = len(P - Su)
    fp = len(Su & N)
    return {
        "name": name,
        "called": len(Su),
        "tp": tp,
        "n_pos": len(P),
        "fp": fp,
        "n_neg": len(N),
        "fpr": 100.0 * fp / len(N),
        "fnr": 100.0 * fn / len(P),
        "ppv": 100.0 * tp / max(tp + fp, 1),
    }


def main():
    drv = BASE / "fuma_bayes_or_redo/drive_inputs"
    f22_snps = pd.read_csv(drv / "fuma_2022/snps.txt", sep="\t")
    f25_snps = pd.read_csv(drv / "fuma_2025/FUMA_job789636/snps.txt", sep="\t")
    vdf = pd.read_csv(BASE / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    bench = pd.read_csv(BASE / "step1_benchmarks_inventory.tsv", sep="\t")

    P_var = set(bench["rsid"].astype(str))
    s22 = set(f22_snps["rsID"].dropna().astype(str))
    s25 = set(f25_snps["rsID"].dropna().astype(str))
    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    vd = vdf.drop_duplicates("rs_key").copy()
    U_var = s22 | s25 | set(vd["rs_key"])

    # Sets for Panel A (FUMA + SUTTON-SuSiE intersections)
    sut_cs  = set(vd[vd["in_cs_sutton"] == True]["rs_key"])
    sut_p05 = set(vd[vd["pip_sutton"] >= 0.05]["rs_key"])
    sut_p10 = set(vd[vd["pip_sutton"] >= 0.10]["rs_key"])

    panel_a_rows = [
        compute_metrics("FUMA 2025 (all candidates)",              s25,                 U_var, P_var),
        compute_metrics("FUMA 2022 (all candidates)",              s22,                 U_var, P_var),
        compute_metrics("FUMA 2022 ∩ FUMA 2025",                   s22 & s25,           U_var, P_var),
        compute_metrics("FUMA 2025 ∩ SUTTON+SuSiE (95% CS)",       s25 & sut_cs,        U_var, P_var),
        compute_metrics("FUMA 22 ∩ FUMA 25 ∩ SUTTON+SuSiE (95%CS)",s22 & s25 & sut_cs,  U_var, P_var),
        compute_metrics("FUMA 22 ∩ FUMA 25 ∩ SUTTON+SuSiE (≥.05)", s22 & s25 & sut_p05, U_var, P_var),
        compute_metrics("SUTTON+SuSiE alone (PIP ≥ 0.10)",         sut_p10,             U_var, P_var),
    ]
    df_a = pd.DataFrame(panel_a_rows)

    # Sets for Panel B (Component Ablation: Pure SuSiE vs Pure SUTTON vs SUTTON + SuSiE at matched budgets)
    sut_sorted = vd[vd["sutton_raw"].notna()].sort_values("sutton_raw", ascending=False)
    top1_unif = set(vd.sort_values("pip_unif", ascending=False).groupby("GenomicLocus").head(1)["rs_key"])
    top1_sut  = set(sut_sorted.groupby("GenomicLocus").head(1)["rs_key"])
    top1_comb = set(vd.sort_values("pip_sutton", ascending=False).groupby("GenomicLocus").head(1)["rs_key"])

    unif_p10 = set(vd[vd["pip_unif"] >= 0.10]["rs_key"])
    sut_t33  = set(sut_sorted.head(33)["rs_key"])

    unif_cs  = set(vd[vd["in_cs_unif"] == True]["rs_key"])
    sut_t175 = set(sut_sorted.head(175)["rs_key"])

    panel_b_rows = [
        # Budget 1: Top-1 / Locus (n = 13)
        compute_metrics("Pure SuSiE   (Top-1 / locus, n=13)",       top1_unif, U_var, P_var),
        compute_metrics("Pure SUTTON  (Top-1 / locus, 0 GWAS)",     top1_sut,  U_var, P_var),
        compute_metrics("SUTTON + SuSiE (Top-1 / locus, n=13)",     top1_comb, U_var, P_var),
        # Budget 2: High-precision (PIP >= 0.10 / Top-33)
        compute_metrics("Pure SuSiE   (PIP ≥ 0.10, n=37)",          unif_p10,  U_var, P_var),
        compute_metrics("Pure SUTTON  (Top-33 global, 0 GWAS)",     sut_t33,   U_var, P_var),
        compute_metrics("SUTTON + SuSiE (PIP ≥ 0.10, n=33)",        sut_p10,   U_var, P_var),
        # Budget 3: 95% CS budget (n ≈ 175)
        compute_metrics("Pure SuSiE   (95% CS, n=183)",             unif_cs,   U_var, P_var),
        compute_metrics("Pure SUTTON  (Top-175 global, 0 GWAS)",    sut_t175,  U_var, P_var),
        compute_metrics("SUTTON + SuSiE (95% CS, n=175)",           sut_cs,    U_var, P_var),
    ]
    df_b = pd.DataFrame(panel_b_rows)

    # --- Plot ---
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17.6, 7.6),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.56}
    )
    fig.patch.set_facecolor("white")

    col_fpr = "#BE123C"  # crimson: False Positive Rate
    col_fnr = "#D97706"  # amber:   False Negative Rate

    def draw_panel(ax, df_p, title, note_txt, note_bg, note_ec, bold_fn, sep_idx, y_pad_bot, group_labels=None):
        y = np.arange(len(df_p))[::-1].astype(float)
        h = 0.34

        ax.barh(y + h / 2, df_p["fpr"].values, height=h, color=col_fpr, edgecolor="#0F172A", linewidth=0.6, alpha=0.88)
        ax.barh(y - h / 2, df_p["fnr"].values, height=h, color=col_fnr, edgecolor="#0F172A", linewidth=0.6, alpha=0.88)

        for idx_s in sep_idx:
            ax.axhline(y[idx_s] - 0.5, color="#94A3B8", lw=0.85, ls="--", alpha=0.85)

        if group_labels:
            for row_idx, glbl in group_labels:
                ax.text(146.5, y[row_idx] + 0.36, glbl, ha="right", va="top",
                        fontsize=7.9, fontweight="bold", color="#475569",
                        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.95), zorder=5)

        for yi, r in zip(y, df_p.itertuples()):
            is_bold = bold_fn(r.name)
            fw = "bold" if is_bold else "normal"
            ax.text(r.fpr + 1.4, yi + h / 2, f"{r.fpr:4.1f}%  ({r.fp}/{r.n_neg} FP)",
                    va="center", ha="left", fontsize=8.2, fontweight=fw, color="#881337")
            ax.text(r.fnr + 1.4, yi - h / 2, f"{r.fnr:4.1f}%  ({r.tp}/{r.n_pos} TP · PPV {r.ppv:.1f}%)",
                    va="center", ha="left", fontsize=8.2, fontweight=fw, color="#92400E")

        ax.set_yticks(y)
        ax.set_yticklabels(df_p["name"].values, fontsize=9.1, color="#0F172A")
        for tick, nm in zip(ax.get_yticklabels(), df_p["name"]):
            if bold_fn(nm):
                tick.set_fontweight("bold")
                tick.set_color("#0F4C81")

        ax.set_xlim(0.0, 148.0)
        ax.set_ylim(y_pad_bot, len(df_p) - 0.15)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.axvline(100.0, color="#E2E8F0", lw=0.9, ls=":", zorder=1)
        ax.grid(axis="x", alpha=0.14, color="#64748B")
        ax.set_xlabel("Error Rate (%) — Lower Is Better", fontsize=9.8, fontweight="semibold", color="#1E293B", labelpad=6)
        ax.set_title(title, fontsize=11.4, fontweight="bold", color="#0F172A", pad=10)

        ax.text(2.0, y_pad_bot + 0.88, note_txt, ha="left", va="center", fontsize=7.9, color="#0F172A", linespacing=1.32,
                bbox=dict(boxstyle="round,pad=0.36", facecolor=note_bg, edgecolor=note_ec, alpha=0.96))

    draw_panel(
        ax1, df_a,
        title="A. FUMA 2022 / 2025 & SUTTON+SuSiE Intersections",
        note_txt=(
            "Integration Takeaway (FUMA vs. SUTTON+SuSiE):\n"
            "• FUMA 22 ∩ FUMA 25 leaves 39.3% FPR (943 LD bystanders) & 50.0% FNR (6/12 TP)\n"
            "• Intersecting with SUTTON+SuSiE cuts FPR to 1.2–2.6%, but raises FNR to 58.3%\n"
            "  because FUMA's hg19/1KG filter silently dropped FAN1 R507H & PMS2 rs1805326"
        ),
        note_bg="#F0F9FF", note_ec="#BAE6FD",
        bold_fn=lambda s: "SUTTON" in s,
        sep_idx=[2, 5],
        y_pad_bot=-2.15,
    )

    draw_panel(
        ax2, df_b,
        title="B. Ablation: Pure SuSiE vs. Pure SUTTON vs. SUTTON + SuSiE",
        note_txt=(
            "Component Attribution (Matched Call Budgets):\n"
            "• Top-1/locus & PIP≥0.10: SUTTON + SuSiE beats BOTH Pure SuSiE (−16.7% FNR,\n"
            "  2× Top-1 hits) AND Pure SUTTON (−8.3% FNR) while lowering FPR simultaneously\n"
            "• 95% CS (n≈175): SuSiE handles bulk LD pruning; Pure SUTTON hits 10/12 (16.7% FNR)"
        ),
        note_bg="#ECFDF5", note_ec="#A7F3D0",
        bold_fn=lambda s: s.startswith("SUTTON + SuSiE"),
        sep_idx=[2, 5],
        y_pad_bot=-2.45,
        group_labels=[
            (0, "Budget: Top-1 / locus (n=13)"),
            (3, "Budget: PIP ≥ 0.10 / Top-33"),
            (6, "Budget: 95% CS / Top-175"),
        ],
    )

    # Unified top legend
    leg_handles = [
        Patch(facecolor=col_fpr, edgecolor="#0F172A", linewidth=0.6, alpha=0.88, label="False Positive Rate — FPR (LD bystanders called out of 2,400)"),
        Patch(facecolor=col_fnr, edgecolor="#0F172A", linewidth=0.6, alpha=0.88, label="False Negative Rate — FNR (known HD modifier variants missed out of 12)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=2,
               frameon=False, fontsize=9.3, columnspacing=1.8)

    fig.suptitle("HD 2025 Integration & Ablation: FUMA Intersections vs. Pure SuSiE, Pure SUTTON & SUTTON + SuSiE",
                 fontsize=13.0, fontweight="bold", color="#0F172A", y=0.985)
    fig.text(
        0.5, 0.012,
        "Evaluated on the exact same N = 2,412 HD LD-block candidate SNVs (union of FUMA 2022, FUMA 2025, and GeM-HD 2025 GWS blocks; 12 known HD modifier variants). "
        "Pure SUTTON uses Evo 2 20B SAE DNA sequence scores alone (0 GWAS p-values). SUTTON + SuSiE uses frozen Stage-1 τ = 0.25 with 0 HD tuning.",
        ha="center", fontsize=8.1, color="#475569"
    )

    fig.subplots_adjust(left=0.225, right=0.985, top=0.835, bottom=0.11, wspace=0.58)

    out_png = BASE / "fuma_bayes_or_redo/integration_fuma_sutton_fpr_fnr.png"
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    shutil.copy2(out_png, ART_DIR / "integration_fuma_sutton_fpr_fnr.png")
    plt.close(fig)
    print(f"[saved] {ART_DIR / 'integration_fuma_sutton_fpr_fnr.png'}")


if __name__ == "__main__":
    main()
