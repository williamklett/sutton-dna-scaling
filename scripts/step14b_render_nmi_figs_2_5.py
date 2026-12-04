"""Step 14B: Analyze unified 0.05-step tau fine-mapping + linear/MLP controls and render NMI Figures 2 and 5.

Zero mixed tau grids anywhere:
  - Pulls ALL priors strictly from the identical 0.05-step tau evaluation:
    (1) step12b_calibration_and_tracks_per_locus.tsv
    (2) p500_all14_fine_tau_per_locus.tsv
    (3) step13d_fine_tau_mlps_and_missing_per_locus.tsv
  - Computes exact paired locus sign-flip permutation p-values (20,000 iters) for ALL, NC (449), and CD (45),
    plus Clean 493, Winsorized +/-5, W/L counts, PIP>=0.50, PIP>=0.90, and mean dCS95.
  - Renders publication-grade NMI Figure 2 (1B -> 20B* Linear & Nonlinear MLP vs SUTTON on 0.05-step tau)
    and NMI Figure 5 (Unified 0.05-step tau 494-locus fine-mapping with stacked NC/CD bars & tight x-axis).
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
EVAL = P500 / "eval_prereg"
SC = BASE / "results/scaling_law"
OUT_DIR = BASE / "results/nmi_figs"
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b

C_NAVY   = "#0B4F8A"
C_NAVY_L = "#3B82F6"
C_TEAL   = "#0F766E"
C_TEAL_L = "#2DD4BF"
C_ORANGE = "#D97706"
C_VIOLET = "#6D28D9"
C_RED    = "#DC2626"
C_SLATE  = "#475569"
C_SLATE_L = "#94A3B8"
C_DARK   = "#0F172A"
C_MUTED  = "#475569"
C_GRID   = "#E2E8F0"
C_AXIS   = "#94A3B8"


def setup_nmi_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"],
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": C_AXIS,
        "axes.linewidth": 0.9,
        "text.color": C_DARK,
        "axes.labelcolor": C_DARK,
        "xtick.color": C_MUTED,
        "ytick.color": C_MUTED,
        "xtick.labelsize": 9.3,
        "ytick.labelsize": 9.3,
        "axes.labelsize": 10.3,
        "axes.titlesize": 10.4,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "savefig.dpi": 300,
    })


def clean_ax(ax, grid="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_AXIS)
    ax.spines["bottom"].set_color(C_AXIS)
    ax.tick_params(axis="both", which="major", length=3.5, width=0.8)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=C_GRID, linewidth=0.75, zorder=0)
    ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.12, y=1.05):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            color=C_DARK, ha="left", va="bottom")


def perm_p(a, b, n=20000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = float(d.sum())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = (signs * d[None, :]).sum(axis=1)
    return obs, float((np.abs(null) >= abs(obs)).mean())


def fmt_p_short(p):
    if p < 1e-4:
        return "p<10⁻⁴"
    if p < 1e-3:
        return f"p={p:.1e}".replace("e-0", "×10⁻")
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def save_fig(fig, name):
    for d in (OUT_DIR, ART_DIR):
        fig.savefig(d / name, dpi=300, bbox_inches="tight", pad_inches=0.14)
    print(f"[saved] {name}")


def load_unified_fine_tables():
    diag = pd.read_csv(EVAL / "step13a_uniform_susie_diagnostics.tsv", sep="\t").set_index("locus_id")
    all_lids = sorted(diag.index.tolist())
    nc_lids = [l for l in all_lids if diag.loc[l, "is_cd"] == 0]
    cd_lids = [l for l in all_lids if diag.loc[l, "is_cd"] == 1]
    clean_lids = [l for l in all_lids if l != "Melanoma_P3_chr20_35102k"]

    d12 = pd.read_csv(EVAL / "step12b_calibration_and_tracks_per_locus.tsv", sep="\t")
    d13 = pd.read_csv(EVAL / "step13d_fine_tau_mlps_and_missing_per_locus.tsv", sep="\t")
    d14 = pd.read_csv(SC / "p500_all14_fine_tau_per_locus.tsv", sep="\t")

    elbo = {}
    pip = {}
    dcs = {}
    u_cs = diag["cs95_top_size"]

    for p, g in d12.groupby("prior"):
        g = g.set_index("locus_id").loc[all_lids]
        elbo[p] = g["delta_elbo"]
        pip[p] = g["max_pip"]
    for p, g in d13.groupby("prior"):
        g = g.set_index("locus_id").loc[all_lids]
        elbo[p] = g["delta_elbo"]
        pip[p] = g["max_pip"]
        dcs[p] = float((g["cs95_top_size"] - u_cs.loc[all_lids]).dropna().mean())
    for p_k, name in [
        ("evo2_1b_base__sutton", "SUTTON (Evo 2 1B)"),
        ("evo2_20b_40b__linand", "Evo 2 20B* Linear-AND"),
    ]:
        g = d14[d14["prior"] == p_k].set_index("locus_id").loc[all_lids]
        elbo[name] = g["delta_elbo"]

    return diag, all_lids, nc_lids, cd_lids, clean_lids, elbo, pip, dcs


def _cluster_boot_roc(df_sub, col, ref_col=None, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = (df_sub["unif_pip"].values >= 0.5).astype(int)
    v = df_sub[col].values.astype(float)
    v_ref = df_sub[ref_col].values.astype(float) if ref_col else None
    m_nc = (df_sub["consequence_gencode"].values != "cds_exon")
    m_cd = ~m_nc
    roc_all = float(roc_auc_score(y, v))
    roc_nc = float(roc_auc_score(y[m_nc], v[m_nc]))
    roc_cd = float(roc_auc_score(y[m_cd], v[m_cd]))
    ap_all = float(average_precision_score(y, v))
    lids = df_sub["locus_id"].unique()
    l_idx = {l: np.where(df_sub["locus_id"].values == l)[0] for l in lids}
    b_lids = rng.integers(0, len(lids), size=(n_boot, len(lids)))
    rocs, diffs = [], []
    for bi in range(n_boot):
        idx = np.concatenate([l_idx[lids[k]] for k in b_lids[bi]])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        r = roc_auc_score(yy, v[idx])
        rocs.append(r)
        if v_ref is not None:
            diffs.append(r - roc_auc_score(yy, v_ref[idx]))
    se = float(np.std(rocs))
    if v_ref is not None:
        diffs = np.array(diffs)
        obs = roc_all - float(roc_auc_score(y, v_ref))
        p = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
        return roc_all, roc_nc, roc_cd, ap_all, se, obs, p
    return roc_all, roc_nc, roc_cd, ap_all, se, np.nan, np.nan


def analyze_and_render():
    diag, all_lids, nc_lids, cd_lids, clean_lids, elbo, pip, dcs = load_unified_fine_tables()

    # ==========================================================================
    # PART 1: Print complete Experiment 2 (1B -> 20B*) unified 0.05-step tau table
    # ==========================================================================
    print("\n=== EXPERIMENT 2: UNIFIED 0.05-STEP TAU (1B -> 20B* LINEAR & NONLINEAR MLPs vs SUTTON) ===")
    s20_or = elbo["Fine1D: SUTTON (Evo 2 20B SAE)"]
    s20_nc = elbo["NC SAE solo (Evo 2 20B*)"]
    s1_or  = elbo["SUTTON (Evo 2 1B)"]
    s1_nc  = elbo["NC SAE solo (Evo 2 1B)"]

    exp2_rows = [
        ("SUTTON (65K SAE, Bayes-OR)",       "SUTTON (Evo 2 1B)",             "Fine1D: SUTTON (Evo 2 20B SAE)",     "OR"),
        ("NC SAE solo (65K SAE, Track 2)",   "NC SAE solo (Evo 2 1B)",        "NC SAE solo (Evo 2 20B*)",           "NC"),
        ("MLP-2048 Static (OR)",             "1B MLP-2048 Static (OR)",       "20B* MLP-2048 Static (OR)",          "OR"),
        ("MLP-2048 Static (NC solo)",        None,                            "20B* MLP-2048 Static (NC solo)",     "NC"),
        ("Res-MLP-1024 Static (OR)",         "1B Res-MLP-1024 Static (OR)",   "20B* Res-MLP-1024 Static (OR)",      "OR"),
        ("Res-MLP-1024 Static (NC solo)",    None,                            "20B* Res-MLP-1024 Static (NC solo)", "NC"),
        ("Res-MLP-1024 Prod-Δ (OR)",         "1B Res-MLP-1024 Prod-d (OR)",   "20B* Res-MLP-1024 Prod-d (OR)",      "OR"),
        ("Res-MLP-1024 Prod-Δ (NC solo)",    None,                            "20B* Res-MLP-1024 Prod-d (NC solo)", "NC"),
        ("MLP-2048 Output-Δ (OR)",           "1B MLP-2048 Output-d (OR)",     "20B* MLP-2048 Output-d (OR)",        "OR"),
        ("Res-MLP-1024 Output-Δ (OR)",       "1B Res-MLP-1024 Output-d (OR)", "20B* Res-MLP-1024 Output-d (OR)",    "OR"),
        ("MLP-2048 Hidden-Δ Ph (OR)",        None,                            "20B* MLP-2048 Hidden-d Ph (OR)",     "OR"),
        ("Linear Static (OR)",               "1B Linear Static (OR)",         "20B* Linear Static (OR)",            "OR"),
        ("Linear Static (NC solo)",          None,                            "20B* Linear Static (NC solo)",       "NC"),
        ("Linear 12D ⊥ CDS (OR)",            "1B Linear 12D orth.CDS (OR)",   "20B* Linear 12D orth.CDS (OR)",      "OR"),
        ("Linear 1D Δh (OR)",                "1B Linear 1D dh (OR)",          "20B* Linear 1D dh (OR)",             "OR"),
        ("Dense L2 (no SAE)",                None,                            "Evo 2 20B* Dense L2 (no SAE)",       "OR"),
    ]
    summary_exp2 = []
    for lbl, k1, k20, kind in exp2_rows:
        s20 = elbo[k20]
        all20, cln20, nc20, cd20 = s20.sum(), s20.loc[clean_lids].sum(), s20.loc[nc_lids].sum(), s20.loc[cd_lids].sum()
        if k1 is not None:
            s1 = elbo[k1]
            all1, nc1, cd1 = s1.sum(), s1.loc[nc_lids].sum(), s1.loc[cd_lids].sum()
        else:
            all1 = nc1 = cd1 = np.nan
        ref20 = s20_or if kind == "OR" else s20_nc
        da, pa = perm_p(ref20.loc[all_lids], s20.loc[all_lids])
        dcl, pcl = perm_p(ref20.loc[clean_lids], s20.loc[clean_lids])
        dn, pn = perm_p(ref20.loc[nc_lids], s20.loc[nc_lids])
        dc, pc = perm_p(ref20.loc[cd_lids], s20.loc[cd_lids])
        print(f"  {lbl:32s} | 1B(All/NC/CD)={all1:+6.2f}/{nc1:+6.2f}/{cd1:+6.2f} | "
              f"20B*(All/Cln/NC/CD)={all20:+6.2f}/{cln20:+6.2f}/{nc20:+6.2f}/{cd20:+6.2f} | "
              f"vsSAE All={da:+6.2f}(p={pa:.4g}) Cln={dcl:+6.2f}(p={pcl:.4g}) NC={dn:+6.2f}(p={pn:.4g})")
        summary_exp2.append({
            "method": lbl, "kind": kind,
            "elbo1b_all": all1, "elbo1b_nc": nc1, "elbo1b_cd": cd1,
            "elbo20b_all": all20, "elbo20b_clean": cln20, "elbo20b_nc": nc20, "elbo20b_cd": cd20,
            "diff_all": da, "p_all": pa, "diff_clean": dcl, "p_clean": pcl, "diff_nc": dn, "p_nc": pn, "diff_cd": dc, "p_cd": pc,
        })
    pd.DataFrame(summary_exp2).to_csv(SC / "extended_data_table4_exp2_fine_tau_mlps.tsv", sep="\t", index=False)

    # ==========================================================================
    # PART 2: Print ALL Table 1 (494-locus fine-mapping) paired p-values on 0.05-step tau
    # ==========================================================================
    print("\n=== TABLE 1: UNIFIED 0.05-STEP TAU PAIRWISE PERMUTATION TESTS ===")
    t1_pairs = [
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Fine1D: AlphaGenome AVI"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Fine1D: PolyFun BLF"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Borzoi-SNIFF"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "CADD v1.7"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "AlphaMissense (am_max)"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Fine1D: GPN-Star-M447 (-LLR)"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Direct Track OR: Bayes-OR(CDS*Ph, Ph*DHS)"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Evo 2 20B* Dense L2 (no SAE)"),
        ("Fine1D: SUTTON (Evo 2 20B SAE)",       "Evo 2 20B* Linear-AND"),
        ("GPN-M447 (-LLR) + SUTTON",             "Fine1D: GPN-Star-M447 (-LLR)"),
        ("3-Way NC (AVI + GPN-M447 + NC SAE)",   "Fine1D: AVI + GPN-M447 (-LLR)"),
        ("Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)", "Fine1D: AVI + GPN-M447 (-LLR)"),
        ("Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)", "Fine1D: AlphaGenome AVI"),
        ("Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)", "Fine1D: PolyFun BLF"),
        ("Fine1D: AVI + SUTTON",                 "Fine1D: AlphaGenome AVI"),
        ("Fine1D: PolyFun + SUTTON",             "Fine1D: PolyFun BLF"),
    ]
    for a, b in t1_pairs:
        da, pa = perm_p(elbo[a], elbo[b])
        dn, pn = perm_p(elbo[a].loc[nc_lids], elbo[b].loc[nc_lids])
        dc, pc = perm_p(elbo[a].loc[cd_lids], elbo[b].loc[cd_lids])
        print(f"  {a:42s} vs {b:38s} | All={da:+6.2f}(p={pa:.4g}) | NC={dn:+6.2f}(p={pn:.4g}) | CD={dc:+6.2f}(p={pc:.4g})")

    # Also print Clean 493 & Winsorized +/-5 for every key prior in Table 1
    print("\n=== TABLE 1: EXACT ALL / CLEAN493 / WIN5 / NC / CD / W/L / PIP50 / PIP90 ===")
    t1_list = [
        "Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)",
        "Fine1D: AVI + SUTTON",
        "Fine1D: PolyFun + SUTTON",
        "3-Way NC (AVI + GPN-M447 + NC SAE)",
        "GPN-M447 (-LLR) + SUTTON",
        "Fine1D: SUTTON (Evo 2 20B SAE)",
        "Fine1D: AVI + GPN-M447 (-LLR)",
        "Fine1D: AlphaGenome AVI",
        "Fine1D: PolyFun BLF",
        "Fine1D: PolyFun + NC_SAE (NC-only combo)",
        "Fine1D: AVI + NC_SAE (NC-only combo)",
        "Borzoi-SNIFF",
        "Evo 2 20B* Linear-AND",
        "CADD v1.7",
        "Direct Track OR: Bayes-OR(CDS*Ph, Ph*DHS)",
        "Direct Meuleman DHS (log_nsamp)",
        "I(cds_exon)",
        "Fine1D: GPN-Star-M447 (-LLR)",
        "Direct PhyloP+ x log(DHS_sig)",
        "AlphaMissense (am_max)",
        "NC SAE solo (Evo 2 20B*)",
        "Direct Meuleman DHS (binary)",
        "Direct PhyloP-447 (MSA lookup)",
        "Evo 2 20B* Dense L2 (no SAE)",
    ]
    for k in t1_list:
        s = elbo[k]
        w5 = np.clip(s.values, -5.0, 5.0).sum()
        p50 = int((pip[k] >= 0.5).sum()) if k in pip else -1
        p90 = int((pip[k] >= 0.9).sum()) if k in pip else -1
        print(f"  {k:44s} | All={s.sum():+6.2f} | Cln={s.loc[clean_lids].sum():+6.2f} | W5={w5:+6.2f} | NC={s.loc[nc_lids].sum():+6.2f} | CD={s.loc[cd_lids].sum():+6.2f} | W/L={(s>0).sum():3d}/{(s<0).sum():<3d} | P50={p50:3d} | P90={p90:3d}")

    # ==========================================================================
    # FIGURE 2: 1B -> 20B* LINEAR & NONLINEAR MLPs vs SUTTON (IDENTICAL 0.05-STEP TAU!)
    # ==========================================================================
    setup_nmi_rc()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 4.9))
    plt.subplots_adjust(wspace=0.30, top=0.82, bottom=0.14)

    df_e2 = pd.DataFrame(summary_exp2).set_index("method")
    # 2-point trajectory series (1B -> 20B*) for Panel a (All 494), Panel b (NC 449), Panel c (CD 45)
    traj_specs = [
        ("SUTTON (65K SAE, Bayes-OR)",     "SUTTON (SAE)",            C_NAVY,   "o", "-",  2.6, 8.0),
        ("NC SAE solo (65K SAE, Track 2)", "SUTTON Non-Coding",       C_TEAL,   "s", "--", 2.0, 6.5),
        ("Res-MLP-1024 Static (OR)",       "Static Res-MLP-1024",     C_VIOLET, "^", "-",  1.9, 6.2),
        ("MLP-2048 Static (OR)",           "Static MLP-2048",         "#A855F7","D", "-.", 1.7, 5.8),
        ("Res-MLP-1024 Prod-Δ (OR)",       "Perturb MLP (Prod-Δ)",    C_ORANGE, "P", "-",  1.9, 6.8),
        ("Res-MLP-1024 Output-Δ (OR)",     "Perturb MLP (Output-Δ)",  "#EA580C","v", ":",  1.7, 6.0),
        ("Linear Static (OR)",             "Linear Static",           C_SLATE,  "s", ":",  1.6, 5.5),
        ("Linear 1D Δh (OR)",              "Linear Δh",               C_RED,    "x", "--", 1.8, 6.5),
    ]

    panels_f2 = [
        (ax1, "a", "All 494 tight-LD disease loci",     "elbo1b_all", "elbo20b_all", "Fine-mapping ΔELBO (nats)", True),
        (ax2, "b", "449 non-coding loci (91%)",         "elbo1b_nc",  "elbo20b_nc",  "Non-coding ΔELBO (nats)",   False),
        (ax3, "c", "45 coding loci (9% · positive ctrl)","elbo1b_cd", "elbo20b_cd",  "Coding ΔELBO (nats)",       False),
    ]
    for ax, letter, title, c1, c20, ylab, is_all in panels_f2:
        clean_ax(ax, "y")
        add_panel_label(ax, letter, x=-0.14, y=1.05)
        ax.set_title(title, loc="left", fontweight="bold", pad=6)
        ax.axhline(0.0, color=C_AXIS, lw=0.9, zorder=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Evo 2 1B\n(d = 1,920)", "Evo 2 40B*\n(d = 8,192)"], fontsize=9.5)
        ax.set_xlim(-0.18, 1.76)
        ax.set_ylabel(ylab)

        end_pts = []
        for mkey, short, col, mk, ls, lw, ms in traj_specs:
            if mkey == "NC SAE solo (65K SAE, Track 2)" and letter == "c":
                continue  # NC solo doesn't score coding loci by design
            y1 = float(df_e2.loc[mkey, c1])
            y20 = float(df_e2.loc[mkey, c20])
            zord = 10 if "SUTTON" in mkey else 6
            ax.plot([0, 1], [y1, y20], color=col, ls=ls, lw=lw, marker=mk, markersize=ms,
                    markeredgecolor="#FFFFFF" if mk != "x" else col, markeredgewidth=0.7 if mk != "x" else 1.5,
                    zorder=zord, label=short if letter == "a" else None)
            end_pts.append((y20, short, col, "SUTTON" in mkey or "NC SAE" in mkey))

        # Smart non-overlapping right-side endpoint labels
        end_pts.sort(key=lambda t: t[0])
        ys_all = [t[0] for t in end_pts]
        span = max(max(ys_all) - min(ys_all), 12.0)
        min_gap = span * 0.088
        placed = []
        for yv, short, col, bold in end_pts:
            yp = yv
            if placed and yp < placed[-1] + min_gap:
                yp = placed[-1] + min_gap
            placed.append(yp)
            ax.text(1.045, yp, f"{short} ({yv:+.1f})", va="center", ha="left",
                    fontsize=7.9, color=col, fontweight="bold" if bold else "normal")

        ymin_p = min(min(ys_all) - span * 0.14, -4.0)
        ymax_p = max(max(placed) + span * 0.12, max(ys_all) + span * 0.14)
        ax.set_ylim(ymin_p, ymax_p)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4,
               columnspacing=1.2, handletextpad=0.45, fontsize=8.8)
    save_fig(fig, "nmi_fig2_mlp_controls.png")
    plt.close(fig)

    # ==========================================================================
    # FIGURE 5: UNIFIED 0.05-STEP TAU 494-LOCUS FINE-MAPPING (Stacked NC/CD + Tight x-axis!)
    # ==========================================================================
    snvs = pd.read_csv(P500 / "prospective500_snvs_annotated.tsv", sep="\t")
    df_pip = pd.read_csv(EVAL / "unif_pip_p500.tsv", sep="\t")
    m_pip = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")

    raw6e = BASE / "results/step6e_20b_raw"
    u_meta, u_mats = s6g.load_sparse_6e(P500 / "stage8_20b_61m_prospective500_sparse.npz")
    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5)
    cds_dom = (enr.argmax(axis=1) == 0).astype(np.float64)
    cds_lt15 = (enr[:, 0] < 1.5).astype(np.float64)
    A64 = u_mats["loss_w64"] + u_mats["gain_w64"]
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + w["odd_med_u"]),
        "nc_dhs": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + w["odd_med_u"]), 0.0)),
        "dense_l2": u_meta["dense_l2_w64"].values.astype(np.float64),
    })
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv",
               "phylop447_p500.tsv", "gpn_star_p500.tsv", "meuleman_dhs_p500.tsv", "cds_vep_alphamissense_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(P500 / fn, sep="\t"), on="variant_id", how="left")
    sub = m_pip.merge(u_sc, on="variant_id", how="left")
    sub = sub[((sub["unif_pip"] >= 0.5) | (sub["unif_pip"] < 0.05)) &
              sub["polyfun_log_snpvar_mean5"].notna() & sub["avi_phred"].notna() & sub["cadd_v17_phred"].notna()].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    ph = sub["phyloP447way"].fillna(0).values
    sub["sutton"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_ph03"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["nc_dhs"].values), -3, 5))
    sub["gpn_nllr"] = -sub["gpn_m447_llr"].values
    sub["avi_sutton"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["sutton"].values)
    sub["pf_sutton"] = 0.5 * zs(sub["polyfun_log_snpvar_mean5"].values) + 0.5 * zs(sub["sutton"].values)
    sub["gpn_sutton"] = 0.5 * zs(sub["gpn_nllr"].values) + 0.5 * zs(sub["sutton"].values)
    sub["avi_gpn"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["gpn_nllr"].values)
    sub["three_way"] = (zs(sub["avi_phred"].values) + zs(sub["gpn_nllr"].values) + zs(sub["sutton"].values)) / 3.0
    sub["cds_x_ph"] = (sub["consequence_gencode"] == "cds_exon").astype(float).values * np.maximum(ph, 0)
    sub["ph_x_dhs"] = np.maximum(ph, 0) * sub["dhs_log_sig"].fillna(0).values
    sub["track_or"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_x_ph"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["ph_x_dhs"].values), -3, 5))
    sub["am_max_fill"] = sub["am_max"].fillna(0.0)

    f5_specs = [
        ("3-Way: AlphaGenome + GPN-Star + SUTTON","Combo",    "Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)",  "Fine1D: AVI + GPN-M447 (-LLR)", "three_way", "avi_gpn", "AVI+GPN"),
        ("AlphaGenome AVI + SUTTON",             "Combo",    "Fine1D: AVI + SUTTON",                     "Fine1D: AlphaGenome AVI",       "avi_sutton","avi_phred","AVI"),
        ("PolyFun + SUTTON",                     "Combo",    "Fine1D: PolyFun + SUTTON",                 "Fine1D: PolyFun BLF",           "pf_sutton", "polyfun_log_snpvar_mean5","PolyFun"),
        ("GPN-Star-M447 + SUTTON",               "Combo",    "GPN-M447 (-LLR) + SUTTON",                 "Fine1D: GPN-Star-M447 (-LLR)",  "gpn_sutton","gpn_nllr","GPN"),
        ("SUTTON (Evo 2 40B* SAE)",              "Ours",     "Fine1D: SUTTON (Evo 2 20B SAE)",           None,                            "sutton",    None, None),
        ("AlphaGenome + GPN-Star-M447",          "Baseline", "Fine1D: AVI + GPN-M447 (-LLR)",            None,                            "avi_gpn",   None, None),
        ("AlphaGenome AVI",                      "Baseline", "Fine1D: AlphaGenome AVI",                  None,                            "avi_phred", None, None),
        ("PolyFun (187 GWAS annot.)",            "Baseline", "Fine1D: PolyFun BLF",                      None,                            "polyfun_log_snpvar_mean5", None, None),
        ("Borzoi-SNIFF",                         "Baseline", "Borzoi-SNIFF",                             None,                            "sniff_log_snpvar_mean5", None, None),
        ("CADD v1.7",                            "Baseline", "CADD v1.7",                                None,                            "cadd_v17_phred", None, None),
        ("Direct annotation control",            "Control",  "Direct Track OR: Bayes-OR(CDS*Ph, Ph*DHS)",None,                            "track_or",  None, None),
        ("GPN-Star-M447 (447-mammal)",           "Baseline", "Fine1D: GPN-Star-M447 (-LLR)",             None,                            "gpn_nllr",  None, None),
        ("AlphaMissense",                        "Baseline", "AlphaMissense (am_max)",                   None,                            "am_max_fill", None, None),
        ("Evo 2 40B* Dense L2 (no SAE)",         "Ablation", "Evo 2 20B* Dense L2 (no SAE)",             None,                            "dense_l2",  None, None),
    ]

    cache5 = EVAL / "step14b_nmi_fig5_data.tsv"
    if cache5.exists() and len(pd.read_csv(cache5, sep="\t")) == len(f5_specs):
        df5 = pd.read_csv(cache5, sep="\t")
        df5["label"] = [r[0] for r in f5_specs]
    else:
        rows5 = []
        for lbl, cat, key, vs_k, scol, vs_scol, vs_lbl in f5_specs:
            s = elbo[key]
            ea, en, ec = float(s.sum()), float(s.loc[nc_lids].sum()), float(s.loc[cd_lids].sum())
            _, pe = perm_p(s, elbo[vs_k]) if vs_k else (ea, np.nan)
            ra, rn, rc, ap, rse, droc, proc = _cluster_boot_roc(sub, scol, vs_scol, n_boot=2000)
            rows5.append(dict(label=lbl, cat=cat, elbo_all=ea, elbo_nc=en, elbo_cd=ec, p_elbo=pe,
                              vs_lbl=vs_lbl, roc_all=ra, roc_nc=rn, roc_cd=rc, ap_all=ap, roc_se=rse, droc=droc, p_roc=proc))
        df5 = pd.DataFrame(rows5)
        df5.to_csv(cache5, sep="\t", index=False)

    setup_nmi_rc()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.0), sharey=True,
                                   gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.08})
    plt.subplots_adjust(top=0.845, bottom=0.10, left=0.24, right=0.98)
    y_pos = np.arange(len(df5))[::-1]

    # Stacked NC (lighter) + CD (darker) bars on Panel a!
    cat_pair = {
        "Combo":    ("#2DD4BF", "#0F766E"),
        "Ours":     ("#60A5FA", "#0B4F8A"),
        "Baseline": ("#CBD5E1", "#475569"),
        "Control":  ("#FCD34D", "#B45309"),
        "Ablation": ("#FCA5A5", "#DC2626"),
    }

    clean_ax(ax1, "x")
    add_panel_label(ax1, "a", x=-0.30, y=1.04)
    ax1.set_title("Prospective fine-mapping ΔELBO (494 loci)", loc="left", fontweight="bold", pad=6)
    ax1.axvline(0.0, color=C_DARK, lw=0.9, zorder=2)
    ax1.axhline(y_pos[3] - 0.5, color=C_AXIS, ls="--", lw=0.85, zorder=2)
    ax1.axhline(y_pos[4] - 0.5, color=C_AXIS, ls="--", lw=0.85, zorder=2)

    for yi, r in zip(y_pos, df5.itertuples()):
        c_nc, c_cd = cat_pair[r.cat]
        # Handle negative NC cleanly (e.g. AlphaMissense NC=-8.55, CD=+30.15 -> net +21.60)
        if r.elbo_nc >= 0 and r.elbo_cd >= 0:
            ax1.barh(yi, r.elbo_nc, height=0.64, color=c_nc, edgecolor="#FFFFFF", lw=0.5, zorder=3)
            ax1.barh(yi, r.elbo_cd, left=r.elbo_nc, height=0.64, color=c_cd, edgecolor="#FFFFFF", lw=0.5, zorder=3)
            x_end = r.elbo_nc + r.elbo_cd
        else:
            ax1.barh(yi, r.elbo_nc, height=0.64, color=c_nc, edgecolor="#FFFFFF", lw=0.5, zorder=3)
            ax1.barh(yi, r.elbo_cd, left=0.0, height=0.64, color=c_cd, edgecolor="#FFFFFF", lw=0.5, zorder=3)
            x_end = max(r.elbo_cd, r.elbo_all, 0.0)

        is_hi = r.cat in ("Ours", "Combo")
        if isinstance(r.vs_lbl, str) and len(r.vs_lbl) > 0 and np.isfinite(r.p_elbo):
            txt = f"{r.elbo_all:+.1f}  ({fmt_p_short(r.p_elbo)})"
        else:
            txt = f"{r.elbo_all:+.1f}"
        ax1.text(x_end + 1.0, yi, txt, va="center", ha="left", fontsize=8.4,
                 color=C_DARK if is_hi else C_MUTED, fontweight="bold" if is_hi else "normal")

    ax1.set_xlim(-12.0, 82.0)  # Tight x-axis: ZERO wasted right half!
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df5["label"].values, fontsize=9.2)
    for tick, cat in zip(ax1.get_yticklabels(), df5["cat"]):
        if cat in ("Ours", "Combo"):
            tick.set_fontweight("bold"); tick.set_color(C_DARK)
        elif cat == "Control":
            tick.set_color("#92400E")
        else:
            tick.set_color(C_MUTED)
    ax1.set_xlabel("Held-out 5-fold LODO EB-SuSiE ΔELBO vs. uniform (nats)")

    # Panel b: Sequence-only causal AUROC
    clean_ax(ax2, "x")
    add_panel_label(ax2, "b", x=-0.04, y=1.04)
    ax2.set_title("Sequence-only causal ranking (18,713 SNVs)", loc="left", fontweight="bold", pad=6)
    ax2.axvline(0.50, color=C_DARK, lw=0.9, zorder=2)
    ax2.axhline(y_pos[3] - 0.5, color=C_AXIS, ls="--", lw=0.85, zorder=2)
    ax2.axhline(y_pos[4] - 0.5, color=C_AXIS, ls="--", lw=0.85, zorder=2)

    for yi, r in zip(y_pos, df5.itertuples()):
        _, c_bar = cat_pair[r.cat]
        ax2.barh(yi, r.roc_all - 0.5, left=0.5, height=0.64, color=c_bar, alpha=0.88, edgecolor="#FFFFFF", lw=0.5, zorder=3)
        ax2.errorbar(r.roc_all, yi, xerr=1.96 * r.roc_se, fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=2.2, zorder=5)
        is_hi = r.cat in ("Ours", "Combo")
        if isinstance(r.vs_lbl, str) and len(r.vs_lbl) > 0 and np.isfinite(r.p_roc):
            txt = f"{r.roc_all:.3f} (Δ{r.droc:+.3f}, {fmt_p_short(r.p_roc)})"
        else:
            txt = f"{r.roc_all:.3f}"
        x_t = max(r.roc_all + 1.96 * r.roc_se, r.roc_all) + 0.004
        ax2.text(x_t, yi, txt, va="center", ha="left", fontsize=8.3,
                 color=C_DARK if is_hi else C_MUTED, fontweight="bold" if is_hi else "normal")

    ax2.set_xlim(0.47, 0.77)
    ax2.set_xlabel("AUROC (324 causal PIP ≥ 0.50 vs. 18,389 background, 95% cluster CI)")

    # Shared legend explaining NC (light) vs CD (dark) stacking cleanly at top
    leg_h = [
        Patch(facecolor="#2DD4BF", label="Combo: 449 NC loci"),
        Patch(facecolor="#0F766E", label="Combo: 45 CD loci"),
        Patch(facecolor="#60A5FA", label="SUTTON: 449 NC loci"),
        Patch(facecolor="#0B4F8A", label="SUTTON: 45 CD loci"),
        Patch(facecolor="#CBD5E1", label="Baselines: NC"),
        Patch(facecolor="#475569", label="Baselines: CD"),
        Patch(facecolor="#B45309", label="Direct annot. control"),
    ]
    fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.56, 0.995), ncol=4,
               columnspacing=1.1, handletextpad=0.45, fontsize=8.6)
    save_fig(fig, "nmi_fig5_finemapping.png")
    plt.close(fig)


if __name__ == "__main__":
    analyze_and_render()
