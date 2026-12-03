"""Step 12D (Local): Render updated publication-grade Figures 5, 6, and 7 for Manuscript Draft v8.
  - Figure 5 (poster_chart2_sutton_finemapping.png): Updated with Fine1D 0.05-tau LODO EB-SuSiE
    results including 3-Way (AVI + GPN-M447 + SUTTON = +62.71), AVI+SUTTON (+55.07),
    PolyFun+SUTTON (+53.48), SUTTON (+45.07), Direct Track OR calibration control (+26.20),
    GPN-Star-M447 (-LLR = +23.01), and unified '324 causal / 18,713 total SNVs' axis label.
  - Figure 6 (poster_chart3_hd_variant_recovery.png): Adds CADD v1.7 (AUROC 0.811, AUPRC 0.448)
    and Coding/Splice Indicator (AUROC 0.937, AUPRC 0.199) to Panel B, framed transparently as
    an interpretability & prioritization case study (11/12 coding/splice, 11/12 odd chr).
  - Figure 7 (integration_fuma_sutton_fpr_fnr.png): Reports both full-FUMA (N=2,400) and
    within-GWS (N=927) FPR denominators transparently on Panel A.
"""

import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
ART_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step9p_render_all_ft_poster_charts as s9p

C_NAVY = "#0F4C81"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_SLATE = "#64748B"
C_CRIMSON = "#BE123C"
C_PURPLE = "#7C3AED"
FT_BG = "#FFFFFF"
FT_TEXT = "#111827"
FT_MUTED = "#4B5563"
FT_AXIS = "#9CA3AF"
FT_GRID = "#E5E7EB"
FT_NEUTRAL = "#CBD5E1"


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
        return roc_all, roc_nc, roc_cd, se, obs, p
    return roc_all, roc_nc, roc_cd, se, np.nan, np.nan


def render_fig5_finemapping():
    s9p.setup_rc()
    p500 = BASE / "results/prospective_500"
    eval_dir = p500 / "eval_prereg"

    df12 = pd.read_csv(eval_dir / "step12b_calibration_and_tracks_per_locus.tsv", sep="\t")
    df_m8 = pd.read_csv(eval_dir / "or_gate_master_table_p500.tsv", sep="\t").set_index("model")
    snvs = pd.read_csv(p500 / "prospective500_snvs_annotated.tsv", sep="\t")
    df_pip = pd.read_csv(eval_dir / "unif_pip_p500.tsv", sep="\t")
    m_pip = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    cd_lids = set(m_pip.loc[(m_pip["unif_pip"] >= 0.10) & (m_pip["consequence_gencode"] == "cds_exon"), "locus_id"])

    # Load variant-level scores for exact AUROC + cluster bootstrap SE/p
    raw6e = BASE / "results/step6e_20b_raw"
    u_meta, u_mats = s6g.load_sparse_6e(p500 / "stage8_20b_61m_prospective500_sparse.npz")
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
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv", "phylop447_p500.tsv", "gpn_star_p500.tsv", "meuleman_dhs_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(p500 / fn, sep="\t"), on="variant_id", how="left")
    sub = m_pip.merge(u_sc, on="variant_id", how="left")
    sub = sub[((sub["unif_pip"] >= 0.5) | (sub["unif_pip"] < 0.05)) & sub["polyfun_log_snpvar_mean5"].notna() & sub["avi_phred"].notna() & sub["cadd_v17_phred"].notna()].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    ph = sub["phyloP447way"].fillna(0).values
    sub["sutton"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_ph03"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["nc_dhs"].values), -3, 5))
    sub["gpn_nllr"] = -sub["gpn_m447_llr"].values
    sub["avi_sutton"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["sutton"].values)
    sub["pf_sutton"] = 0.5 * zs(sub["polyfun_log_snpvar_mean5"].values) + 0.5 * zs(sub["sutton"].values)
    sub["avi_gpn"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["gpn_nllr"].values)
    sub["three_way"] = (zs(sub["avi_phred"].values) + zs(sub["gpn_nllr"].values) + zs(sub["sutton"].values)) / 3.0
    sub["cds_x_ph"] = (sub["consequence_gencode"] == "cds_exon").astype(float).values * np.maximum(ph, 0)
    sub["ph_x_dhs"] = np.maximum(ph, 0) * sub["dhs_log_sig"].fillna(0).values
    sub["track_or"] = np.logaddexp(np.log(0.05) + np.clip(zs(sub["cds_x_ph"].values), -3, 8), np.log(0.95) + np.clip(zs(sub["ph_x_dhs"].values), -3, 5))

    piv = df12.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())
    nc_lids = [l for l in all_lids if l not in cd_lids]
    cd_lids_l = [l for l in all_lids if l in cd_lids]

    rng = np.random.default_rng(42)
    def get_elbo(p12_key, m8_key=None, vs_p12_key=None):
        if p12_key is not None:
            va = piv.loc[all_lids, p12_key].values
            vn = piv.loc[nc_lids, p12_key].values
            vc = piv.loc[cd_lids_l, p12_key].values
            if vs_p12_key is not None:
                d = va - piv.loc[all_lids, vs_p12_key].values
            else:
                d = va
            signs = rng.choice([-1.0, 1.0], size=(20000, len(d)))
            p_perm = float((np.abs((signs * d[None, :]).sum(axis=1)) >= abs(d.sum())).mean())
            return float(va.sum()), float(vn.sum()), float(vc.sum()), p_perm
        r = df_m8.loc[m8_key]
        return float(r["elbo_all"]), float(r["elbo_nc"]), float(r["elbo_cd"]), float(r["p_elbo_perm"])

    specs = [
        # (Label, cat, p12_key, m8_key, vs_p12_key, score_col, vs_score_col, vs_lbl)
        ("3-Way: AVI + GPN-M447 + SUTTON",        "Combo",    "Fine1D: 3-Way (AVI + GPN-M447 + SUTTON)",  None, "Fine1D: AVI + GPN-M447 (-LLR)", "three_way", "avi_gpn",   "AVI+GPN"),
        ("AlphaGenome AVI + SUTTON",              "Combo",    "Fine1D: AVI + SUTTON",                     None, "Fine1D: AlphaGenome AVI",       "avi_sutton","avi_phred", "AVI"),
        ("PolyFun BLF + SUTTON",                  "Combo",    "Fine1D: PolyFun + SUTTON",                 None, "Fine1D: PolyFun BLF",           "pf_sutton", "polyfun_log_snpvar_mean5", "PolyFun"),
        ("AVI + GPN-Star-M447 (−LLR)",            "Baseline", "Fine1D: AVI + GPN-M447 (-LLR)",            None, None,                            "avi_gpn",   None, None),
        ("SUTTON (Evo 2 20B* SAE, 0 GWAS)",       "Ours",     "Fine1D: SUTTON (Evo 2 20B SAE)",           None, None,                            "sutton",    None, None),
        ("AlphaGenome AVI",                       "Baseline", "Fine1D: AlphaGenome AVI",                  None, None,                            "avi_phred", None, None),
        ("PolyFun BLF (187 ann.)",                "Baseline", "Fine1D: PolyFun BLF",                      None, None,                            "polyfun_log_snpvar_mean5", None, None),
        ("Borzoi-SNIFF",                          "Baseline", None, "Borzoi-SNIFF (BLF+Borzoi-102)",      None, "sniff_log_snpvar_mean5",        None, None),
        ("Direct Track OR (PhyloP+DHS+CDS)",      "Control",  "Direct Track OR: Bayes-OR(CDS*Ph, Ph*DHS)",None, None,                            "track_or",  None, None),
        ("GPN-Star-M447 (−LLR, 447-mammal)",      "Baseline", "Fine1D: GPN-Star-M447 (-LLR)",             None, None,                            "gpn_nllr",  None, None),
        ("CADD v1.7",                             "Baseline", None, "CADD v1.7 PHRED (linear)",           None, "cadd_v17_phred",                None, None),
        ("Evo 2 20B* Dense L2 (no SAE)",          "Ablation", None, "20B Dense L2 (no SAE)",              None, "dense_l2",                      None, None),
    ]

    rows = []
    for lbl, cat, p12, m8, vs12, scol, vs_scol, vs_lbl in specs:
        ea, en, ec, pe = get_elbo(p12, m8, vs12)
        ra, rn, rc, rse, droc, proc = _cluster_boot_roc(sub, scol, vs_scol, n_boot=2000)
        rows.append(dict(label=lbl, cat=cat, elbo_all=ea, elbo_nc=en, elbo_cd=ec, p_elbo=pe,
                         vs_lbl=vs_lbl, roc_all=ra, roc_nc=rn, roc_cd=rc, roc_se=rse, droc=droc, p_roc=proc))
    df_p = pd.DataFrame(rows)

    cat_color = {"Combo": C_TEAL, "Ours": C_NAVY, "Baseline": C_SLATE, "Control": C_AMBER, "Ablation": FT_NEUTRAL}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 8.3), sharey=True,
                                   gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.06})
    y_pos = np.arange(len(df_p))[::-1]
    colors = [cat_color[c] for c in df_p["cat"]]

    # Panel A: Fine1D Delta-ELBO
    s9p.style_ft_axes(ax1, grid_axis="x")
    ax1.barh(y_pos, df_p["elbo_all"].values, color=colors, edgecolor="none", height=0.66)
    ax1.axvline(0.0, color=FT_TEXT, lw=1.0)
    ax1.axhline(y_pos[3] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax1.axhline(y_pos[4] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax1.set_xlim(-2.0, 128.0)

    for yi, r in zip(y_pos, df_p.itertuples()):
        is_hi = r.cat in ("Ours", "Combo")
        if r.vs_lbl:
            txt = f"{r.elbo_all:+.1f}  (NC {r.elbo_nc:+.1f} | CD {r.elbo_cd:+.1f}; vs {r.vs_lbl} {s9p.fmt_p(r.p_elbo)})"
        else:
            txt = f"{r.elbo_all:+.1f}  (NC {r.elbo_nc:+.1f} | CD {r.elbo_cd:+.1f})"
        ax1.text(max(r.elbo_all, 0.0) + 1.1, yi, txt, va="center", ha="left", fontsize=8.45,
                 color=FT_TEXT if is_hi else FT_MUTED, fontweight="bold" if is_hi else "normal")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df_p["label"].values, fontsize=9.5)
    for tick, cat in zip(ax1.get_yticklabels(), df_p["cat"]):
        if cat in ("Ours", "Combo"):
            tick.set_fontweight("bold"); tick.set_color(FT_TEXT)
        elif cat == "Control":
            tick.set_color("#92400E")
        else:
            tick.set_color(FT_MUTED)
    ax1.set_xlabel("Held-out 5-fold LODO EB-SuSiE ΔELBO vs. uniform (nats; 0.05-step τ grid)", fontsize=9.6, color=FT_TEXT, labelpad=6)
    ax1.set_title("A. Prospective fine-mapping gain (494 loci, 29 diseases)", loc="left", fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    # Panel B: Sequence-only AUROC
    s9p.style_ft_axes(ax2, grid_axis="x")
    ax2.barh(y_pos, df_p["roc_all"].values - 0.5, left=0.5, color=colors, edgecolor="none", height=0.66)
    ax2.errorbar(df_p["roc_all"].values, y_pos, xerr=1.96 * df_p["roc_se"].values,
                 fmt="none", ecolor=FT_TEXT, elinewidth=1.05, capsize=2.5, zorder=5)
    ax2.axvline(0.5, color=FT_TEXT, lw=1.0)
    ax2.axhline(y_pos[3] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax2.axhline(y_pos[4] - 0.5, color=FT_AXIS, ls="--", lw=0.85)
    ax2.set_xlim(0.465, 0.805)

    for yi, r in zip(y_pos, df_p.itertuples()):
        is_hi = r.cat in ("Ours", "Combo")
        if r.vs_lbl:
            txt = f"{r.roc_all:.3f}  (Δ{r.droc:+.3f} vs {r.vs_lbl}, {s9p.fmt_p(r.p_roc)})"
        else:
            txt = f"{r.roc_all:.3f}  (NC {r.roc_nc:.3f} | CD {r.roc_cd:.3f})"
        x_t = max(r.roc_all + 1.96 * r.roc_se, r.roc_all) + 0.0045
        ax2.text(x_t, yi, txt, va="center", ha="left", fontsize=8.45,
                 color=FT_TEXT if is_hi else FT_MUTED, fontweight="bold" if is_hi else "normal")

    ax2.set_xlabel("Sequence-only AUROC (324 causal / 18,713 total SNVs, 95% cluster CI)", fontsize=9.6, color=FT_TEXT, labelpad=6)
    ax2.set_title("B. Sequence-only causal ranking & orthogonality gain", loc="left", fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    leg_handles = [
        Patch(facecolor=C_TEAL, label="Baseline + SUTTON combo"),
        Patch(facecolor=C_NAVY, label="SUTTON (Evo 2 20B* SAE, 0 GWAS)"),
        Patch(facecolor=C_SLATE, label="Published baselines"),
        Patch(facecolor=C_AMBER, label="Direct annotation mirror (even chr)"),
        Patch(facecolor=FT_NEUTRAL, label="Dense L2 ablation (no SAE)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.875), ncol=5,
               frameon=False, fontsize=8.8, columnspacing=1.1)

    s9p.add_ft_chrome(
        fig,
        "SUTTON reaches frontier fine-mapping parity solo and improves every baseline in combination",
        "Held-out 5-fold LODO EB-SuSiE ΔELBO (0.05-step τ) and causal-variant AUROC across 494 even-chromosome tight-LD disease loci",
        "Note: *Evo 2 20B = block 19 half-depth trunk of Evo 2 40B; 100% single-sequence at inference, 0 GWAS labels. Panel A combo p-values = paired locus permutation vs. baseline without SUTTON. Panel B ΔAUROC = 2,000 cluster bootstraps.",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.20, right=0.975, top=0.79, bottom=0.115, wspace=0.06)
    s9p.save_ft(fig, [
        eval_dir / "poster_chart2_sutton_finemapping.png",
        eval_dir / "or_gate_prospective494_chart.png",
        ART_DIR / "poster_chart2_sutton_finemapping.png",
        ART_DIR / "or_gate_prospective494_chart.png",
    ])
    print("[saved] Updated Figure 5 (poster_chart2_sutton_finemapping.png)")


def render_fig6_hd():
    s9p.setup_rc()
    res_dir = BASE / "results"
    bench = pd.read_csv(res_dir / "step1_benchmarks_inventory.tsv", sep="\t")
    vdf = pd.read_csv(res_dir / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    hd_ext = pd.read_csv(res_dir / "hd_snvs_with_external_baselines.tsv", sep="\t")

    pretty_names = {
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

    m = hd_ext[["variant_id", "rsid", "locus_id", "ld_cluster_r2_02"]].rename(
        columns={"ld_cluster_r2_02": "ld_cluster"}
    ).copy()
    m = m.merge(vdf[["variant_id", "sutton_raw", "avi_phred", "cadd_v17_phred"]].drop_duplicates("variant_id"), on="variant_id", how="left")

    rows = []
    for b in bench.itertuples():
        cl = m[m["ld_cluster"] == b.ld_cluster]
        sub_b = m[m["variant_id"] == b.variant_id].iloc[0]
        r_sut, n_c = rk(cl, "sutton_raw", float(sub_b["sutton_raw"]))
        r_avi, _   = rk(cl, "avi_phred", float(sub_b["avi_phred"]))
        r_cad, _   = rk(cl, "cadd_v17_phred", float(sub_b["cadd_v17_phred"]))
        pct_sut = 100.0 * (1.0 - (r_sut - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_avi = 100.0 * (1.0 - (r_avi - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        pct_cad = 100.0 * (1.0 - (r_cad - 1.0) / max(n_c - 1.0, 1.0)) if n_c > 1 else 100.0
        rows.append(dict(rsid=b.rsid, tier=b.tier, label=pretty_names[b.rsid], n_c=n_c,
                         r_sut=r_sut, pct_sut=pct_sut, pct_avi=pct_avi, pct_cad=pct_cad))
    df_a = pd.DataFrame(rows)
    df_a = df_a[df_a["n_c"] > 1].copy()
    df_a["is_t1"] = df_a["tier"].str.startswith("Tier1").astype(int)
    df_a = df_a.sort_values(["is_t1", "pct_sut", "n_c"], ascending=[False, False, False]).reset_index(drop=True)

    P_var = set(bench["rsid"].astype(str))
    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    sc = vdf.drop_duplicates("rs_key")
    sc = sc[sc["sutton_raw"].notna() & sc["pip_unif"].notna()].copy()
    y = sc["rs_key"].isin(P_var).astype(int).values
    vc = sc["most_severe_consequence"].astype(str).str.lower()
    sc["is_cod_spl"] = vc.str.contains("missense|splice|stop|frameshift|coding|cds").astype(float)
    sc["cadd_fill"] = sc["cadd_v17_phred"].fillna(sc["cadd_v17_phred"].median())

    curves = [
        ("Pure SUTTON (0 GWAS)", sc["sutton_raw"].values, C_NAVY, 2.8, "-"),
        ("SUTTON + SuSiE (τ=0.25)", sc["pip_sutton"].values, C_TEAL, 2.2, "-"),
        ("Pure SuSiE (GWAS LD)", sc["pip_unif"].values, C_SLATE, 2.0, "--"),
        ("CADD v1.7", sc["cadd_fill"].values, C_AMBER, 2.0, "-."),
        ("Coding/Splice indicator", sc["is_cod_spl"].values, C_PURPLE, 1.8, ":"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.7),
                                   gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24})

    # Panel A
    s9p.style_ft_axes(ax1, grid_axis="x")
    y_a = np.arange(len(df_a))[::-1]
    ax1.axvline(50.0, color=FT_AXIS, lw=1.0, ls="--", zorder=1)
    ax1.axvline(df_a["pct_sut"].mean(), color=C_NAVY, lw=1.3, ls=":", alpha=0.75, zorder=2)
    n_t1 = int(df_a["is_t1"].sum())
    ax1.axhline(y_a[n_t1 - 1] - 0.5, color=FT_AXIS, lw=0.85, ls="--", alpha=0.85)
    ax1.hlines(y_a, 0.0, df_a["pct_sut"], color="#93c5fd", lw=4.2, alpha=0.75, zorder=3)
    ax1.scatter(df_a["pct_avi"], y_a, s=64, facecolors=FT_BG, edgecolors=C_SLATE, marker="D", linewidths=1.5, zorder=6)
    ax1.scatter(df_a["pct_cad"], y_a, s=60, facecolors=FT_BG, edgecolors=C_AMBER, marker="^", linewidths=1.5, zorder=7)
    ax1.scatter(df_a["pct_sut"], y_a, s=115, c=C_NAVY, marker="o", edgecolors=FT_BG, linewidths=1.1, zorder=8)
    for yi, r in zip(y_a, df_a.itertuples()):
        rk_str = f"#{int(round(r.r_sut))}/{int(r.n_c)}"
        ax1.text(103.0, yi, f"{rk_str:>7s} ({r.pct_sut:4.1f}%)", va="center", ha="left", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax1.set_yticks(y_a)
    ax1.set_yticklabels(df_a["label"].values, fontsize=9.0, color=FT_TEXT)
    for tick, is_t1 in zip(ax1.get_yticklabels(), df_a["is_t1"]):
        if is_t1: tick.set_fontweight("bold")
    ax1.set_xlim(0.0, 128.0); ax1.set_ylim(-2.15, len(df_a) - 0.05)
    ax1.set_xticks([0, 25, 50, 75, 100]); ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.text(3.0, y_a[0] + 0.42, "Tier 1 (experimentally validated)", fontsize=8.0, color=C_NAVY, fontweight="bold")
    ax1.text(3.0, y_a[n_t1] + 0.22, "Tier 2 (canonical HD modifiers)", fontsize=8.0, color=FT_MUTED, fontweight="bold")
    ax1.text(2.0, -1.25,
             f"Mean within-block percentile (11 HD LD blocks):  SUTTON = {df_a['pct_sut'].mean():.1f}% (median {df_a['pct_sut'].median():.1f}%)\n"
             f"vs. CADD v1.7 = {df_a['pct_cad'].mean():.1f}%  |  AlphaGenome AVI = {df_a['pct_avi'].mean():.1f}%",
             ha="left", va="center", fontsize=8.1, color=FT_TEXT, linespacing=1.32)
    ax1.set_xlabel("Sequence-only rank percentile inside tight-LD block (0 GWAS)", fontsize=9.6, color=FT_TEXT, labelpad=6)
    ax1.set_title("A. Within-LD-block recovery (11 multi-SNV HD blocks)", loc="left", fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    # Panel B
    s9p.style_ft_axes(ax2, grid_axis="both")
    gx = np.linspace(0, 35, 50)
    ax2.plot(gx, gx, color=FT_GRID, lw=1.1, ls=":", zorder=1)
    y_lbls = [100.0, 89.5, 79.0, 68.5, 57.5]
    for (nm, vals, col, lw, ls), yl in zip(curves, y_lbls):
        fpr, tpr, _ = roc_curve(y, vals.astype(float))
        roc = roc_auc_score(y, vals); pr = average_precision_score(y, vals)
        ax2.step(100.0 * fpr, 100.0 * tpr, where="post", color=col, lw=lw, ls=ls, zorder=6 if "SUTTON" in nm else 4)
        ax2.text(35.8, yl, f"{nm}\nAUROC {roc:.3f} · AUPRC {pr:.3f}",
                 va="center", ha="left", fontsize=8.1, fontweight="bold" if "SUTTON" in nm else "normal", color=col, linespacing=1.18)

    fpr_sut, tpr_sut, _ = roc_curve(y, sc["sutton_raw"].values.astype(float))
    x100 = 100.0 * fpr_sut[int(np.argmax(tpr_sut >= 0.999))]
    ax2.scatter([x100], [100.0], s=80, c=C_NAVY, edgecolors=FT_BG, linewidths=1.2, zorder=10)
    ax2.annotate(f"Pure SUTTON hits 12/12\n(0% FNR) at {x100:.1f}% GWS FPR",
                 xy=(x100 - 0.3, 99.6), xytext=(3.8, 89.5),
                 arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.3, connectionstyle="arc3,rad=-0.10"),
                 fontsize=8.2, fontweight="bold", color=C_NAVY, linespacing=1.22)

    ax2.set_xlim(0.0, 35.0); ax2.set_ylim(0.0, 105.0)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30, 35]); ax2.set_xticklabels(["0%", "5%", "10%", "15%", "20%", "25%", "30%", "35%"])
    ax2.set_yticks([0, 25, 50, 75, 100]); ax2.set_yticklabels(["0%\n(0/12)", "25%\n(3/12)", "50%\n(6/12)", "75%\n(9/12)", "100%\n(12/12)"])
    ax2.set_xlabel("Within-GWS false positive rate (N = 927 GWS negatives)", fontsize=9.6, color=FT_TEXT, labelpad=6)
    ax2.set_ylabel("Known HD modifier recall (1 − FNR)", fontsize=9.6, color=FT_TEXT)
    ax2.set_title("B. Matched-FPR recovery across 939 GWS SNVs", loc="left", fontsize=11.0, fontweight="bold", color=FT_TEXT, pad=9)

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markersize=8.0, label="Pure SUTTON (0 GWAS)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=FT_BG, markeredgecolor=C_AMBER, markeredgewidth=1.5, markersize=7.0, label="CADD v1.7"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=FT_BG, markeredgecolor=C_SLATE, markeredgewidth=1.5, markersize=6.8, label="AlphaGenome AVI"),
        Line2D([0], [0], color=C_TEAL, lw=2.2, label="SUTTON + SuSiE"),
        Line2D([0], [0], color=C_PURPLE, lw=1.8, ls=":", label="Coding/Splice indicator"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.870), ncol=5, frameon=False, fontsize=8.7, columnspacing=1.1, handletextpad=0.4)

    s9p.add_ft_chrome(
        fig,
        "Huntington's disease case study: SUTTON prioritizes known modifiers alongside CADD, SuSiE, and coding baselines",
        "Within-LD-block ranking (left) and matched-FPR recall across N = 939 GeM-HD 2025 GWS SNVs (12 known modifiers: 11/12 coding/splice, 11/12 on odd chromosomes)",
        "Note: Because 11/12 known HD modifiers are coding/splice and lie on odd chromosomes, this cohort serves as a clinical prioritization and interpretability case study rather than an out-of-chromosome non-coding benchmark. Pure SUTTON matches Coding/Splice AUROC (0.932 vs. 0.937) at 1.7× higher AUPRC (0.336 vs. 0.199).",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.19, right=0.845, top=0.775, bottom=0.125, wspace=0.25)
    s9p.save_ft(fig, [
        res_dir / "fuma_bayes_or_redo/poster_chart3_hd_variant_recovery.png",
        ART_DIR / "poster_chart3_hd_variant_recovery.png",
    ])
    print("[saved] Updated Figure 6 (poster_chart3_hd_variant_recovery.png)")


def render_fig7_fuma():
    s9p.setup_rc()
    res_dir = BASE / "results"
    drv = res_dir / "fuma_bayes_or_redo/drive_inputs"
    f22_s = set(pd.read_csv(drv / "fuma_2022/snps.txt", sep="\t")["rsID"].dropna().astype(str))
    f25_s = set(pd.read_csv(drv / "fuma_2025/FUMA_job789636/snps.txt", sep="\t")["rsID"].dropna().astype(str))
    f22_g = set(pd.read_csv(drv / "fuma_2022/genes.txt", sep="\t")["symbol"].dropna().astype(str))
    f25_g = set(pd.read_csv(drv / "fuma_2025/FUMA_job789636/genes.txt", sep="\t")["symbol"].dropna().astype(str))
    vdf = pd.read_csv(res_dir / "fuma_bayes_or_redo/fuma2025_sutton_variants.tsv", sep="\t")
    bench = pd.read_csv(res_dir / "step1_benchmarks_inventory.tsv", sep="\t")

    P_var = set(bench["rsid"].astype(str))
    vdf["rs_key"] = vdf["rsid"].fillna(vdf["rsID"]).astype(str)
    vd = vdf.drop_duplicates("rs_key").copy()
    U_var = f22_s | f25_s | set(vd["rs_key"])
    U_gws = set(vd[vd["sutton_raw"].notna()]["rs_key"])
    N_gws = len(U_gws - P_var)
    sut_sorted = vd[vd["sutton_raw"].notna()].sort_values("sutton_raw", ascending=False)
    s_top25 = set(sut_sorted.head(235)["rs_key"])
    s_lt1 = set(sut_sorted.head(25)["rs_key"])

    def cm(name, S, U, P, show_gws=False):
        N = U - P
        Su = S & U
        tp = len(Su & P); fp = len(Su & N); fn = len(P - Su)
        gws_fpr = 100.0 * len((S & U_gws) - P) / N_gws if show_gws else np.nan
        return {"name": name, "tp": tp, "n_pos": len(P), "fp": fp, "n_neg": len(N),
                "fpr": 100.0 * fp / len(N), "fnr": 100.0 * fn / len(P),
                "ppv": 100.0 * tp / max(tp + fp, 1), "gws_fpr": gws_fpr}

    df_v = pd.DataFrame([
        cm("FUMA 2025 (all candidates)",             f25_s,                  U_var, P_var, False),
        cm("FUMA 2022 (all candidates)",             f22_s,                  U_var, P_var, False),
        cm("FUMA 2022 ∩ FUMA 2025",                  f22_s & f25_s,          U_var, P_var, False),
        cm("Pure SUTTON (Top 25% of GWS)",           s_top25,                U_var, P_var, True),
        cm("Pure SUTTON (Top 2.7% of GWS)",          s_lt1,                  U_var, P_var, True),
        cm("FUMA 2025 ∩ Pure SUTTON (Top 25%)",      f25_s & s_top25,        U_var, P_var, True),
        cm("FUMA 22 ∩ FUMA 25 ∩ SUTTON (Top 25%)",   f22_s & f25_s & s_top25,U_var, P_var, True),
        cm("FUMA 22 ∩ FUMA 25 ∩ SUTTON (Top 2.7%)",  f22_s & f25_s & s_lt1,  U_var, P_var, True),
    ])

    CANON = {"MLH1", "MSH3", "PMS1", "PMS2", "FAN1", "LIG1", "RRM2B", "TCERG1"}
    U_gene = f22_g | f25_g | CANON
    g_lt1 = set(sut_sorted.head(25)["best_gene"].dropna().astype(str))
    df_g = pd.DataFrame([
        cm("FUMA 2025 (all mapped)",                 f25_g,                  U_gene, CANON),
        cm("FUMA 2022 (all mapped)",                 f22_g,                  U_gene, CANON),
        cm("FUMA 2022 ∩ FUMA 2025",                  f22_g & f25_g,          U_gene, CANON),
        cm("Pure SUTTON (Top 2.7% of GWS)",          g_lt1,                  U_gene, CANON),
        cm("FUMA 2025 ∩ Pure SUTTON (Top 2.7%)",     f25_g & g_lt1,          U_gene, CANON),
        cm("FUMA 22 ∩ FUMA 25 ∩ SUTTON (Top 2.7%)",  f22_g & f25_g & g_lt1,  U_gene, CANON),
    ])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.4, 7.9),
                                   gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.56})

    def draw_err_panel(ax, df_p, title, note_txt, sep_idx, y_pad_bot, show_gws_note=False):
        s9p.style_ft_axes(ax, grid_axis="x")
        y = np.arange(len(df_p))[::-1].astype(float)
        h = 0.34
        ax.barh(y + h / 2, df_p["fpr"].values, height=h, color=C_CRIMSON, edgecolor="none", alpha=0.90)
        ax.barh(y - h / 2, df_p["fnr"].values, height=h, color=C_AMBER,   edgecolor="none", alpha=0.90)
        for s_i in sep_idx:
            ax.axhline(y[s_i] - 0.5, color=FT_AXIS, lw=0.85, ls="--")
        for yi, r in zip(y, df_p.itertuples()):
            is_hi = "SUTTON" in r.name
            fw = "bold" if is_hi else "normal"
            fpr_fmt = f"{r.fpr:.2f}%" if r.fpr < 1.0 else f"{r.fpr:4.1f}%"
            if show_gws_note and np.isfinite(r.gws_fpr):
                g_fmt = f"{r.gws_fpr:.2f}%" if r.gws_fpr < 1.0 else f"{r.gws_fpr:.1f}%"
                fpr_txt = f"{fpr_fmt} full ({r.fp}/2,400) · {g_fmt} GWS"
            else:
                fpr_txt = f"{fpr_fmt} ({r.fp}/{r.n_neg} FP)"
            ax.text(r.fpr + 1.5, yi + h / 2, fpr_txt, va="center", ha="left", fontsize=8.0, fontweight=fw, color="#881337")
            ax.text(r.fnr + 1.5, yi - h / 2, f"{r.fnr:4.1f}% ({r.tp}/{r.n_pos} TP · PPV {r.ppv:.1f}%)",
                    va="center", ha="left", fontsize=8.0, fontweight=fw, color="#92400E")
        ax.set_yticks(y); ax.set_yticklabels(df_p["name"].values, fontsize=9.1)
        for tick, nm in zip(ax.get_yticklabels(), df_p["name"]):
            if "SUTTON" in nm: tick.set_fontweight("bold"); tick.set_color(C_NAVY)
            else: tick.set_color(FT_TEXT)
        ax.set_xlim(0.0, 158.0); ax.set_ylim(y_pad_bot, len(df_p) - 0.30)
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("Error rate (%) — lower is better", fontsize=9.6, color=FT_TEXT, labelpad=6)
        ax.set_title(title, loc="left", fontsize=10.9, fontweight="bold", color=FT_TEXT, pad=9)
        ax.text(1.5, y_pad_bot + 0.72, note_txt, ha="left", va="center", fontsize=7.9, color=FT_TEXT, linespacing=1.34)

    draw_err_panel(
        ax1, df_v,
        title="A. Variant-level filtering (12 known HD modifiers · full N = 2,412 / GWS N = 939)",
        note_txt=(
            "• Both denominators shown transparently: full FUMA universe (N = 2,400 neg) and within-GWS (N = 927 neg).\n"
            "• Triple consensus (FUMA 22 ∩ FUMA 25 ∩ SUTTON Top 2.7%) reaches 0.33% full-universe / 0.86% within-GWS FPR\n"
            "  (8 undiscovered candidates; 33.3% PPV among known modifiers)."
        ),
        sep_idx=[2, 4], y_pad_bot=-2.00, show_gws_note=True,
    )
    draw_err_panel(
        ax2, df_g,
        title="B. Gene-level filtering (8 canonical modifiers · N = 82)",
        note_txt=(
            "• At the Top 2.7% variant cutoff, Pure SUTTON reaches 9.5% gene FPR (6/8 canonical retained, 46.2% PPV).\n"
            "• Intersecting with FUMA 2025 cuts gene FPR 10× vs. FUMA 2025 alone (93.2% to 9.5%, 6/8 TP).\n"
            "• Triple intersection drops gene FPR to 5.4% (4 non-canonical genes remaining, 55.6% PPV)."
        ),
        sep_idx=[2, 3], y_pad_bot=-1.65, show_gws_note=False,
    )

    leg_handles = [
        Patch(facecolor=C_CRIMSON, alpha=0.90, label="False positive rate — FPR (LD bystanders called)"),
        Patch(facecolor=C_AMBER,   alpha=0.90, label="False negative rate — FNR (known HD variants / modifiers missed)"),
    ]
    fig.legend(handles=leg_handles, loc="upper left", bbox_to_anchor=(0.052, 0.870), ncol=2, frameon=False, fontsize=9.1, columnspacing=1.8)
    s9p.add_ft_chrome(
        fig,
        "Combining FUMA with Pure SUTTON sharply filters LD bystanders at both full-FUMA and within-GWS denominators",
        "FPR and FNR for FUMA 2022, FUMA 2025, Pure SUTTON (Evo 2 20B* SAE, 0 GWAS), and their intersections on Huntington's disease",
        "Source: FUMA 2022 & FUMA 2025 (FUMA_job789636) candidate tables intersected with frozen Pure SUTTON sequence ranks over GeM-HD 2025 GWS SNVs (939 GWS; 2,412 full FUMA union; 82 mapped genes).",
        left=0.055, top=0.970, bottom=0.015,
    )
    fig.subplots_adjust(left=0.22, right=0.975, top=0.785, bottom=0.115, wspace=0.56)
    s9p.save_ft(fig, [
        res_dir / "fuma_bayes_or_redo/integration_fuma_sutton_fpr_fnr.png",
        ART_DIR / "integration_fuma_sutton_fpr_fnr.png",
    ])
    print("[saved] Updated Figure 7 (integration_fuma_sutton_fpr_fnr.png)")


if __name__ == "__main__":
    render_fig5_finemapping()
    render_fig6_hd()
    render_fig7_fuma()
