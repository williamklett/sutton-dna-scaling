"""Step 7E (Local): Strictly Non-Coding LODO EB-SuSiE & GWAS-Blind Annotation-Stratified Tau Audit.

Answers two exact scientific questions with 100% symmetric treatment of EVERY baseline
(Evo 2 20B 61M SAE, Google DeepMind AlphaGenome AVI, Calico Borzoi-102, CADD v1.7):

  Part 1 — Pure Non-Coding LODO EB-SuSiE (fine low-tau grid: 0.0..0.75):
    Standardize AND fit tau strictly on training-fold non-coding loci (5-fold strictly
    disease-disjoint CV, ex-SLC2A9 in both train & test). Reports BOTH:
      (a) 48 loci with no coding-exon GWAS signal (unif_pip >= 0.10 in cds_exon)
      (b) Strictly GWAS-blind subset of loci with ZERO cds_exon candidate SNVs in the window.

  Part 2 — 100% GWAS-Blind Coding/Non-Coding 2-Slope (tau_nc, tau_cd) across ALL 59 Clean Loci:
    Uses ONLY GENCODE cds_exon membership (zero GWAS peeking):
      log pi_j = tau_nc * z_j * I(not cds_exon) + tau_cd * z_j * I(cds_exon)
    with (mu, sd) fit strictly on training-fold SNVs and (tau_nc, tau_cd) selected on
    training folds identically for every model.
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step7c_borzoi_head_to_head as s7c

TAU_GRID_NC = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75]
TAU_PAIRS_2D = [
    (0.00, 0.00),
    (0.00, 0.30), (0.00, 0.60), (0.00, 1.00),
    (0.15, 0.15), (0.15, 0.30), (0.15, 0.60), (0.15, 1.00),
    (0.30, 0.30), (0.30, 0.60), (0.30, 1.00),
    (0.50, 0.50), (0.50, 0.75), (0.50, 1.00),
]


def _eval_nc_only_lodo(task):
    warnings.filterwarnings("ignore")
    pname, grp, raw_by_lid, loci_meta, ld_map, unif_res, tau_grid, L_susie = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = min(5, len(diseases))
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []

    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        tr_vals = np.concatenate([raw_by_lid[l] for l in train_lids])
        mu = float(np.nanmean(tr_vals))
        sd = float(np.nanstd(tr_vals)) + 1e-8

        def std_loc(lid):
            v = raw_by_lid[lid]
            z = (v - mu) / sd
            return np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

        best_tau = 0.0
        best_tr = -np.inf
        for tau in tau_grid:
            if tau == 0.0:
                tr_elbo = 0.0
            else:
                tr_elbo = 0.0
                for l in train_lids:
                    ld = ld_map[l]
                    lp = tau * std_loc(l)
                    lp -= np.max(lp)
                    pi = np.exp(lp)
                    pi /= pi.sum()
                    el = susie_rss(
                        ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                        prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                    )["elbo"]
                    tr_elbo += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
            if tr_elbo > best_tr:
                best_tr = tr_elbo
                best_tau = tau

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                lp = best_tau * std_loc(lid)
                lp -= np.max(lp)
                pi = np.exp(lp)
                pi /= pi.sum()
                res_h = susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            rows.append({
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_lodo": best_tau,
                "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
            })
    return pname, rows


def _eval_2slope_lodo(task):
    """100% GWAS-blind coding vs non-coding 2-slope (tau_nc, tau_cd) LODO EB-SuSiE across all 59 loci."""
    warnings.filterwarnings("ignore")
    pname, grp, raw_by_lid, is_cd_by_lid, loci_meta, ld_map, unif_res, tau_pairs, L_susie = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = min(5, len(diseases))
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
    rows = []

    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        tr_vals = np.concatenate([raw_by_lid[l] for l in train_lids])
        mu = float(np.nanmean(tr_vals))
        sd = float(np.nanstd(tr_vals)) + 1e-8

        z_cache = {}
        for l in all_lids:
            z = (raw_by_lid[l] - mu) / sd
            z_cache[l] = np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

        # Cache (l, effective_key) within fold: loci with 0 cds_exon SNVs depend ONLY on tau_nc!
        elbo_cache = {}

        def get_de(l, t_nc, t_cd):
            cd_mask = is_cd_by_lid[l]
            has_cd = bool(cd_mask.any())
            key = (l, t_nc, t_cd if has_cd else -1.0)
            if key in elbo_cache:
                return elbo_cache[key]
            if t_nc == 0.0 and (not has_cd or t_cd == 0.0):
                elbo_cache[key] = 0.0
                return 0.0
            ld = ld_map[l]
            z = z_cache[l]
            lp = np.where(cd_mask, t_cd * z, t_nc * z)
            lp -= np.max(lp)
            pi = np.exp(lp)
            pi /= pi.sum()
            el = susie_rss(
                ld["z_alt"], ld["R"], n=ld["n_gwas"], L=L_susie,
                prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
            )["elbo"]
            de = float(el - unif_res[l]["elbo"])
            elbo_cache[key] = de
            return de

        best_pair = (0.0, 0.0)
        best_tr = -np.inf
        for t_nc, t_cd in tau_pairs:
            tr_elbo = sum(float(np.clip(get_de(l, t_nc, t_cd), -10.0, 10.0)) for l in train_lids)
            if tr_elbo > best_tr:
                best_tr = tr_elbo
                best_pair = (t_nc, t_cd)

        bt_nc, bt_cd = best_pair
        for lid in held_lids:
            m = meta_by_lid[lid]
            de = get_de(lid, bt_nc, bt_cd)
            rows.append({
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_nc": bt_nc, "tau_cd": bt_cd, "delta_elbo": de,
            })
    return pname, rows


def summarize_table(df, priors_order, dis_map, sub_masks=None):
    piv = df.pivot(index="locus_id", columns="prior", values="delta_elbo")
    out = []
    for pn, grp in priors_order:
        v = piv[pn].values
        vs = np.sort(v)
        rl = s7b.paired_perm_test(v, np.zeros(len(v)))
        nz = v[np.abs(v) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        row = {
            "grp": grp, "prior": pn,
            "sum": float(v.sum()),
            "trim2": float(vs[2:-2].sum()) if len(vs) > 6 else float(v.sum()),
            "med": float(np.median(v)),
            "pos": f"{int((v > 1e-6).sum())}/{len(v)}",
            "min": float(v.min()), "max": float(v.max()),
            "p_perm": rl["p_two"], "p_wilc": wp,
        }
        if "tau_lodo" in df.columns:
            row["tau"] = float(df[df["prior"] == pn]["tau_lodo"].mean())
        else:
            row["t_nc"] = float(df[df["prior"] == pn]["tau_nc"].mean())
            row["t_cd"] = float(df[df["prior"] == pn]["tau_cd"].mean())
        if sub_masks:
            for k, lids in sub_masks.items():
                row[k] = float(piv.loc[lids, pn].sum())
        out.append(row)
    return pd.DataFrame(out).sort_values(["grp", "sum"], ascending=[True, False]).reset_index(drop=True), piv


def main():
    t0 = time.time()
    data_dir = BASE / "results/multi_disease_20"
    out_dir = data_dir / "alphagenome_showdown/noncoding_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(data_dir / "20diseases_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(data_dir / "20diseases_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(data_dir / "stage7_20b_61m_20diseases_sparse.npz")
    u_uniq = pd.read_csv(data_dir / "20diseases_unique_snvs.tsv", sep="\t")
    avi = pd.read_csv(data_dir / "alphagenome_avi_20diseases.tsv", sep="\t")
    b_u = s7c.match_borzoi_table(u_uniq, data_dir / "borzoi102_20diseases.parquet", "rsid", "ref", "alt")
    b_u["variant_id"] = u_uniq["variant_id"].astype(str).values

    w = s7b.fit_odd_chr_weights(BASE / "results/step6e_20b_raw")
    L64, G64 = u_mats["loss_w64"], u_mats["gain_w64"]
    A64 = L64 + G64
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    med_u = w["odd_med_u"]

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "sae20b_m4_loss": np.asarray(L64 @ w["w_m4_sharp"]).ravel(),
        "sae20b_m4_ratio": np.log((np.asarray(A64 @ w["w_idf_ph_pos"]).ravel() + 0.05 * med_u) / (np.asarray(A64 @ w["w_ph_neg"]).ravel() + 0.05 * med_u)),
        "sae20b_ph03_share": np.asarray(A64 @ w["w_ph03"]).ravel() / (u64 + med_u),
        "sae20b_dhs_share": np.asarray(A64 @ w["w_dhs_enr"]).ravel() / (u64 + med_u),
        "sae20b_m2_bgnr_share": np.asarray(A64 @ w["w_m2_bgnr"]).ravel() / (u64 + med_u),
    })
    M_org_sust = np.asarray(A64 @ w["W_org_sust"]) / (u64[:, None] + med_u)
    ax_to_i = {a: i for i, a in enumerate(s6g.ORGAN_AXES)}
    for k, ax in enumerate(s6g.ORGAN_AXES):
        u_sc[f"org_sust_{ax}"] = M_org_sust[:, k]

    u_sc = u_sc.merge(avi, on="variant_id", how="left").merge(b_u[["variant_id", "borzoi_mean6_pc0"]], on="variant_id", how="left")
    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    snvs["sae20b_org_sust_enh"] = [getattr(r, f"org_sust_{r.organ_axis}") for r in snvs.itertuples()]

    loci_59 = [m for m in manifest.to_dict("records") if m["locus_id"] != "Gout_Urate_L1_chr4_9942k"]
    ld_map, snvs_by_lid, unif_res, is_cd_by_lid = {}, {}, {}, {}
    nc48_meta, zero_cds_lids, cd11_lids, amb_lids = [], [], [], []
    for m in loci_59:
        lid = m["locus_id"]
        d = np.load(data_dir / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        sub_l = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        snvs_by_lid[lid] = sub_l
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        res = susie_rss(ld_map[lid]["z_alt"], ld_map[lid]["R"], n=ld_map[lid]["n_gwas"], L=5, min_s_reg=0.05, tol=1e-4, max_iter=100)
        unif_res[lid] = res
        cd_mask = (sub_l["consequence_gencode"].values == "cds_exon")
        is_cd_by_lid[lid] = cd_mask
        if not cd_mask.any():
            zero_cds_lids.append(lid)
        if bool(((res["pip"] >= 0.10) & cd_mask).any()):
            cd11_lids.append(lid)
        else:
            nc48_meta.append(m)
        if float(np.max(res["pip"])) < 0.80:
            amb_lids.append(lid)

    nc48_lids = [m["locus_id"] for m in nc48_meta]
    nc48_amb = [l for l in nc48_lids if l in set(amb_lids)]
    print(f"Loci: total_clean={len(loci_59)} | nc48(no coding PIP>=0.1)={len(nc48_lids)} (ambig={len(nc48_amb)}) | zero_cds_window(GWAS-blind)={len(zero_cds_lids)} | cd11={len(cd11_lids)}", flush=True)

    def col_dict(col, log1p=False):
        return {lid: s7b.transform_raw(sub_l[col].values, log1p) for lid, sub_l in snvs_by_lid.items()}

    def exc_dict(col, thresh):
        return {lid: np.maximum(sub_l[col].values - thresh, 0.0) for lid, sub_l in snvs_by_lid.items()}

    def combo_dict(c1, l1, c2, l2, lids_ref=None):
        ref_lids = lids_ref if lids_ref is not None else list(snvs_by_lid.keys())
        v1 = np.concatenate([s7b.transform_raw(snvs_by_lid[l][c1].values, l1) for l in ref_lids])
        v2 = np.concatenate([s7b.transform_raw(snvs_by_lid[l][c2].values, l2) for l in ref_lids])
        m1, s1 = float(np.nanmean(v1)), float(np.nanstd(v1)) + 1e-8
        m2, s2 = float(np.nanmean(v2)), float(np.nanstd(v2)) + 1e-8
        return {
            lid: 0.5 * np.nan_to_num((s7b.transform_raw(sub_l[c1].values, l1) - m1) / s1, nan=0.0)
               + 0.5 * np.nan_to_num((s7b.transform_raw(sub_l[c2].values, l2) - m2) / s2, nan=0.0)
            for lid, sub_l in snvs_by_lid.items()
        }

    # --- PART 1: STRICTLY NON-CODING LODO EB-SuSiE (48 NC LOCI, FINE LOW-TAU GRID) ---
    priors_nc = [
        ("20B 61M M4 Ratio",                  "A", col_dict("sae20b_m4_ratio", False)),
        ("20B 61M M4 Cons-Sharp Loss (log)",  "A", col_dict("sae20b_m4_loss", True)),
        ("20B 61M PhyloP>0.3 Share",          "A", col_dict("sae20b_ph03_share", False)),
        ("20B 61M DHS Share (0-cons)",        "A", col_dict("sae20b_dhs_share", False)),
        ("20B 61M Org-Sust-Enh (0-cons)",     "A", col_dict("sae20b_org_sust_enh", False)),
        ("20B 61M M2 Bg-NonRep (0-cons)",     "A", col_dict("sae20b_m2_bgnr_share", False)),
        ("AlphaGenome AVI (Phred linear)",    "A", col_dict("avi_phred", False)),
        ("AlphaGenome AVI (Phred>5 excess)",  "A", exc_dict("avi_phred", 5.0)),
        ("AlphaGenome AVI (Raw logit)",       "A", col_dict("avi_raw", False)),
        ("Borzoi Mean-6 PC0",                 "A", col_dict("borzoi_mean6_pc0", False)),
        ("CADD v1.7 PHRED (linear)",          "A", col_dict("cadd_v17_phred", False)),
        ("AVI (lin) + 20B DHS (0-cons)",      "B", combo_dict("avi_phred", False, "sae20b_dhs_share", False, nc48_lids)),
        ("AVI (lin) + 20B M4 Loss",           "B", combo_dict("avi_phred", False, "sae20b_m4_loss", True, nc48_lids)),
        ("AVI (lin) + 20B M4 Ratio",          "B", combo_dict("avi_phred", False, "sae20b_m4_ratio", False, nc48_lids)),
    ]

    t1 = time.time()
    mp_ctx = multiprocessing.get_context("spawn")
    tasks_p1 = [(pn, grp, rd, nc48_meta, ld_map, unif_res, TAU_GRID_NC, 5) for pn, grp, rd in priors_nc]
    rows_p1 = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_nc_only_lodo, tasks_p1):
            rows_p1.extend(lrows)
    df_p1 = pd.DataFrame(rows_p1)
    df_p1.to_csv(out_dir / "part1_nc48_per_locus.tsv", sep="\t", index=False)
    dis_map_nc = df_p1.drop_duplicates("locus_id").set_index("locus_id")["disease"]
    zero_in_nc = [l for l in zero_cds_lids if l in set(nc48_lids)]
    s_p1, piv_p1 = summarize_table(
        df_p1, [(p, g) for p, g, _ in priors_nc], dis_map_nc,
        sub_masks={"nc_amb": nc48_amb, "zero_cds": zero_in_nc},
    )
    s_p1.to_csv(out_dir / "part1_nc48_summary.tsv", sep="\t", index=False)
    print(f"\n=== PART 1: STRICTLY NON-CODING LODO EB-SuSiE ({len(nc48_lids)} NC LOCI, FINE TAU GRID; {time.time()-t1:.1f}s) ===")
    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 240)
    print(s_p1.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    # --- PART 2: 100% GWAS-BLIND 2-SLOPE (tau_nc, tau_cd) ACROSS ALL 59 CLEAN LOCI ---
    priors_2d = [
        ("20B 61M M4 Ratio",                 "A", col_dict("sae20b_m4_ratio", False)),
        ("20B 61M PhyloP>0.3 Share",         "A", col_dict("sae20b_ph03_share", False)),
        ("20B 61M M4 Cons-Sharp Loss (log)", "A", col_dict("sae20b_m4_loss", True)),
        ("20B 61M DHS Share (0-cons)",       "A", col_dict("sae20b_dhs_share", False)),
        ("AlphaGenome AVI (Phred linear)",   "A", col_dict("avi_phred", False)),
        ("AlphaGenome AVI (Phred>5 excess)", "A", exc_dict("avi_phred", 5.0)),
        ("Borzoi Mean-6 PC0",                "A", col_dict("borzoi_mean6_pc0", False)),
        ("CADD v1.7 PHRED (linear)",         "A", col_dict("cadd_v17_phred", False)),
        ("AVI (lin) + 20B PhyloP>0.3",       "B", combo_dict("avi_phred", False, "sae20b_ph03_share", False)),
        ("AVI (lin) + 20B M4 Ratio",         "B", combo_dict("avi_phred", False, "sae20b_m4_ratio", False)),
    ]

    t2 = time.time()
    tasks_p2 = [(pn, grp, rd, is_cd_by_lid, loci_59, ld_map, unif_res, TAU_PAIRS_2D, 5) for pn, grp, rd in priors_2d]
    rows_p2 = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_2slope_lodo, tasks_p2):
            rows_p2.extend(lrows)
    df_p2 = pd.DataFrame(rows_p2)
    df_p2.to_csv(out_dir / "part2_2slope59_per_locus.tsv", sep="\t", index=False)
    dis_map_59 = df_p2.drop_duplicates("locus_id").set_index("locus_id")["disease"]
    s_p2, piv_p2 = summarize_table(
        df_p2, [(p, g) for p, g, _ in priors_2d], dis_map_59,
        sub_masks={"amb33": amb_lids, "nc48": nc48_lids, "cd11": cd11_lids},
    )
    s_p2.to_csv(out_dir / "part2_2slope59_summary.tsv", sep="\t", index=False)
    print(f"\n=== PART 2: 100% GWAS-BLIND 2-SLOPE (tau_nc, tau_cd) LODO EB-SuSiE (ALL 59 CLEAN LOCI; {time.time()-t2:.1f}s) ===")
    print(s_p2.to_string(index=False, float_format=lambda x: f"{x:+.3f}" if abs(x) < 100 else f"{x:.2f}"), flush=True)

    print("\n=== PART 2 PAIRED SIGNIFICANCE (2-SLOPE FAIR COMPARISON, ALL 59 LOCI) ===")
    for a, b in [
        ("20B 61M M4 Ratio", "AlphaGenome AVI (Phred linear)"),
        ("20B 61M M4 Ratio", "AlphaGenome AVI (Phred>5 excess)"),
        ("20B 61M M4 Ratio", "CADD v1.7 PHRED (linear)"),
        ("20B 61M M4 Ratio", "Borzoi Mean-6 PC0"),
        ("AVI (lin) + 20B PhyloP>0.3", "AlphaGenome AVI (Phred linear)"),
        ("AVI (lin) + 20B PhyloP>0.3", "CADD v1.7 PHRED (linear)"),
    ]:
        rl = s7b.paired_perm_test(piv_p2[a].values, piv_p2[b].values)
        d = piv_p2[a].values - piv_p2[b].values
        wp = float(stats.wilcoxon(d[np.abs(d) > 1e-9]).pvalue)
        nc_d = float((piv_p2.loc[nc48_lids, a] - piv_p2.loc[nc48_lids, b]).sum())
        cd_d = float((piv_p2.loc[cd11_lids, a] - piv_p2.loc[cd11_lids, b]).sum())
        print(f"  {a:30s} vs {b:32s} | all={rl['sum_diff']:+6.2f} ({rl['wins']:2d}W/{rl['losses']:2d}L, perm_p={rl['p_two']:.4f}, wilc_p={wp:.4f}) | NC48={nc_d:+5.2f}, CD11={cd_d:+6.2f}")
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
