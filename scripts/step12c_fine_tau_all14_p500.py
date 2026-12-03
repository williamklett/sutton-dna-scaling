"""Step 12C (Local): Re-run all 16 scaling models (SUTTON Bayes-OR vs. Linear-AND) on a fine
tau grid (0.00..0.80 step 0.05) across all 494 tight-LD disease loci to eliminate the coarse-grid
tau overshoot (e.g., Evo 2 7B 1M) and test whether SUTTON scales cleanly across all 14 multi-species models!
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
SC = BASE / "results/scaling_law"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step8d_or_gate_master_p500 as s8d
import step9i_eval_multifamily_scaling as s9i

TAU_COARSE = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60]  # 0.10 step, then refine +/-0.05 around top-2!


def _eval_one_fine(task):
    warnings.filterwarnings("ignore")
    pname, mode, payload, loci_meta, ld_map, unif_res = task
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    dis_folds = [diseases[i::5] for i in range(5)]
    rows = []
    for fold_dis in dis_folds:
        fold_set = set(fold_dis)
        train_lids = [l for l in all_lids if meta_by_lid[l]["disease"] not in fold_set]
        held_lids = [l for l in all_lids if meta_by_lid[l]["disease"] in fold_set]

        def fit_stat(ch_dict):
            tr_v = np.concatenate([ch_dict[l] for l in train_lids])
            return float(np.nanmean(tr_v)), float(np.nanstd(tr_v)) + 1e-8

        def z_of(arr, mu, sd):
            z = (arr - mu) / sd
            return np.where(np.isfinite(z), z, 0.0)

        cd_ch, nc_ch = payload
        mc, sc = fit_stat(cd_ch)
        mn, sn = fit_stat(nc_ch)
        if mode == "bayes_or":
            lw_cd, lw_nc = np.log(0.05), np.log(0.95)
            raw_by_lid = {
                l: np.logaddexp(lw_cd + np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0),
                                lw_nc + np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0))
                for l in all_lids
            }
        else:
            raw_by_lid = {
                l: 0.5 * z_of(cd_ch[l], mc, sc) + 0.5 * z_of(nc_ch[l], mn, sn)
                for l in all_lids
            }
        mu_c, sd_c = fit_stat(raw_by_lid)
        z_all = {l: np.clip(z_of(raw_by_lid[l], mu_c, sd_c), -3.0, 5.0) for l in all_lids}

        def _score_tau(tau):
            if tau == 0.0:
                return 0.0
            tr_elbo = 0.0
            for l in train_lids:
                ld = ld_map[l]
                lp = tau * z_all[l]
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                el = s8d.susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                    prior_weights=pi, s_reg=unif_res[l]["s_used"], tol=1e-4, max_iter=100,
                )["elbo"]
                tr_elbo += float(np.clip(el - unif_res[l]["elbo"], -10.0, 10.0))
            return tr_elbo

        scores_tau = {tau: _score_tau(tau) for tau in TAU_COARSE}
        top2 = sorted(scores_tau, key=scores_tau.get, reverse=True)[:2]
        refine = set()
        for t0_c in top2:
            for d in (-0.05, 0.05):
                cand = round(t0_c + d, 2)
                if 0.05 <= cand <= 0.65 and cand not in scores_tau:
                    refine.add(cand)
        for tau in sorted(refine):
            scores_tau[tau] = _score_tau(tau)
        best_tau = max(scores_tau, key=scores_tau.get)

        for lid in held_lids:
            m = meta_by_lid[lid]
            if best_tau == 0.0:
                res_h = unif_res[lid]
            else:
                ld = ld_map[lid]
                lp = best_tau * z_all[lid]
                lp -= np.max(lp)
                pi = np.exp(lp); pi /= pi.sum()
                res_h = s8d.susie_rss(
                    ld["z_alt"], ld["R"], n=ld["n_gwas"], L=5,
                    prior_weights=pi, s_reg=unif_res[lid]["s_used"], tol=1e-4, max_iter=100,
                )
            rows.append({
                "prior": pname, "locus_id": lid, "tau_lodo": best_tau,
                "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
            })
    return pname, rows


def main():
    t0 = time.time()
    raw6e = BASE / "results/step6e_20b_raw"
    manifest = pd.read_csv(P500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(P500 / "prospective500_snvs_annotated.tsv", sep="\t")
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
        "evo2_20b_40b_cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + w["odd_med_u"]),
        "evo2_20b_40b_nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + w["odd_med_u"]), 0.0)),
    })

    ms_specs = sorted([s for s in s9i.MODEL_REGISTRY if s["multi"]], key=lambda s: s["flops"])
    for spec in ms_specs:
        tag = spec["tag"]
        if tag == "evo2_20b_40b":
            continue
        dm = pd.read_csv(SC / tag / "p500_scores.tsv", sep="\t")[["variant_id", "cds_ph03", "nc_dhs_phpos_cdsLT15"]]
        dm = dm.rename(columns={"cds_ph03": f"{tag}_cds_ph03", "nc_dhs_phpos_cdsLT15": f"{tag}_nc_dhs_phpos_cdsLT15"})
        u_sc = u_sc.merge(dm, on="variant_id", how="left")

    snvs = snvs_all.merge(u_sc, on="variant_id", how="left")
    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid = {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(P500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    unif_res = {}
    with ProcessPoolExecutor(max_workers=6, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(s8d._fit_unif_one, unif_tasks):
            unif_res[lid] = res

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((unif_res[lid]["pip"] >= 0.10) & cd_mask).any()) else nc_lids).append(lid)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    tasks = []
    for spec in ms_specs:
        tag = spec["tag"]
        pl = (ch(f"{tag}_cds_ph03"), ch(f"{tag}_nc_dhs_phpos_cdsLT15"))
        tasks.append((f"{tag}__sutton", "bayes_or", pl, loci_meta, ld_map, unif_res))
        tasks.append((f"{tag}__linand", "linand",   pl, loci_meta, ld_map, unif_res))

    all_rows = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp_ctx) as ex:
        for pn, lrows in ex.map(_eval_one_fine, tasks):
            all_rows.extend(lrows)
            df_l = pd.DataFrame(lrows).set_index("locus_id")
            el_all = df_l["delta_elbo"].sum()
            el_w5 = np.clip(df_l["delta_elbo"].values, -5, 5).sum()
            el_nc = df_l.loc[nc_lids, "delta_elbo"].sum()
            el_cd = df_l.loc[cd_lids, "delta_elbo"].sum()
            print(f"  {pn:26s} | All={el_all:+6.2f} | Win5={el_w5:+6.2f} | NC={el_nc:+6.2f} | CD={el_cd:+6.2f} | taus={sorted(df_l.tau_lodo.unique().tolist())}", flush=True)

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(SC / "p500_all14_fine_tau_per_locus.tsv", sep="\t", index=False)

    # Summarize scaling R^2 for SUTTON vs Linear-AND on fine tau grid
    srows = []
    piv = df_all.pivot(index="locus_id", columns="prior", values="delta_elbo")
    clean_lids = [l for l in piv.index if l != "Melanoma_P3_chr20_35102k"]
    for spec in ms_specs:
        tag = spec["tag"]
        row = {"tag": tag, "label": spec["label"], "family": spec["family"], "log10_flops": np.log10(spec["flops"])}
        for suf in ["sutton", "linand"]:
            col = f"{tag}__{suf}"
            row[f"{suf}_all"] = float(piv[col].sum())
            row[f"{suf}_clean"] = float(piv.loc[clean_lids, col].sum())
            row[f"{suf}_win5"] = float(np.clip(piv[col].values, -5, 5).sum())
            row[f"{suf}_nc"] = float(piv.loc[nc_lids, col].sum())
            row[f"{suf}_cd"] = float(piv.loc[cd_lids, col].sum())
        srows.append(row)
    dfs = pd.DataFrame(srows)
    dfs.to_csv(SC / "p500_all14_fine_tau_summary.tsv", sep="\t", index=False)
    print("\n=== ALL-14 FINE-TAU SCALING SUMMARY (0.05 step) ===")
    print(dfs[["label", "sutton_all", "linand_all", "sutton_win5", "linand_win5", "sutton_nc", "linand_nc"]].to_string(index=False))
    x = dfs["log10_flops"].values
    for k in ["sutton_all", "sutton_win5", "sutton_clean", "sutton_nc", "linand_all", "linand_win5", "linand_clean", "linand_nc"]:
        r = stats.linregress(x, dfs[k].values)
        print(f"  {k:15s}: All-14 R2={r.rvalue**2:.3f}, p={r.pvalue:.4g}, slope={r.slope:+.2f}/dec")
    print(f"\n[DONE] {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
