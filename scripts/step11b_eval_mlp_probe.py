"""Step 11B (Local): Exact Apples-to-Apples Evaluation of Steelmanned Odd-Chr Nonlinear MLP Probes
(Evo 2 1B_base and Evo 2 20B, H=512 and H=2048) vs. SUTTON (65K SAE) & Linear Dense Probes
on BOTH Sealed TraitGym (N=4,200) AND Prospective 494 Tight-LD Disease Loci (5-Fold LODO EB-SuSiE).
"""

from concurrent.futures import ProcessPoolExecutor
import json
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
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
import step8d_or_gate_master_p500 as s8d


def odd_or_score(df_odd: pd.DataFrame, df_eval: pd.DataFrame, col_cd: str, col_nc: str, w_cd: float = 0.05) -> np.ndarray:
    """Zero-leakage odd-chromosome Z-scored Bayesian-OR (exact same formula as SUTTON)."""
    mc, sc = float(df_odd[col_cd].mean()), float(df_odd[col_cd].std()) + 1e-8
    mn, sn = float(df_odd[col_nc].mean()), float(df_odd[col_nc].std()) + 1e-8
    zc = np.clip((df_eval[col_cd].values.astype(np.float64) - mc) / sc, -3.0, 8.0)
    zn = np.clip((df_eval[col_nc].values.astype(np.float64) - mn) / sn, -3.0, 5.0)
    zc = np.where(np.isfinite(zc), zc, 0.0)
    zn = np.where(np.isfinite(zn), zn, 0.0)
    return np.logaddexp(np.log(w_cd) + zc, np.log(1.0 - w_cd) + zn)


def eval_tg_4200(mlp_root: Path):
    """Evaluate all H=512 and H=2048 MLP probes on Sealed TraitGym (N=4,200) vs SUTTON & NC SAE."""
    tg_meta = pd.read_csv(BASE / "results/scaling_law/gpn_star_vs_sutton_sealed_tg_4200.tsv", sep="\t")
    tg_meta["var_uid"] = tg_meta["var_uid"].astype(str)

    y = tg_meta["label"].astype(int).values
    gcol = "match_group"

    def top1_count(scores):
        tmp = pd.DataFrame({"g": tg_meta[gcol].values, "y": y, "s": scores})
        top = tmp.sort_values("s", ascending=False).groupby("g", sort=False).first()
        return int(top["y"].sum())

    # Paired bootstrap p-value on AUROC over 420 matched groups
    rng = np.random.default_rng(42)
    n_boot = 2000
    g_list = tg_meta[gcol].unique()
    g_to_idx = {g: np.where(tg_meta[gcol].values == g)[0] for g in g_list}
    boot_gs = rng.integers(0, len(g_list), size=(n_boot, len(g_list)))

    def boot_p_roc(s_ref, s_cand):
        obs = roc_auc_score(y, s_ref) - roc_auc_score(y, s_cand)
        diffs = []
        for bi in range(n_boot):
            idx = np.concatenate([g_to_idx[g_list[k]] for k in boot_gs[bi]])
            diffs.append(roc_auc_score(y[idx], s_ref[idx]) - roc_auc_score(y[idx], s_cand[idx]))
        diffs = np.array(diffs)
        return float(obs), float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))

    s20_sutton = tg_meta["SUTTON_20B"].values.astype(np.float64)
    s20_nc = tg_meta["NC_SAE_20B"].values.astype(np.float64)
    print(f"\n=== SEALED TRAITGYM COMPLEX (N = 4,200, {len(g_list)} groups) — NONLINEAR MLP PROBES vs. SUTTON ===")
    print(f"  Ref 20B SUTTON : AUROC={roc_auc_score(y, s20_sutton):.4f}, AUPRC={average_precision_score(y, s20_sutton):.4f}, Top-1={top1_count(s20_sutton)}")
    print(f"  Ref 20B NC SAE : AUROC={roc_auc_score(y, s20_nc):.4f}, AUPRC={average_precision_score(y, s20_nc):.4f}, Top-1={top1_count(s20_nc)}")

    rows = []
    for tag, lbl in [("evo2_1b_base", "Evo 2 1B"), ("evo2_20b", "Evo 2 20B")]:
        tdir = mlp_root / tag
        if not (tdir / "mlp_probe_tg_4200.tsv").exists():
            continue
        df_tg = pd.read_csv(tdir / "mlp_probe_tg_4200.tsv", sep="\t")
        df_tg["var_uid"] = df_tg["var_uid"].astype(str)
        df_odd = pd.read_csv(tdir / "mlp_probe_odd_2952.tsv", sep="\t")
        m = tg_meta[["var_uid"]].merge(df_tg, on="var_uid", how="left")
        assert m["dense_l2_w64"].notna().all(), f"Missing var_uids in {tag}"

        met_all = json.loads((tdir / "odd_mlp_metrics.json").read_text())
        rb = met_all["ridge_baseline"]
        print(f"  [{lbl} RIDGE baseline] odd-chr val: PhyloP R2={rb['r2_ph']:.4f}, NC-Ph R2={rb['r2_ph_nc']:.4f}, 8-Strata Acc={rb['strata_acc']:.4f}, Pan-DHS R2={rb['r2_dhs']:.4f}")
        met = met_all["metrics"]
        for aname in ["mlp2048", "res1024"]:
            mh = met[aname]
            print(f"  [{lbl} {aname}] odd-chr val: PhyloP R2={mh['ref']['r2_ph']:.4f}, NC-Ph R2={mh['ref']['r2_ph_nc']:.4f}, 8-Strata Acc={mh['ref']['strata_acc']:.4f}, Pan-DHS R2={mh['dhs']['r2_dhs']:.4f}")
            p = aname
            specs_tg = [
                (f"{lbl} — {aname} static (OR)",          f"{p}_static_cd",    f"{p}_static_nc"),
                (f"{lbl} — {aname} static (NC only)",     None,                f"{p}_static_nc"),
                (f"{lbl} — {aname} dout_norm (OR)",       f"{p}_dout_norm_cd", f"{p}_dout_norm_nc"),
                (f"{lbl} — {aname} dout_norm (NC only)",  None,                f"{p}_dout_norm_nc"),
                (f"{lbl} — {aname} dout_raw (OR)",        f"{p}_dout_raw_cd",  f"{p}_dout_raw_nc"),
                (f"{lbl} — {aname} prod_norm (OR)",       f"{p}_prod_norm_cd", f"{p}_prod_norm_nc"),
                (f"{lbl} — {aname} prod_raw (OR)",        f"{p}_prod_raw_cd",  f"{p}_prod_raw_nc"),
                (f"{lbl} — {aname} hid_norm (OR)",        f"{p}_hid_norm_cd",  f"{p}_hid_norm_nc"),
                (f"{lbl} — {aname} hid_norm_ph (OR)",     f"{p}_hid_norm_cd",  f"{p}_hid_norm_nc_ph"),
                (f"{lbl} — {aname} hid_norm_ph (NC only)",None,                f"{p}_hid_norm_nc_ph"),
            ]
            for name, c_cd, c_nc in specs_tg:
                sc = odd_or_score(df_odd, m, c_cd, c_nc, 0.05) if c_cd is not None else m[c_nc].values.astype(np.float64)
                roc = float(roc_auc_score(y, sc))
                ap = float(average_precision_score(y, sc))
                t1 = top1_count(sc)
                d_s, p_s = (boot_p_roc(s20_sutton, sc) if (tag == "evo2_20b" and s20_sutton is not None) else (np.nan, np.nan))
                rows.append({"tag": tag, "method": name, "tg_auroc": roc, "tg_auprc": ap, "tg_top1": t1, "sutton20_minus_roc": d_s, "p_roc_vs_sutton20": p_s})

    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))
    df_out.to_csv(mlp_root / "mlp_probe_tg_summary.tsv", sep="\t", index=False)
    return df_out


def eval_p500(mlp_root: Path):
    """Exact 5-fold LODO EB-SuSiE on all 494 tight-LD disease loci (bit-identical to step9q & SUTTON)."""
    t0 = time.time()
    p500 = BASE / "results/prospective_500"
    eval8 = p500 / "eval_prereg"

    manifest = pd.read_csv(p500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(p500 / "prospective500_snvs_annotated.tsv", sep="\t")
    up = pd.read_csv(eval8 / "unif_pip_p500.tsv", sep="\t")

    u_mlp = snvs_all[["variant_id"]].drop_duplicates().reset_index(drop=True)
    avail_tags = []
    for tag in ["evo2_1b_base", "evo2_20b"]:
        fp = mlp_root / tag / "mlp_probe_p500.tsv"
        if not fp.exists():
            continue
        avail_tags.append(tag)
        d = pd.read_csv(fp, sep="\t")
        cols = [c for c in d.columns if c not in ("variant_id", "ref_match_hg38")]
        d = d[["variant_id"] + cols].rename(columns={c: f"{tag}_{c}" for c in cols})
        u_mlp = u_mlp.merge(d, on="variant_id", how="left")
    snvs = snvs_all.merge(u_mlp, on="variant_id", how="left")

    loci_meta = manifest.to_dict("records")
    ld_map, snvs_by_lid = {}, {}
    unif_tasks = []
    for m in loci_meta:
        lid = m["locus_id"]
        d = np.load(p500 / f"ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        snvs_by_lid[lid] = snvs[snvs["locus_id"] == lid].set_index("variant_id").loc[vids].reset_index()
        ld_map[lid] = {"vids": vids, "R": d["R"].astype(np.float64), "z_alt": d["z_alt"].astype(np.float64), "n_gwas": float(d["n_gwas"])}
        unif_tasks.append((lid, ld_map[lid]["z_alt"], ld_map[lid]["R"], ld_map[lid]["n_gwas"]))

    mp_ctx = multiprocessing.get_context("spawn")
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(s8d._fit_unif_one, unif_tasks):
            unif_res[lid] = res
    print(f"\n[p500] Uniform SuSiE ready in {time.time()-t0:.1f}s", flush=True)

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        pips = unif_res[lid]["pip"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)
    print(f"[p500] Split verified: All={len(loci_meta)}, NC={len(nc_lids)}, CD={len(cd_lids)}", flush=True)

    def ch(col):
        return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    specs = []
    for tag, lbl in [("evo2_1b_base", "Evo 2 1B"), ("evo2_20b", "Evo 2 20B")]:
        if tag not in avail_tags:
            continue
        for aname in ["mlp2048", "res1024"]:
            p = f"{tag}_{aname}"
            specs.extend([
                (f"{lbl} — {aname} static (OR)",      tag, "bayes_or", (ch(f"{p}_static_cd"),    ch(f"{p}_static_nc"),    0.05)),
                (f"{lbl} — {aname} dout_norm (OR)",   tag, "bayes_or", (ch(f"{p}_dout_norm_cd"), ch(f"{p}_dout_norm_nc"), 0.05)),
                (f"{lbl} — {aname} dout_raw (OR)",    tag, "bayes_or", (ch(f"{p}_dout_raw_cd"),  ch(f"{p}_dout_raw_nc"),  0.05)),
                (f"{lbl} — {aname} prod_norm (OR)",   tag, "bayes_or", (ch(f"{p}_prod_norm_cd"), ch(f"{p}_prod_norm_nc"), 0.05)),
                (f"{lbl} — {aname} prod_raw (OR)",    tag, "bayes_or", (ch(f"{p}_prod_raw_cd"),  ch(f"{p}_prod_raw_nc"),  0.05)),
                (f"{lbl} — {aname} hid_norm (OR)",    tag, "bayes_or", (ch(f"{p}_hid_norm_cd"),  ch(f"{p}_hid_norm_nc"),  0.05)),
                (f"{lbl} — {aname} hid_norm_ph (OR)", tag, "bayes_or", (ch(f"{p}_hid_norm_cd"),  ch(f"{p}_hid_norm_nc_ph"), 0.05)),
            ])

    tasks = [(pn, g, mode, pl, loci_meta, ld_map, unif_res) for pn, g, mode, pl in specs]
    rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows, _ in ex.map(s8d._eval_spec_lodo_p500, tasks):
            rows.extend(lrows)
    df_res = pd.DataFrame(rows)
    df_res.to_csv(mlp_root / "mlp_probe_p500_per_locus.tsv", sep="\t", index=False)

    df_sc = pd.read_csv(BASE / "results/scaling_law/p500_scaling_lodo_per_locus.tsv", sep="\t")
    df_8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    sutton_1b = df_sc[df_sc["prior"] == "Evo 2 1B_base — SUTTON (65K SAE)"].set_index("locus_id")["delta_elbo"]
    sutton_20b = df_8d[df_8d["prior"] == "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]"].set_index("locus_id")["delta_elbo"]

    piv = df_res.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())
    clean_lids = [l for l in all_lids if l != "Melanoma_P3_chr20_35102k"]

    rng = np.random.default_rng(42)
    b_all = rng.integers(0, len(all_lids), size=(10000, len(all_lids)))
    b_cl = rng.integers(0, len(clean_lids), size=(10000, len(clean_lids)))
    b_nc = rng.integers(0, len(nc_lids), size=(10000, len(nc_lids)))
    b_cd = rng.integers(0, len(cd_lids), size=(10000, len(cd_lids)))

    def paired_p(v_sae, v_cand, bidx):
        d = v_sae - v_cand
        bd = d[bidx].sum(axis=1)
        return float(d.sum()), float(2.0 * min((bd <= 0).mean(), (bd >= 0).mean()))

    print("\n=== NONLINEAR MLP PROBE CONTROL ON 494 PROSPECTIVE TIGHT-LD DISEASE LOCI (5-FOLD LODO EB-SuSiE) ===")
    print(f"{'Prior':38s} | {'All494':>7s} | {'Cln493':>7s} | {'NC(449)':>7s} | {'CD(45)':>7s} | {'SAE-MLP Cln493 (p)':>20s} | {'SAE-MLP NC449 (p)':>20s}")
    print("-" * 124)

    summary = []
    for ref_lbl, ref_ser in [("Evo 2 1B — SUTTON (65K SAE)", sutton_1b), ("Evo 2 20B — SUTTON (65K SAE)", sutton_20b)]:
        va, vc, vn, vd = ref_ser.loc[all_lids].values, ref_ser.loc[clean_lids].values, ref_ser.loc[nc_lids].values, ref_ser.loc[cd_lids].values
        print(f"{ref_lbl:38s} | {va.sum():+7.2f} | {vc.sum():+7.2f} | {vn.sum():+7.2f} | {vd.sum():+7.2f} | {'[REFERENCE]':>20s} | {'[REFERENCE]':>20s}")
        summary.append({"prior": ref_lbl, "elbo_all494": va.sum(), "elbo_clean493": vc.sum(), "elbo_nc449": vn.sum(), "elbo_cd45": vd.sum()})
    print("-" * 124)

    for pn, _, _, _ in specs:
        s = piv[pn]
        va, vc, vn, vd = s.loc[all_lids].values, s.loc[clean_lids].values, s.loc[nc_lids].values, s.loc[cd_lids].values
        ref_ser = sutton_20b if pn.startswith("Evo 2 20B") else sutton_1b
        d_cl, p_cl = paired_p(ref_ser.loc[clean_lids].values, vc, b_cl)
        d_nc, p_nc = paired_p(ref_ser.loc[nc_lids].values, vn, b_nc)
        d_cd, p_cd = paired_p(ref_ser.loc[cd_lids].values, vd, b_cd)
        d_all, p_all = paired_p(ref_ser.loc[all_lids].values, va, b_all)
        print(f"{pn:38s} | {va.sum():+7.2f} | {vc.sum():+7.2f} | {vn.sum():+7.2f} | {vd.sum():+7.2f} | {d_cl:+6.2f} (p={p_cl:.4f}) | {d_nc:+6.2f} (p={p_nc:.4f})")
        summary.append({
            "prior": pn, "elbo_all494": va.sum(), "elbo_clean493": vc.sum(),
            "elbo_nc449": vn.sum(), "elbo_cd45": vd.sum(),
            "sutton_minus_mlp_all494": d_all, "p_all494": p_all,
            "sutton_minus_mlp_clean493": d_cl, "p_clean493": p_cl,
            "sutton_minus_mlp_nc449": d_nc, "p_nc449": p_nc,
            "sutton_minus_mlp_cd45": d_cd, "p_cd45": p_cd,
        })

    pd.DataFrame(summary).to_csv(mlp_root / "mlp_probe_p500_summary.tsv", sep="\t", index=False)
    print(f"\nSaved: {mlp_root / 'mlp_probe_p500_summary.tsv'} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    mlp_root = BASE / "results/scaling_law/mlp_probe_control"
    eval_tg_4200(mlp_root)
    eval_p500(mlp_root)
