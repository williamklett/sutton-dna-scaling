"""Step 9Q (Local): Exact 5-Fold LODO EB-SuSiE Evaluation of Fair Odd-Chr Dense Linear Probes
(Evo 2 1B_base and Evo 2 20B) vs. SUTTON 65K SAE on Prospective 494 & 493 Clean Disease Loci.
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

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
import step8d_or_gate_master_p500 as s8d


def main():
    t0 = time.time()
    p500 = BASE / "results/prospective_500"
    eval8 = p500 / "eval_prereg"
    dp_root = BASE / "results/scaling_law/dense_probe_control"

    manifest = pd.read_csv(p500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(p500 / "prospective500_snvs_annotated.tsv", sep="\t")

    u_dp = snvs_all[["variant_id"]].drop_duplicates().reset_index(drop=True)
    for tag in ["evo2_1b_base", "evo2_20b"]:
        d = pd.read_csv(dp_root / tag / "dense_probe_p500.tsv", sep="\t")
        cols = [c for c in d.columns if c not in ("variant_id", "ref_match_hg38")]
        d = d[["variant_id"] + cols].rename(columns={c: f"{tag}_{c}" for c in cols})
        u_dp = u_dp.merge(d, on="variant_id", how="left")

    snvs = snvs_all.merge(u_dp, on="variant_id", how="left")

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
    print(f"[unif] Ready in {time.time()-t0:.1f}s", flush=True)

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        pips = unif_res[lid]["pip"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)

    def ch(col):
        return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    specs = []
    for tag, lbl in [("evo2_1b_base", "Evo 2 1B"), ("evo2_20b", "Evo 2 20B")]:
        specs.extend([
            (f"{lbl} — DP1_lin (OR-gate)",        tag, "bayes_or", (ch(f"{tag}_dp1_cd"),       ch(f"{tag}_dp1_nc"),       0.05)),
            (f"{lbl} — DP2_sub12 (OR-gate)",      tag, "bayes_or", (ch(f"{tag}_dp2_cd"),       ch(f"{tag}_dp2_nc"),       0.05)),
            (f"{lbl} — DP2_sub12_ph (OR-gate)",   tag, "bayes_or", (ch(f"{tag}_dp2_cd"),       ch(f"{tag}_dp2_nc_ph"),    0.05)),
            (f"{lbl} — DP3_raw (OR-gate)",        tag, "bayes_or", (ch(f"{tag}_dp3_cd"),       ch(f"{tag}_dp3_nc"),       0.05)),
            (f"{lbl} — DP_static (OR-gate)",      tag, "bayes_or", (ch(f"{tag}_dp_static_cd"), ch(f"{tag}_dp_static_nc"), 0.05)),
            (f"{lbl} — DP_ph_only (linear)",      tag, "linear",   ([ch(f"{tag}_dp_ph_only")], [1.0])),
            (f"{lbl} — DP_dhs_only (linear)",     tag, "linear",   ([ch(f"{tag}_dp_dhs_only")], [1.0])),
            (f"{lbl} — DP_sub12_unwt (linear)",   tag, "linear",   ([ch(f"{tag}_dp_sub12_unwt")], [1.0])),
            (f"{lbl} — Dense L2 (no probe)",      tag, "linear",   ([ch(f"{tag}_dense_l2_w64")], [1.0])),
        ])

    tasks = [(pn, g, mode, pl, loci_meta, ld_map, unif_res) for pn, g, mode, pl in specs]
    rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for pn, lrows, _ in ex.map(s8d._eval_spec_lodo_p500, tasks):
            rows.extend(lrows)
    df_res = pd.DataFrame(rows)
    df_res.to_csv(dp_root / "dense_probe_p500_per_locus.tsv", sep="\t", index=False)

    df_sc = pd.read_csv(BASE / "results/scaling_law/p500_scaling_lodo_per_locus.tsv", sep="\t")
    df_8d = pd.read_csv(eval8 / "step8d_or_gate_per_locus.tsv", sep="\t")
    sutton_1b = df_sc[df_sc["prior"] == "Evo 2 1B_base — SUTTON (65K SAE)"].set_index("locus_id")["delta_elbo"]
    sutton_20b = df_8d[df_8d["prior"] == "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]"].set_index("locus_id")["delta_elbo"]

    piv = df_res.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())
    clean_lids = [l for l in all_lids if l != "Melanoma_P3_chr20_35102k"]

    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(all_lids), size=(4000, len(all_lids)))
    boot_idx_cl = rng.integers(0, len(clean_lids), size=(4000, len(clean_lids)))

    def paired_p(v_sae, v_dp, bidx):
        d = v_sae - v_dp
        bd = d[bidx].sum(axis=1)
        return float(d.sum()), float(2.0 * min((bd <= 0).mean(), (bd >= 0).mean()))

    print("\n=== FAIR DENSE PROBE CONTROL ON PROSPECTIVE 494 (AND 493 CLEAN) TIGHT-LD DISEASE LOCI (5-FOLD LODO EB-SuSiE) ===")
    print(f"{'Prior':38s} | {'All494':>8s} | {'Clean493':>8s} | {'Win5':>7s} | {'NC(454)':>8s} | {'CD(40)':>7s} | {'SUTTON - DP (All494 / Clean493)':>36s}")
    print("-" * 126)

    summary = []
    for ref_lbl, ref_ser in [("Evo 2 1B — SUTTON (65K SAE)", sutton_1b), ("Evo 2 20B — SUTTON (65K SAE)", sutton_20b)]:
        v_all = ref_ser.loc[all_lids].values
        v_cl = ref_ser.loc[clean_lids].values
        v_nc = ref_ser.loc[nc_lids].values
        v_cd = ref_ser.loc[cd_lids].values
        w5 = np.clip(v_all, -5, 5).sum()
        print(f"{ref_lbl:38s} | {v_all.sum():+8.2f} | {v_cl.sum():+8.2f} | {w5:+7.2f} | {v_nc.sum():+8.2f} | {v_cd.sum():+7.2f} | {'[REFERENCE]':>36s}")
        summary.append({"prior": ref_lbl, "elbo_all494": v_all.sum(), "elbo_clean493": v_cl.sum(), "win5": w5, "elbo_nc": v_nc.sum(), "elbo_cd": v_cd.sum()})

    print("-" * 126)
    for pn, _, _, _ in specs:
        s = piv[pn]
        v_all = s.loc[all_lids].values
        v_cl = s.loc[clean_lids].values
        v_nc = s.loc[nc_lids].values
        v_cd = s.loc[cd_lids].values
        w5 = np.clip(v_all, -5, 5).sum()
        ref_ser = sutton_20b if pn.startswith("Evo 2 20B") else sutton_1b
        d_all, p_all = paired_p(ref_ser.loc[all_lids].values, v_all, boot_idx)
        d_cl, p_cl = paired_p(ref_ser.loc[clean_lids].values, v_cl, boot_idx_cl)
        print(f"{pn:38s} | {v_all.sum():+8.2f} | {v_cl.sum():+8.2f} | {w5:+7.2f} | {v_nc.sum():+8.2f} | {v_cd.sum():+7.2f} | {d_all:+6.2f} (p={p_all:.4f}) / {d_cl:+6.2f} (p={p_cl:.4f})")
        summary.append({
            "prior": pn, "elbo_all494": v_all.sum(), "elbo_clean493": v_cl.sum(), "win5": w5,
            "elbo_nc": v_nc.sum(), "elbo_cd": v_cd.sum(),
            "sutton_minus_dp_all494": d_all, "p_all494": p_all, "sutton_minus_dp_clean493": d_cl, "p_clean493": p_cl,
        })

    pd.DataFrame(summary).to_csv(dp_root / "dense_probe_p500_summary.tsv", sep="\t", index=False)
    print(f"\nSaved: {dp_root / 'dense_probe_p500_summary.tsv'} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
