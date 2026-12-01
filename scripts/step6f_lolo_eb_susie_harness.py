"""Step 6f (Local): Strictly Fair Leave-One-Locus-Out Empirical-Bayes SuSiE-RSS (LOLO EB-SuSiE)
Benchmark Harness for Single-Prior vs. Multi-Prior Fine-Mapping on HD GWAS (8 Multi-Variant Loci).

Key Design Guarantees:
  1. ZERO label leakage in prior strength (tau): for every held-out locus l, BOTH score
     standardization (mu_{-l}, sd_{-l}) AND prior weight tau_{-l} are fit EXCLUSIVELY on the
     other 7 loci (l' != l) by maximizing unsupervised GWAS marginal likelihood (sum_{l' != l} ELBO).
  2. Strict 1-Prior vs. 2-Prior Leaderboard Separation:
       - Table A (Single-Prior EB-SuSiE): every SAE model is evaluated with ZERO CADD or external
         VEP blended in, competing apples-to-apples against single-prior CADD v1.7, PhyloP-447,
         PhyloP-100, PhastCons-100, Evo 2 |dLL|, and negative controls (Unfiltered / Repeat-Only SAE).
       - Table B (2-Prior Ensemble EB-SuSiE): explicitly separated multi-prior combinations
         (e.g., SAE + CADD, SAE + PhyloP-447).
  3. Plug-in Ready for 20B SAE: pass `--extra-scores-tsv <path>` (keyed by `variant_id`) to evaluate
     any newly scored 20B blocks.19 SAE priors under the exact same LOLO EB-SuSiE protocol.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss

CANONICAL_LOCUS_GENES = {
    "L03_chr2": "PMS1",
    "L05_chr3": "MLH1",
    "L07_chr5": "MSH3",
    "L10_chr7": "PMS2",
    "L11_chr8": "RRM2B",
    "L12_chr11": "CCDC82",
    "L13_chr15": "FAN1",
    "L14_chr19": "LIG1",
}

TAU_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def compute_rank_pct(scores: np.ndarray, target_idx: int) -> tuple:
    vals = np.asarray(scores, dtype=np.float64)
    t = vals[target_idx]
    if not np.isfinite(t):
        return np.nan, np.nan, np.nan
    v = vals[np.isfinite(vals)]
    n = len(v)
    if n <= 1:
        return 1.0, 1.0, 1.0
    rk = float(np.sum(v > t) + 0.5 * (np.sum(v == t) + 1.0))
    return rk, float(1.0 - (rk - 1.0) / (n - 1.0)), float(1.0 / rk)


def exact_paired_perm_test(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    mask = np.isfinite(a) & np.isfinite(b)
    x = a[mask] - b[mask]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean_diff": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "perm_p_two": np.nan, "perm_p_one": np.nan, "wins": 0, "losses": 0}
    obs = float(np.mean(x))
    wins = int(np.sum(x > 1e-12))
    losses = int(np.sum(x < -1e-12))
    rng = np.random.default_rng(seed)
    if n <= 14:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        pm = (bits * x[None, :]).mean(axis=1)
        p_two = float(np.mean(np.abs(pm) >= abs(obs) - 1e-12))
        p_one = float(np.mean(pm >= obs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        pm = (signs * x[None, :]).mean(axis=1)
        p_two = float((np.sum(np.abs(pm) >= abs(obs) - 1e-12) + 1) / (n_boot + 1))
        p_one = float((np.sum(pm >= obs - 1e-12) + 1) / (n_boot + 1))
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = x[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(boot, [0.025, 0.975])
    return {
        "n": n, "mean_diff": obs, "ci_lo": float(ci_lo), "ci_hi": float(ci_hi),
        "perm_p_two": p_two, "perm_p_one": p_one, "wins": wins, "losses": losses,
    }


def load_sparse_step5(npz_path: Path):
    d = np.load(npz_path, allow_pickle=True)
    mats = {}
    for name in ("loss_w64", "gain_w64", "loss_exp", "gain_exp"):
        mats[name] = sp.csr_matrix(
            (d[f"{name}_data"], d[f"{name}_indices"], d[f"{name}_indptr"]),
            shape=tuple(d[f"{name}_shape"]),
            dtype=np.float32,
        )
    meta = pd.read_csv(npz_path.with_suffix(".tsv"), sep="\t")
    return meta, mats


def attach_7b_generic_deconv(hd: pd.DataFrame) -> pd.DataFrame:
    """Attach odd-chr-calibrated 7B M2 (Neutral-IDF x Sharpness) & M4 (Conserved-Sharp) to HD 940."""
    raw5 = BASE / "results/step5_colab_raw"
    st1_path = raw5 / "stage1_odd_conservation_sharpness.npz"
    cal_path = raw5 / "stage2_odd_selection_sparse.npz"
    hd_path = raw5 / "stage3_hd_940_sparse.npz"
    if not (st1_path.exists() and cal_path.exists() and hd_path.exists()):
        print("[warn] step5_colab_raw missing; skipping 7B M2/M4 generic deconv priors.")
        return hd

    st1 = np.load(st1_path)
    cal_meta, cal_mats = load_sparse_step5(cal_path)
    hd_meta, hd_mats = load_sparse_step5(hd_path)

    cnt = st1["feat_cnt"].astype(np.float64)
    p_cont = np.where(cnt > 0, np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 0.999), 0.5)
    sharpness = 1.0 - p_cont

    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_diff = np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0)
    w_phylop_pos = np.maximum((ph_cnt / (ph_cnt + 50.0)) * ph_diff, 0.0)

    m_common = (cal_meta["role"] == "common_af05").values
    n_c = float(m_common.sum())
    A_cal_c = cal_mats["loss_w64"][m_common] + cal_mats["gain_w64"][m_common]
    df_A = np.asarray((A_cal_c > 0.1).sum(axis=0)).ravel().astype(np.float64)
    idf_A = np.log((n_c + 5.0) / (df_A + 5.0))

    w_m2 = idf_A * sharpness
    w_m4 = w_phylop_pos * sharpness

    A_hd = hd_mats["loss_w64"] + hd_mats["gain_w64"]
    L_hd = hd_mats["loss_w64"]
    tot_hd = np.asarray(A_hd.sum(axis=1)).ravel() + 1.0

    add = pd.DataFrame({
        "variant_id": hd_meta["variant_id"].astype(str).values,
        "sae7b_m2_idf_sharp_loss": np.asarray(L_hd @ w_m2).ravel(),
        "sae7b_m2_idf_sharp_l1": np.asarray(A_hd @ w_m2).ravel(),
        "sae7b_m2_idf_sharp_mps": np.asarray(A_hd @ w_m2).ravel() / tot_hd,
        "sae7b_m4_cons_sharp_loss": np.asarray(L_hd @ w_m4).ravel(),
        "sae7b_m4_cons_sharp_l1": np.asarray(A_hd @ w_m4).ravel(),
    })
    return hd.merge(add, on="variant_id", how="left")


def load_hd_and_loci(extra_tsv: Path = None):
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    ext = pd.read_csv(BASE / "results/external_baselines_hd_snvs.tsv", sep="\t")
    ext_cols = [c for c in ext.columns if c not in ("rsid", "chrom", "pos1", "ref", "alt")]
    hd = hd.merge(ext[ext_cols], on="variant_id", how="left")
    hd["sae_nonrep_act_l1_w64"] = np.maximum(0.0, hd["sae_active_l1_sum_w64"] - hd["sae_rep_l1_sum_w64"])
    hd = attach_7b_generic_deconv(hd)

    extra_cols = []
    if extra_tsv is not None and extra_tsv.exists():
        ex = pd.read_csv(extra_tsv, sep="\t")
        extra_cols = [c for c in ex.columns if c != "variant_id" and c not in hd.columns]
        hd = hd.merge(ex[["variant_id"] + extra_cols], on="variant_id", how="left")
        print(f"[extra] Merged {len(extra_cols)} columns from {extra_tsv.name}: {extra_cols}")

    benchmarks = pd.read_csv(BASE / "results/step1_benchmarks_inventory.tsv", sep="\t")
    loci = sorted(CANONICAL_LOCUS_GENES.keys())
    vid_to_row = {v: i for i, v in enumerate(hd["variant_id"].astype(str).values)}

    locus_data = {}
    for lid in loci:
        d = np.load(BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz", allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        locus_data[lid] = {
            "vids": vids,
            "row_idx": np.array([vid_to_row[v] for v in vids], dtype=int),
            "R": d["R"],
            "z_alt": d["z_alt"],
            "n_gwas": float(d["n_gwas"]),
        }
    return hd, benchmarks, loci, locus_data, extra_cols


def transform_raw(vals: np.ndarray, log1p: bool) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    if log1p:
        v = np.log1p(np.maximum(v, 0.0))
    return v


def _eval_one_prior(task):
    """Evaluate one prior under strictly out-of-locus LOLO EB-SuSiE across all 8 HD loci."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    pname, table_grp, raw_all, loci, locus_data, unif_res, hd_genes, hd_bench_map = task

    chosen_taus = []
    heldout_delta_elbo = 0.0
    bench_pips = []
    bench_pct08 = []
    bench_cs_sizes = []
    bench_in_cs = 0
    bench_top1_ld = 0
    bench_top1_loc = 0
    n_bench_total = 0
    n_canon_genes = 0
    pip_rows = []

    for held_lid in loci:
        if raw_all is None:
            tau_star = 0.0
            res_held = unif_res[held_lid]
        else:
            train_lids = [l for l in loci if l != held_lid]
            train_idx = np.concatenate([locus_data[l]["row_idx"] for l in train_lids])
            tr_vals = raw_all[train_idx]
            mu = float(np.nanmean(tr_vals))
            sd = float(np.nanstd(tr_vals)) + 1e-8

            def std_loc(lid):
                v = raw_all[locus_data[lid]["row_idx"]]
                z = (v - mu) / sd
                return np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

            best_tau = 0.0
            best_tr_elbo = -np.inf
            for tau in TAU_GRID:
                if tau == 0.0:
                    tr_elbo = sum(unif_res[l]["elbo"] for l in train_lids)
                else:
                    tr_elbo = 0.0
                    for l in train_lids:
                        ld_tr = locus_data[l]
                        lp = tau * std_loc(l)
                        lp -= np.max(lp)
                        pi = np.exp(lp)
                        pi /= pi.sum()
                        tr_elbo += susie_rss(ld_tr["z_alt"], ld_tr["R"], n=ld_tr["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)["elbo"]
                if tr_elbo > best_tr_elbo:
                    best_tr_elbo = tr_elbo
                    best_tau = tau

            tau_star = best_tau
            ld_h = locus_data[held_lid]
            if tau_star == 0.0:
                res_held = unif_res[held_lid]
            else:
                lp = tau_star * std_loc(held_lid)
                lp -= np.max(lp)
                pi = np.exp(lp)
                pi /= pi.sum()
                res_held = susie_rss(ld_h["z_alt"], ld_h["R"], n=ld_h["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)

        chosen_taus.append(tau_star)
        heldout_delta_elbo += float(res_held["elbo"] - unif_res[held_lid]["elbo"])

        ld_h = locus_data[held_lid]
        vids = ld_h["vids"]
        pip = res_held["pip"]
        top_i = int(np.argmax(pip))
        top_gene = hd_genes[vids[top_i]]
        if top_gene == CANONICAL_LOCUS_GENES[held_lid]:
            n_canon_genes += 1

        vid_to_loc = {v: i for i, v in enumerate(vids)}
        for b_rsid, b_gene, b_tier, b_vid in hd_bench_map[held_lid]:
            if b_vid not in vid_to_loc:
                continue
            bi = vid_to_loc[b_vid]
            b_pip = float(pip[bi])
            n_bench_total += 1
            bench_pips.append(b_pip)

            cs_hits = [c["size"] for c in res_held["credible_sets"] if bi in c["variants"]]
            in_cs = len(cs_hits) > 0
            cs_size = min(cs_hits) if in_cs else len(vids)
            if in_cs:
                bench_in_cs += 1
            bench_cs_sizes.append(cs_size)

            r2_row = ld_h["R"][bi] ** 2
            idx08 = np.where(r2_row >= 0.8)[0]
            rk_loc, pct_loc, _ = compute_rank_pct(pip, bi)
            if len(idx08) >= 2:
                pos08 = int(np.where(idx08 == bi)[0][0])
                rk_08, pct_08, _ = compute_rank_pct(pip[idx08], pos08)
                bench_pct08.append(pct_08)
                if rk_08 <= 1.001:
                    bench_top1_ld += 1
            else:
                rk_08, pct_08 = np.nan, np.nan
            if rk_loc <= 1.001:
                bench_top1_loc += 1

            pip_rows.append({
                "table": table_grp, "prior": pname, "locus_id": held_lid,
                "rsid": b_rsid, "gene": b_gene, "tier": b_tier,
                "tau_lolo": tau_star, "pip": b_pip, "in_95cs": int(in_cs),
                "cs_size": cs_size, "rank_pip_08": rk_08, "pct_pip_08": pct_08,
                "rank_pip_loc": rk_loc, "pct_pip_loc": pct_loc,
            })

    pips_arr = np.array(bench_pips, dtype=np.float64)
    summary_row = {
        "table": table_grp,
        "prior": pname,
        "n_bench": n_bench_total,
        "tau_mean": float(np.mean(chosen_taus)),
        "tau_min": float(np.min(chosen_taus)),
        "tau_max": float(np.max(chosen_taus)),
        "heldout_delta_elbo": float(heldout_delta_elbo),
        "mean_pip": float(np.mean(pips_arr)),
        "median_pip": float(np.median(pips_arr)),
        "n_pip_gt_05": int((pips_arr > 0.5).sum()),
        "n_pip_gt_02": int((pips_arr > 0.2).sum()),
        "n_in_95cs": int(bench_in_cs),
        "mean_cs_size": float(np.mean(bench_cs_sizes)),
        "mean_pct_ld08": float(np.mean(bench_pct08)) if bench_pct08 else np.nan,
        "top1_ld08": int(bench_top1_ld),
        "top1_locus": int(bench_top1_loc),
        "canon_genes_8": int(n_canon_genes),
    }
    return summary_row, pip_rows


def run_lolo_eb_susie(hd: pd.DataFrame, benchmarks: pd.DataFrame, loci: list, locus_data: dict, prior_specs: list):
    """Run strictly out-of-locus LOLO EB-SuSiE across all 8 multi-variant HD loci (parallelized across priors)."""
    hd_genes = dict(zip(hd["variant_id"].astype(str), hd["best_gene"].astype(str)))
    rsid_to_vid = dict(zip(hd["rsid"].astype(str), hd["variant_id"].astype(str)))
    hd_bench_map = {}
    for lid in loci:
        sub = benchmarks[benchmarks["locus_id"] == lid]
        hd_bench_map[lid] = [
            (str(b["rsid"]), str(b["gene"]), str(b["tier"]), rsid_to_vid[str(b["rsid"])])
            for _, b in sub.iterrows() if str(b["rsid"]) in rsid_to_vid
        ]

    unif_res = {}
    for lid in loci:
        ld = locus_data[lid]
        unif_res[lid] = susie_rss(ld["z_alt"], ld["R"], n=ld["n_gwas"], L=10, prior_weights=None, min_s_reg=0.05)

    tasks = []
    for pname, table_grp, raw_fn in prior_specs:
        raw_all = None if raw_fn is None else raw_fn(hd)
        tasks.append((pname, table_grp, raw_all, loci, locus_data, unif_res, hd_genes, hd_bench_map))

    summary_rows = []
    pip_rows = []
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(6, len(tasks)), mp_context=ctx) as ex:
        for i_done, (srow, prows) in enumerate(ex.map(_eval_one_prior, tasks), 1):
            summary_rows.append(srow)
            pip_rows.extend(prows)
            if i_done % 10 == 0 or i_done == len(tasks):
                print(f"[step6f] Completed {i_done}/{len(tasks)} priors", flush=True)

    return pd.DataFrame(summary_rows), pd.DataFrame(pip_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-scores-tsv", type=str, default=None, help="Optional TSV with variant_id + new 20B prior columns")
    ap.add_argument("--out-prefix", type=str, default=str(BASE / "results/step6f_lolo_eb_susie"))
    args = ap.parse_args()

    hd, benchmarks, loci, locus_data, extra_cols = load_hd_and_loci(Path(args.extra_scores_tsv) if args.extra_scores_tsv else None)

    # Strict Table A (Single-Prior) vs Table B (2-Prior Ensemble) separation
    prior_specs = [
        # --- TABLE A: SINGLE-PRIOR EB-SuSiE (Zero CADD inside our SAE models!) ---
        ("Uniform (No Prior)", "A_Single_Prior", None),
        ("7B SAE Func L1 (Odd-Chr)", "A_Single_Prior", lambda df: transform_raw(df["sae_func_l1_sum_w64"], True)),
        ("7B SAE Z-Func (Odd-Chr)", "A_Single_Prior", lambda df: transform_raw(df["sae_z_func_sum_w64"], True)),
        ("7B SAE NonRep Active (Odd-Chr)", "A_Single_Prior", lambda df: transform_raw(df["sae_nonrep_act_l1_w64"], True)),
        ("CADD v1.7 PHRED", "A_Single_Prior", lambda df: transform_raw(df["cadd_v17_phred"], False)),
        ("PhyloP-447way", "A_Single_Prior", lambda df: transform_raw(df["phyloP447way"], False)),
        ("PhyloP-100way", "A_Single_Prior", lambda df: transform_raw(df["phyloP100way"], False)),
        ("PhastCons-100way", "A_Single_Prior", lambda df: transform_raw(df["phastCons100way"], False)),
        ("Evo 2 7B |dLL|", "A_Single_Prior", lambda df: transform_raw(df["abs_dll_full_mean"], True)),
        ("7B SAE Unfiltered (Neg Ctrl)", "A_Single_Prior", lambda df: transform_raw(df["sae_l1_sum_w64"], True)),
        ("7B SAE Repeat-Only (Neg Ctrl)", "A_Single_Prior", lambda df: transform_raw(df["sae_rep_l1_sum_w64"], True)),
    ]
    if "sae7b_m2_idf_sharp_loss" in hd.columns:
        prior_specs.insert(1, ("7B SAE M2 Neutral-IDF*Sharp Loss (0-Label)", "A_Single_Prior", lambda df: transform_raw(df["sae7b_m2_idf_sharp_loss"], True)))
        prior_specs.insert(2, ("7B SAE M4 Cons-Sharp Loss (Odd-Chr)", "A_Single_Prior", lambda df: transform_raw(df["sae7b_m4_cons_sharp_loss"], True)))

    for col in extra_cols:
        grp = "B_Two_Prior_Ensemble" if ("cadd" in col.lower() or "joint" in col.lower() or "ensemble" in col.lower()) else "A_Single_Prior"
        use_log = any(tok in col.lower() for tok in ("_l1_", "_loss_", "unfilt", "dense_l2"))
        prior_specs.append((col, grp, lambda df, c=col, lg=use_log: transform_raw(df[c], lg)))

    # --- TABLE B: 2-PRIOR ENSEMBLES (Strictly Separate Table!) ---
    def _zglob(arr):
        v = np.asarray(arr, dtype=np.float64)
        return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)

    # Pair key 20B single-prior columns with CADD in Table B (never mixed into Table A!)
    for col20 in ("sae20b_m4_cons_sharp_share_w64", "sae20b_m4_ratio_w64", "sae20b_ph03_share_w64", "sae20b_ph03_or_dhs3_share_w64", "sae20b_m2_idf_sharp_share_w64", "sae20b_unified_share_w64"):
        if col20 in hd.columns:
            prior_specs.append((
                f"2-Prior: {col20} + CADD v1.7",
                "B_Two_Prior_Ensemble",
                lambda df, c=col20: 0.5 * _zglob(transform_raw(df[c], False)) + 0.5 * _zglob(transform_raw(df["cadd_v17_phred"], False)),
            ))

    prior_specs.extend([
        ("2-Prior: 7B SAE Func L1 + CADD v1.7", "B_Two_Prior_Ensemble",
         lambda df: 0.5 * _zglob(transform_raw(df["sae_func_l1_sum_w64"], True)) + 0.5 * _zglob(transform_raw(df["cadd_v17_phred"], False))),
        ("2-Prior: 7B SAE Func L1 + PhyloP-447", "B_Two_Prior_Ensemble",
         lambda df: 0.5 * _zglob(transform_raw(df["sae_func_l1_sum_w64"], True)) + 0.5 * _zglob(transform_raw(df["phyloP447way"], False))),
    ])
    if "sae7b_m4_cons_sharp_loss" in hd.columns:
        prior_specs.append(
            ("2-Prior: 7B SAE M4 + CADD v1.7", "B_Two_Prior_Ensemble",
             lambda df: 0.5 * _zglob(transform_raw(df["sae7b_m4_cons_sharp_loss"], True)) + 0.5 * _zglob(transform_raw(df["cadd_v17_phred"], False)))
        )

    summ_df, pip_df = run_lolo_eb_susie(hd, benchmarks, loci, locus_data, prior_specs)

    # Paired exact sign-flip permutation significance against Uniform & CADD v1.7
    sig_rows = []
    for comp in ("Uniform (No Prior)", "CADD v1.7 PHRED", "PhyloP-447way"):
        c_sub = pip_df[pip_df["prior"] == comp].sort_values("rsid")
        for pname in summ_df["prior"].values:
            if pname == comp:
                continue
            p_sub = pip_df[pip_df["prior"] == pname].sort_values("rsid")
            tp = exact_paired_perm_test(p_sub["pip"].values, c_sub["pip"].values)
            sig_rows.append({"prior": pname, "comparator": comp, "metric": "PIP", **tp})
    sig_df = pd.DataFrame(sig_rows)

    out_p = Path(args.out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    summ_df.to_csv(f"{out_p}_summary.tsv", sep="\t", index=False)
    pip_df.to_csv(f"{out_p}_pips.tsv", sep="\t", index=False)
    sig_df.to_csv(f"{out_p}_sig.tsv", sep="\t", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    for grp in ("A_Single_Prior", "B_Two_Prior_Ensemble"):
        print(f"\n=== {grp} (Strictly Out-of-Locus LOLO EB-SuSiE, 8 HD Loci) ===")
        sub = summ_df[summ_df["table"] == grp].sort_values("mean_pip", ascending=False)
        print(sub[["prior", "tau_mean", "heldout_delta_elbo", "mean_pip", "n_pip_gt_05", "n_in_95cs", "mean_cs_size", "top1_ld08", "top1_locus", "canon_genes_8"]].to_string(index=False))


if __name__ == "__main__":
    main()
