"""Step 8F (Local): Fetch Precomputed Canonical GPN-Star (M447, V100, P243) Scores on 494 Prospective Loci
and Run Bit-Identical 5-Fold Disease-Disjoint LODO EB-SuSiE Head-to-Head vs. SUTTON, AlphaGenome AVI, & PolyFun.

Uses HTTP-Range Parquet row-group pushdown against huggingface.co/datasets/songlab/gpn-star-scores
to read ONLY the row groups covering our 21,715 unique SNVs across the 11 held-out even chromosomes.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import io
import multiprocessing
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
OUT_DIR = P500 / "eval_prereg"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step8d_or_gate_master_p500 as s8d

HF_ROOT = "https://huggingface.co/datasets/songlab/gpn-star-scores/resolve/main/data"
MODELS = [
    ("m447", "gpn-star-hg38-m447-200m"),
    ("v100", "gpn-star-hg38-v100-200m"),
    ("p243", "gpn-star-hg38-p243-200m"),
]


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url, sess=None):
        self.url = url
        self.sess = sess or requests.Session()
        for attempt in range(4):
            try:
                r = self.sess.head(url, allow_redirects=True, timeout=30)
                r.raise_for_status()
                self.final_url = r.url
                self.size = int(r.headers["Content-Length"])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        end = self.pos + n - 1
        for attempt in range(4):
            try:
                r = self.sess.get(self.final_url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=90)
                r.raise_for_status()
                data = r.content
                b[:len(data)] = data
                self.pos += len(data)
                return len(data)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0


def fetch_one_chrom(short_name, model_dir, chrom, df_ch):
    """Fetch exact (pos, ref, alt) -> (llr_calibrated, abs_llr_calibrated) for one chromosome."""
    t0 = time.time()
    url = f"{HF_ROOT}/{model_dir}/llr/llr_chr{chrom}.parquet"
    pos_set = set(df_ch["pos1"].astype(np.int64).tolist())
    pos_arr = np.sort(np.array(list(pos_set), dtype=np.int64))

    sess = requests.Session()
    f = io.BufferedReader(HTTPRangeFile(url, sess=sess), buffer_size=512 * 1024)
    pf = pq.ParquetFile(f)
    md = pf.metadata

    # Find row groups overlapping pos_arr via binary search
    hit_rgs = []
    for rg in range(md.num_row_groups):
        st = md.row_group(rg).column(1).statistics
        lo, hi = int(st.min), int(st.max)
        idx = np.searchsorted(pos_arr, lo)
        if idx < len(pos_arr) and pos_arr[idx] <= hi:
            hit_rgs.append(rg)

    parts = []
    # Read matching row groups
    for rg in hit_rgs:
        tbl = pf.read_row_group(rg, columns=["pos", "ref", "alt", "llr_calibrated", "abs_llr_calibrated"])
        p_col = tbl.column("pos").to_numpy()
        mask = np.isin(p_col, pos_arr)
        if mask.any():
            sub = tbl.filter(mask.tolist()).to_pandas()
            parts.append(sub)
    sess.close()

    if parts:
        df_hit = pd.concat(parts, ignore_index=True)
        df_hit["ref"] = df_hit["ref"].astype(str).str.upper()
        df_hit["alt"] = df_hit["alt"].astype(str).str.upper()
        df_hit = df_hit.rename(columns={
            "pos": "pos1",
            "llr_calibrated": f"gpn_{short_name}_llr",
            "abs_llr_calibrated": f"gpn_{short_name}_absllr",
        })
        m = df_ch[["variant_id", "pos1", "ref", "alt"]].merge(
            df_hit[["pos1", "ref", "alt", f"gpn_{short_name}_llr", f"gpn_{short_name}_absllr"]].drop_duplicates(["pos1", "ref", "alt"]),
            on=["pos1", "ref", "alt"], how="left",
        )
    else:
        m = df_ch[["variant_id"]].copy()
        m[f"gpn_{short_name}_llr"] = np.nan
        m[f"gpn_{short_name}_absllr"] = np.nan

    n_ok = int(m[f"gpn_{short_name}_llr"].notna().sum())
    print(f"  [fetch] {short_name} chr{chrom:2s}: {len(hit_rgs):3d}/{md.num_row_groups:3d} RGs | {n_ok:4d}/{len(df_ch):4d} matched | {time.time()-t0:.1f}s", flush=True)
    return m[["variant_id", f"gpn_{short_name}_llr", f"gpn_{short_name}_absllr"]]


def fetch_all_gpn_star(u_snvs, out_path):
    if out_path.exists():
        df_ex = pd.read_csv(out_path, sep="\t")
        if len(df_ex) == len(u_snvs) and "gpn_m447_llr" in df_ex.columns and "gpn_v100_llr" in df_ex.columns:
            print(f"[fetch] Reusing cached {out_path} ({len(df_ex)} SNVs)", flush=True)
            return df_ex

    # 1. Quick chr22 sanity verification vs TraitGym official M447 predictions
    tg = pd.read_csv(BASE / "results/scaling_law/gpn_star_vs_sutton_sealed_tg_4200.tsv", sep="\t")
    tg22 = tg[tg["chrom"].astype(str) == "22"].head(25).copy()
    tg22["pos1"] = tg22["pos"].astype(np.int64)
    tg22["ref"] = tg22["ref"].astype(str).str.upper()
    tg22["alt"] = tg22["alt"].astype(str).str.upper()
    tg22["variant_id"] = tg22["var_uid"].astype(str)
    chk = fetch_one_chrom("m447", "gpn-star-hg38-m447-200m", "22", tg22)
    chk = tg22[["variant_id", "GPN-Star-M447"]].merge(chk, on="variant_id", how="inner").dropna()
    r_abs = stats.pearsonr(chk["GPN-Star-M447"], chk["gpn_m447_absllr"]).statistic
    max_diff = float(np.max(np.abs(chk["GPN-Star-M447"] - chk["gpn_m447_absllr"])))
    print(f"[verify] TraitGym chr22 official GPN-Star-M447 vs Parquet abs_llr_calibrated: r={r_abs:.8f}, max|diff|={max_diff:.2e} (n={len(chk)})", flush=True)
    assert r_abs > 0.9999, f"Verification failed: r={r_abs}"

    u = u_snvs[["variant_id", "chrom", "pos1", "ref", "alt"]].copy()
    u["chrom"] = u["chrom"].astype(str).str.replace("chr", "", regex=False)
    u["pos1"] = u["pos1"].astype(np.int64)
    u["ref"] = u["ref"].astype(str).str.upper()
    u["alt"] = u["alt"].astype(str).str.upper()
    chroms = sorted(u["chrom"].unique(), key=lambda c: int(c))

    res = u[["variant_id"]].copy()
    for short_name, model_dir in MODELS:
        t_m = time.time()
        print(f"\n[fetch] Streaming {short_name} ({model_dir}) across {len(chroms)} even chromosomes...", flush=True)
        parts = []
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_one_chrom, short_name, model_dir, ch, u[u["chrom"] == ch]): ch for ch in chroms}
            for fut in as_completed(futs):
                parts.append(fut.result())
        df_m = pd.concat(parts, ignore_index=True)
        res = res.merge(df_m, on="variant_id", how="left")
        cov = res[f"gpn_{short_name}_llr"].notna().mean() * 100.0
        print(f"[fetch] Done {short_name}: coverage={cov:.2f}% ({int(res[f'gpn_{short_name}_llr'].notna().sum())}/{len(res)}) in {time.time()-t_m:.1f}s", flush=True)

    res.to_csv(out_path, sep="\t", index=False)
    print(f"[fetch] Saved {out_path}", flush=True)
    return res


def _eval_3way_lodo_p500(task):
    """Strict in-fold 3-way equal-weight blend (base1 + base2 + Bayes-OR) on exact Step 8D protocol."""
    warnings.filterwarnings("ignore")
    pname, grp, payload, loci_meta, ld_map, unif_res = task
    base1_ch, base2_ch, cd_ch, nc_ch, w_cd = payload
    diseases = sorted({m["disease"] for m in loci_meta})
    all_lids = [m["locus_id"] for m in loci_meta]
    meta_by_lid = {m["locus_id"]: m for m in loci_meta}

    n_folds = 5
    dis_folds = [diseases[i::n_folds] for i in range(n_folds)]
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

        m1, s1 = fit_stat(base1_ch)
        m2, s2 = fit_stat(base2_ch)
        mc, sc = fit_stat(cd_ch)
        mn, sn = fit_stat(nc_ch)
        lw_cd, lw_nc = np.log(w_cd), np.log(1.0 - w_cd)
        or_by_lid = {
            l: np.logaddexp(lw_cd + np.clip(z_of(cd_ch[l], mc, sc), -3.0, 8.0),
                            lw_nc + np.clip(z_of(nc_ch[l], mn, sn), -3.0, 5.0))
            for l in all_lids
        }
        mo, so = fit_stat(or_by_lid)
        raw_by_lid = {
            l: (z_of(base1_ch[l], m1, s1) + z_of(base2_ch[l], m2, s2) + z_of(or_by_lid[l], mo, so)) / 3.0
            for l in all_lids
        }
        mu_c, sd_c = fit_stat(raw_by_lid)
        z_all = {l: np.clip(z_of(raw_by_lid[l], mu_c, sd_c), -3.0, 5.0) for l in all_lids}

        best_tau, best_tr = 0.0, -np.inf
        for tau in s8d.TAU_GRID_FAST:
            if tau == 0.0:
                tr_elbo = 0.0
            else:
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
            if tr_elbo > best_tr:
                best_tr, best_tau = tr_elbo, tau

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
                "grp": grp, "prior": pname, "locus_id": lid, "disease": m["disease"],
                "tau_lodo": best_tau, "delta_elbo": float(res_h["elbo"] - unif_res[lid]["elbo"]),
                "max_pip": float(np.max(res_h["pip"])),
            })
    return pname, rows


def main():
    t0 = time.time()
    u_snvs = pd.read_csv(P500 / "prospective500_unique_snvs.tsv", sep="\t")
    gpn_path = P500 / "gpn_star_p500.tsv"
    df_gpn = fetch_all_gpn_star(u_snvs, gpn_path)

    # Load exact Step 8D inputs
    raw6e = BASE / "results/step6e_20b_raw"
    manifest = pd.read_csv(P500 / "prospective500_loci_manifest.tsv", sep="\t")
    snvs_all = pd.read_csv(P500 / "prospective500_snvs_annotated.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(P500 / "stage8_20b_61m_prospective500_sparse.npz")

    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    cds_dom = (enr.argmax(axis=1) == 0).astype(np.float64)
    cds_lt15 = (enr[:, 0] < 1.5).astype(np.float64)
    med_u = w["odd_med_u"]
    A64 = u_mats["loss_w64"] + u_mats["gain_w64"]
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)

    u_sc = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "cds_ph03": np.asarray(A64 @ (w["w_ph03"] * cds_dom)).ravel() / (u64 + med_u),
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(np.asarray(A64 @ (w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15)).ravel() / (u64 + med_u), 0.0)),
    })
    for fn in ["alphagenome_avi_p500.tsv", "cadd_v17_p500.tsv", "polyfun_sniff_ukb5_p500.tsv", "phylop447_p500.tsv", "gpn_star_p500.tsv"]:
        u_sc = u_sc.merge(pd.read_csv(P500 / fn, sep="\t"), on="variant_id", how="left")
    for short_name, _ in MODELS:
        # Orient higher = more deleterious/functional: -llr_calibrated and +abs_llr_calibrated
        u_sc[f"gpn_{short_name}_nllr"] = -u_sc[f"gpn_{short_name}_llr"]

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
    t_u = time.time()
    unif_res = {}
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        for lid, res in ex.map(s8d._fit_unif_one, unif_tasks):
            unif_res[lid] = res
    print(f"\n[unif] Fitted Uniform SuSiE across 494 loci in {time.time()-t_u:.1f}s", flush=True)

    cd_lids, nc_lids = [], []
    for m in loci_meta:
        lid = m["locus_id"]
        pips = unif_res[lid]["pip"]
        cd_mask = (snvs_by_lid[lid]["consequence_gencode"].values == "cds_exon")
        (cd_lids if bool(((pips >= 0.10) & cd_mask).any()) else nc_lids).append(lid)
    print(f"[split] {len(nc_lids)} non-coding loci, {len(cd_lids)} coding loci", flush=True)

    def ch(col): return {l: snvs_by_lid[l][col].values.astype(np.float64) for l in snvs_by_lid}

    std_specs = [
        ("GPN-Star-M447 (absLLR)",                "GPN", "linear",        ([ch("gpn_m447_absllr")], [1.0])),
        ("GPN-Star-M447 (-LLR)",                  "GPN", "linear",        ([ch("gpn_m447_nllr")],   [1.0])),
        ("GPN-Star-V100 (absLLR)",                "GPN", "linear",        ([ch("gpn_v100_absllr")], [1.0])),
        ("GPN-Star-V100 (-LLR)",                  "GPN", "linear",        ([ch("gpn_v100_nllr")],   [1.0])),
        ("GPN-Star-P243 (absLLR)",                "GPN", "linear",        ([ch("gpn_p243_absllr")], [1.0])),
        ("GPN-Star-P243 (-LLR)",                  "GPN", "linear",        ([ch("gpn_p243_nllr")],   [1.0])),
        ("GPN-Star-M447 (absLLR) + SUTTON",       "CMB", "blend_base_or", (ch("gpn_m447_absllr"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("GPN-Star-M447 (-LLR) + SUTTON",         "CMB", "blend_base_or", (ch("gpn_m447_nllr"),   ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("GPN-Star-V100 (-LLR) + SUTTON",         "CMB", "blend_base_or", (ch("gpn_v100_nllr"),   ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05, 0.5)),
        ("AVI + GPN-Star-M447 (-LLR)",            "CMB", "linear",        ([ch("avi_phred"), ch("gpn_m447_nllr")],   [0.5, 0.5])),
        ("AVI + GPN-Star-M447 (absLLR)",          "CMB", "linear",        ([ch("avi_phred"), ch("gpn_m447_absllr")], [0.5, 0.5])),
    ]
    three_specs = [
        ("3-Way: AVI + GPN-M447(-LLR) + SUTTON",  "CMB", (ch("avi_phred"), ch("gpn_m447_nllr"),   ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05)),
        ("3-Way: AVI + GPN-M447(abs) + SUTTON",   "CMB", (ch("avi_phred"), ch("gpn_m447_absllr"), ch("cds_ph03"), ch("nc_dhs_phpos_cdsLT15"), 0.05)),
    ]

    t_l = time.time()
    new_rows = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp_ctx) as ex:
        futs1 = [ex.submit(s8d._eval_spec_lodo_p500, (pn, g, mode, pl, loci_meta, ld_map, unif_res)) for pn, g, mode, pl in std_specs]
        futs2 = [ex.submit(_eval_3way_lodo_p500, (pn, g, pl, loci_meta, ld_map, unif_res)) for pn, g, pl in three_specs]
        for f in futs1:
            pn, lrows, _ = f.result()
            new_rows.extend(lrows)
            print(f"  [done] {pn:40s} | all={sum(r['delta_elbo'] for r in lrows):+7.2f}", flush=True)
        for f in futs2:
            pn, lrows = f.result()
            new_rows.extend(lrows)
            print(f"  [done] {pn:40s} | all={sum(r['delta_elbo'] for r in lrows):+7.2f}", flush=True)
    print(f"[lodo] Completed all 13 GPN-Star priors & combos in {time.time()-t_l:.1f}s", flush=True)

    df_new = pd.DataFrame(new_rows)
    df_new.to_csv(OUT_DIR / "gpn_star_p500_per_locus.tsv", sep="\t", index=False)

    # Merge with existing Step 8C + 8D per-locus results
    df_8c = pd.read_csv(OUT_DIR / "part2_p500_per_locus.tsv", sep="\t")
    df_8d = pd.read_csv(OUT_DIR / "step8d_or_gate_per_locus.tsv", sep="\t")
    df_all = pd.concat([df_8c, df_8d, df_new], ignore_index=True)
    piv = df_all.pivot(index="locus_id", columns="prior", values="delta_elbo")
    all_lids = sorted(piv.index.tolist())

    # AUROC evaluation on exact same Step 8D variant subset
    df_pip = pd.read_csv(OUT_DIR / "unif_pip_p500.tsv", sep="\t")
    df_au = snvs.merge(df_pip, on=["locus_id", "variant_id"], how="inner")
    sub = df_au[((df_au["unif_pip"] >= 0.5) | (df_au["unif_pip"] < 0.05)) & df_au["polyfun_log_snpvar_mean5"].notna() & df_au["avi_phred"].notna() & df_au["cadd_v17_phred"].notna()].copy()

    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    z_cd = zs(sub["cds_ph03"].values)
    z_dhs = zs(sub["nc_dhs_phpos_cdsLT15"].values)
    sub["or05"] = np.logaddexp(np.log(0.05) + np.clip(z_cd, -3.0, 8.0), np.log(0.95) + np.clip(z_dhs, -3.0, 5.0))
    sub["avi_or"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["or05"].values)
    sub["pf_or"] = 0.5 * zs(sub["polyfun_log_snpvar_mean5"].values) + 0.5 * zs(sub["or05"].values)
    sub["gpn_m447_abs_or"] = 0.5 * zs(sub["gpn_m447_absllr"].values) + 0.5 * zs(sub["or05"].values)
    sub["gpn_m447_nllr_or"] = 0.5 * zs(sub["gpn_m447_nllr"].values) + 0.5 * zs(sub["or05"].values)
    sub["gpn_v100_nllr_or"] = 0.5 * zs(sub["gpn_v100_nllr"].values) + 0.5 * zs(sub["or05"].values)
    sub["avi_gpn_nllr"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["gpn_m447_nllr"].values)
    sub["avi_gpn_abs"] = 0.5 * zs(sub["avi_phred"].values) + 0.5 * zs(sub["gpn_m447_absllr"].values)
    sub["tri_nllr"] = (zs(sub["avi_phred"].values) + zs(sub["gpn_m447_nllr"].values) + zs(sub["or05"].values)) / 3.0
    sub["tri_abs"] = (zs(sub["avi_phred"].values) + zs(sub["gpn_m447_absllr"].values) + zs(sub["or05"].values)) / 3.0

    y = (sub["unif_pip"] >= 0.5).astype(int).values
    m_cd = (sub["consequence_gencode"] == "cds_exon").values
    m_nc = ~m_cd
    lids_sub = sub["locus_id"].values
    uniq_l = np.unique(lids_sub)
    l_idx = [np.where(lids_sub == l)[0] for l in uniq_l]
    rng = np.random.default_rng(42)
    boot_sets = [np.concatenate([l_idx[k] for k in rng.integers(0, len(l_idx), size=len(l_idx))]) for _ in range(2000)]

    summary_models = [
        ("20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05"),
        ("AlphaGenome AVI (Phred linear)",          "avi_phred"),
        ("PolyFun Baseline-LF (187 ann)",           "polyfun_log_snpvar_mean5"),
        ("CADD v1.7 PHRED (linear)",                "cadd_v17_phred"),
        ("GPN-Star-M447 (-LLR)",                    "gpn_m447_nllr"),
        ("GPN-Star-M447 (absLLR)",                  "gpn_m447_absllr"),
        ("GPN-Star-V100 (-LLR)",                    "gpn_v100_nllr"),
        ("GPN-Star-V100 (absLLR)",                  "gpn_v100_absllr"),
        ("GPN-Star-P243 (-LLR)",                    "gpn_p243_nllr"),
        ("GPN-Star-P243 (absLLR)",                  "gpn_p243_absllr"),
        ("AlphaGenome AVI + 20B Bayes-OR [PH]",     "avi_or"),
        ("PolyFun BLF + 20B Bayes-OR [PH]",         "pf_or"),
        ("GPN-Star-M447 (-LLR) + SUTTON",           "gpn_m447_nllr_or"),
        ("GPN-Star-M447 (absLLR) + SUTTON",         "gpn_m447_abs_or"),
        ("GPN-Star-V100 (-LLR) + SUTTON",           "gpn_v100_nllr_or"),
        ("AVI + GPN-Star-M447 (-LLR)",              "avi_gpn_nllr"),
        ("AVI + GPN-Star-M447 (absLLR)",            "avi_gpn_abs"),
        ("3-Way: AVI + GPN-M447(-LLR) + SUTTON",    "tri_nllr"),
        ("3-Way: AVI + GPN-M447(abs) + SUTTON",     "tri_abs"),
    ]

    srows = []
    for pn, col in summary_models:
        v_el = piv.loc[all_lids, pn].values
        v_sc = sub[col].fillna(sub[col].median()).values
        srows.append({
            "model": pn,
            "elbo_all": float(v_el.sum()),
            "elbo_win5": float(np.clip(v_el, -5.0, 5.0).sum()),
            "elbo_nc": float(piv.loc[nc_lids, pn].sum()),
            "elbo_cd": float(piv.loc[cd_lids, pn].sum()),
            "roc_all": roc_auc_score(y, v_sc),
            "roc_nc": roc_auc_score(y[m_nc], v_sc[m_nc]),
            "roc_cd": roc_auc_score(y[m_cd], v_sc[m_cd]),
            "pr_all": average_precision_score(y, v_sc),
        })
    df_s = pd.DataFrame(srows).sort_values("elbo_all", ascending=False).reset_index(drop=True)
    df_s.to_csv(OUT_DIR / "gpn_star_master_summary_p500.tsv", sep="\t", index=False)

    print("\n=== 494-LOCUS FINE-MAPPING LEADERBOARD (WITH GPN-STAR M447 / V100 / P243) ===")
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 20)
    print(df_s.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) < 1 else f"{x:+.2f}"), flush=True)

    # Paired head-to-head tests
    pairs = [
        ("SUTTON vs GPN-Star-M447 (-LLR)",           "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",             "GPN-Star-M447 (-LLR)",   "gpn_m447_nllr"),
        ("SUTTON vs GPN-Star-M447 (absLLR)",         "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",             "GPN-Star-M447 (absLLR)", "gpn_m447_absllr"),
        ("SUTTON vs GPN-Star-V100 (-LLR)",           "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",             "GPN-Star-V100 (-LLR)",   "gpn_v100_nllr"),
        ("SUTTON vs GPN-Star-P243 (-LLR)",           "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]", "or05",             "GPN-Star-P243 (-LLR)",   "gpn_p243_nllr"),
        ("GPN-M447(-LLR)+SUTTON vs GPN-M447(-LLR)",  "GPN-Star-M447 (-LLR) + SUTTON",           "gpn_m447_nllr_or", "GPN-Star-M447 (-LLR)",   "gpn_m447_nllr"),
        ("GPN-M447(abs)+SUTTON  vs GPN-M447(abs)",   "GPN-Star-M447 (absLLR) + SUTTON",         "gpn_m447_abs_or",  "GPN-Star-M447 (absLLR)", "gpn_m447_absllr"),
        ("GPN-V100(-LLR)+SUTTON vs GPN-V100(-LLR)",  "GPN-Star-V100 (-LLR) + SUTTON",           "gpn_v100_nllr_or", "GPN-Star-V100 (-LLR)",   "gpn_v100_nllr"),
        ("3-Way(-LLR) vs AVI + GPN-M447(-LLR)",      "3-Way: AVI + GPN-M447(-LLR) + SUTTON",    "tri_nllr",         "AVI + GPN-Star-M447 (-LLR)",   "avi_gpn_nllr"),
        ("3-Way(abs)  vs AVI + GPN-M447(abs)",       "3-Way: AVI + GPN-M447(abs) + SUTTON",     "tri_abs",          "AVI + GPN-Star-M447 (absLLR)", "avi_gpn_abs"),
    ]
    print("\n=== PAIRED HEAD-TO-HEAD: SUTTON vs GPN-STAR & COMPLEMENTARITY ===")
    hrows = []
    for desc, pa, ca, pb, cb in pairs:
        ea, eb = piv.loc[all_lids, pa].values, piv.loc[all_lids, pb].values
        rl = s7b.paired_perm_test(ea, eb)
        d = ea - eb
        nz = d[np.abs(d) > 1e-9]
        wp = float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0
        va, vb = sub[ca].fillna(sub[ca].median()).values, sub[cb].fillna(sub[cb].median()).values
        dr0 = roc_auc_score(y, va) - roc_auc_score(y, vb)
        dr_b = np.array([roc_auc_score(y[ii], va[ii]) - roc_auc_score(y[ii], vb[ii]) for ii in boot_sets])
        p_roc = 2.0 * min(float(np.mean(dr_b <= 0)), float(np.mean(dr_b >= 0)))
        dnc = float((piv.loc[nc_lids, pa] - piv.loc[nc_lids, pb]).sum())
        dcd = float((piv.loc[cd_lids, pa] - piv.loc[cd_lids, pb]).sum())
        hrows.append({
            "comparison": desc, "dELBO": rl["sum_diff"], "dELBO_nc": dnc, "dELBO_cd": dcd,
            "W": rl["wins"], "L": rl["losses"], "p_elbo_perm": rl["p_two"], "p_elbo_wilc": wp,
            "dROC": dr0, "p_roc": p_roc,
        })
        print(f"  {desc:42s} | dELBO={rl['sum_diff']:+7.2f} (NC={dnc:+6.2f}, CD={dcd:+6.2f}, p_perm={rl['p_two']:.4f}, p_wilc={wp:.4f}) | dROC={dr0:+.4f} (p={p_roc:.4f})", flush=True)
    pd.DataFrame(hrows).to_csv(OUT_DIR / "gpn_star_head_to_head_p500.tsv", sep="\t", index=False)
    print(f"\n[ALL DONE] Total wall time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
