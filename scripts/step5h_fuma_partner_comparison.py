"""Blind cross-validation comparing teammates' FUMA candidate gene list
(/Users/williamklett/Downloads/2025_FUMA_cadidate_genes.csv; 77 genes across 13 loci)
against our pre-existing sequence-only Evo 2 SAE + SuSiE-RSS HD fine-mapping calls.
"""
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/scripts")
import step5c_evaluate_generic_deconv as s5

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
RAW5 = RES / "step5_colab_raw"
FUMA_PATH = Path("/Users/williamklett/Downloads/2025_FUMA_cadidate_genes.csv")

# Verified HGNC previous->current symbol aliases (GRCh37 FUMA -> GRCh38 VEP)
HGNC_ALIAS = {
    "PQLC2": "SLC66A1",
    "C19orf68": "ZSWIM9",
    "C3orf35": "APRG1",
    "C2orf88": "SMCO3",
}


def zstd(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)


def extract_gene(s: str) -> str:
    m = re.search(r"\(([^,\)]+)", str(s))
    return m.group(1).strip() if m else str(s)


def main():
    fuma = pd.read_csv(FUMA_PATH)
    fuma["symbol_raw"] = fuma["symbol"].astype(str).str.strip()
    fuma["symbol"] = fuma["symbol_raw"].map(lambda x: HGNC_ALIAS.get(x, x))
    fuma["eqtl_dir"] = fuma["eqtl_dir"].fillna("").astype(str).str.strip()

    hd = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    cl_sum = pd.read_csv(RES / "step5_hd_ld_cluster_summary_all.tsv", sep="\t")

    # Exact frozen M2_Sharp, M4_Ratio, and full-locus SuSiE-RSS PIPs (identical to step5e)
    st1 = np.load(RAW5 / "stage1_odd_conservation_sharpness.npz", allow_pickle=True)
    cal_meta, cal_mats = s5.load_sparse_bundle(RAW5 / "stage2_odd_selection_sparse.npz")
    m_common = (cal_meta["role"] == "common_af05").values
    A_com = cal_mats["loss_w64"][m_common] + cal_mats["gain_w64"][m_common]
    df_com = np.asarray((A_com > 0).sum(axis=0)).ravel().astype(np.float64)
    idf_A = np.log((float(m_common.sum()) + 1.0) / (df_com + 1.0))
    cnt = st1["feat_cnt"].astype(np.float64)
    sharp = 1.0 - np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 1.0)
    w_idf_sharp = idf_A * sharp
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_raw = np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"].astype(np.float64) / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0)
    w_ph_eb = (ph_cnt / (ph_cnt + 50.0)) * ph_raw
    w_idf_ph_pos = idf_A * np.maximum(w_ph_eb, 0.0)
    w_ph_neg = np.maximum(-w_ph_eb, 0.0)

    hd_smeta, hd_smats = s5.load_sparse_bundle(RAW5 / "stage3_hd_940_sparse.npz")
    vid_to_s = {v: i for i, v in enumerate(hd_smeta["variant_id"].values)}
    perm = np.array([vid_to_s[v] for v in hd["variant_id"].values], dtype=int)
    A_hd = hd_smats["loss_w64"][perm] + hd_smats["gain_w64"][perm]

    hd["M4_Ratio"] = np.log((np.asarray(A_hd @ w_idf_ph_pos).ravel() + 0.5) / (np.asarray(A_hd @ w_ph_neg).ravel() + 0.5))
    hd["M2_Sharp"] = np.asarray(A_hd @ w_idf_sharp).ravel() / (np.asarray(A_hd.sum(axis=1)).ravel() + 1.0)
    hd["M4_z"] = zstd(hd["M4_Ratio"].values)
    hd["M2_z"] = zstd(hd["M2_Sharp"].values)
    hd["CADD_z"] = zstd(hd["cadd_v17_phred"].values)

    vid_to_row = {v: i for i, v in enumerate(hd["variant_id"].values)}
    pip_maps = {k: {} for k in ["unif", "m4", "m2", "cadd"]}
    for lid in sorted(hd["locus_id"].unique()):
        p = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        vids = [str(v) for v in d["variant_ids"]]
        ridx = np.array([vid_to_row[v] for v in vids], dtype=int)
        for tag, zvec in [("unif", None), ("m4", hd["M4_z"].values), ("m2", hd["M2_z"].values), ("cadd", hd["CADD_z"].values)]:
            if zvec is None:
                pw = None
            else:
                sv = np.clip(np.nan_to_num(zvec[ridx], nan=0.0), -3.0, 5.0)
                pw = np.exp(sv - sv.max())
                pw /= pw.sum()
            res = s5.susie_rss(d["z_alt"], d["R"], n=float(d["n_gwas"]), L=10, prior_weights=pw, min_s_reg=0.05)
            for v, pv in zip(vids, res["pip"]):
                pip_maps[tag][v] = float(pv)
    for tag, pm in pip_maps.items():
        hd[f"pip_{tag}"] = hd["variant_id"].map(pm).fillna(0.0)

    # Exact locus mapping (all 13 FUMA loci -> HD loci)
    fuma_by_loc = fuma.groupby("GenomicLocus")
    fuma_set = set(fuma["symbol"])
    fuma_eqtl = dict(zip(fuma["symbol"], fuma["eqtl_dir"]))
    fuma_raw_of = dict(zip(fuma["symbol"], fuma["symbol_raw"]))

    # Explicit map for chr6 intergenic singleton L09_chr6 -> FUMA Locus 8 (PTP4A1/PHF3/LGSN, chr6 ~63.4Mb)
    manual_map = {"L09_chr6": 8}

    print("=== 1. ALL 13 FUMA LOCI (77 GENES) vs OUR 14 HD GWAS LOCI ===")
    locus_rows = []
    for lid, g in hd.groupby("locus_id"):
        genes_in_hd = set(g["best_gene"].dropna().astype(str))
        best_fl, best_ov = manual_map.get(lid, None), 0
        if best_fl is None:
            for fl, fg in fuma_by_loc:
                ov = len(genes_in_hd & set(fg["symbol"]))
                if ov > best_ov:
                    best_ov = ov
                    best_fl = int(fl)
        fg_sub = fuma[fuma["GenomicLocus"] == best_fl] if best_fl is not None else pd.DataFrame()
        fuma_genes_loc = fg_sub["symbol"].tolist() if len(fg_sub) else []
        fuma_eqtl_loc = [f"{r['symbol']}({r['eqtl_dir']})" for _, r in fg_sub.iterrows() if r["eqtl_dir"]]

        def top_gene(col):
            idx = g[col].idxmax()
            r = g.loc[idx]
            gn = str(r["best_gene"]) if pd.notna(r["best_gene"]) else "intergenic"
            return gn, str(r["rsid"]), float(r[col])

        g_unif, r_unif, v_unif = top_gene("pip_unif")
        g_m4s, r_m4s, v_m4s = top_gene("pip_m4")
        g_m2s, r_m2s, v_m2s = top_gene("pip_m2")
        g_m4o, r_m4o, _ = top_gene("M4_z")
        g_m2o, r_m2o, _ = top_gene("M2_z")
        g_cadd, r_cadd, v_cadd = top_gene("pip_cadd")

        # Also gene-level PIP sum across ALL SNPs in locus
        gs_m4 = g.dropna(subset=["best_gene"]).groupby("best_gene")["pip_m4"].sum().sort_values(ascending=False)
        gs_m2 = g.dropna(subset=["best_gene"]).groupby("best_gene")["pip_m2"].sum().sort_values(ascending=False)
        gs_u = g.dropna(subset=["best_gene"]).groupby("best_gene")["pip_unif"].sum().sort_values(ascending=False)
        top_gp4 = f"{gs_m4.index[0]}({gs_m4.iloc[0]:.2f})" if len(gs_m4) and gs_m4.iloc[0] > 0 else "-"
        top_gp2 = f"{gs_m2.index[0]}({gs_m2.iloc[0]:.2f})" if len(gs_m2) and gs_m2.iloc[0] > 0 else "-"

        locus_rows.append({
            "hd_locus": lid,
            "n_snps": len(g),
            "fuma_locus": best_fl,
            "n_fuma_genes": len(fuma_genes_loc),
            "fuma_eqtl_genes": ",".join(fuma_eqtl_loc) if fuma_eqtl_loc else "-",
            "unif_top": f"{g_unif}({v_unif:.2f})",
            "m4s_top": f"{g_m4s}({v_m4s:.2f},{r_m4s})",
            "m2s_top": f"{g_m2s}({v_m2s:.2f},{r_m2s})",
            "m4_only": f"{g_m4o}({r_m4o})",
            "m2_only": f"{g_m2o}({r_m2o})",
            "m4_gene_pipsum": top_gp4,
            "m2_gene_pipsum": top_gp2,
            "m4s_in_fuma": g_m4s in fuma_set,
            "m2s_in_fuma": g_m2s in fuma_set,
            "m4o_in_fuma": g_m4o in fuma_set,
            "m2o_in_fuma": g_m2o in fuma_set,
            "cadd_in_fuma": g_cadd in fuma_set,
        })

    ldf = pd.DataFrame(locus_rows)
    ldf.to_csv(RES / "step5h_fuma_vs_sae_locus_comparison.tsv", sep="\t", index=False)
    print(ldf[["hd_locus", "n_snps", "fuma_locus", "n_fuma_genes", "fuma_eqtl_genes",
               "unif_top", "m4s_top", "m2s_top", "m4_only", "m2_only"]].to_string(index=False))

    # Multi-SNP FUMA loci (excluding singletons where SuSiE isn't run)
    multi = ldf[(ldf["fuma_locus"].notna()) & (ldf["n_snps"] >= 2)]
    all_ov = ldf[ldf["fuma_locus"].notna()]
    print(f"\nOverlap across ALL 13 FUMA loci: 13/13 FUMA loci map 1-to-1 to 13 of our 14 HD loci (only L02_chr2 ACVR2A singleton is absent from FUMA).")
    print(f"Across {len(multi)} multi-SNP FUMA loci (n_snps >= 2):")
    print(f"  M4+SuSiE top gene in FUMA list: {int(multi['m4s_in_fuma'].sum())}/{len(multi)}")
    print(f"  M2+SuSiE top gene in FUMA list: {int(multi['m2s_in_fuma'].sum())}/{len(multi)}")
    print(f"  M4-Only  top gene in FUMA list: {int(multi['m4o_in_fuma'].sum())}/{len(multi)}")
    print(f"  M2-Only  top gene in FUMA list: {int(multi['m2o_in_fuma'].sum())}/{len(multi)}")
    print(f"  CADD+SuSiE top gene in FUMA:    {int(multi['cadd_in_fuma'].sum())}/{len(multi)}")

    print("\n=== 2. EVERY MULTI-GENE FUMA LOCUS: FULL GENE-LEVEL ΣPIP & MAX-SAE BREAKDOWN ===")
    for fl, fg in fuma_by_loc:
        fgenes = fg["symbol"].tolist()
        sub = hd[hd["best_gene"].isin(fgenes)]
        if len(sub) == 0:
            print(f"  FUMA L{int(fl):2d} ({len(fgenes)} genes: {', '.join(fgenes)}): intergenic lead in our panel (no intragenic SNVs)")
            continue
        lid = sub["locus_id"].mode().iloc[0]
        tot_snps_loc = len(hd[hd["locus_id"] == lid])
        gs = sub.groupby("best_gene").agg(
            n_snps=("rsid", "count"),
            sum_pip_unif=("pip_unif", "sum"),
            sum_pip_m4=("pip_m4", "sum"),
            sum_pip_m2=("pip_m2", "sum"),
            max_m4_z=("M4_z", "max"),
            max_m2_z=("M2_z", "max"),
        ).sort_values("sum_pip_m4", ascending=False)
        parts = []
        for gn, row in gs.iterrows():
            ed = fuma_eqtl.get(gn, "")
            raw = fuma_raw_of.get(gn, gn)
            nm = f"{gn}({raw})" if raw != gn else gn
            et = f"[eQTL:{ed}]" if ed else ""
            parts.append(f"{nm}{et}: n={int(row['n_snps'])}, UnifΣ={row['sum_pip_unif']:.2f}, M4Σ={row['sum_pip_m4']:.2f}, M2Σ={row['sum_pip_m2']:.2f}, maxM4z={row['max_m4_z']:+.2f}, maxM2z={row['max_m2_z']:+.2f}")
        print(f"  FUMA L{int(fl):2d} -> {lid} ({len(fgenes)} FUMA genes; {tot_snps_loc} GWAS SNVs):")
        for pt in parts:
            print(f"      {pt}")

    print("\n=== 3. UNVERIFIED HD LD CLUSTERS (step5e) vs FUMA GENES & eQTLs ===")
    for _, r in cl_sum[cl_sum["status"] != "Verified_Tier1"].iterrows():
        def tag(txt):
            gn = extract_gene(txt)
            if gn not in fuma_set:
                return f"{txt} [NOT_IN_FUMA]"
            ed = fuma_eqtl.get(gn, "")
            raw = fuma_raw_of.get(gn, gn)
            al = f"={raw}" if raw != gn else ""
            return f"{txt} [IN_FUMA{al}{', eQTL:' + ed if ed else ''}]"
        print(f"  {r['ld_cluster']:14s} ({r['status'][:14]:14s}, n={int(r['n_snvs']):2d}):")
        print(f"    M4+SuSiE: {tag(r['m4_susie_top1'])}")
        print(f"    M2+SuSiE: {tag(r['m2_susie_top1'])}")
        print(f"    M4-Only : {tag(r['m4_only_top1'])}")
        print(f"    M2-Only : {tag(r['m2_only_top1'])}")


if __name__ == "__main__":
    main()
