"""Step 6i: Strictly Fair LOLO EB-SuSiE Gene-Level FUMA Cross-Verification for Evo 2 20B (61M).

Computes exact gene-level TP, FP, FN, FPR, FNR, and Precision across:
  A. The 6 already-mapped multi-SNP HD loci (MLH1, MSH3, PMS2, RRM2B, CCDC82, FAN1; 37 genes = 6 true + 31 bystanders)
  B. All 8 multi-SNP HD loci (including unmapped PMS1 & LIG1; 49 genes = 8 true + 41 bystanders)
  C. Primary multi-SNP LD cluster per locus (excluding 1-SNP rare singletons with trivial PIP=1.0)

Uses strictly Leave-One-Locus-Out Empirical-Bayes SuSiE-RSS (tau selected exclusively on the other 7 loci
by unsupervised GWAS ELBO — zero benchmark labels, zero FUMA inputs!).
"""
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
from susie_rss import susie_rss
import step6f_lolo_eb_susie_harness as s6f

FUMA_PATH = Path("/Users/williamklett/Downloads/2025_FUMA_cadidate_genes.csv")
HGNC_ALIAS = {"PQLC2": "SLC66A1", "C19orf68": "ZSWIM9", "C3orf35": "APRG1", "C2orf88": "SMCO3"}

LOC_MAP = {
    "L03_chr2":  (2,  "PMS1",   "Unmapped_Noncoding"),
    "L05_chr3":  (4,  "MLH1",   "Mapped_Tier2"),
    "L07_chr5":  (6,  "MSH3",   "Mapped_Tier2"),
    "L10_chr7":  (9,  "PMS2",   "Mapped_Tier2"),
    "L11_chr8":  (10, "RRM2B",  "Mapped_Tier2"),
    "L12_chr11": (11, "CCDC82", "Mapped_Tier2"),
    "L13_chr15": (12, "FAN1",   "Mapped_Tier1_WetLab"),
    "L14_chr19": (13, "LIG1",   "Unmapped_Noncoding"),
}


def compute_lolo_pips_for_priors(hd: pd.DataFrame, loci: list, locus_data: dict, prior_defs: list) -> dict:
    """Return {prior_name: {variant_id: lolo_pip}} strictly using LOLO unsupervised GWAS ELBO tau."""
    unif_res = {
        lid: susie_rss(locus_data[lid]["z_alt"], locus_data[lid]["R"], n=locus_data[lid]["n_gwas"], L=10, prior_weights=None, min_s_reg=0.05)
        for lid in loci
    }
    out = {}
    for pname, raw_fn in prior_defs:
        pip_map = {}
        if raw_fn is None:
            for lid in loci:
                for v, p in zip(locus_data[lid]["vids"], unif_res[lid]["pip"]):
                    pip_map[v] = float(p)
            out[pname] = pip_map
            continue
        raw_all = raw_fn(hd)
        for held_lid in loci:
            train_lids = [l for l in loci if l != held_lid]
            tr_idx = np.concatenate([locus_data[l]["row_idx"] for l in train_lids])
            tr_vals = raw_all[tr_idx]
            ok = np.isfinite(tr_vals)
            mu = float(np.mean(tr_vals[ok])) if ok.any() else 0.0
            sd = float(np.std(tr_vals[ok])) if ok.any() else 1.0
            if sd < 1e-8:
                sd = 1.0

            def std_loc(lid):
                v = raw_all[locus_data[lid]["row_idx"]]
                z = (v - mu) / sd
                return np.clip(np.where(np.isfinite(z), z, 0.0), -3.0, 5.0)

            best_tau, best_elbo = 0.0, -np.inf
            for tau in s6f.TAU_GRID:
                if tau == 0.0:
                    el = sum(unif_res[l]["elbo"] for l in train_lids)
                else:
                    el = 0.0
                    for l in train_lids:
                        lp = tau * std_loc(l)
                        lp -= np.max(lp)
                        pi = np.exp(lp)
                        pi /= pi.sum()
                        el += susie_rss(locus_data[l]["z_alt"], locus_data[l]["R"], n=locus_data[l]["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)["elbo"]
                if el > best_elbo:
                    best_elbo = el
                    best_tau = tau

            if best_tau == 0.0:
                res_h = unif_res[held_lid]
            else:
                lp = best_tau * std_loc(held_lid)
                lp -= np.max(lp)
                pi = np.exp(lp)
                pi /= pi.sum()
                res_h = susie_rss(locus_data[held_lid]["z_alt"], locus_data[held_lid]["R"], n=locus_data[held_lid]["n_gwas"], L=10, prior_weights=pi, min_s_reg=0.05)
            for v, p in zip(locus_data[held_lid]["vids"], res_h["pip"]):
                pip_map[v] = float(p)
        out[pname] = pip_map
    return out


def eval_gene_table(gdf: pd.DataFrame, title: str, methods: list) -> list:
    n_pos = int(gdf["is_true"].sum())
    n_neg = int((~gdf["is_true"]).sum())
    print(f"\n=== {title} (n_genes={len(gdf)}: {n_pos} canonical true, {n_neg} bystander genes) ===")
    summary = []
    for name, pred in methods:
        tp = int((pred & gdf["is_true"]).sum())
        fp = int((pred & ~gdf["is_true"]).sum())
        fn = int((~pred & gdf["is_true"]).sum())
        fpr = fp / max(n_neg, 1) * 100.0
        fnr = fn / max(n_pos, 1) * 100.0
        ppv = tp / max(tp + fp, 1) * 100.0
        fps = gdf[pred & ~gdf["is_true"]]["gene"].tolist()
        fns = gdf[~pred & gdf["is_true"]]["gene"].tolist()
        print(f"  {name:38s} | TP={tp:2d}/{n_pos} | FP={fp:2d}/{n_neg:2d} (FPR={fpr:5.1f}%) | FN={fn}/{n_pos} (FNR={fnr:5.1f}%) | PPV={ppv:5.1f}% | FPs={fps[:6]} | FNs={fns}")
        summary.append({
            "scope": title, "method": name, "tp": tp, "n_pos": n_pos, "fp": fp, "n_neg": n_neg,
            "fpr_pct": round(fpr, 2), "fn": fn, "fnr_pct": round(fnr, 2), "ppv_pct": round(ppv, 2),
            "fp_genes": ",".join(fps), "fn_genes": ",".join(fns),
        })
    return summary


def main():
    sc20_path = BASE / "results/eval_61m/step6g_20b_hd_scores.tsv"
    hd, benchmarks, loci, locus_data, _ = s6f.load_hd_and_loci(sc20_path)

    fuma = pd.read_csv(FUMA_PATH)
    fuma["symbol"] = fuma["symbol"].astype(str).str.strip().map(lambda x: HGNC_ALIAS.get(x, x))
    fuma["has_eqtl"] = fuma["eqtl_dir"].notna() & (fuma["eqtl_dir"].astype(str).str.strip() != "")

    prior_defs = [
        ("Uniform", None),
        ("CADD_v17", lambda df: s6f.transform_raw(df["cadd_v17_phred"], False)),
        ("20B_M4_Loss", lambda df: s6f.transform_raw(df["sae20b_m4_cons_sharp_loss_w64"], True)),
        ("20B_M4_Ratio", lambda df: s6f.transform_raw(df["sae20b_m4_ratio_w64"], False)),
        ("20B_Ph03_Share", lambda df: s6f.transform_raw(df["sae20b_ph03_share_w64"], False)),
        ("20B_M2_BgNR", lambda df: s6f.transform_raw(df["sae20b_m2_idf_bgnonrep_share_w64"], False)),
        ("20B_Dense_L2", lambda df: s6f.transform_raw(df["sae20b_dense_l2_w64"], True)),
    ]
    pip_maps = compute_lolo_pips_for_priors(hd, loci, locus_data, prior_defs)
    for pname, pm in pip_maps.items():
        hd[f"lolo_pip_{pname}"] = hd["variant_id"].astype(str).map(pm).fillna(0.0)

    # Save full 940-SNV LOLO PIPs for downstream plotting/case studies
    out_dir = BASE / "results/eval_61m"
    keep_cols = ["locus_id", "ld_cluster_r2_02", "variant_id", "rsid", "best_gene", "most_severe_consequence",
                 "p_value", "r2_with_locus_lead", "cadd_v17_phred", "phyloP447way"] + [f"lolo_pip_{p}" for p, _ in prior_defs]
    hd[keep_cols].to_csv(out_dir / "step6i_hd_940_20b_61m_lolo_pips.tsv", sep="\t", index=False)

    # Build gene-level table in TWO scopes: (1) all locus SNPs, (2) multi-SNP LD clusters only (cluster size >= 2, removing trivial PIP=1 singletons!)
    all_summaries = []
    for scope_tag, multi_only in [("Locus_All_SNPs", False), ("MultiSNP_LD_Clusters_Only", True)]:
        rows = []
        for lid, (floc, canon_g, status) in LOC_MAP.items():
            sub = hd[hd["locus_id"] == lid].copy()
            if multi_only:
                cl_sz = sub["ld_cluster_r2_02"].value_counts()
                valid_cls = set(cl_sz[cl_sz >= 2].index)
                sub = sub[sub["ld_cluster_r2_02"].isin(valid_cls)].copy()
            fg = fuma[fuma["GenomicLocus"] == floc]
            fuma_all = set(fg["symbol"])
            fuma_eqtl = set(fg[fg["has_eqtl"]]["symbol"])
            hd_genes = set(sub["best_gene"].dropna().astype(str))
            universe = sorted(fuma_all | hd_genes)

            # Gene-level sum PIP & max PIP per prior
            g_sums = {}
            g_top1 = {}
            for pname, _ in prior_defs:
                gs = sub.dropna(subset=["best_gene"]).groupby("best_gene")[f"lolo_pip_{pname}"].sum()
                g_sums[pname] = gs
                g_top1[pname] = gs.idxmax() if len(gs) else ""

            for g in universe:
                row = {
                    "locus": lid, "status": status, "gene": g,
                    "is_true": g == canon_g,
                    "in_fuma": g in fuma_all,
                    "in_fuma_eqtl": g in fuma_eqtl,
                }
                for pname, _ in prior_defs:
                    row[f"sum_{pname}"] = float(g_sums[pname].get(g, 0.0))
                    row[f"top1_{pname}"] = (g == g_top1[pname])
                rows.append(row)
        gdf = pd.DataFrame(rows)

        for subset_label, sub_g in [
            (f"{scope_tag} | 6 Mapped Loci", gdf[gdf["status"] != "Unmapped_Noncoding"]),
            (f"{scope_tag} | All 8 Multi-SNP Loci", gdf),
        ]:
            methods = [
                ("FUMA All Candidate Genes",              sub_g["in_fuma"]),
                ("FUMA eQTL-Significant Genes",           sub_g["in_fuma_eqtl"]),
                ("Uniform LOLO SuSiE Top-1 Gene",         sub_g["top1_Uniform"]),
                ("CADD v1.7 LOLO EB-SuSiE Top-1 Gene",    sub_g["top1_CADD_v17"]),
                ("20B Dense L2 LOLO EB-SuSiE Top-1 Gene", sub_g["top1_20B_Dense_L2"]),
                ("20B 61M M4 Loss LOLO EB-SuSiE Top-1",   sub_g["top1_20B_M4_Loss"]),
                ("20B 61M Ph03 Share LOLO EB-SuSiE Top1", sub_g["top1_20B_Ph03_Share"]),
                ("20B 61M M2 BgNR (0-cons) LOLO Top-1",   sub_g["top1_20B_M2_BgNR"]),
                ("FUMA_All ∩ 20B_M4_Loss (Top-1)",        sub_g["in_fuma"] & sub_g["top1_20B_M4_Loss"]),
                ("FUMA_All ∩ 20B_M2_BgNR (Top-1)",        sub_g["in_fuma"] & sub_g["top1_20B_M2_BgNR"]),
                ("FUMA_eQTL ∩ 20B_M4_Loss (Top-1)",       sub_g["in_fuma_eqtl"] & sub_g["top1_20B_M4_Loss"]),
                ("FUMA_eQTL ∩ 20B_M4_Loss (ΣPIP>=0.5)",   sub_g["in_fuma_eqtl"] & (sub_g["sum_20B_M4_Loss"] >= 0.5)),
            ]
            all_summaries.extend(eval_gene_table(sub_g, subset_label, methods))

    pd.DataFrame(all_summaries).to_csv(out_dir / "step6i_fuma_20b_61m_gene_fp_fn.tsv", sep="\t", index=False)
    print(f"\n[done] Saved -> {out_dir / 'step6i_fuma_20b_61m_gene_fp_fn.tsv'}")


if __name__ == "__main__":
    main()
