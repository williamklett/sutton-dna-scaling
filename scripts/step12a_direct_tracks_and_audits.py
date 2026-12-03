"""Step 12A (Local): Fast Reviewer-2 Audits:
  1. Direct even-chromosome lookup of Meuleman Pan-DHS, PhyloP-447, and PhyloP-447 x DHS
     on BOTH TraitGym Complex (N=4,200; Enhancers N=1,500) AND p500 (21,715 SNVs, saved for LODO EB-SuSiE).
  2. Readout consistency audit across all 4 tasks: SUTTON (exact frozen 2-track / NC_SAE) vs regDom_mag.
  3. Huntington's Disease forensic audit: CADD v1.7, PhyloP-447, I(coding/splice), within-GWS vs full-FUMA FPR.
"""

import gzip
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
SC = BASE / "results/scaling_law"
P500 = BASE / "results/prospective_500"
MT_DATA = BASE / "data/multitask_transfer"
MT_RES = SC / "multitask_transfer"
sys.path.insert(0, str(BASE / "scripts"))
import step9i_eval_multifamily_scaling as s9i


def lookup_meuleman_dhs(df_snvs, chrom_col, pos_col):
    """Exact interval lookup in Meuleman 2020 DHS_Index_and_Vocabulary_hg38_WM20190703.txt.gz
    using sorted start/end binary search per even chromosome."""
    dhs_path = BASE / "data/tissue_atlas/DHS_Index_and_Vocabulary_hg38_WM20190703.txt.gz"
    needed_ch = set("chr" + df_snvs[chrom_col].astype(str).str.replace("chr", "", regex=False).unique())
    by_ch = {c: [] for c in needed_ch}
    with gzip.open(dhs_path, "rt") as f:
        hdr = f.readline().strip().split("\t")
        i_ch, i_st, i_en, i_ms, i_ns = hdr.index("seqname"), hdr.index("start"), hdr.index("end"), hdr.index("mean_signal"), hdr.index("numsamples")
        for line in f:
            parts = line.split("\t")
            ch = parts[i_ch]
            if ch in by_ch:
                by_ch[ch].append((int(parts[i_st]), int(parts[i_en]), float(parts[i_ms]), int(parts[i_ns])))

    # Convert to sorted numpy arrays per chrom
    idx_ch = {}
    for ch, rows in by_ch.items():
        if not rows:
            continue
        rows.sort(key=lambda r: r[0])
        arr_st = np.array([r[0] for r in rows], dtype=np.int64)
        arr_en = np.array([r[1] for r in rows], dtype=np.int64)
        arr_ms = np.array([r[2] for r in rows], dtype=np.float64)
        arr_ns = np.array([r[3] for r in rows], dtype=np.float64)
        # Prefix max of end so we can handle any rare nested intervals cleanly
        idx_ch[ch] = (arr_st, arr_en, arr_ms, arr_ns)

    n = len(df_snvs)
    dhs_bin = np.zeros(n, dtype=np.float64)
    dhs_ms = np.zeros(n, dtype=np.float64)
    dhs_ns = np.zeros(n, dtype=np.float64)
    chs = ("chr" + df_snvs[chrom_col].astype(str).str.replace("chr", "", regex=False)).values
    ps = df_snvs[pos_col].astype(np.int64).values

    for ch in needed_ch:
        if ch not in idx_ch:
            continue
        st, en, ms, ns = idx_ch[ch]
        m = np.where(chs == ch)[0]
        p_sub = ps[m]
        # 1-based pos falls in 0-based [start, end) iff start < pos <= end (or start <= pos-1 < end)
        pos0 = p_sub - 1
        j = np.searchsorted(st, pos0, side="right") - 1
        # Check j and j-1 (in case of overlapping DHS peaks)
        for off in (0, -1, -2):
            jj = j + off
            ok = (jj >= 0) & (jj < len(st))
            ok_idx = np.where(ok)[0]
            hit = (pos0[ok_idx] >= st[jj[ok_idx]]) & (pos0[ok_idx] < en[jj[ok_idx]])
            h_i = ok_idx[hit]
            gi = m[h_i]
            dhs_bin[gi] = 1.0
            dhs_ms[gi] = np.maximum(dhs_ms[gi], ms[jj[h_i]])
            dhs_ns[gi] = np.maximum(dhs_ns[gi], ns[jj[h_i]])
    return dhs_bin, dhs_ms, dhs_ns


def part1_direct_tracks():
    print("=== PART 1: DIRECT EVEN-CHR LOOKUP OF SUTTON'S CALIBRATION TRACKS (PhyloP-447 + Meuleman DHS) ===")
    tg = pd.read_csv(SC / "gpn_star_vs_sutton_sealed_tg_4200.tsv", sep="\t")
    b, ms, ns = lookup_meuleman_dhs(tg, "chrom", "pos")
    tg["dhs_bin"] = b
    tg["dhs_mean_sig"] = ms
    tg["dhs_log_ns"] = np.log1p(ns)
    ph = tg["PhyloP-M447"].fillna(0.0).values
    ph_pos = np.maximum(ph, 0.0)
    tg["ph_x_dhs_bin"] = ph_pos * b
    tg["ph_x_dhs_sig"] = ph_pos * np.log1p(ms)
    tg["ph_x_dhs_ns"] = ph_pos * np.log1p(ns)
    # Z-score blend of PhyloP-447 + log1p(DHS numsamples)
    def zs(x): return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-8)
    tg["ph_plus_dhs"] = 0.5 * zs(ph) + 0.5 * zs(np.log1p(ns))
    tg["ph_plus_dhs_sig"] = 0.5 * zs(ph) + 0.5 * zs(np.log1p(ms))

    y = tg["label"].values
    m_all = np.ones(len(tg), bool)
    m_prom = (tg["consequence"] == "PLS").values
    m_enh = tg["consequence"].isin(["dELS", "pELS"]).values
    m_dels = (tg["consequence"] == "dELS").values
    m_int = tg["consequence"].isin(["intron_variant", "intergenic_variant"]).values
    print(f"  Meuleman DHS hit rate on TraitGym: ALL={b.mean()*100:.1f}% | Prom={b[m_prom].mean()*100:.1f}% | Enh={b[m_enh].mean()*100:.1f}% | Int={b[m_int].mean()*100:.1f}%")
    print("  %-34s | %9s | %9s | %9s | %9s | %9s | %9s" % ("Score (Even Chr)", "ALL(4200)", "Prom(130)", "Enh(1500)", "dELS(1180)", "Int(1930)", "Enh AUPRC"))
    for nm, col in [
        ("SUTTON_20B (single-seq SAE)", "SUTTON_20B"),
        ("NC_SAE_20B (single-seq SAE)", "NC_SAE_20B"),
        ("Direct PhyloP-M447 (MSA lookup)", "PhyloP-M447"),
        ("Direct Meuleman DHS (binary)", "dhs_bin"),
        ("Direct Meuleman DHS (mean_sig)", "dhs_mean_sig"),
        ("Direct Meuleman DHS (log_nsamp)", "dhs_log_ns"),
        ("Direct PhyloP+ x DHS_bin", "ph_x_dhs_bin"),
        ("Direct PhyloP+ x log(DHS_sig)", "ph_x_dhs_sig"),
        ("Direct PhyloP+ x log(DHS_nsamp)", "ph_x_dhs_ns"),
        ("Direct 0.5*PhyloP + 0.5*DHS_ns", "ph_plus_dhs"),
        ("Direct 0.5*PhyloP + 0.5*DHS_sig", "ph_plus_dhs_sig"),
    ]:
        v = tg[col].fillna(tg[col].median()).values
        print("  %-34s | %9.3f | %9.3f | %9.3f | %9.3f | %9.3f | %9.3f" % (
            nm, roc_auc_score(y[m_all], v[m_all]), roc_auc_score(y[m_prom], v[m_prom]),
            roc_auc_score(y[m_enh], v[m_enh]), roc_auc_score(y[m_dels], v[m_dels]),
            roc_auc_score(y[m_int], v[m_int]), average_precision_score(y[m_enh], v[m_enh]),
        ))

    # Save exact Meuleman DHS lookup on p500 (21,715 SNVs) for Part 2 LODO EB-SuSiE!
    u_p500 = pd.read_csv(P500 / "prospective500_unique_snvs.tsv", sep="\t")
    b2, ms2, ns2 = lookup_meuleman_dhs(u_p500, "chrom", "pos1")
    out_dhs = pd.DataFrame({
        "variant_id": u_p500["variant_id"].astype(str).values,
        "dhs_bin": b2, "dhs_mean_sig": ms2, "dhs_log_ns": np.log1p(ns2), "dhs_log_sig": np.log1p(ms2),
    })
    out_dhs.to_csv(P500 / "meuleman_dhs_p500.tsv", sep="\t", index=False)
    print(f"  Saved {P500 / 'meuleman_dhs_p500.tsv'} (DHS overlap rate = {b2.mean()*100:.1f}%)")


def part2_readout_consistency():
    print("\n=== PART 2: READOUT CONSISTENCY AUDIT ACROSS ALL 4 TASKS (Exact SUTTON / NC_SAE vs regDom_mag) ===")
    uniq = pd.read_csv(MT_DATA / "sealed_multitask_unique_snvs.tsv", sep="\t")
    uniq["key"] = uniq["chrom"].astype(str).str.replace("chr","",regex=False)+":"+uniq["pos"].astype(int).astype(str)+":"+uniq["ref"].str.upper()+":"+uniq["alt"].str.upper()
    u2k = dict(zip(uniq["var_uid"], uniq["key"]))

    mend = pd.read_csv(MT_DATA / "sealed_mendelian_nc_1240.tsv", sep="\t")
    mend["key"] = mend["chrom"].astype(str).str.replace("chr","",regex=False)+":"+mend["pos"].astype(int).astype(str)+":"+mend["ref"].str.upper()+":"+mend["alt"].str.upper()
    y_me = mend["label"].astype(int).values
    m_me_enh = mend["consequence"].isin(["dELS", "pELS", "pELS_flank", "intron_variant", "intergenic_variant"]).values
    m_me_easy = ~m_me_enh

    mpra = pd.read_csv(MT_DATA / "sealed_cagi5_mpra_1949.tsv", sep="\t")
    mpra["key"] = mpra["chrom"].astype(str).str.replace("chr","",regex=False)+":"+mpra["pos"].astype(int).astype(str)+":"+mpra["ref"].str.upper()+":"+mpra["alt"].str.upper()
    prom_els = ["MSMB", "GP1BA", "F9", "HNF4A"]
    enh_els = ["IRF4", "ZFAND3", "TCF7L2", "MYCrs6983267"]

    gtex = pd.read_csv(MT_DATA / "sealed_gtex_eqtl_3854.tsv", sep="\t")
    gtex["key"] = gtex["chrom"].astype(str).str.replace("chr","",regex=False)+":"+gtex["pos"].astype(int).astype(str)+":"+gtex["ref"].str.upper()+":"+gtex["alt"].str.upper()
    y_gx = gtex["label"].astype(int).values
    m_gx_prom = (gtex["subset"] == "tss_proximal").values
    m_gx_enh = gtex["consequence_final"].isin(["dELS", "pELS"]).values

    ms_specs = sorted([s for s in s9i.MODEL_REGISTRY if s["multi"]], key=lambda s: s["flops"])
    # Compare 3 frozen SAE readouts across ALL 14 multi-species models:
    #   (A) nc_dhs_phpos_cdsLT15 (exact share-normalized NC_SAE from SUTTON Track 2!)
    #   (B) nc_dhs_mag = log1p(expm1(nc_dhs_phpos_cdsLT15) * (u64 + med_u)) (exact Track 2 without u64 denominator)
    #   (C) regDom_mag (used previously in Figure 4 Panels C-H)
    #   (D) sutton_proxy = logaddexp(ln(0.05)+z(cds_ph03), ln(0.95)+z(nc_dhs_phpos_cdsLT15))
    rows = []
    for spec in ms_specs:
        tag = spec["tag"]
        dtag = "evo2_20b" if tag == "evo2_20b_40b" else tag
        dm = pd.read_csv(MT_RES / dtag / "multitask_scores.tsv", sep="\t")
        dm["key"] = dm["var_uid"].map(u2k)
        dm = dm.drop_duplicates("key").set_index("key")
        med_u = float(dm["u64"].median())
        dm["nc_sae"] = dm["nc_dhs_phpos_cdsLT15"]
        dm["nc_dhs_mag"] = np.log1p(np.expm1(dm["nc_dhs_phpos_cdsLT15"]) * (dm["u64"] + med_u))
        dm["regDom_mag"] = np.log1p(np.expm1(dm["nc_ph03_regDom"]) * (dm["u64"] + med_u))
        # Exact SUTTON 2-track using internal standardization on the model's odd_2952 if available, else dm
        def zc(v): return (v - np.nanmean(v)) / (np.nanstd(v) + 1e-8)
        dm["sutton_or"] = np.logaddexp(np.log(0.05) + np.clip(zc(dm["cds_ph03"].values), -3, 8),
                                       np.log(0.95) + np.clip(zc(dm["nc_dhs_phpos_cdsLT15"].values), -3, 5))

        row = {"tag": tag, "lx": np.log10(spec["flops"])}
        for cname in ["sutton_or", "nc_sae", "nc_dhs_mag", "regDom_mag"]:
            row[f"me_easy_{cname}"] = roc_auc_score(y_me[m_me_easy], dm.loc[mend.loc[m_me_easy, "key"], cname])
            row[f"me_enh_{cname}"]  = roc_auc_score(y_me[m_me_enh],  dm.loc[mend.loc[m_me_enh, "key"], cname])
            row[f"mp_prom_{cname}"] = np.mean([stats.spearmanr(np.abs(mpra[mpra["element"]==e]["label"]), dm.loc[mpra[mpra["element"]==e]["key"], cname]).statistic for e in prom_els])
            row[f"mp_enh_{cname}"]  = np.mean([stats.spearmanr(np.abs(mpra[mpra["element"]==e]["label"]), dm.loc[mpra[mpra["element"]==e]["key"], cname]).statistic for e in enh_els])
            row[f"gx_prom_{cname}"] = roc_auc_score(y_gx[m_gx_prom], dm.loc[gtex.loc[m_gx_prom, "key"], cname])
            row[f"gx_enh_{cname}"]  = roc_auc_score(y_gx[m_gx_enh],  dm.loc[gtex.loc[m_gx_enh, "key"], cname])
        rows.append(row)
    df = pd.DataFrame(rows)
    x = df["lx"].values
    for task_pfx, lbl in [
        ("me_easy", "Mendelian Easy (1090)"), ("me_enh", "Mendelian Enh+Int (150)"),
        ("mp_prom", "CAGI5 MPRA Prom (782)"), ("mp_enh", "CAGI5 MPRA Enh (1167)"),
        ("gx_prom", "GTEx eQTL Prom (392)"),  ("gx_enh", "GTEx eQTL Enh (1116)"),
    ]:
        print(f"\n  -- {lbl} --")
        for cname in ["sutton_or", "nc_sae", "nc_dhs_mag", "regDom_mag"]:
            v = df[f"{task_pfx}_{cname}"].values
            r = stats.linregress(x, v)
            print(f"    {cname:12s}: All-14 R2={r.rvalue**2:.3f} (p={r.pvalue:.3g}) | 20B={v[-1]:.3f}")


def part3_hd_audit():
    print("\n=== PART 3: HD CASE STUDY FORENSIC AUDIT (CADD, I(coding), Odd-vs-Even, GWS vs FUMA Denominator) ===")
    # Find the exact HD 939 GWS dataset used by poster_chart3_hd_variant_recovery.png
    for p in sorted((BASE / "results").rglob("*hd*939*")):
        print("  HD file:", p.relative_to(BASE))
    for p in sorted((BASE / "results").rglob("*gem*hd*")):
        print("  GeM-HD file:", p.relative_to(BASE))
    # Also inspect step9n_render_chart3_hd_recovery.py for exact data paths
    p_sc = BASE / "scripts/step9n_render_chart3_hd_recovery.py"
    if p_sc.exists():
        for i, l in enumerate(p_sc.read_text().splitlines(), 1):
            if any(k in l.lower() for k in ["read_csv", "cadd", "phylop", "cds", "missense", "auroc", "939"]):
                print(f"  step9n L{i}: {l.strip()[:110]}")


if __name__ == "__main__":
    part1_direct_tracks()
    part2_readout_consistency()
    part3_hd_audit()
