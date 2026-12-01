"""Step 3: Audit the 32,768-feature Layer-26 SAE atlas, run the known-causal-vs-LD-partner sanity check,
compare SAE fine-mapping vs delta log-likelihood vs dense Layer-26, and generate locus-level calls & figures.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES = ROOT / "results"
GPU_OUT = RES / "colab_raw"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


# Curated primary-literature-verified HD modifier benchmarks present in Lee 2025 significant_variants.tsv
BENCHMARKS = [
    # Tier 1: Experimentally proven molecular mechanism (in vitro + structural/knock-in/cellular proof)
    dict(rsid="rs150393409", tier="Tier1_Coding", gene="FAN1", mech="R507H missense; impairs FAN1-PCNA-DNA complex (Aretz et al. 2025)"),
    dict(rsid="rs151322829", tier="Tier1_Coding", gene="FAN1", mech="R377W missense; impairs FAN1 DNA binding/nuclease (GeM-HD 2019/2025)"),
    dict(rsid="rs145821638", tier="Tier1_Coding", gene="LIG1", mech="K845N missense; increases LIG1 fidelity, suppresses striatal CAG expansion (GeM-HD / knock-in)"),
    dict(rsid="rs3512",      tier="Tier1_Noncoding_UTR", gene="FAN1", mech="3' UTR; C allele weakens miR-124-3p repression (Kim et al. 2024)"),
    # Tier 2: Genetically established GeM-HD modifier loci with candidate coding/splice SNVs
    dict(rsid="rs118089305", tier="Tier2_Splice", gene="FAN1", mech="Independent FAN1 signal (15AM4); splice polypyrimidine tract variant"),
    dict(rsid="rs1799977",   tier="Tier2_Coding", gene="MLH1", mech="I219V missense; lead coding modifier in MLH1 locus (3AM1)"),
    dict(rsid="rs1650697",   tier="Tier2_Coding_Splice", gene="MSH3", mech="I79V missense/splice_region in MSH3 exon 1 (also tagged to exon 1 repeat)"),
    dict(rsid="rs1805326",   tier="Tier2_Splice", gene="PMS2", mech="Splice region / polypyrimidine tract variant; lead PMS2 signal"),
    dict(rsid="rs1805321",   tier="Tier2_Coding", gene="PMS2", mech="P470S missense in PMS2"),
    dict(rsid="rs62456182",  tier="Tier2_Coding", gene="PMS2", mech="Y241C missense in PMS2"),
    dict(rsid="rs1037699",   tier="Tier2_Coding", gene="RRM2B", mech="A26T missense in RRM2B (locus also has 3' UTR/frameshift complexity)"),
    dict(rsid="rs10831519",  tier="Tier2_Coding", gene="CCDC82", mech="Q327R missense in CCDC82"),
]

SCORERS = [
    # (column_name, short_label, family)
    ("abs_dll_full_mean",      "Evo2 |dLL| full (baseline)",         "Likelihood"),
    ("abs_dll_loc64_mean",     "Evo2 |dLL| local 64bp",              "Likelihood"),
    ("dense_mean_l2_full",     "Dense L26 mean L2 full (v1-like)",   "Dense_Diluted"),
    ("dense_max_l2_w64",       "Dense L26 max L2 (64bp)",            "Dense_Local"),
    ("sae_max_abs_full",       "SAE max |df| full",                  "SAE_Unfiltered"),
    ("sae_max_abs_w64",        "SAE max |df| (64bp)",                "SAE_Unfiltered"),
    ("sae_l1_sum_w64",         "SAE L1 sum (64bp)",                  "SAE_Unfiltered"),
    ("sae_flips_sum_w64",      "SAE feature flips (64bp)",           "SAE_Unfiltered"),
    ("sae_jacc_max_w64",       "SAE max Jaccard (64bp)",             "SAE_Unfiltered"),
    ("tok64_flips_sum_w64",    "SAE per-tok Top64 flips (64bp)",     "SAE_Unfiltered"),
    ("sae_active_max_w64",     "SAE active-human max (64bp)",        "SAE_Filtered"),
    ("sae_func_max_w64",       "SAE Functional max (64bp)",          "SAE_Functional"),
    ("sae_func_l1_sum_w64",    "SAE Functional L1 sum (64bp)",       "SAE_Functional"),
    ("sae_func_flips_sum_w64", "SAE Functional flips (64bp)",        "SAE_Functional"),
    ("sae_cs_max_w64",         "SAE Coding/Splice max (64bp)",       "SAE_Functional"),
    ("sae_cs_l1_sum_w64",      "SAE Coding/Splice L1 sum (64bp)",    "SAE_Functional"),
    ("sae_ru_max_w64",         "SAE Reg/UTR max (64bp)",             "SAE_Functional"),
    ("sae_z_func_max_w64",     "SAE Z-Functional max (64bp)",        "SAE_Functional"),
    ("sae_z_func_sum_w64",     "SAE Z-Functional sum (64bp)",        "SAE_Functional"),
    ("sae_rep_max_w64",        "SAE Repeat-only max (NEG CTRL)",     "Negative_Control"),
    ("sae_rep_l1_sum_w64",     "SAE Repeat-only L1 (NEG CTRL)",      "Negative_Control"),
]


def load_atlas_summary(atlas_path: Path):
    a = np.load(atlas_path, allow_pickle=True)
    track_names = [str(x) for x in a["track_names"]]
    tidx = {name: i for i, name in enumerate(track_names)}
    D = len(a["discovery_feat_active"])

    def split_metrics(sp: str):
        tot = float(a[f"{sp}_total_tokens"])
        tr = a[f"{sp}_track_tokens"].astype(np.float64)
        fa = a[f"{sp}_feat_active"].astype(np.float64)
        fta = a[f"{sp}_feat_track_active"].astype(np.float64)
        base = tr / tot
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(fa[:, None] > 0, fta / fa[:, None], 0.0)
            rec = np.where(tr[None, :] > 0, fta / tr[None, :], 0.0)
            f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
            fold = np.where(base[None, :] > 0, prec / base[None, :], 0.0)
        return dict(tot=tot, fa=fa, prec=prec, rec=rec, f1=f1, fold=fold)

    disc = split_metrics("discovery")
    val = split_metrics("validation")

    # Classify each feature by its best non-GC track in validation
    non_gc_cols = [i for i, n in enumerate(track_names) if n != "is_GC"]
    rows = []
    for fid in range(D):
        if disc["fa"][fid] == 0 and val["fa"][fid] == 0:
            continue
        # Best enriched track on validation (requiring at least 5 active tokens)
        if val["fa"][fid] >= 5:
            vf = val["fold"][fid, non_gc_cols]
            best_local = int(np.argmax(vf))
            best_col = non_gc_cols[best_local]
            val_best_track = track_names[best_col]
            val_best_fold = float(val["fold"][fid, best_col])
            val_best_prec = float(val["prec"][fid, best_col])
            val_best_f1 = float(val["f1"][fid, best_col])
            val_gc_prec = float(val["prec"][fid, tidx["is_GC"]])
        else:
            val_best_track, val_best_fold, val_best_prec, val_best_f1, val_gc_prec = "rare_in_val", 0.0, 0.0, 0.0, np.nan

        cat = "unmapped_or_other"
        if bool(a["mask_coding_splice"][fid]):
            cat = "coding_splice"
        elif bool(a["mask_reg_utr"][fid]):
            cat = "regulatory_utr"
        elif bool(a["mask_repeat"][fid]):
            cat = "repeat_artifact"
        elif bool(a["mask_intron"][fid]):
            cat = "intron"

        rows.append(dict(
            feature_id=fid,
            disc_category=cat,
            disc_active=int(disc["fa"][fid]),
            val_active=int(val["fa"][fid]),
            disc_sd=float(a["disc_sd"][fid]),
            val_best_track=val_best_track,
            val_best_fold=val_best_fold,
            val_best_prec=val_best_prec,
            val_best_f1=val_best_f1,
            val_gc_frac=val_gc_prec,
            val_cds_fold=float(val["fold"][fid, tidx["CDS"]]),
            val_splice_d_fold=float(val["fold"][fid, tidx["splice_donor"]]),
            val_splice_a_fold=float(val["fold"][fid, tidx["splice_acceptor"]]),
            val_utr_fold=float(val["fold"][fid, tidx["UTR"]]),
            val_intron_fold=float(val["fold"][fid, tidx["genic_nonexonic"]]),
            val_cds_start_fold=float(val["fold"][fid, tidx["cds_start_3bp"]]),
            val_cds_end_fold=float(val["fold"][fid, tidx["cds_end_3bp"]]),
        ))

    atlas_df = pd.DataFrame(rows).set_index("feature_id")
    atlas_df.to_csv(RES / "sae_atlas_active_features.tsv", sep="\t")
    return a, atlas_df, disc, val, track_names


def load_ld_partners(locus_id: str, variant_id: str):
    p = DATA / "ld_matrices" / f"{locus_id}_eur_r2.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=True)
    vids = [str(x) for x in z["variant_ids"]]
    if variant_id not in vids:
        return {}
    idx = vids.index(variant_id)
    r2_row = z["r2"][idx]
    return {vids[j]: float(r2_row[j]) for j in range(len(vids)) if np.isfinite(r2_row[j])}


def compute_rank_stats(values: pd.Series, target_vid: str):
    """Higher score = better (rank 1 is highest)."""
    s = values.dropna()
    if target_vid not in s.index or len(s) < 2:
        return np.nan, np.nan, len(s), np.nan
    tv = float(s.loc[target_vid])
    # Average tie rank (1 = highest)
    gt = int((s > tv).sum())
    eq = int((s == tv).sum())
    rank = gt + 0.5 * (eq + 1)
    n = len(s)
    pct = 1.0 - (rank - 1.0) / (n - 1.0)
    # Z-score within set
    sd = float(s.std(ddof=0))
    z = (tv - float(s.mean())) / sd if sd > 1e-12 else 0.0
    return rank, pct, n, z


def main():
    ann = pd.read_csv(DATA / "variants_annotated_ld.tsv", sep="\t")
    hd_scores = pd.read_csv(GPU_OUT / "scores_hd_snvs.tsv", sep="\t")
    ctrl_scores = pd.read_csv(GPU_OUT / "scores_matched_controls.tsv", sep="\t")
    ctrl_meta = pd.DataFrame([json.loads(line) for line in open(DATA / "gpu_bundle" / "matched_controls.jsonl")])
    ctrl_meta = ctrl_meta.drop(columns=["early_seq", "late_seq"])
    ctrl = ctrl_meta.merge(ctrl_scores, on="control_id", how="inner")

    df = ann[ann["is_snv"]].merge(hd_scores, on="variant_id", how="inner")
    assert len(df) == 940, f"Expected 940 scored HD SNVs, got {len(df)}"

    # Add matched-control empirical percentiles for key scorers
    prop_ctrl = ctrl[ctrl["pool_tag"] == "proportional"]
    for col, _, _ in SCORERS:
        if col in df.columns and col in prop_ctrl.columns:
            ref_vals = np.sort(prop_ctrl[col].dropna().to_numpy())
            df[f"ctrl_pct_{col}"] = np.searchsorted(ref_vals, df[col].to_numpy(), side="right") / max(len(ref_vals), 1)

    df.to_csv(RES / "hd_snvs_full_scored.tsv", sep="\t", index=False)

    # 1. Atlas validation audit
    atlas_npz, atlas_df, disc, val, track_names = load_atlas_summary(GPU_OUT / "sae_feature_atlas.npz")
    print("=== AUDIT 3A: GOODFIRE SHOWCASE FEATURES ON HELD-OUT EVEN CHROMOSOMES ===")
    showcase_rows = []
    for fid, expected in [(15680, "CDS"), (28339, "genic_nonexonic"), (1050, "cds_start_3bp"), (25666, "cds_end_3bp")]:
        if fid in atlas_df.index:
            r = atlas_df.loc[fid]
            print(
                f"  f/{fid:5d} (expected {expected:15s}) | disc_cat={r['disc_category']:15s} | "
                f"val_active={int(r['val_active']):6d} | val_best={r['val_best_track']} "
                f"({r['val_best_fold']:.1f}x, prec={r['val_best_prec']:.2f}, F1={r['val_best_f1']:.2f})"
            )
            showcase_rows.append(dict(feature_id=fid, expected=expected, **r.to_dict()))

    print("\n=== ODD->EVEN CHROMOSOME REPLICATION OF DISCOVERY FEATURE CATEGORIES ===")
    rep_rows = []
    for cat in ["coding_splice", "regulatory_utr", "intron", "repeat_artifact"]:
        sub = atlas_df[atlas_df["disc_category"] == cat]
        if cat == "coding_splice":
            rep = (sub[["val_cds_fold", "val_splice_d_fold", "val_splice_a_fold", "val_cds_start_fold", "val_cds_end_fold"]].max(axis=1) >= 2.0).mean()
        elif cat == "regulatory_utr":
            rep = (sub["val_best_fold"] >= 1.5).mean()
        elif cat == "intron":
            rep = (sub["val_intron_fold"] >= 1.2).mean()
        else:
            rep = (sub["val_best_track"].str.startswith("repeat_") & (sub["val_best_fold"] >= 2.0)).mean()
        print(f"  {cat:16s}: n={len(sub):5d} | val_replication={100*rep:.1f}% | median_val_best_fold={sub['val_best_fold'].median():.2f}x")
        rep_rows.append(dict(category=cat, n_features=len(sub), val_replication_rate=float(rep), median_val_best_fold=float(sub["val_best_fold"].median())))

    # 2. Sanity Check Gate: Known Causal Benchmarks vs. High-LD Partners / LD Cluster / Full Locus
    bench_rows = []
    for b in BENCHMARKS:
        matches = df[df["rsid"] == b["rsid"]]
        if len(matches) != 1:
            print(f"WARNING: benchmark {b['rsid']} matched {len(matches)} rows")
            continue
        row = matches.iloc[0]
        vid = row["variant_id"]
        lid = row["locus_id"]
        cid = row["ld_cluster_r2_02"]

        ld_map = load_ld_partners(lid, vid)
        r2_08_vids = [v for v, r2 in ld_map.items() if r2 >= 0.8]
        r2_05_vids = [v for v, r2 in ld_map.items() if r2 >= 0.5]

        sets = {
            "LD_r2_08": df[(df["locus_id"] == lid) & (df["variant_id"].isin(r2_08_vids))].set_index("variant_id"),
            "LD_r2_05": df[(df["locus_id"] == lid) & (df["variant_id"].isin(r2_05_vids))].set_index("variant_id"),
            "LD_cluster_02": df[df["ld_cluster_r2_02"] == cid].set_index("variant_id"),
            "Full_locus": df[df["locus_id"] == lid].set_index("variant_id"),
        }

        for scope_name, sub_df in sets.items():
            if len(sub_df) < 2 or vid not in sub_df.index:
                continue
            for col, label, fam in SCORERS:
                if col not in sub_df.columns:
                    continue
                rk, pct, n_set, z_in = compute_rank_stats(sub_df[col], vid)
                bench_rows.append(dict(
                    rsid=b["rsid"],
                    variant_id=vid,
                    tier=b["tier"],
                    gene=b["gene"],
                    locus_id=lid,
                    ld_cluster=cid,
                    scope=scope_name,
                    n_in_set=n_set,
                    scorer=col,
                    scorer_label=label,
                    scorer_family=fam,
                    raw_value=float(row[col]),
                    ctrl_pct=float(row.get(f"ctrl_pct_{col}", np.nan)),
                    rank=rk,
                    rank_pct=pct,
                    within_set_z=z_in,
                    is_top1=int(rk <= 1.0),
                    is_top3=int(rk <= 3.0),
                    is_top10pct=int(pct >= 0.90),
                    gwas_p_rank=float((sub_df["p_value"] < row["p_value"]).sum() + 1),
                ))

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(RES / "benchmark_sanity_check_all.tsv", sep="\t", index=False)

    # Print aggregate comparison across scorers on Full_locus and LD_r2_08 for Tier 1, Tier 1+2 Coding/Splice, and All
    print("\n=== AUDIT 3C: SCORER HEAD-TO-HEAD ON KNOWN CAUSAL BENCHMARKS ===")
    summary_rows = []
    for scope in ["LD_r2_08", "LD_cluster_02", "Full_locus"]:
        print(f"\n--- Scope: {scope} ---")
        sc_df = bench_df[bench_df["scope"] == scope]
        for subset_name, mask in [
            ("Tier1_All", sc_df["tier"].str.startswith("Tier1")),
            ("Tier1_Coding", sc_df["tier"] == "Tier1_Coding"),
            ("All_Benchmarks", pd.Series(True, index=sc_df.index)),
        ]:
            ss = sc_df[mask]
            if ss.empty:
                continue
            agg = (
                ss.groupby(["scorer", "scorer_label", "scorer_family"])
                .agg(
                    n_bench=("rsid", "nunique"),
                    mean_rank_pct=("rank_pct", "mean"),
                    median_rank_pct=("rank_pct", "median"),
                    mrr=("rank", lambda x: float((1.0 / x).mean())),
                    top1=("is_top1", "sum"),
                    top3=("is_top3", "sum"),
                    top10pct=("is_top10pct", "sum"),
                    mean_ctrl_pct=("ctrl_pct", "mean"),
                )
                .reset_index()
                .sort_values(["mean_rank_pct", "mrr"], ascending=False)
            )
            agg["scope"] = scope
            agg["subset"] = subset_name
            summary_rows.append(agg)
            if subset_name in ("Tier1_All", "All_Benchmarks"):
                print(f"  [{subset_name} (n={agg['n_bench'].iloc[0]})]")
                for _, rr in agg.head(12).iterrows():
                    print(
                        f"    {rr['scorer_label']:34s} | mean_pct={100*rr['mean_rank_pct']:5.1f}% | "
                        f"MRR={rr['mrr']:.3f} | top1={int(rr['top1'])}/{int(rr['n_bench'])} | "
                        f"top3={int(rr['top3'])}/{int(rr['n_bench'])} | ctrl_pct={100*rr['mean_ctrl_pct']:5.1f}%"
                    )

    summary_df = pd.concat(summary_rows, ignore_index=True)
    summary_df.to_csv(RES / "scorer_head_to_head_summary.tsv", sep="\t", index=False)

    # Print per-benchmark detailed table for top representative scorers
    key_scorers = [
        "abs_dll_full_mean", "dense_mean_l2_full", "dense_max_l2_w64",
        "sae_max_abs_w64", "sae_flips_sum_w64",
        "sae_func_max_w64", "sae_func_l1_sum_w64", "sae_z_func_max_w64",
        "sae_cs_l1_sum_w64", "sae_rep_l1_sum_w64",
    ]
    print("\n=== PER-BENCHMARK RANKS (Full_locus & LD_r2_08) ===")
    for scope in ["LD_r2_08", "Full_locus"]:
        print(f"\n[{scope}]")
        piv_r = bench_df[(bench_df["scope"] == scope) & (bench_df["scorer"].isin(key_scorers))].pivot(
            index=["tier", "gene", "rsid", "n_in_set", "gwas_p_rank"], columns="scorer", values="rank"
        )
        cols_present = [c for c in key_scorers if c in piv_r.columns]
        print(piv_r[cols_present].to_string())

    # 3. Inspect exact Top-5 shifted SAE features on each Tier-1 & Tier-2 benchmark!
    top_npz = np.load(GPU_OUT / "top_sae_features_hd_snvs.npz", allow_pickle=True)
    top_ids = [str(x) for x in top_npz["ids"]]
    top_idx_map = {v: i for i, v in enumerate(top_ids)}
    exemplars_df = pd.read_csv(GPU_OUT / "sae_feature_exemplars_val.tsv", sep="\t")
    exemplars_df["base_tracks"] = exemplars_df["base_tracks"].fillna("").astype(str)
    ex_by_feat = exemplars_df.groupby("feature_id").head(2).groupby("feature_id").apply(
        lambda g: " | ".join(f"{r.motif_25bp}({r.base_tracks[:28]})" for r in g.itertuples()),
        include_groups=False,
    ).to_dict()

    feat_inspect_rows = []
    print("\n=== TOP SHIFTED SAE FEATURES ON KEY CAUSAL BENCHMARKS ===")
    for b in BENCHMARKS:
        m = df[df["rsid"] == b["rsid"]]
        if len(m) != 1:
            continue
        vid = m.iloc[0]["variant_id"]
        ti = top_idx_map[vid]
        print(f"\n  {b['rsid']} ({b['gene']} — {b['tier']}): {b['mech']}")
        for rank_k in range(5):
            fid = int(top_npz["feat_ids"][ti, rank_k])
            ma = float(top_npz["max_abs"][ti, rank_k])
            fw = float(top_npz["fwd_signed"][ti, rank_k])
            rc = float(top_npz["rc_signed"][ti, rank_k])
            off_f = int(top_npz["peak_off_fwd"][ti, rank_k])
            off_r = int(top_npz["peak_off_rc"][ti, rank_k])
            fl_f = int(top_npz["flipped_fwd"][ti, rank_k])
            fl_r = int(top_npz["flipped_rc"][ti, rank_k])
            if fid in atlas_df.index:
                ar = atlas_df.loc[fid]
                cat = ar["disc_category"]
                vtr = f"{ar['val_best_track']}({ar['val_best_fold']:.1f}x,prec={ar['val_best_prec']:.2f})"
            else:
                cat, vtr = "inactive_in_human_panel", "none"
            ex_str = ex_by_feat.get(fid, "")
            print(
                f"    #{rank_k+1} f/{fid:5d} | max={ma:.3f} (fwd={fw:+.3f}@{off_f}, rc={rc:+.3f}@{off_r}, flip={fl_f}/{fl_r}) "
                f"| cat={cat:16s} | val={vtr}"
            )
            feat_inspect_rows.append(dict(
                rsid=b["rsid"], variant_id=vid, gene=b["gene"], tier=b["tier"],
                feat_rank=rank_k + 1, feature_id=fid, max_abs=ma, fwd_signed=fw, rc_signed=rc,
                off_fwd=off_f, off_rc=off_r, flip_fwd=fl_f, flip_rc=fl_r,
                disc_category=cat, val_annotation=vtr, val_exemplars=ex_str,
            ))
    pd.DataFrame(feat_inspect_rows).to_csv(RES / "benchmark_top_sae_features.tsv", sep="\t", index=False)

    # 4. Per-Locus Fine-Mapping Calls (Ready for Step 4 Partner Gene Comparison!)
    # Pick top-ranked SNV per locus across GWAS P, Evo2 |dLL|, Unfiltered SAE, and Functional SAE
    locus_calls = []
    for lid, g in df.groupby("locus_id", sort=True):
        def top_call(col, ascending=False):
            r = g.sort_values(col, ascending=ascending).iloc[0]
            gene = r["protein_coding_overlap"] if pd.notna(r["protein_coding_overlap"]) and str(r["protein_coding_overlap"]) else (
                f"nearest:{r['best_gene']}" if pd.notna(r["best_gene"]) and str(r["best_gene"]) else "intergenic"
            )
            return r["rsid"] or r["variant_id"], gene, r["most_severe_consequence"], float(r[col]), float(r.get(f"ctrl_pct_{col}", np.nan))

        p_rs, p_g, p_c, p_v, _ = top_call("p_value", ascending=True)
        dll_rs, dll_g, dll_c, dll_v, dll_cp = top_call("abs_dll_full_mean")
        sae_rs, sae_g, sae_c, sae_v, sae_cp = top_call("sae_l1_sum_w64")
        fsae_rs, fsae_g, fsae_c, fsae_v, fsae_cp = top_call("sae_func_l1_sum_w64")
        zf_rs, zf_g, zf_c, zf_v, zf_cp = top_call("sae_z_func_max_w64")

        locus_calls.append(dict(
            locus_id=lid, n_snvs=len(g),
            gwas_lead_rsid=p_rs, gwas_lead_gene=p_g, gwas_lead_cons=p_c, gwas_min_p=p_v,
            dll_top_rsid=dll_rs, dll_top_gene=dll_g, dll_top_cons=dll_c, dll_val=dll_v, dll_ctrl_pct=dll_cp,
            sae_unfilt_top_rsid=sae_rs, sae_unfilt_gene=sae_g, sae_unfilt_cons=sae_c, sae_unfilt_ctrl_pct=sae_cp,
            sae_func_top_rsid=fsae_rs, sae_func_gene=fsae_g, sae_func_cons=fsae_c, sae_func_val=fsae_v, sae_func_ctrl_pct=fsae_cp,
            sae_zfunc_top_rsid=zf_rs, sae_zfunc_gene=zf_g, sae_zfunc_cons=zf_c, sae_zfunc_ctrl_pct=zf_cp,
        ))
    lcalls_df = pd.DataFrame(locus_calls)
    lcalls_df.to_csv(RES / "locus_finemapping_calls.tsv", sep="\t", index=False)
    print("\n=== PER-LOCUS TOP FINE-MAPPED SNV & MAPPED GENE (ALL 14 LOCI) ===")
    print(lcalls_df[[
        "locus_id", "n_snvs", "gwas_lead_rsid", "gwas_lead_gene",
        "dll_top_rsid", "dll_top_gene", "sae_func_top_rsid", "sae_func_gene", "sae_func_cons", "sae_func_ctrl_pct"
    ]].to_string(index=False))

    # Also per independent LD cluster (clusters with >= 5 SNVs)
    cluster_calls = []
    for cid, g in df.groupby("ld_cluster_r2_02", sort=True):
        if len(g) < 5:
            continue
        lead_p = g.sort_values("p_value").iloc[0]
        top_dll = g.sort_values("abs_dll_full_mean", ascending=False).iloc[0]
        top_fsae = g.sort_values("sae_func_l1_sum_w64", ascending=False).iloc[0]
        top_zf = g.sort_values("sae_z_func_max_w64", ascending=False).iloc[0]
        cluster_calls.append(dict(
            ld_cluster=cid, locus_id=lead_p["locus_id"], n_snvs=len(g),
            gwas_lead=lead_p["rsid"], gwas_gene=lead_p["best_gene"], gwas_p=lead_p["p_value"],
            dll_top=top_dll["rsid"], dll_gene=top_dll["best_gene"], dll_cons=top_dll["most_severe_consequence"], dll_ctrl_pct=top_dll["ctrl_pct_abs_dll_full_mean"],
            func_sae_top=top_fsae["rsid"], func_sae_gene=top_fsae["best_gene"], func_sae_cons=top_fsae["most_severe_consequence"], func_sae_ctrl_pct=top_fsae["ctrl_pct_sae_func_l1_sum_w64"],
            zfunc_sae_top=top_zf["rsid"], zfunc_sae_gene=top_zf["best_gene"], zfunc_sae_cons=top_zf["most_severe_consequence"], zfunc_sae_ctrl_pct=top_zf["ctrl_pct_sae_z_func_max_w64"],
        ))
    ccalls_df = pd.DataFrame(cluster_calls)
    ccalls_df.to_csv(RES / "ld_cluster_finemapping_calls.tsv", sep="\t", index=False)

    # 5. Generate Figures
    make_figures(bench_df, summary_df, df, atlas_df, showcase_rows, rep_rows)
    print("\nSTEP 3 ANALYSIS & FIGURES COMPLETE!")


def make_figures(bench_df, summary_df, df, atlas_df, showcase_rows, rep_rows):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    # Figure 1: Benchmark Sanity Check Head-to-Head (Full Locus & High-LD r2>=0.8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fam_colors = {
        "Likelihood": "#1f77b4",
        "Dense_Diluted": "#7f7f7f",
        "Dense_Local": "#9467bd",
        "SAE_Unfiltered": "#ff7f0e",
        "SAE_Filtered": "#e377c2",
        "SAE_Functional": "#2ca02c",
        "Negative_Control": "#d62728",
    }
    for ax, (scope, title) in zip(axes, [("LD_r2_08", "Strict High-LD Partners (EUR r² ≥ 0.8)"), ("Full_locus", "Full Genomic Locus (All Significant SNVs)")]):
        sub = summary_df[(summary_df["scope"] == scope) & (summary_df["subset"] == "All_Benchmarks")].sort_values("mean_rank_pct", ascending=True)
        colors = [fam_colors.get(f, "#333333") for f in sub["scorer_family"]]
        y = np.arange(len(sub))
        ax.barh(y, 100 * sub["mean_rank_pct"], color=colors, alpha=0.88, edgecolor="none")
        ax.axvline(50.0, color="#666666", linestyle="--", lw=1, label="Random chance (50%)")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["scorer_label"], fontsize=8)
        ax.set_xlim(0, 108)
        ax.set_xlabel("Mean Within-Set Rank Percentile (%) — Higher is Better")
        ax.set_title(title, fontweight="bold")
        for yi, (_, rr) in enumerate(sub.iterrows()):
            ax.text(100 * rr["mean_rank_pct"] + 1.2, yi, f"{100*rr['mean_rank_pct']:.1f}% (T1:{int(rr['top1'])})", va="center", fontsize=7.5)
    fig.suptitle("Evo 2 + Layer-26 SAE Fine-Mapping Sanity Check: Known Causal HD Modifiers vs. LD Partners", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "fig1_scorer_head_to_head.png", dpi=220)
    plt.close(fig)

    # Figure 2: Per-Benchmark Heatmap across key scorers (Full_locus rank percentile)
    key_cols = [
        ("abs_dll_full_mean", "Evo2 |dLL|"),
        ("dense_mean_l2_full", "Dense L26\nFull (v1)"),
        ("dense_max_l2_w64", "Dense L26\nLocal 64bp"),
        ("sae_max_abs_w64", "SAE Max\nUnfiltered"),
        ("sae_flips_sum_w64", "SAE Flips\nUnfiltered"),
        ("sae_func_l1_sum_w64", "SAE Func\nL1 Sum"),
        ("sae_z_func_max_w64", "SAE Z-Func\nMax"),
        ("sae_cs_l1_sum_w64", "SAE Cod/Spl\nL1 Sum"),
        ("sae_rep_l1_sum_w64", "SAE Repeat\n(Neg Ctrl)"),
    ]
    sub_fl = bench_df[bench_df["scope"] == "Full_locus"]
    order_rsids = [b["rsid"] for b in BENCHMARKS if b["rsid"] in set(sub_fl["rsid"])]
    mat = np.full((len(order_rsids), len(key_cols)), np.nan)
    rk_txt = np.empty((len(order_rsids), len(key_cols)), dtype=object)
    ylabels = []
    for ri, rs in enumerate(order_rsids):
        b = next(x for x in BENCHMARKS if x["rsid"] == rs)
        n_set = int(sub_fl[sub_fl["rsid"] == rs]["n_in_set"].iloc[0])
        ylabels.append(f"{b['gene']} {rs} ({b['tier'].replace('_',' ')}, n={n_set})")
        for ci, (col, _) in enumerate(key_cols):
            m = sub_fl[(sub_fl["rsid"] == rs) & (sub_fl["scorer"] == col)]
            if len(m) == 1:
                mat[ri, ci] = 100.0 * float(m["rank_pct"].iloc[0])
                rk_txt[ri, ci] = f"#{int(round(m['rank'].iloc[0]))}"
            else:
                rk_txt[ri, ci] = "-"

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(key_cols)))
    ax.set_xticklabels([lbl for _, lbl in key_cols], fontsize=8.5)
    ax.set_yticks(np.arange(len(order_rsids)))
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for ri in range(len(order_rsids)):
        for ci in range(len(key_cols)):
            val = mat[ri, ci]
            if np.isfinite(val):
                tc = "white" if (val < 25 or val > 85) else "black"
                ax.text(ci, ri, f"{rk_txt[ri, ci]}\n({val:.0f}%)", ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold" if val >= 90 else "normal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, label="Within-Locus Rank Percentile (%)")
    ax.set_title("Per-Benchmark Within-Locus Rank (#Rank and Percentile) Across Evo 2 & SAE Fine-Mapping Scorers", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_benchmark_rank_heatmap.png", dpi=220)
    plt.close(fig)

    # Figure 3: Locus-Zoom Fine-Mapping Plots for 6 Major Multi-Variant Loci
    focus_loci = [
        ("L13_chr15", "chr15: FAN1 / MTMR10 (355 SNVs)", ["rs150393409", "rs151322829", "rs3512", "rs118089305"]),
        ("L14_chr19", "chr19: LIG1 / ZSWIM9 (69 SNVs)", ["rs145821638"]),
        ("L05_chr3",  "chr3: MLH1 / LRRFIP2 (143 SNVs)", ["rs1799977"]),
        ("L07_chr5",  "chr5: MSH3 / DHFR (73 SNVs)", ["rs1650697"]),
        ("L10_chr7",  "chr7: PMS2 / EIF2AK1 (114 SNVs)", ["rs1805326", "rs1805321", "rs62456182"]),
        ("L03_chr2",  "chr2: PMS1 / ORMDL1 (54 SNVs)", []),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for ax, (lid, title, hl_rsids) in zip(axes.ravel(), focus_loci):
        g = df[df["locus_id"] == lid].copy()
        x = -np.log10(np.clip(g["p_value"].to_numpy(), 1e-300, 1.0))
        y = g["sae_func_l1_sum_w64"].to_numpy()
        is_cod = g["most_severe_consequence"].isin(["missense_variant", "splice_region_variant", "splice_polypyrimidine_tract_variant", "splice_donor_variant", "splice_acceptor_variant"])
        is_utr = g["most_severe_consequence"].isin(["3_prime_UTR_variant", "5_prime_UTR_variant"])
        is_other = ~(is_cod | is_utr)

        ax.scatter(x[is_other], y[is_other], s=18, alpha=0.45, color="#888888", label="Intronic / Intergenic")
        ax.scatter(x[is_utr], y[is_utr], s=28, alpha=0.80, color="#1f77b4", label="UTR")
        ax.scatter(x[is_cod], y[is_cod], s=42, alpha=0.95, color="#d62728", marker="D", label="Coding / Splice")

        # Annotate benchmark variants + top Functional-SAE variant
        to_annotate = set(hl_rsids)
        top_vid = g.sort_values("sae_func_l1_sum_w64", ascending=False).iloc[0]
        to_annotate.add(top_vid["rsid"])
        for _, rr in g[g["rsid"].isin(to_annotate)].iterrows():
            rx = -np.log10(max(rr["p_value"], 1e-300))
            ry = rr["sae_func_l1_sum_w64"]
            lbl = f"{rr['rsid']} ({rr['best_gene']})"
            ax.annotate(lbl, (rx, ry), xytext=(4, 4), textcoords="offset points", fontsize=7,
                        fontweight="bold" if rr["rsid"] in hl_rsids else "normal",
                        color="#900000" if rr["rsid"] in hl_rsids else "#222222")
        ax.set_title(title, fontweight="bold", fontsize=9.5)
        ax.set_xlabel("GWAS −log₁₀(P)")
        ax.set_ylabel("Functional SAE L1 Shift (64bp)")
    axes[0, 0].legend(fontsize=7.5, loc="upper left", frameon=True)
    fig.suptitle("GWAS Significance vs. Layer-26 Functional SAE Shift Across Six Major HD Modifier Loci", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "fig3_locus_finemapping_scatter.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
