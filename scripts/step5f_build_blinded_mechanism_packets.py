"""Build strictly blinded, odd-chr-calibrated SAE mechanistic feature packets for
subagent ad-hoc mechanism plausibility scoring on:
  1. HD GWAS high-LD (r2 >= 0.8) benchmark sets (n = 11 sets, 195 variant-entries)
  2. TraitGym UKBB Complex stratified random consequence-matched groups (n = 20 groups, 200 variants)

Strictly withheld from all packets: rsID, chromosome, coordinate, alleles, gene name,
VEP consequence label, GWAS Z/p-value, CADD, and ground-truth labels.
All feature annotations (track enrichments, sharpness, IDF, PhyloP lift) are derived
100% from ODD chromosomes only (zero even-chr leakage into TraitGym).
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/scripts")
import step5c_evaluate_generic_deconv as s5

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
RAW5 = RES / "step5_colab_raw"
OUT = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval")
OUT.mkdir(parents=True, exist_ok=True)


def build_odd_feature_dictionary():
    """100% odd-chromosome feature metadata (zero validation/even-chr leakage)."""
    st1 = np.load(RAW5 / "stage1_odd_conservation_sharpness.npz", allow_pickle=True)
    cal_meta, cal_mats = s5.load_sparse_bundle(RAW5 / "stage2_odd_selection_sparse.npz")
    atlas = np.load(RES / "colab_raw/sae_feature_atlas.npz", allow_pickle=True)

    # Common-SNP IDF (odd chromosomes)
    m_com = (cal_meta["role"] == "common_af05").values
    A_com = cal_mats["loss_w64"][m_com] + cal_mats["gain_w64"][m_com]
    df_com = np.asarray((A_com > 0).sum(axis=0)).ravel().astype(np.float64)
    idf = np.log((float(m_com.sum()) + 1.0) / (df_com + 1.0))

    # Motif sharpness (odd chromosomes)
    cnt = st1["feat_cnt"].astype(np.float64)
    sharp = 1.0 - np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 1.0)

    # EB-shrunk odd-chr PhyloP-447 elevation
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_raw = np.where(
        ph_cnt > 0,
        st1["feat_phylop_bin_sum"].astype(np.float64) / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]),
        0.0,
    )
    d_phylop = (ph_cnt / (ph_cnt + 50.0)) * ph_raw

    # Odd-chr PhastCons-100 elevation
    pc_cnt = st1["feat_phast_cnt"].astype(np.float64)
    pc_raw = np.where(
        pc_cnt > 0,
        st1["feat_phast_bin_sum"].astype(np.float64) / np.maximum(pc_cnt, 1.0) - float(st1["phast_mean"]),
        0.0,
    )
    d_phast = (pc_cnt / (pc_cnt + 50.0)) * pc_raw

    # Discovery (ODD chromosomes ONLY!) track fold-enrichments and precision
    tracks = [str(t) for t in atlas["track_names"]]
    disc_tot = float(atlas["discovery_total_tokens"])
    disc_trk_tot = atlas["discovery_track_tokens"].astype(np.float64)
    disc_f_act = atlas["discovery_feat_active"].astype(np.float64)
    disc_ft_act = atlas["discovery_feat_track_active"].astype(np.float64)  # (32768, 21)

    bg_rate = np.maximum(disc_trk_tot / max(disc_tot, 1.0), 1e-12)
    prec = disc_ft_act / np.maximum(disc_f_act[:, None], 1.0)
    fold = prec / bg_rate[None, :]

    mask_cs = atlas["mask_coding_splice"].astype(bool)
    mask_ru = atlas["mask_reg_utr"].astype(bool)
    mask_rep = atlas["mask_repeat"].astype(bool)
    mask_int = atlas["mask_intron"].astype(bool)

    track_short = {
        "CDS": "CDS",
        "cds_start_3bp": "start_codon",
        "cds_end_3bp": "stop_codon",
        "splice_donor": "splice_donor",
        "splice_acceptor": "splice_acc",
        "UTR": "UTR",
        "lncRNA_exon": "lncRNA_exon",
        "promoter": "promoter",
        "ccre_PLS": "PLS",
        "ccre_pELS": "pELS",
        "ccre_dELS": "dELS",
        "ccre_CTCF_bound": "CTCF",
        "cpg_island": "CpG_isl",
        "genic_nonexonic": "intron",
        "repeat_SINE": "rep_SINE",
        "repeat_LINE": "rep_LINE",
        "repeat_LTR": "rep_LTR",
        "repeat_DNA": "rep_DNA",
        "repeat_Simple_low": "rep_Simple",
        "intergenic": "intergenic",
        "is_GC": "GC",
    }

    feat_track_desc = []
    for fid in range(32768):
        if disc_f_act[fid] < 5:
            feat_track_desc.append("rare/unobs_odd")
            continue
        cands = []
        for ti, tn in enumerate(tracks):
            if tn == "is_GC":
                continue
            fl = float(fold[fid, ti])
            pr = float(prec[fid, ti])
            if fl >= 1.6 and pr >= 0.015:
                cands.append((fl * np.sqrt(pr), fl, pr, track_short[tn]))
        cands.sort(reverse=True)
        if not cands:
            gc_p = float(prec[fid, tracks.index("is_GC")]) * 100.0
            feat_track_desc.append(f"broad_bg(GC={gc_p:.0f}%)")
        else:
            parts = [f"{name}:{fl:.1f}x({pr*100:.0f}%)" for _, fl, pr, name in cands[:3]]
            feat_track_desc.append(",".join(parts))

    return {
        "idf": idf,
        "sharp": sharp,
        "d_phylop": d_phylop,
        "d_phast": d_phast,
        "w_idf_sharp": idf * sharp,
        "w_idf_ph_pos": idf * np.maximum(d_phylop, 0.0),
        "w_ph_neg": np.maximum(-d_phylop, 0.0),
        "mask_cs": mask_cs,
        "mask_ru": mask_ru,
        "mask_rep": mask_rep,
        "mask_int": mask_int,
        "track_desc": feat_track_desc,
    }


def compute_m2_m4(mats, fdict):
    A = mats["loss_w64"] + mats["gain_w64"]
    m4 = np.log(
        (np.asarray(A @ fdict["w_idf_ph_pos"]).ravel() + 0.5)
        / (np.asarray(A @ fdict["w_ph_neg"]).ravel() + 0.5)
    )
    m2 = np.asarray(A @ fdict["w_idf_sharp"]).ravel() / (np.asarray(A.sum(axis=1)).ravel() + 1.0)
    return m2, m4


def format_variant_card(vid_anon, row_idx, mats, dll_w64, fdict, include_scalar=False,
                        m2_z=None, m4_z=None, m2_rk=None, m4_rk=None, n_set=None):
    rl = mats["loss_w64"][row_idx]
    rg = mats["gain_w64"][row_idx]
    l_map = {int(c): float(v) for c, v in zip(rl.indices, rl.data)}
    g_map = {int(c): float(v) for c, v in zip(rg.indices, rg.data)}
    all_fids = sorted(set(l_map.keys()) | set(g_map.keys()))

    tot_loss = sum(l_map.values())
    tot_gain = sum(g_map.values())
    tot_l1 = tot_loss + tot_gain
    loss_pct = 100.0 * tot_loss / max(tot_l1, 1e-8)

    cs_l1 = sum((l_map.get(f, 0.0) + g_map.get(f, 0.0)) for f in all_fids if fdict["mask_cs"][f])
    ru_l1 = sum((l_map.get(f, 0.0) + g_map.get(f, 0.0)) for f in all_fids if fdict["mask_ru"][f])
    rep_l1 = sum((l_map.get(f, 0.0) + g_map.get(f, 0.0)) for f in all_fids if fdict["mask_rep"][f])
    int_l1 = sum((l_map.get(f, 0.0) + g_map.get(f, 0.0)) for f in all_fids if fdict["mask_int"][f])

    denom = max(tot_l1, 1e-8)
    hdr = (
        f"  {vid_anon}: nF={len(all_fids)} L1={tot_l1:.1f} loss={loss_pct:.0f}% "
        f"mix[CS={100*cs_l1/denom:.0f}%,RU={100*ru_l1/denom:.0f}%,REP={100*rep_l1/denom:.0f}%,INT={100*int_l1/denom:.0f}%] "
        f"dLL64={dll_w64:+.2f}"
    )
    if include_scalar:
        hdr += f" | SCALAR: M2_z={m2_z:+.2f}(rk {m2_rk}/{n_set}) M4_z={m4_z:+.2f}(rk {m4_rk}/{n_set})"

    # Select top-4 by raw shift magnitude + top-4 by (idf * sharp * shift), deduplicated (up to 7 features)
    by_raw = sorted(all_fids, key=lambda f: l_map.get(f, 0.0) + g_map.get(f, 0.0), reverse=True)[:4]
    by_spec = sorted(
        all_fids,
        key=lambda f: (l_map.get(f, 0.0) + g_map.get(f, 0.0)) * fdict["w_idf_sharp"][f] * (1.0 + max(fdict["d_phylop"][f], 0.0)),
        reverse=True,
    )[:4]
    chosen = []
    for f in by_spec + by_raw:
        if f not in chosen:
            chosen.append(f)
    chosen = chosen[:7]

    lines = [hdr]
    for f in chosen:
        lv = l_map.get(f, 0.0)
        gv = g_map.get(f, 0.0)
        dir_s = f"L={lv:.2f},G={gv:.2f}"
        lines.append(
            f"    - F{f}[{dir_s} | sh={fdict['sharp'][f]:.2f} idf={fdict['idf'][f]:.1f} "
            f"dPhP={fdict['d_phylop'][f]:+.2f} | {fdict['track_desc'][f]}]"
        )
    return "\n".join(lines)


def rank_desc(vals):
    order = np.argsort(-vals)
    rks = np.empty(len(vals), dtype=int)
    for rk, idx in enumerate(order, 1):
        rks[idx] = rk
    return rks


def z_within(vals):
    sd = float(np.std(vals))
    return (vals - float(np.mean(vals))) / (sd if sd > 1e-8 else 1.0)


def main():
    rng = np.random.default_rng(20261128)
    fdict = build_odd_feature_dictionary()

    # =========================================================
    # 1. HD GWAS High-LD (r2 >= 0.8) Benchmark Sets (n = 11)
    # =========================================================
    hd = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    bench = pd.read_csv(RES / "step1_benchmarks_inventory.tsv", sep="\t")
    hd_smeta, hd_smats = s5.load_sparse_bundle(RAW5 / "stage3_hd_940_sparse.npz")
    vid_to_s = {v: i for i, v in enumerate(hd_smeta["variant_id"].values)}
    perm_hd = np.array([vid_to_s[v] for v in hd["variant_id"].values], dtype=int)
    hd_mats = {k: m[perm_hd] for k, m in hd_smats.items()}
    hd_m2, hd_m4 = compute_m2_m4(hd_mats, fdict)
    hd_dll64 = hd_smeta["dll_w64"].values[perm_hd]

    hd_sets = []
    for _, b in bench.iterrows():
        lid = b["locus_id"]
        d = np.load(BASE / f"data/ld_matrices/{lid}_eur_r2.npz", allow_pickle=True)
        vmap = {str(v): i for i, v in enumerate(d["variant_ids"])}
        sub_idx = np.where(hd["locus_id"].values == lid)[0]
        sub_vids = hd["variant_id"].values[sub_idx]
        t_pos = int(np.where(hd["rsid"].values[sub_idx] == b["rsid"])[0][0])
        t_vid = sub_vids[t_pos]
        if t_vid in vmap:
            ib = vmap[t_vid]
            r2v = np.array([d["r2"][ib, vmap[v]] if v in vmap else 0.0 for v in sub_vids])
        else:
            r2v = np.zeros(len(sub_vids))
            r2v[t_pos] = 1.0
        idx08_local = np.where((r2v >= 0.8) | (np.arange(len(sub_vids)) == t_pos))[0]
        if len(idx08_local) < 2:
            continue
        global_rows = sub_idx[idx08_local]
        hd_sets.append({
            "bench_rsid": str(b["rsid"]),
            "bench_gene": str(b["gene"]),
            "bench_tier": str(b["tier"]),
            "locus_id": str(lid),
            "target_global_row": int(sub_idx[t_pos]),
            "global_rows": [int(r) for r in global_rows],
        })

    # Shuffle the order of the 11 HD sets and variants inside each set
    set_order = rng.permutation(len(hd_sets))
    hd_key = []
    hd_armA_blocks, hd_armB_blocks = [], []

    for new_i, old_i in enumerate(set_order, 1):
        sinfo = hd_sets[old_i]
        set_code = f"HD{new_i:02d}"
        grows = np.array(sinfo["global_rows"], dtype=int)
        vperm = rng.permutation(len(grows))
        grows_shuf = grows[vperm]

        m2_sub = hd_m2[grows_shuf]
        m4_sub = hd_m4[grows_shuf]
        m2_z = z_within(m2_sub)
        m4_z = z_within(m4_sub)
        m2_rk = rank_desc(m2_sub)
        m4_rk = rank_desc(m4_sub)

        cards_A = [f"=== {set_code} (n={len(grows_shuf)} tight-LD GWAS candidate SNPs; 1 causal) ==="]
        cards_B = [f"=== {set_code} (n={len(grows_shuf)} tight-LD GWAS candidate SNPs; 1 causal) ==="]
        vmap_key = []
        for j, gr in enumerate(grows_shuf, 1):
            va = f"{set_code}_V{j:02d}"
            cards_A.append(format_variant_card(va, int(gr), hd_mats, float(hd_dll64[gr]), fdict, include_scalar=False))
            cards_B.append(format_variant_card(
                va, int(gr), hd_mats, float(hd_dll64[gr]), fdict, include_scalar=True,
                m2_z=float(m2_z[j - 1]), m4_z=float(m4_z[j - 1]),
                m2_rk=int(m2_rk[j - 1]), m4_rk=int(m4_rk[j - 1]), n_set=len(grows_shuf)
            ))
            vmap_key.append({
                "anon_id": va,
                "global_row": int(gr),
                "variant_id": str(hd.loc[gr, "variant_id"]),
                "rsid": str(hd.loc[gr, "rsid"]),
                "gene": str(hd.loc[gr, "best_gene"]),
                "consequence": str(hd.loc[gr, "most_severe_consequence"]),
                "is_target": bool(int(gr) == sinfo["target_global_row"]),
                "m2": float(hd_m2[gr]),
                "m4": float(hd_m4[gr]),
                "cadd": float(hd.loc[gr, "cadd_v17_phred"]) if pd.notna(hd.loc[gr, "cadd_v17_phred"]) else None,
            })

        hd_armA_blocks.append((set_code, len(grows_shuf), "\n".join(cards_A)))
        hd_armB_blocks.append((set_code, len(grows_shuf), "\n".join(cards_B)))
        hd_key.append({
            "set_code": set_code,
            "bench_rsid": sinfo["bench_rsid"],
            "bench_gene": sinfo["bench_gene"],
            "bench_tier": sinfo["bench_tier"],
            "locus_id": sinfo["locus_id"],
            "n_variants": len(grows_shuf),
            "variants": vmap_key,
        })

    # Partition HD into 2 balanced shards by variant count
    hd_s1_idx, hd_s2_idx = [], []
    c1, c2 = 0, 0
    for i, (_, nv, _) in enumerate(hd_armA_blocks):
        if c1 <= c2:
            hd_s1_idx.append(i); c1 += nv
        else:
            hd_s2_idx.append(i); c2 += nv

    (OUT / "hd_armA_shard1.txt").write_text("\n\n".join(hd_armA_blocks[i][2] for i in hd_s1_idx))
    (OUT / "hd_armA_shard2.txt").write_text("\n\n".join(hd_armA_blocks[i][2] for i in hd_s2_idx))
    (OUT / "hd_armB_shard1.txt").write_text("\n\n".join(hd_armB_blocks[i][2] for i in hd_s1_idx))
    (OUT / "hd_armB_shard2.txt").write_text("\n\n".join(hd_armB_blocks[i][2] for i in hd_s2_idx))

    # =========================================================
    # 2. TraitGym UKBB Complex Stratified Sample (n = 20 groups = 200 SNPs)
    # =========================================================
    tg = pd.read_csv(RES / "traitgym_complex_merged_scores.tsv", sep="\t")
    tg_smeta, tg_smats = s5.load_sparse_bundle(RAW5 / "stage3_traitgym_2250_sparse.npz")
    tg_c_mask = (tg_smeta["dataset"] == "complex").values
    tg_smeta_c = tg_smeta[tg_c_mask].reset_index(drop=True)
    uid_to_s = {str(u): int(i) for i, u in zip(np.where(tg_c_mask)[0], tg_smeta_c["var_uid"].values)}
    perm_tg = np.array([uid_to_s[str(u)] for u in tg["var_uid"].values], dtype=int)
    tg_mats = {k: m[perm_tg] for k, m in tg_smats.items()}
    tg_m2, tg_m4 = compute_m2_m4(tg_mats, fdict)
    tg_dll64 = tg_smeta["dll_w64"].values[perm_tg]

    # Stratified random sample of 20 match_groups proportional to consequence class (seed=42)
    rng_tg = np.random.default_rng(42)
    pos_df = tg[tg["label"] == 1][["match_group", "consequence"]].copy()
    # Group rare consequences into 'other_reg' for clean stratification
    major = ["dELS", "intron_variant", "dELS_flank", "intergenic_variant", "pELS", "non_coding_transcript_exon_variant"]
    pos_df["stratum"] = pos_df["consequence"].where(pos_df["consequence"].isin(major), "utr_pls_other")
    # Allocate 20 groups proportionally: dELS=5, intron=4, dELS_flank=3, intergenic=2, pELS=2, nc_exon=1, utr_pls_other=3
    quotas = {
        "dELS": 5, "intron_variant": 4, "dELS_flank": 3, "intergenic_variant": 2,
        "pELS": 2, "non_coding_transcript_exon_variant": 1, "utr_pls_other": 3,
    }
    chosen_groups = []
    for st, q in quotas.items():
        pool = sorted(pos_df[pos_df["stratum"] == st]["match_group"].unique().tolist())
        sel = rng_tg.choice(pool, size=q, replace=False).tolist()
        chosen_groups.extend(sel)
    rng.shuffle(chosen_groups)

    tg_key = []
    tg_armA_blocks, tg_armB_blocks = [], []
    for gi, mg in enumerate(chosen_groups, 1):
        set_code = f"TG{gi:02d}"
        grows = np.where(tg["match_group"].values == mg)[0]
        vperm = rng.permutation(len(grows))
        grows_shuf = grows[vperm]

        m2_sub = tg_m2[grows_shuf]
        m4_sub = tg_m4[grows_shuf]
        m2_z = z_within(m2_sub)
        m4_z = z_within(m4_sub)
        m2_rk = rank_desc(m2_sub)
        m4_rk = rank_desc(m4_sub)

        cards_A = [f"=== {set_code} (n={len(grows_shuf)} consequence/MAF/TSS-matched complex-trait SNPs; 1 causal) ==="]
        cards_B = [f"=== {set_code} (n={len(grows_shuf)} consequence/MAF/TSS-matched complex-trait SNPs; 1 causal) ==="]
        vmap_key = []
        for j, gr in enumerate(grows_shuf, 1):
            va = f"{set_code}_V{j:02d}"
            cards_A.append(format_variant_card(va, int(gr), tg_mats, float(tg_dll64[gr]), fdict, include_scalar=False))
            cards_B.append(format_variant_card(
                va, int(gr), tg_mats, float(tg_dll64[gr]), fdict, include_scalar=True,
                m2_z=float(m2_z[j - 1]), m4_z=float(m4_z[j - 1]),
                m2_rk=int(m2_rk[j - 1]), m4_rk=int(m4_rk[j - 1]), n_set=len(grows_shuf)
            ))
            vmap_key.append({
                "anon_id": va,
                "global_row": int(gr),
                "var_uid": str(tg.loc[gr, "var_uid"]),
                "consequence": str(tg.loc[gr, "consequence"]),
                "is_target": bool(int(tg.loc[gr, "label"]) == 1),
                "m2": float(tg_m2[gr]),
                "m4": float(tg_m4[gr]),
                "cadd": float(tg.loc[gr, "off_CADD.plus.RawScore"]),
                "borzoi": float(tg.loc[gr, "off_Borzoi_L2_L2.plus.all"]),
                "gpn": float(tg.loc[gr, "off_GPN-MSA_absLLR.plus.score"]),
                "evo40": float(tg.loc[gr, "off_evo2_40b_absLLR.plus.score"]),
            })

        tg_armA_blocks.append((set_code, len(grows_shuf), "\n".join(cards_A)))
        tg_armB_blocks.append((set_code, len(grows_shuf), "\n".join(cards_B)))
        tg_key.append({
            "set_code": set_code,
            "match_group": str(mg),
            "consequence": str(tg.loc[grows[tg["label"].values[grows] == 1][0], "consequence"]),
            "n_variants": len(grows_shuf),
            "variants": vmap_key,
        })

    (OUT / "tg_armA_shard1.txt").write_text("\n\n".join(b[2] for b in tg_armA_blocks[:10]))
    (OUT / "tg_armA_shard2.txt").write_text("\n\n".join(b[2] for b in tg_armA_blocks[10:]))
    (OUT / "tg_armB_shard1.txt").write_text("\n\n".join(b[2] for b in tg_armB_blocks[:10]))
    (OUT / "tg_armB_shard2.txt").write_text("\n\n".join(b[2] for b in tg_armB_blocks[10:]))

    secret = {"hd": hd_key, "tg": tg_key}
    (OUT / "SECRET_answer_key.json").write_text(json.dumps(secret, indent=2))

    print(f"Built blinded packets in {OUT}")
    print(f"  HD: {len(hd_key)} sets (shard1: {len(hd_s1_idx)} sets / {c1} SNPs, shard2: {len(hd_s2_idx)} sets / {c2} SNPs)")
    print(f"  TG: {len(tg_key)} groups (shard1: 10 groups / 100 SNPs, shard2: 10 groups / 100 SNPs)")
    for fn in ["hd_armA_shard1.txt", "hd_armA_shard2.txt", "hd_armB_shard1.txt", "hd_armB_shard2.txt",
               "tg_armA_shard1.txt", "tg_armA_shard2.txt", "tg_armB_shard1.txt", "tg_armB_shard2.txt"]:
        p = OUT / fn
        print(f"    {fn:22s}: {p.stat().st_size:7,d} bytes, {len(p.read_text().splitlines()):4d} lines")
    print("\n--- SAMPLE ANONYMIZED VARIANT CARDS (HD Arm B, first 25 lines) ---")
    print("\n".join((OUT / "hd_armB_shard1.txt").read_text().splitlines()[:25]))


if __name__ == "__main__":
    main()
