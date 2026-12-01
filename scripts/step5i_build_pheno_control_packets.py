"""Build strictly blinded, phenotype-conditioned 2x2 + No-SAE Control evaluation packets:
  - Arm 0 (NO-SAE CONTROL): Phenotype + local +-30 bp hg38 DNA [ref/alt] ONLY (zero SAE!)
  - Arm 1 (Pheno + Decomposed SAE, no scalar): Phenotype + +-30 bp DNA + full-32k decomposed
      odd-chr SAE mechanistic axes + top-7 odd-chr SAE features (zero M2/M4 scalar!)
  - Arm 2 (Pheno + Scalar + Decomposed SAE): Arm 1 + within-set scalar M2_z / M4_z ranks

Evaluated on the exact same:
  - 11 HD GWAS high-LD (r2 >= 0.8) benchmark sets (195 SNP-entries)
  - 20 stratified TraitGym UKBB Complex consequence-matched groups (200 SNPs)
Withheld from ALL arms: rsID, chromosome, coordinate, gene name, VEP consequence, GWAS Z/p, CADD, label.
"""
import json
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/scripts")
import step5c_evaluate_generic_deconv as s5
import step5f_build_blinded_mechanism_packets as s5f

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
RAW5 = RES / "step5_colab_raw"
OLD_MECH = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval")
OUT = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval_v2_pheno")
OUT.mkdir(parents=True, exist_ok=True)


def fetch_hg38_flanks_ensembl(coords, flank=30):
    """Fetch exact +-flank hg38 sequences for list of (chrom, pos1) via Ensembl REST POST (batch 50)."""
    seqs = {}
    uniq = sorted(set(coords))
    for i in range(0, len(uniq), 50):
        batch = uniq[i : i + 50]
        regions = [f"{c}:{p - flank}..{p + flank}:1" for c, p in batch]
        req = urllib.request.Request(
            "https://rest.ensembl.org/sequence/region/human",
            data=json.dumps({"regions": regions}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for (c, p), item in zip(batch, data):
            seqs[(c, p)] = item["seq"].upper()
    return seqs


def build_extended_odd_dict():
    fdict = s5f.build_odd_feature_dictionary()
    atlas = np.load(RES / "colab_raw/sae_feature_atlas.npz", allow_pickle=True)
    tracks = [str(t) for t in atlas["track_names"]]
    disc_tot = float(atlas["discovery_total_tokens"])
    disc_trk_tot = atlas["discovery_track_tokens"].astype(np.float64)
    disc_f_act = atlas["discovery_feat_active"].astype(np.float64)
    disc_ft_act = atlas["discovery_feat_track_active"].astype(np.float64)
    bg_rate = np.maximum(disc_trk_tot / max(disc_tot, 1.0), 1e-12)
    prec = disc_ft_act / np.maximum(disc_f_act[:, None], 1.0)
    fold = prec / bg_rate[None, :]

    i_simp = tracks.index("repeat_Simple_low")
    fdict["mask_rep_simple"] = (fold[:, i_simp] >= 5.0) & (prec[:, i_simp] >= 0.08)
    fdict["mask_rep_te"] = fdict["mask_rep"] & (~fdict["mask_rep_simple"])
    return fdict


def decomposed_axes_line(row_idx, mats, fdict):
    rl = mats["loss_w64"][row_idx]
    rg = mats["gain_w64"][row_idx]
    A_idx = rl.indices
    l_map = {int(c): float(v) for c, v in zip(rl.indices, rl.data)}
    g_map = {int(c): float(v) for c, v in zip(rg.indices, rg.data)}
    all_fids = sorted(set(l_map.keys()) | set(g_map.keys()))

    w_pos = fdict["w_idf_ph_pos"]
    w_neg = fdict["w_ph_neg"]
    m_cs = fdict["mask_cs"]
    m_ru = fdict["mask_ru"]
    m_simp = fdict["mask_rep_simple"]
    m_te = fdict["mask_rep_te"]

    cs_cons = ru_cons = oth_cons = uncons = 0.0
    tot_l1 = simp_l1 = te_l1 = 0.0
    for f in all_fids:
        v = l_map.get(f, 0.0) + g_map.get(f, 0.0)
        tot_l1 += v
        if m_simp[f]:
            simp_l1 += v
        elif m_te[f]:
            te_l1 += v
        wp = float(w_pos[f]) * v
        wn = float(w_neg[f]) * v
        if wp > 0:
            if m_cs[f]:
                cs_cons += wp
            elif m_ru[f]:
                ru_cons += wp
            else:
                oth_cons += wp
        uncons += wn
    denom = max(tot_l1, 1e-8)
    return (
        f"32k_AXES[CS_cons={cs_cons:.1f} RU_cons={ru_cons:.1f} Oth_cons={oth_cons:.1f} "
        f"Uncons={uncons:.1f} RepSimp={100*simp_l1/denom:.0f}% RepTE={100*te_l1/denom:.0f}%]"
    )


def format_dna_bracket(seq61, ref, alt, flank=30):
    left = seq61[:flank]
    mid = seq61[flank]
    right = seq61[flank + 1 :]
    assert mid == ref.upper(), f"Ref mismatch: got {mid} expected {ref}"
    return f"{left}[{ref.upper()}/{alt.upper()}]{right}"


def main():
    rng = np.random.default_rng(20261129)
    old_key = json.loads((OLD_MECH / "SECRET_answer_key.json").read_text())
    fdict = build_extended_odd_dict()

    # Load HD sequences (exact ref/alt from hd_snv_windows.jsonl!)
    hd = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    hd_smeta, hd_smats = s5.load_sparse_bundle(RAW5 / "stage3_hd_940_sparse.npz")
    vid_to_s = {v: i for i, v in enumerate(hd_smeta["variant_id"].values)}
    perm_hd = np.array([vid_to_s[v] for v in hd["variant_id"].values], dtype=int)
    hd_mats = {k: m[perm_hd] for k, m in hd_smats.items()}
    hd_m2, hd_m4 = s5f.compute_m2_m4(hd_mats, fdict)
    hd_dll64 = hd_smeta["dll_w64"].values[perm_hd]

    hd_dna = {}
    with open(BASE / "data/gpu_bundle/hd_snv_windows.jsonl") as f:
        for line in f:
            r = json.loads(line)
            vid = r["variant_id"]
            ref = r["ref"].upper()
            alt = r["alt"].upper()
            early_a = r["early_allele"].upper()
            seq = r["early_seq"].upper() if early_a == ref else r["late_seq"].upper()
            c = len(seq) // 2
            hd_dna[vid] = format_dna_bracket(seq[c - 30 : c + 31], ref, alt, flank=30)

    # Load TraitGym sequences & real traits
    tg = pd.read_csv(RES / "traitgym_complex_merged_scores.tsv", sep="\t")
    tg_parq = pd.read_parquet(BASE / "data/traitgym/complex_traits_matched_9_test.parquet")
    tg_parq["key_cp"] = tg_parq["chrom"].astype(str) + ":" + tg_parq["pos"].astype(str) + ":" + tg_parq["ref"].astype(str) + ":" + tg_parq["alt"].astype(str)
    cp_to_trait = dict(zip(tg_parq["key_cp"], tg_parq["trait"].fillna("")))

    tg_smeta, tg_smats = s5.load_sparse_bundle(RAW5 / "stage3_traitgym_2250_sparse.npz")
    tg_c_mask = (tg_smeta["dataset"] == "complex").values
    tg_smeta_c = tg_smeta[tg_c_mask].reset_index(drop=True)
    uid_to_s = {str(u): int(i) for i, u in zip(np.where(tg_c_mask)[0], tg_smeta_c["var_uid"].values)}
    perm_tg = np.array([uid_to_s[str(u)] for u in tg["var_uid"].values], dtype=int)
    tg_mats = {k: m[perm_tg] for k, m in tg_smats.items()}
    tg_m2, tg_m4 = s5f.compute_m2_m4(tg_mats, fdict)
    tg_dll64 = tg_smeta["dll_w64"].values[perm_tg]

    # Collect all 200 TraitGym coords and fetch exact hg38 +-30 bp DNA from Ensembl
    tg_coords = []
    for g in old_key["tg"]:
        for v in g["variants"]:
            gr = v["global_row"]
            tg_coords.append((str(tg.loc[gr, "chrom"]), int(tg.loc[gr, "pos"])))
    print(f"Fetching +-30 bp hg38 DNA for {len(set(tg_coords))} TraitGym SNPs via Ensembl REST...", flush=True)
    tg_flanks = fetch_hg38_flanks_ensembl(tg_coords, flank=30)

    # =========================================================
    # Build HD packets (freshly shuffled sets & variants)
    # =========================================================
    hd_pheno = (
        "Huntington's disease age-at-onset modifier GWAS "
        "(adult-onset neurodegenerative CAG trinucleotide repeat expansion disorder; "
        "known modifying biology involves somatic CAG repeat instability, DNA mismatch repair / nuclease / ligase pathways, "
        "RNA processing/splicing/3'-UTR regulation, and striatal neuronal vulnerability)"
    )
    hd_order = rng.permutation(len(old_key["hd"]))
    hd_key_v2 = []
    hd_arm0_blocks, hd_arm1_blocks, hd_arm2_blocks = [], [], []

    for new_i, old_i in enumerate(hd_order, 1):
        sinfo = old_key["hd"][old_i]
        set_code = f"PHD{new_i:02d}"
        vlist = sinfo["variants"]
        vperm = rng.permutation(len(vlist))
        shuf = [vlist[k] for k in vperm]
        grows = np.array([v["global_row"] for v in shuf], dtype=int)

        m2_sub, m4_sub = hd_m2[grows], hd_m4[grows]
        m2_z, m4_z = s5f.z_within(m2_sub), s5f.z_within(m4_sub)
        m2_rk, m4_rk = s5f.rank_desc(m2_sub), s5f.rank_desc(m4_sub)

        hdr = f"=== {set_code} (n={len(shuf)} tight-LD SNPs; 1 causal) | PHENOTYPE: {hd_pheno} ==="
        b0, b1, b2 = [hdr], [hdr], [hdr]
        vkey = []
        for j, v in enumerate(shuf, 1):
            va = f"{set_code}_V{j:02d}"
            gr = v["global_row"]
            dna_s = hd_dna[v["variant_id"]]
            axes_s = decomposed_axes_line(gr, hd_mats, fdict)

            b0.append(f"  {va}: DNA_61bp={dna_s}")

            c1 = s5f.format_variant_card(va, gr, hd_mats, float(hd_dll64[gr]), fdict, include_scalar=False)
            c1_lines = c1.splitlines()
            b1.append(c1_lines[0] + f" | {axes_s}")
            b1.append(f"    DNA_61bp={dna_s}")
            b1.extend(c1_lines[1:])

            c2 = s5f.format_variant_card(
                va, gr, hd_mats, float(hd_dll64[gr]), fdict, include_scalar=True,
                m2_z=float(m2_z[j - 1]), m4_z=float(m4_z[j - 1]),
                m2_rk=int(m2_rk[j - 1]), m4_rk=int(m4_rk[j - 1]), n_set=len(shuf),
            )
            c2_lines = c2.splitlines()
            b2.append(c2_lines[0] + f" | {axes_s}")
            b2.append(f"    DNA_61bp={dna_s}")
            b2.extend(c2_lines[1:])

            v2_entry = dict(v)
            v2_entry["anon_id"] = va
            vkey.append(v2_entry)

        hd_arm0_blocks.append((set_code, len(shuf), "\n".join(b0)))
        hd_arm1_blocks.append((set_code, len(shuf), "\n".join(b1)))
        hd_arm2_blocks.append((set_code, len(shuf), "\n".join(b2)))
        hd_key_v2.append({
            "set_code": set_code,
            "bench_rsid": sinfo["bench_rsid"],
            "bench_gene": sinfo["bench_gene"],
            "bench_tier": sinfo["bench_tier"],
            "locus_id": sinfo["locus_id"],
            "n_variants": len(shuf),
            "variants": vkey,
        })

    # Arm 0 fits in 1 compact file (~16 KB); Arm 1 & Arm 2 split into 2 balanced shards
    (OUT / "hd_arm0_nosae_all.txt").write_text("\n\n".join(b[2] for b in hd_arm0_blocks))
    s1, s2 = [], []
    c1 = c2 = 0
    for i, (_, nv, _) in enumerate(hd_arm1_blocks):
        if c1 <= c2:
            s1.append(i); c1 += nv
        else:
            s2.append(i); c2 += nv
    (OUT / "hd_arm1_pheno_sae_s1.txt").write_text("\n\n".join(hd_arm1_blocks[i][2] for i in s1))
    (OUT / "hd_arm1_pheno_sae_s2.txt").write_text("\n\n".join(hd_arm1_blocks[i][2] for i in s2))
    (OUT / "hd_arm2_pheno_scalar_sae_s1.txt").write_text("\n\n".join(hd_arm2_blocks[i][2] for i in s1))
    (OUT / "hd_arm2_pheno_scalar_sae_s2.txt").write_text("\n\n".join(hd_arm2_blocks[i][2] for i in s2))

    # =========================================================
    # Build TraitGym UKBB Complex packets (exact real trait names!)
    # =========================================================
    tg_order = rng.permutation(len(old_key["tg"]))
    tg_key_v2 = []
    tg_arm0_blocks, tg_arm1_blocks, tg_arm2_blocks = [], [], []

    for new_i, old_i in enumerate(tg_order, 1):
        ginfo = old_key["tg"][old_i]
        set_code = f"PTG{new_i:02d}"
        vlist = ginfo["variants"]
        t_v = [v for v in vlist if v["is_target"]][0]
        t_gr = t_v["global_row"]
        cp = f"{tg.loc[t_gr,'chrom']}:{tg.loc[t_gr,'pos']}:{tg.loc[t_gr,'ref']}:{tg.loc[t_gr,'alt']}"
        trait_str = cp_to_trait.get(cp, "UKBB Complex Trait")

        vperm = rng.permutation(len(vlist))
        shuf = [vlist[k] for k in vperm]
        grows = np.array([v["global_row"] for v in shuf], dtype=int)

        m2_sub, m4_sub = tg_m2[grows], tg_m4[grows]
        m2_z, m4_z = s5f.z_within(m2_sub), s5f.z_within(m4_sub)
        m2_rk, m4_rk = s5f.rank_desc(m2_sub), s5f.rank_desc(m4_sub)

        hdr = (
            f"=== {set_code} (n={len(shuf)} consequence/MAF/TSS-matched non-coding SNPs; 1 causal) "
            f"| UKBB PHENOTYPE: {trait_str} ==="
        )
        b0, b1, b2 = [hdr], [hdr], [hdr]
        vkey = []
        for j, v in enumerate(shuf, 1):
            va = f"{set_code}_V{j:02d}"
            gr = v["global_row"]
            c_s, p_i = str(tg.loc[gr, "chrom"]), int(tg.loc[gr, "pos"])
            ref_s, alt_s = str(tg.loc[gr, "ref"]), str(tg.loc[gr, "alt"])
            dna_s = format_dna_bracket(tg_flanks[(c_s, p_i)], ref_s, alt_s, flank=30)
            axes_s = decomposed_axes_line(gr, tg_mats, fdict)

            b0.append(f"  {va}: DNA_61bp={dna_s}")

            c1 = s5f.format_variant_card(va, gr, tg_mats, float(tg_dll64[gr]), fdict, include_scalar=False)
            c1_lines = c1.splitlines()
            b1.append(c1_lines[0] + f" | {axes_s}")
            b1.append(f"    DNA_61bp={dna_s}")
            b1.extend(c1_lines[1:])

            c2 = s5f.format_variant_card(
                va, gr, tg_mats, float(tg_dll64[gr]), fdict, include_scalar=True,
                m2_z=float(m2_z[j - 1]), m4_z=float(m4_z[j - 1]),
                m2_rk=int(m2_rk[j - 1]), m4_rk=int(m4_rk[j - 1]), n_set=len(shuf),
            )
            c2_lines = c2.splitlines()
            b2.append(c2_lines[0] + f" | {axes_s}")
            b2.append(f"    DNA_61bp={dna_s}")
            b2.extend(c2_lines[1:])

            v2_entry = dict(v)
            v2_entry["anon_id"] = va
            vkey.append(v2_entry)

        tg_arm0_blocks.append((set_code, len(shuf), "\n".join(b0)))
        tg_arm1_blocks.append((set_code, len(shuf), "\n".join(b1)))
        tg_arm2_blocks.append((set_code, len(shuf), "\n".join(b2)))
        tg_key_v2.append({
            "set_code": set_code,
            "match_group": ginfo["match_group"],
            "consequence": ginfo["consequence"],
            "trait": trait_str,
            "n_variants": len(shuf),
            "variants": vkey,
        })

    (OUT / "tg_arm0_nosae_all.txt").write_text("\n\n".join(b[2] for b in tg_arm0_blocks))
    (OUT / "tg_arm1_pheno_sae_s1.txt").write_text("\n\n".join(b[2] for b in tg_arm1_blocks[:10]))
    (OUT / "tg_arm1_pheno_sae_s2.txt").write_text("\n\n".join(b[2] for b in tg_arm1_blocks[10:]))
    (OUT / "tg_arm2_pheno_scalar_sae_s1.txt").write_text("\n\n".join(b[2] for b in tg_arm2_blocks[:10]))
    (OUT / "tg_arm2_pheno_scalar_sae_s2.txt").write_text("\n\n".join(b[2] for b in tg_arm2_blocks[10:]))

    (OUT / "SECRET_answer_key_v2.json").write_text(json.dumps({"hd": hd_key_v2, "tg": tg_key_v2}, indent=2))
    print(f"Built phenotype-conditioned + No-SAE control packets in {OUT}")
    print("TraitGym 20 group phenotypes:")
    for g in tg_key_v2:
        print(f"  {g['set_code']}: {g['trait']:28s} ({g['consequence']})")
    for p in sorted(OUT.glob("*.txt")):
        print(f"  {p.name:34s}: {p.stat().st_size:7,d} bytes, {len(p.read_text().splitlines()):4d} lines")


if __name__ == "__main__":
    main()
