"""Build compact upload bundle (`data/step6e_bundle.tar.gz`) for Stage 3.1/3.2 scoring
with our trained Evo 2 20B blocks.19 65,536-feature human SAE.

Contents (strictly zero-leakage):
  1. odd_dhs_12k.tsv: 10,000 odd-chr (chr1,3,...,21) DHS summits stratified evenly across
     all 10 ENCODE+Meuleman organ lineages + 2,000 odd-chr non-DHS matched background loci
     (each carrying its exact 10-organ binary + Meuleman component annotation).
  2. odd_ref_512_seqs.jsonl + odd_ref_512_conservation.npz: copied from data/step5_bundle/
     for exact odd-chr PhyloP-447 / PhastCons-470 / sharpness feature profiling.
  3. odd_common_snps_2952.tsv: odd-chr paired common/de-novo SNPs for neutral-IDF profiling.
  4. hd_940.tsv: 940 HD GWAS SNVs (chrom, pos1, ref, alt, variant_id, rsid).
  5. dev_tg_2250.tsv: 2,250 Dev TraitGym SNVs (1,510 even-chr Complex + 740 even-chr Mendelian).
  6. sealed_tg_4200.tsv: 4,200 untouched even-chr UKBB Complex SNVs (coordinates & alleles ONLY;
     ZERO labels or traits included so prospective sealing is 100% preserved).
"""

import bisect
import gzip
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5k_phenotype_tissue_routing as s5k

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
DATA = BASE / "data"
RES = BASE / "results"
ATLAS = DATA / "tissue_atlas"
OUT_DIR = DATA / "step6e_bundle"

ODD_CHROMS = ["chr1", "chr3", "chr5", "chr7", "chr9", "chr11", "chr13", "chr15", "chr17", "chr19", "chr21"]
EVEN_CHROMS = {"2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "22"}


def build_odd_dhs_12k(rng: np.random.Generator) -> pd.DataFrame:
    odd_set = set(ODD_CHROMS)
    enc_dir = ATLAS / "encode_organs"
    encode_maps = {p.name.split("_")[0]: s5k.load_bed_intervals(p, odd_set) for p in sorted(enc_dir.glob("*.bed.gz"))}
    dhs_arr, comp_map = s5k.load_meuleman_components(ATLAS / "DHS_Index_and_Vocabulary_hg38_WM20190703.txt.gz", odd_set)
    id_to_comp = {v: k for k, v in comp_map.items()}

    # Sample 40,000 candidate odd-chr DHS summits uniformly across all odd chromosomes, then stratify 1,000 per organ axis!
    cand_chr, cand_pos, cand_comp = [], [], []
    with gzip.open(ATLAS / "DHS_Index_and_Vocabulary_hg38_WM20190703.txt.gz", "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            ch = p[0]
            if ch not in odd_set:
                continue
            # ~1 in 25 odd DHSs -> ~70k candidates across all 11 odd chromosomes
            if rng.random() < 0.04:
                cand_chr.append(ch.replace("chr", ""))
                cand_pos.append(int(p[6]))  # summit
                cand_comp.append(p[9])

    cand_chr = np.array(cand_chr)
    cand_pos = np.array(cand_pos, dtype=np.int64)
    cand_comp = np.array(cand_comp)
    print(f"Sampled {len(cand_pos):,} odd-chr DHS candidates across {len(odd_set)} odd chromosomes.")

    org_bin, org_sig, enc_only, _, _ = s5k.build_organ_chromatin_matrices(
        cand_chr, cand_pos, encode_maps, dhs_arr, comp_map, pad_enc=150, pad_dhs=150
    )

    # Stratify: pick up to 1,000 unique summits per organ axis (preferring organ-specific sites: fewer total active organs!)
    n_org_active = org_bin.sum(axis=1)
    chosen_idx = set()
    rows = []
    for k, ax in enumerate(s5k.ORGAN_AXES):
        # Prioritize sites where primary ENCODE organ peak OR organ axis is active, preferring specific (n_org_active <= 3)
        elig = np.where((org_bin[:, k] > 0) & (cand_pos > 10000))[0]
        elig = np.array([i for i in elig if i not in chosen_idx], dtype=int)
        # Split 70% organ-specific (<=3 organs), 30% broader (>=4 organs)
        spec = elig[n_org_active[elig] <= 3]
        broad = elig[n_org_active[elig] > 3]
        n_spec = min(700, len(spec))
        n_broad = min(1000 - n_spec, len(broad))
        pick_s = rng.choice(spec, size=n_spec, replace=False) if n_spec > 0 else np.array([], dtype=int)
        pick_b = rng.choice(broad, size=n_broad, replace=False) if n_broad > 0 else np.array([], dtype=int)
        picks = np.concatenate([pick_s, pick_b])
        if len(picks) < 1000:
            rem = np.setdiff1d(elig, picks)
            if len(rem) > 0:
                extra = rng.choice(rem, size=min(1000 - len(picks), len(rem)), replace=False)
                picks = np.concatenate([picks, extra])
        for i in picks:
            chosen_idx.add(int(i))
            rec = {
                "chrom": str(cand_chr[i]),
                "pos1": int(cand_pos[i]),
                "stratum": ax,
                "meuleman_comp": str(cand_comp[i]),
                "is_dhs": 1,
                "n_organs": int(n_org_active[i]),
            }
            for j, ox in enumerate(s5k.ORGAN_AXES):
                rec[f"org_{ox}"] = int(org_bin[i, j])
                rec[f"enc_{ox}"] = int(enc_only[i, j] > 0)
            rows.append(rec)
        print(f"  Stratified {ax:16s}: {len(picks):4d} summits (spec={n_spec}, broad={n_broad})")

    # Add 2,000 odd-chr NON-DHS background loci (offset ±5kb..±25kb from chosen DHSs and verified 0 DHS overlap!)
    bg_chr, bg_pos = [], []
    chosen_list = list(chosen_idx)
    rng.shuffle(chosen_list)
    for i in chosen_list:
        if len(bg_pos) >= 6000:
            break
        shift = int(rng.choice([-1, 1]) * rng.integers(3000, 25000))
        p_new = int(cand_pos[i]) + shift
        if p_new > 10000:
            bg_chr.append(str(cand_chr[i]))
            bg_pos.append(p_new)
    bg_chr = np.array(bg_chr)
    bg_pos = np.array(bg_pos, dtype=np.int64)
    bg_org_bin, _, bg_enc, bg_mbin, _ = s5k.build_organ_chromatin_matrices(
        bg_chr, bg_pos, encode_maps, dhs_arr, comp_map, pad_enc=250, pad_dhs=250
    )
    is_clean_bg = (bg_org_bin.max(axis=1) == 0) & (bg_mbin.max(axis=1) == 0)
    clean_idx = np.where(is_clean_bg)[0][:2000]
    for i in clean_idx:
        rec = {
            "chrom": str(bg_chr[i]),
            "pos1": int(bg_pos[i]),
            "stratum": "non_dhs_bg",
            "meuleman_comp": "none",
            "is_dhs": 0,
            "n_organs": 0,
        }
        for ox in s5k.ORGAN_AXES:
            rec[f"org_{ox}"] = 0
            rec[f"enc_{ox}"] = 0
        rows.append(rec)
    print(f"  Added non_dhs_bg     : {len(clean_idx):4d} clean closed-chromatin controls")

    df = pd.DataFrame(rows).sort_values(["chrom", "pos1"]).reset_index(drop=True)
    return df


def main():
    rng = np.random.default_rng(20261129)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Odd-chr 12k DHS + background organ-lineage atlas manifest
    dhs12k = build_odd_dhs_12k(rng)
    dhs12k.to_csv(OUT_DIR / "odd_dhs_12k.tsv", sep="\t", index=False)

    # 2. Copy odd_ref_512 conservation & seqs
    for fn in ["odd_ref_512_seqs.jsonl", "odd_ref_512_conservation.npz"]:
        shutil.copy2(DATA / "step5_bundle" / fn, OUT_DIR / fn)

    # 3. Odd common/denovo SNPs (2,952)
    s2 = pd.read_csv(RES / "step5_colab_raw/stage2_odd_selection_sparse.tsv", sep="\t")
    s2[["role", "pair_id", "pool", "af_eur", "chrom", "pos1", "ref", "alt", "trimer"]].to_csv(
        OUT_DIR / "odd_common_snps_2952.tsv", sep="\t", index=False
    )

    # 4. HD GWAS 940 SNVs
    hd = pd.read_csv(RES / "step5_colab_raw/stage3_hd_940_sparse.tsv", sep="\t")
    hd[["variant_id", "rsid", "chrom", "pos1", "ref", "alt"]].to_csv(
        OUT_DIR / "hd_940.tsv", sep="\t", index=False
    )

    # 5. Dev TraitGym 2,250 SNVs
    tg = pd.read_csv(RES / "step5_colab_raw/stage3_traitgym_2250_sparse.tsv", sep="\t")
    tg[["var_uid", "dataset", "orig_idx", "chrom", "pos", "ref", "alt", "consequence", "match_group"]].to_csv(
        OUT_DIR / "dev_tg_2250.tsv", sep="\t", index=False
    )

    # 6. Sealed Prospective Even-Chr UKBB Complex Holdout (4,200 SNVs — NO labels or traits!)
    pq = pd.read_parquet(DATA / "traitgym/complex_traits_matched_9_test.parquet")
    pq["chrom_str"] = pq["chrom"].astype(str).str.replace("chr", "", regex=False)
    dev_cx = tg[tg["dataset"] == "complex"]
    dev_keys = set(zip(dev_cx["chrom"].astype(str).str.replace("chr", "", regex=False), dev_cx["pos"], dev_cx["ref"], dev_cx["alt"]))
    pq_even = pq[pq["chrom_str"].isin(EVEN_CHROMS)].copy()
    is_sealed = [k not in dev_keys for k in zip(pq_even["chrom_str"], pq_even["pos"], pq_even["ref"], pq_even["alt"])]
    sealed = pq_even[is_sealed].copy().reset_index(drop=True)
    assert len(sealed) == 4200, f"Expected 4200 sealed SNPs, got {len(sealed)}"
    sealed["var_uid"] = [f"sealed_{i:04d}_chr{r.chrom_str}_{r.pos}_{r.ref}_{r.alt}" for i, r in sealed.iterrows()]
    # Strictly omit label, pip, trait from GPU manifest!
    sealed[["var_uid", "chrom_str", "pos", "ref", "alt", "consequence", "match_group"]].rename(
        columns={"chrom_str": "chrom"}
    ).to_csv(OUT_DIR / "sealed_tg_4200.tsv", sep="\t", index=False)

    # Tarball
    tar_path = DATA / "step6e_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(OUT_DIR.iterdir()):
            tf.add(p, arcname=p.name)
    print(f"\nCreated {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)")
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.name:32s}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
