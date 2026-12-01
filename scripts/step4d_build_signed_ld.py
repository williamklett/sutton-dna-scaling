"""Compute exact allele-oriented SIGNED 1000G EUR LD matrices R for all multi-variant HD loci
(for exact Bayesian SuSiE-RSS fine-mapping).

Verifies allele orientation: z_alt = (+beta/se if test_allele == alt else -beta/se),
and checks sign(z_i * z_j * R_ij) == +1 on strongly linked pairs (|R_ij| > 0.8).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pysam

ROOT = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
DATA = ROOT / "data"
TBI_DIR = DATA / "1000g_tbi"
LD_DIR = DATA / "ld_matrices"
VCF_TMPL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"


def load_unrelated_eur() -> set:
    ped = pd.read_csv(DATA / "1000g_3202_ped.txt", sep=r"\s+", dtype=str)
    return set(ped.loc[(ped["Superpopulation"] == "EUR") & (ped["FatherID"] == "0") & (ped["MotherID"] == "0"), "SampleID"])


def extract_signed_r(chrom: int, locus_df: pd.DataFrame, eur_founders: set):
    vcf_url = VCF_TMPL.format(chrom=chrom)
    tbi_path = TBI_DIR / f"chr{chrom}.vcf.gz.tbi"
    tab = pysam.TabixFile(vcf_url, index=str(tbi_path))
    sample_line = next(h for h in tab.header if h.startswith("#CHROM"))
    sample_names = sample_line.split("\t")[9:]
    eur_indices = [i for i, s in enumerate(sample_names) if s in eur_founders]

    target_by_pos = {}
    for r in locus_df.itertuples():
        target_by_pos.setdefault(int(r.pos1), []).append((r.variant_id, str(r.ref).upper(), str(r.alt).upper()))

    min_pos, max_pos = int(locus_df["pos1"].min()), int(locus_df["pos1"].max())
    haps = {}
    for line in tab.fetch(f"chr{chrom}", max(0, min_pos - 2), max_pos + 2):
        parts = line.split("\t", 9)
        pos = int(parts[1])
        if pos not in target_by_pos:
            continue
        v_ref = parts[3].upper()
        v_alts = [a.upper() for a in parts[4].split(",")]
        gt_idx = parts[8].split(":").index("GT")
        matched = [(vid, v_alts.index(alt) + 1) for vid, ref, alt in target_by_pos[pos] if v_ref == ref and alt in v_alts]
        if not matched:
            continue
        samples_fields = parts[9].split("\t")
        for vid, alt_code in matched:
            vals = np.empty(2 * len(eur_indices), dtype=np.float32)
            valid = True
            for k, si in enumerate(eur_indices):
                gt = samples_fields[si].split(":")[gt_idx]
                if "|" not in gt or "." in gt:
                    valid = False
                    break
                a, b = gt.split("|")
                vals[2 * k] = 1.0 if int(a) == alt_code else 0.0
                vals[2 * k + 1] = 1.0 if int(b) == alt_code else 0.0
            if valid:
                haps[vid] = vals
    tab.close()

    # Keep only SNVs present and polymorphic in 1000G EUR (dosage of ALT allele)
    vids = locus_df["variant_id"].tolist()
    present = [v for v in vids if v in haps and 0.0 < haps[v].mean() < 1.0]
    if not present:
        return [], np.zeros((0, 0), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    # Convert phased haplotypes [N, 2*M] -> diploid genotypes [N, M] for exact genotype correlation R
    H = np.stack([haps[v] for v in present], axis=0).astype(np.float64)
    G = H[:, 0::2] + H[:, 1::2]  # [N, M] in {0, 1, 2}
    af = H.mean(axis=1)
    Gc = G - G.mean(axis=1, keepdims=True)
    sd = np.sqrt((Gc ** 2).mean(axis=1, keepdims=True))
    R = (Gc @ Gc.T) / (G.shape[1] * (sd @ sd.T))
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    R = np.clip(R, -1.0, 1.0)
    return present, R, af


def main():
    hd = pd.read_csv(ROOT / "results/hd_snvs_full_scored.tsv", sep="\t")
    eur = load_unrelated_eur()
    for lid, g in hd.groupby("locus_id", sort=True):
        if len(g) < 5 or lid == "L06_chr4":
            continue
        chrom = int(g["chrom"].iloc[0])
        present, R, af = extract_signed_r(chrom, g, eur)
        g_idx = g.set_index("variant_id").loc[present]
        # Orient Z-score strictly to ALT allele!
        sign = np.where(g_idx["test_allele"].str.upper() == g_idx["alt"].str.upper(), 1.0, -1.0)
        z_alt = sign * (g_idx["beta"].values / g_idx["se"].values)
        n_eff = float(np.median(g_idx["sample_size"].values))

        # Check sign consistency: for strongly correlated pairs |R_ij| > 0.8, z_i * z_j * R_ij should be > 0!
        iu = np.triu_indices(len(present), k=1)
        strong = np.abs(R[iu]) > 0.8
        if strong.sum() > 0:
            agree = ((z_alt[iu[0]][strong] * z_alt[iu[1]][strong] * R[iu][strong]) > 0).mean()
        else:
            agree = np.nan
        print(f"{lid:10s} (chr{chrom:2d}): {len(present):3d}/{len(g):3d} polymorphic EUR SNVs | strong-LD sign agreement={agree:.4f} (pairs={int(strong.sum())}) | N={n_eff:.0f}", flush=True)
        assert np.isnan(agree) or agree >= 0.98, f"Allele sign mismatch in {lid}: agree={agree}"

        np.savez_compressed(
            LD_DIR / f"{lid}_eur_signed_r.npz",
            variant_ids=np.array(present),
            R=R.astype(np.float64),
            z_alt=z_alt.astype(np.float64),
            af_eur=af.astype(np.float64),
            n_gwas=n_eff,
            n_eur=len(eur),
        )


if __name__ == "__main__":
    main()
