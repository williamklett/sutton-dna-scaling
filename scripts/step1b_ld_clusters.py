"""Step 1B: Compute exact GRCh38 1000G EUR pairwise LD matrices and LD clusters for all HD GWAS loci."""
import json
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
import pysam

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TBI_DIR = DATA / "1000g_tbi"
LD_DIR = DATA / "ld_matrices"
TBI_DIR.mkdir(parents=True, exist_ok=True)
LD_DIR.mkdir(parents=True, exist_ok=True)

PED_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt"
VCF_TMPL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"


def load_unrelated_eur() -> set:
    ped_path = DATA / "1000g_3202_ped.txt"
    if not ped_path.exists():
        urlretrieve(PED_URL, ped_path)
    ped = pd.read_csv(ped_path, sep=r"\s+", dtype=str)
    eur_founders = set(
        ped.loc[
            (ped["Superpopulation"] == "EUR")
            & (ped["FatherID"] == "0")
            & (ped["MotherID"] == "0"),
            "SampleID",
        ]
    )
    print(f"Loaded {len(eur_founders)} unrelated 1000G EUR founders.")
    return eur_founders


def extract_haplotypes_for_locus(chrom: int, locus_df: pd.DataFrame, eur_founders: set):
    vcf_url = VCF_TMPL.format(chrom=chrom)
    tbi_path = TBI_DIR / f"chr{chrom}.vcf.gz.tbi"
    if not tbi_path.exists():
        urlretrieve(vcf_url + ".tbi", tbi_path)

    tab = pysam.TabixFile(vcf_url, index=str(tbi_path))
    headers = list(tab.header)
    sample_line = next(h for h in headers if h.startswith("#CHROM"))
    sample_names = sample_line.split("\t")[9:]
    eur_indices = [i for i, s in enumerate(sample_names) if s in eur_founders]
    assert len(eur_indices) >= 490, f"Unexpected EUR count: {len(eur_indices)}"

    # Map positions -> list of (variant_id, ref, alt)
    target_by_pos = {}
    for r in locus_df.itertuples():
        target_by_pos.setdefault(int(r.pos1), []).append((r.variant_id, r.ref, r.alt))

    min_pos = int(locus_df["pos1"].min())
    max_pos = int(locus_df["pos1"].max())
    chrom_str = f"chr{chrom}"

    haps = {}
    for line in tab.fetch(chrom_str, max(0, min_pos - 2), max_pos + 2):
        # Fast pos check before full split
        parts = line.split("\t", 9)
        pos = int(parts[1])
        if pos not in target_by_pos:
            continue
        v_ref = parts[3]
        v_alts = parts[4].split(",")
        fmt = parts[8].split(":")
        gt_idx = fmt.index("GT")
        matched = []
        for vid, ref, alt in target_by_pos[pos]:
            if v_ref == ref and alt in v_alts:
                matched.append((vid, v_alts.index(alt) + 1))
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
    return haps, len(eur_indices)


def compute_r2_matrix(vids: list, haps: dict):
    present = [v for v in vids if v in haps]
    if not present:
        return [], np.zeros((0, 0), dtype=np.float64)
    H = np.stack([haps[v] for v in present], axis=0).astype(np.float64)  # [N, 2*M]
    p = H.mean(axis=1, keepdims=True)  # [N, 1]
    Hc = H - p
    cov = (Hc @ Hc.T) / H.shape[1]
    var = p * (1.0 - p)
    denom = var @ var.T
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(denom > 0, (cov * cov) / denom, np.nan)
    np.fill_diagonal(r2, 1.0)
    r2 = np.clip(r2, 0.0, 1.0)
    return present, r2


def clump_locus(locus_df: pd.DataFrame, present: list, r2_mat: np.ndarray, r2_thresh: float = 0.2):
    """Greedy p-value-ordered LD clumping at r2_thresh."""
    idx_map = {v: i for i, v in enumerate(present)}
    ordered = locus_df.sort_values("p_value")["variant_id"].tolist()
    assigned = {}
    clusters = []

    for vid in ordered:
        if vid in assigned:
            continue
        cid = len(clusters) + 1
        members = [vid]
        assigned[vid] = (cid, vid, 1.0)
        if vid in idx_map:
            i = idx_map[vid]
            for other in ordered:
                if other in assigned or other not in idx_map:
                    continue
                j = idx_map[other]
                val = r2_mat[i, j]
                if np.isfinite(val) and val >= r2_thresh:
                    assigned[other] = (cid, vid, float(val))
                    members.append(other)
        clusters.append((cid, vid, members))
    return assigned, clusters


def main():
    ann_path = DATA / "annotated_significant_variants.tsv"
    df = pd.read_csv(ann_path, sep="\t")
    eur_founders = load_unrelated_eur()

    extra_rows = []
    cluster_summary = []

    for lid, g in df.groupby("locus_id", sort=True):
        chrom = int(g["chrom"].iloc[0])
        print(f"Processing {lid} (chr{chrom}, n={len(g)})...")
        haps, n_eur = extract_haplotypes_for_locus(chrom, g, eur_founders)
        vids = g.sort_values("p_value")["variant_id"].tolist()
        present, r2_mat = compute_r2_matrix(vids, haps)

        # Save pairwise r2 matrix for multi-variant loci
        if len(present) > 0:
            np.savez_compressed(
                LD_DIR / f"{lid}_eur_r2.npz",
                variant_ids=np.array(present),
                r2=r2_mat.astype(np.float32),
                n_eur_founders=n_eur,
            )

        assigned_02, clusters_02 = clump_locus(g, present, r2_mat, r2_thresh=0.2)
        assigned_05, _ = clump_locus(g, present, r2_mat, r2_thresh=0.5)
        assigned_08, _ = clump_locus(g, present, r2_mat, r2_thresh=0.8)

        idx_map = {v: i for i, v in enumerate(present)}
        lead_vid = vids[0]
        lead_idx = idx_map.get(lead_vid)

        cluster_sizes_02 = {cid: len(m) for cid, _, m in clusters_02}
        for r in g.itertuples():
            vid = r.variant_id
            in_1kg = vid in haps
            eur_af = float(haps[vid].mean()) if in_1kg else np.nan
            r2_locus_lead = (
                float(r2_mat[idx_map[vid], lead_idx])
                if (in_1kg and lead_idx is not None)
                else np.nan
            )
            c02, lead02, r2_02 = assigned_02[vid]
            c05, lead05, r2_05 = assigned_05[vid]
            c08, lead08, r2_08 = assigned_08[vid]
            # Count high-LD partners in locus (r2 >= 0.8 and r2 >= 0.5)
            if in_1kg:
                row_r2 = r2_mat[idx_map[vid]]
                n_r2_08 = int(np.nansum(row_r2 >= 0.8)) - 1
                n_r2_05 = int(np.nansum(row_r2 >= 0.5)) - 1
            else:
                n_r2_08, n_r2_05 = -1, -1

            extra_rows.append(
                dict(
                    variant_id=vid,
                    in_1kg_grch38=in_1kg,
                    eur_alt_af=eur_af,
                    r2_with_locus_lead=r2_locus_lead,
                    ld_cluster_r2_02=f"{lid}_C{c02:02d}",
                    ld_cluster_02_lead=lead02,
                    r2_with_cluster_02_lead=r2_02,
                    ld_cluster_02_size=cluster_sizes_02[c02],
                    ld_cluster_r2_05=f"{lid}_C05_{c05:02d}",
                    ld_cluster_r2_08=f"{lid}_C08_{c08:02d}",
                    n_ld_partners_r2_08=n_r2_08,
                    n_ld_partners_r2_05=n_r2_05,
                )
            )

        for cid, cl_lead, members in clusters_02:
            sub = g[g["variant_id"].isin(members)]
            lead_row = sub[sub["variant_id"] == cl_lead].iloc[0]
            genes = sorted({x for s in sub["protein_coding_overlap"].dropna() for x in str(s).split(";") if x})
            cluster_summary.append(
                dict(
                    locus_id=lid,
                    ld_cluster_r2_02=f"{lid}_C{cid:02d}",
                    chrom=chrom,
                    n_variants=len(members),
                    n_snvs=int(sub["is_snv"].sum()),
                    n_indels=int((~sub["is_snv"]).sum()),
                    lead_variant=cl_lead,
                    lead_rsid=lead_row["rsid"] if pd.notna(lead_row["rsid"]) else "",
                    lead_p=float(lead_row["p_value"]),
                    lead_beta=float(lead_row["beta"]),
                    lead_eur_af=float(haps[cl_lead].mean()) if cl_lead in haps else np.nan,
                    lead_consequence=lead_row["most_severe_consequence"],
                    protein_coding_genes=";".join(genes),
                )
            )
        print(
            f"  -> {len(present)}/{len(g)} matched in 1000G GRCh38 ({n_eur} unrelated EUR); "
            f"{len(clusters_02)} independent LD clusters (r2>=0.2)."
        )

    extra_df = pd.DataFrame(extra_rows)
    merged = df.merge(extra_df, on="variant_id", how="left")
    merged.to_csv(DATA / "variants_annotated_ld.tsv", sep="\t", index=False)

    csum = pd.DataFrame(cluster_summary).sort_values(["chrom", "lead_p"])
    csum.to_csv(DATA / "ld_clusters_summary.tsv", sep="\t", index=False)

    print("\n=== INDEPENDENT LD CLUSTERS (r2 >= 0.2) SUMMARY ===")
    print(
        csum[
            ["ld_cluster_r2_02", "n_variants", "n_snvs", "lead_rsid", "lead_p", "lead_eur_af", "lead_consequence", "protein_coding_genes"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
