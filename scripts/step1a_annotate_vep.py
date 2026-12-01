"""Step 1A: Annotate all 1,023 genome-wide significant Lee 2025 HD onset variants via Ensembl VEP GRCh38."""
import json
import re
import time
from pathlib import Path
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
V1_SIG = ROOT.parent / "hd_onset_probe" / "data" / "significant_variants.tsv"
OUT_DIR = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_snp(snp: str, chrom: int, bp: int, test_allele: str, beta: float):
    m = re.fullmatch(r"chr(\d+):(\d+):([ACGT]+):([ACGT]+)", str(snp))
    if not m:
        raise ValueError(f"Bad SNP ID: {snp}")
    c, p, ref, alt = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
    assert c == int(chrom) and p == int(bp), f"Coord mismatch {snp}"
    assert test_allele in (ref, alt), f"Test allele {test_allele} not in {ref}/{alt}"
    other = alt if test_allele == ref else ref
    # Lee 2025: BETA < 0 -> TEST_ALLELE associated with earlier onset; BETA > 0 -> later onset
    if beta < 0:
        early_allele, late_allele = test_allele, other
    else:
        early_allele, late_allele = other, test_allele
    is_snv = (len(ref) == 1 and len(alt) == 1)
    return dict(
        chrom=c,
        pos1=p,
        ref=ref,
        alt=alt,
        is_snv=is_snv,
        early_allele=early_allele,
        late_allele=late_allele,
    )


def assign_loci(df: pd.DataFrame, max_gap: int = 1_000_000) -> pd.DataFrame:
    df = df.sort_values(["chrom", "pos1"]).reset_index(drop=True)
    locus_ids = []
    cur_chrom, cur_end, cur_idx = None, None, 0
    for _, r in df.iterrows():
        if cur_chrom != r["chrom"] or r["pos1"] - cur_end > max_gap:
            cur_idx += 1
            cur_chrom = r["chrom"]
        cur_end = r["pos1"]
        locus_ids.append(f"L{cur_idx:02d}_chr{int(r['chrom'])}")
    df["locus_id"] = locus_ids
    return df


def vep_query_batch(variants_str_list):
    url = "https://rest.ensembl.org/vep/human/region"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    payload = {
        "variants": variants_str_list,
        "canonical": 1,
        "hgvs": 1,
        "protein": 1,
        "numbers": 1,
        "variant_class": 1,
        "distance": 50000,
    }
    for attempt in range(5):
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code in (429, 500, 502, 503, 504):
            wait = float(resp.headers.get("Retry-After", 2 ** attempt))
            print(f"VEP status {resp.status_code}, retrying in {wait:.1f}s...")
            time.sleep(wait)
            continue
        raise RuntimeError(f"VEP HTTP {resp.status_code}: {resp.text[:400]}")
    raise RuntimeError("VEP failed after retries")


def summarize_vep_entry(entry: dict) -> dict:
    # Extract rsID & clin_sig from colocated_variants
    rsids = []
    clin_sigs = []
    for cv in entry.get("colocated_variants", []) or []:
        cid = cv.get("id", "")
        if str(cid).startswith("rs"):
            rsids.append(cid)
        for cs in cv.get("clin_sig", []) or []:
            if cs not in clin_sigs:
                clin_sigs.append(cs)

    tcs = entry.get("transcript_consequences", []) or []
    # Prefer canonical protein_coding transcript, else highest impact
    impact_rank = {"HIGH": 0, "MODERATE": 1, "LOW": 2, "MODIFIER": 3}

    def tc_key(tc):
        biotype_pri = 0 if tc.get("biotype") == "protein_coding" else 1
        imp_pri = impact_rank.get(tc.get("impact", "MODIFIER"), 4)
        canon_pri = 0 if tc.get("canonical") == 1 else 1
        # prioritize coding/splice/utr over upstream/downstream
        cons = tc.get("consequence_terms", []) or []
        non_updown = 0 if not all(c in ("upstream_gene_variant", "downstream_gene_variant") for c in cons) else 1
        return (non_updown, biotype_pri, imp_pri, canon_pri, tc.get("distance", 0) or 0)

    tcs_sorted = sorted(tcs, key=tc_key)
    best = tcs_sorted[0] if tcs_sorted else {}

    # Collect directly overlapping genes (distance is None/0, not upstream/downstream)
    overlap_genes = []
    protein_coding_overlap = []
    nearest_genes = []
    for tc in tcs_sorted:
        g = tc.get("gene_symbol")
        if not g:
            continue
        cons = tc.get("consequence_terms", []) or []
        is_updown = all(c in ("upstream_gene_variant", "downstream_gene_variant") for c in cons)
        if not is_updown:
            if g not in overlap_genes:
                overlap_genes.append(g)
            if tc.get("biotype") == "protein_coding" and g not in protein_coding_overlap:
                protein_coding_overlap.append(g)
        if g not in nearest_genes:
            nearest_genes.append(g)

    # Specifically capture any missense/coding/splice consequence across all transcripts
    coding_notes = []
    for tc in tcs_sorted:
        cons = tc.get("consequence_terms", []) or []
        if any(c in cons for c in (
            "missense_variant", "stop_gained", "stop_lost", "frameshift_variant",
            "inframe_insertion", "inframe_deletion", "splice_donor_variant",
            "splice_acceptor_variant", "splice_region_variant", "synonymous_variant",
            "3_prime_UTR_variant", "5_prime_UTR_variant",
        )):
            g = tc.get("gene_symbol") or tc.get("gene_id")
            aa = tc.get("amino_acids", "")
            ppos = tc.get("protein_start", "")
            cstr = ",".join(cons)
            note = f"{g}:{cstr}"
            if aa and ppos:
                parts = aa.split("/")
                if len(parts) == 2:
                    note += f"({parts[0]}{ppos}{parts[1]})"
            if note not in coding_notes:
                coding_notes.append(note)

    return dict(
        rsid=rsids[0] if rsids else "",
        all_rsids=";".join(rsids[:3]),
        most_severe_consequence=entry.get("most_severe_consequence", ""),
        best_impact=best.get("impact", ""),
        best_gene=best.get("gene_symbol", ""),
        best_biotype=best.get("biotype", ""),
        best_consequences=",".join(best.get("consequence_terms", []) or []),
        best_hgvsp=best.get("hgvsp", ""),
        best_amino_acids=best.get("amino_acids", ""),
        best_protein_pos=best.get("protein_start", ""),
        sift_pred=best.get("sift_prediction", ""),
        polyphen_pred=best.get("polyphen_prediction", ""),
        overlapping_genes=";".join(overlap_genes),
        protein_coding_overlap=";".join(protein_coding_overlap),
        nearby_genes_50kb=";".join(nearest_genes[:5]),
        coding_utr_splice_notes="; ".join(coding_notes[:4]),
        clin_sig=";".join(clin_sigs),
    )


def main():
    raw = pd.read_csv(V1_SIG, sep="\t")
    rows = []
    for _, r in raw.iterrows():
        info = parse_snp(r["SNP"], r["CHR"], r["BP"], r["TEST_ALLELE"], float(r["BETA"]))
        info.update(
            variant_id=r["SNP"],
            sample_size=int(r["SAMPLE_SIZE"]),
            test_allele=r["TEST_ALLELE"],
            beta=float(r["BETA"]),
            se=float(r["SE"]),
            p_value=float(r["P"]),
        )
        rows.append(info)
    df = pd.DataFrame(rows)
    df = assign_loci(df)

    # Check cache first
    vep_cache = OUT_DIR / "vep_raw_responses.json"
    if vep_cache.exists():
        vep_by_id = json.loads(vep_cache.read_text())
        print(f"Loaded {len(vep_by_id)} cached VEP annotations.")
    else:
        vep_by_id = {}
        # Format VCF-style strings for Ensembl VEP /region: "CHROM POS ID REF ALT . . ."
        vcf_lines = [
            f"{r.chrom} {r.pos1} {r.variant_id} {r.ref} {r.alt} . . ."
            for r in df.itertuples()
        ]
        batch_size = 200
        for i in range(0, len(vcf_lines), batch_size):
            batch = vcf_lines[i : i + batch_size]
            print(f"Querying Ensembl VEP batch {i // batch_size + 1} ({len(batch)} variants)...")
            res = vep_query_batch(batch)
            for entry in res:
                vid = entry.get("id") or entry.get("input", "").split()[2]
                vep_by_id[vid] = entry
            time.sleep(0.3)
        vep_cache.write_text(json.dumps(vep_by_id))
        print(f"Saved {len(vep_by_id)} VEP responses to {vep_cache}")

    # Merge VEP summaries
    ann_rows = []
    missing = 0
    for r in df.itertuples():
        entry = vep_by_id.get(r.variant_id)
        if entry is None:
            missing += 1
            ann = {}
        else:
            ann = summarize_vep_entry(entry)
        ann_rows.append(ann)

    ann_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(ann_rows)], axis=1)
    # Rank within locus by p_value
    ann_df["locus_p_rank"] = ann_df.groupby("locus_id")["p_value"].rank(method="first").astype(int)
    ann_df["global_p_rank"] = ann_df["p_value"].rank(method="first").astype(int)

    out_path = OUT_DIR / "annotated_significant_variants.tsv"
    ann_df.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {len(ann_df)} annotated variants ({missing} missing VEP) to {out_path}\n")

    # Summary by locus
    print("=== LOCUS SUMMARY ===")
    for lid, g in ann_df.groupby("locus_id"):
        lead = g.sort_values("p_value").iloc[0]
        genes = sorted({x for s in g["protein_coding_overlap"].dropna() for x in str(s).split(";") if x})
        if not genes:
            genes = sorted({x for s in g["nearby_genes_50kb"].dropna() for x in str(s).split(";") if x})
        n_snv = int(g["is_snv"].sum())
        n_indel = int((~g["is_snv"]).sum())
        print(
            f"{lid}: {g['pos1'].min():,}-{g['pos1'].max():,} | total={len(g)} (SNV={n_snv}, indel={n_indel}) "
            f"| lead={lead['rsid'] or lead['variant_id']} (P={lead['p_value']:.2e}) | genes={','.join(genes[:6])}"
        )

    print("\n=== ALL MISSENSE / HIGH-IMPACT / SPLICE / UTR VARIANTS ===")
    interesting = ann_df[
        ann_df["most_severe_consequence"].isin([
            "missense_variant", "stop_gained", "stop_lost", "frameshift_variant",
            "inframe_insertion", "inframe_deletion", "splice_donor_variant",
            "splice_acceptor_variant", "splice_region_variant",
            "3_prime_UTR_variant", "5_prime_UTR_variant", "synonymous_variant",
        ])
    ].sort_values(["locus_id", "p_value"])
    cols = ["locus_id", "variant_id", "rsid", "is_snv", "p_value", "beta", "most_severe_consequence", "coding_utr_splice_notes"]
    print(interesting[cols].to_string(index=False))


if __name__ == "__main__":
    main()
