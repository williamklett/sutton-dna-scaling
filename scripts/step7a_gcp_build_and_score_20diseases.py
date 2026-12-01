"""Step 7A (GCP Spot g4-standard-48): 20-Disease Tight-LD GWAS Replication Pipeline.

Strictly Chromosome-Disjoint (Even Chromosomes Only, Non-HLA, Zero Huntington's)
& Zero-Leakage Replication of Evo 2 20B blocks.19 65K Human SAE Fine-Mapping.

Phase 1 (CPU, ~10 min on 48 vCPU):
  1. Download GENCODE v44 basic GRCh38 GTF + 11 even-chr 1000G high-coverage .tbi indices.
  2. Download & stream-parse 20 diverse European clinical disease GWAS from EBI Harmonised FTP.
  3. Select up to 3 independent tight-LD even-chr non-HLA loci per disease (prioritizing
     non-circular Open Targets Gold-Standard causal-gene loci first, purely by GWAS p-value
     and OT annotation — ZERO look at SAE/CADD/PhyloP!).
  4. Build exact allele-oriented SIGNED 1000G EUR LD matrices R via pysam + enforce hard
     allele-orientation gate (strong-LD |R|>0.8 sign agreement >= 0.95) & tight-LD gate
     (>= 10 polymorphic EUR SNVs and >= 2 LD-tied partners with r^2 >= 0.5 to lead).
  5. Annotate all unique SNVs with GENCODE v44 protein-coding genes/consequences,
     CADD v1.7 GRCh38, and UCSC PhyloP-447way.
  6. Sync Phase 1 bundle to GCS immediately.

Phase 2 (GPU, ~60 min on RTX PRO 6000 96 GB):
  1. Pull frozen Evo 2 20B blocks.19 61M SAE checkpoint from GCS.
  2. Score all unique SNVs across all 20 diseases with exact 2,049 bp bidirectional forward+revcomp
     Evo 2 20B blocks.19 activations (bit-identical to Step 6E Stages 4-6).
  3. Upload sparse CSR outputs + STEP7_DONE marker to GCS.
"""

import argparse
import bisect
import concurrent.futures
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import stats

EVEN_CHROMS_INT = {2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22}
EVEN_CHROMS_STR = [f"chr{c}" for c in sorted(EVEN_CHROMS_INT)]
HLA_START, HLA_END = 25_000_000, 36_000_000
HTT_START, HTT_END = 2_500_000, 4_000_000  # exclude HD HTT locus just in case

VCF_TMPL = (
    "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/"
    "1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/"
    "1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"
)
GENCODE_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_44/"
    "gencode.v44.basic.annotation.gtf.gz"
)

# 20 diverse, verified-live, full-genome European clinical disease GWAS (+ 2 fallbacks)
# Organ axis is biologically pre-registered strictly from disease physiology BEFORE any scoring!
DISEASE_ROSTER = [
    # (disease_id, gcst_id, organ_axis, system, default_n, ot_keywords, efo_ids)
    ("Type_2_Diabetes",     "GCST006867",   "pancreas_metab", "Metabolic",      659316, ["type ii diabetes", "type 2 diabetes"], ["EFO_0001360"]),
    ("Coronary_Artery_Dis", "GCST005194",   "vascular_heart", "Cardiovascular", 296525, ["coronary artery", "myocardial infarction"], ["EFO_0001645", "EFO_0000378"]),
    ("Breast_Cancer",       "GCST004988",   "bone_stromal",   "Oncology",       139274, ["breast carcinoma", "breast cancer"], ["EFO_0000305"]),
    ("Prostate_Cancer",     "GCST006085",   "kidney",         "Oncology",       140254, ["prostate carcinoma", "prostate cancer"], ["EFO_0001663"]),
    ("Hypertension",        "GCST90038604", "vascular_heart", "Cardiovascular", 484598, ["hypertension", "systolic blood pressure", "diastolic blood pressure"], ["EFO_0000537"]),
    ("Type_1_Diabetes",     "GCST90014023", "lymphoid",       "Autoimmune",     520580, ["insulin-dependent diabetes", "type 1 diabetes", "type i diabetes"], ["EFO_0001359"]),
    ("Crohns_Disease",      "GCST004132",   "myeloid",        "Autoimmune",      40266, ["crohn"], ["EFO_0000384"]),
    ("Ulcerative_Colitis",  "GCST004133",   "myeloid",        "Autoimmune",      45975, ["ulcerative colitis"], ["EFO_0000729"]),
    ("Rheumatoid_Arthritis","GCST002318",   "lymphoid",       "Autoimmune",      80799, ["rheumatoid arthritis"], ["EFO_0000685"]),
    ("Parkinsons_Disease",  "GCST009325",   "brain",          "Neurologic",     482730, ["parkinson"], ["EFO_0002508"]),
    ("Alzheimers_Disease",  "GCST90027158", "brain",          "Neurologic",     487511, ["alzheimer"], ["EFO_0000249", "MONDO_0004975"]),
    ("Major_Depression",    "GCST006477",   "brain",          "Psychiatric",    361398, ["depress"], ["EFO_0003761"]),
    ("Bipolar_Disorder",    "GCST90016604", "brain",          "Psychiatric",    413466, ["bipolar"], ["EFO_0000289"]),
    ("Migraine",            "GCST90038646", "brain",          "Neurologic",     484598, ["migraine"], ["EFO_0003821"]),
    ("Lupus_SLE",           "GCST003156",   "lymphoid",       "Autoimmune",      23210, ["lupus"], ["EFO_0002690"]),
    ("Asthma_Allergy",      "GCST005038",   "lymphoid",       "Autoimmune",     360838, ["asthma", "allergy", "allergic"], ["EFO_0000270", "EFO_0003785"]),
    ("Atrial_Fibrillation", "GCST006414",   "vascular_heart", "Cardiovascular", 1030836,["atrial fibrillation"], ["EFO_0000275"]),
    ("Ischemic_Stroke",     "GCST005843",   "vascular_heart", "Cardiovascular", 521612, ["stroke"], ["EFO_0000712", "HP_0002140"]),
    ("Osteoarthritis_Hip",  "GCST007091",   "bone_stromal",   "Musculoskeletal",393873, ["osteoarthritis"], ["EFO_0002506", "EFO_1000786"]),
    ("Gout_Urate",          "GCST001791",   "kidney",         "Metabolic",      110347, ["uric acid", "urate", "gout"], ["EFO_0004274", "EFO_0004530"]),
]

FALLBACK_ROSTER = [
    ("Multiple_Sclerosis",  "GCST005531",   "lymphoid",       "Autoimmune",      38582, ["multiple sclerosis"], ["EFO_0003885"]),
    ("Psoriasis",           "GCST005527",   "lymphoid",       "Autoimmune",      33394, ["psoriasis"], ["EFO_0000676"]),
]


def load_ebi_url_map(index_path: Path) -> dict:
    url_map = {}
    with open(index_path) as f:
        for line in f:
            p = line.strip()
            if not p or not p.endswith(".h.tsv.gz"):
                continue
            parts = p.split("/")
            if len(parts) >= 3 and parts[2].startswith("GCST"):
                url_map[parts[2]] = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/" + p.lstrip("./")
    return url_map


def load_open_targets_gs(ot_tsv_path: Path, ot_json_path: Path) -> pd.DataFrame:
    """Load unified even-chr non-HLA Open Targets Gold Standards from TSV + JSON."""
    rows = []
    if ot_tsv_path.exists():
        ot = pd.read_csv(ot_tsv_path, sep="\t", dtype=str)
        for _, r in ot.iterrows():
            try:
                ch = int(float(r["sentinel_variant.locus_GRCh38.chromosome"]))
                pos = int(float(r["sentinel_variant.locus_GRCh38.position"]))
            except Exception:
                continue
            if ch not in EVEN_CHROMS_INT:
                continue
            if ch == 6 and HLA_START <= pos <= HLA_END:
                continue
            ensg = str(r.get("gold_standard_info.gene_id", "")).split(".")[0].strip()
            if not ensg.startswith("ENSG"):
                continue
            rows.append({
                "source": "ot_tsv",
                "gcst": str(r.get("association_info.gwas_catalog_id", "")).strip(),
                "chrom": ch,
                "pos": pos,
                "ensg": ensg,
                "confidence": str(r.get("gold_standard_info.highest_confidence", "Medium")),
                "trait_text": (
                    str(r.get("trait_info.standard_trait_name", "")) + " " +
                    str(r.get("trait_info.reported_trait_name", ""))
                ).lower(),
                "efos": str(r.get("trait_info.ontology", "")),
                "evidence_class": str(r.get("gold_standard_info.evidence.class", "")),
            })

    if ot_json_path.exists():
        txt = ot_json_path.read_text().strip()
        items = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
        for it in items:
            loc = (it.get("sentinel_variant") or {}).get("locus_GRCh38") or {}
            try:
                ch = int(loc["chromosome"])
                pos = int(loc["position"])
            except Exception:
                continue
            if ch not in EVEN_CHROMS_INT:
                continue
            if ch == 6 and HLA_START <= pos <= HLA_END:
                continue
            gs = it.get("gold_standard_info") or {}
            ensg = str(gs.get("gene_id", "")).split(".")[0].strip()
            if not ensg.startswith("ENSG"):
                continue
            otg_id = str((it.get("association_info") or {}).get("otg_id", ""))
            m = re.search(r"(GCST\d+)", otg_id)
            gcst = m.group(1) if m else ""
            efos = (it.get("trait_info") or {}).get("ontology") or []
            if isinstance(efos, list):
                efo_s = "|".join(str(x) for x in efos)
            else:
                efo_s = str(efos)
            rows.append({
                "source": "ot_json23",
                "gcst": gcst,
                "chrom": ch,
                "pos": pos,
                "ensg": ensg,
                "confidence": str(gs.get("highest_confidence", "Medium")),
                "trait_text": "",
                "efos": efo_s,
                "evidence_class": str((it.get("metadata") or {}).get("set_label", "ot_platform")),
            })
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.drop_duplicates(subset=["chrom", "pos", "ensg", "gcst", "efos"]).reset_index(drop=True)
    print(f"[ot] Loaded {len(df)} even-chr non-HLA Open Targets gold-standard entries ({df['ensg'].nunique()} unique genes)", flush=True)
    return df


def match_disease_ot_gs(ot_df: pd.DataFrame, gcst_id: str, keywords: list, efo_ids: list) -> pd.DataFrame:
    """Return OT gold-standard entries matching this disease (exact study OR same disease EFO/name)."""
    if len(ot_df) == 0:
        return ot_df
    m_exact = ot_df["gcst"] == gcst_id
    m_kw = ot_df["trait_text"].apply(lambda s: any(k in s for k in keywords))
    m_efo = ot_df["efos"].apply(lambda s: any(e in s for e in efo_ids))
    sub = ot_df[m_exact | m_kw | m_efo].copy()
    sub["ot_match_type"] = np.where(m_exact[sub.index], "exact_study", "same_disease_efo")
    # Deduplicate by (chrom, ensg), keeping exact_study first
    sub = sub.sort_values(["ot_match_type", "confidence"]).drop_duplicates(subset=["chrom", "ensg"], keep="first")
    return sub.reset_index(drop=True)


def download_if_missing(url: str, dst: Path, min_bytes: int = 1000):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    cmd = ["curl", "-fsSL", "--retry", "4", "--retry-delay", "3", "-o", str(tmp), url]
    subprocess.run(cmd, check=True)
    tmp.rename(dst)


def build_gencode_index(gtf_path: Path) -> dict:
    """Parse GENCODE v44 basic GTF into per-even-chrom protein-coding gene & exon/UTR indices."""
    download_if_missing(GENCODE_URL, gtf_path, min_bytes=10_000_000)
    t0 = time.time()
    genes = {c: [] for c in EVEN_CHROMS_INT}   # (start, end, strand, tss, ensg, symbol)
    cds = {c: [] for c in EVEN_CHROMS_INT}     # (start, end, ensg)
    utrs = {c: [] for c in EVEN_CHROMS_INT}    # (start, end, ensg)
    exons = {c: [] for c in EVEN_CHROMS_INT}   # (start, end, ensg)
    ensg_to_sym = {}

    rx_gid = re.compile(r'gene_id "([^"]+)"')
    rx_gnm = re.compile(r'gene_name "([^"]+)"')
    rx_gtp = re.compile(r'gene_type "([^"]+)"')

    proc = subprocess.Popen(["gzip", "-dc", str(gtf_path)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    for line in proc.stdout:
        if not line or line[0] == "#":
            continue
        parts = line.split("\t", 8)
        ch_s = parts[0]
        if not ch_s.startswith("chr"):
            continue
        try:
            ch = int(ch_s[3:])
        except ValueError:
            continue
        if ch not in EVEN_CHROMS_INT:
            continue
        ftype = parts[2]
        if ftype not in ("gene", "CDS", "UTR", "exon"):
            continue
        attr = parts[8]
        mt = rx_gtp.search(attr)
        if not mt or mt.group(1) != "protein_coding":
            continue
        mg = rx_gid.search(attr)
        if not mg:
            continue
        ensg = mg.group(1).split(".")[0]
        st, en = int(parts[3]), int(parts[4])
        strand = parts[6]
        if ftype == "gene":
            mn = rx_gnm.search(attr)
            sym = mn.group(1) if mn else ensg
            tss = st if strand == "+" else en
            genes[ch].append((st, en, strand, tss, ensg, sym))
            ensg_to_sym[ensg] = sym
        elif ftype == "CDS":
            cds[ch].append((st, en, ensg))
        elif ftype == "UTR":
            utrs[ch].append((st, en, ensg))
        elif ftype == "exon":
            exons[ch].append((st, en, ensg))
    proc.wait()

    cds_starts = {}
    utrs_starts = {}
    exons_starts = {}
    for ch in EVEN_CHROMS_INT:
        genes[ch].sort(key=lambda x: x[0])
        cds[ch].sort(key=lambda x: x[0])
        utrs[ch].sort(key=lambda x: x[0])
        exons[ch].sort(key=lambda x: x[0])
        cds_starts[ch] = [x[0] for x in cds[ch]]
        utrs_starts[ch] = [x[0] for x in utrs[ch]]
        exons_starts[ch] = [x[0] for x in exons[ch]]

    n_genes = sum(len(v) for v in genes.values())
    print(f"[gencode] Parsed {n_genes} even-chr protein-coding genes in {time.time()-t0:.1f}s", flush=True)
    return {
        "genes": genes, "cds": cds, "utrs": utrs, "exons": exons,
        "cds_starts": cds_starts, "utrs_starts": utrs_starts, "exons_starts": exons_starts,
        "ensg_to_sym": ensg_to_sym,
    }


def annotate_snv_gencode(chrom: int, pos1: int, gidx: dict) -> dict:
    """Fast exact GENCODE v44 protein-coding gene & consequence annotation for a single SNV."""
    glist = gidx["genes"][chrom]
    best_dist = 10**12
    best_tss_dist = 10**12
    nearest_gene = ""
    nearest_ensg = ""
    overlap_syms = []
    overlap_ensgs = []

    # Check overlapping genes & nearest TSS/gene body
    for st, en, strand, tss, ensg, sym in glist:
        if st > pos1 + 1_000_000:
            break
        if en < pos1 - 1_000_000:
            continue
        if st <= pos1 <= en:
            overlap_syms.append(sym)
            overlap_ensgs.append(ensg)
            d_body = 0
        else:
            d_body = min(abs(pos1 - st), abs(pos1 - en))
        d_tss = abs(pos1 - tss)
        # Rank nearest gene by body distance first, then TSS distance
        if (d_body < best_dist) or (d_body == best_dist and d_tss < best_tss_dist):
            best_dist = d_body
            best_tss_dist = d_tss
            nearest_gene = sym
            nearest_ensg = ensg

    # Fallback if >1Mb from any protein-coding gene
    if not nearest_ensg:
        for st, en, strand, tss, ensg, sym in glist:
            d_body = 0 if st <= pos1 <= en else min(abs(pos1 - st), abs(pos1 - en))
            d_tss = abs(pos1 - tss)
            if (d_body < best_dist) or (d_body == best_dist and d_tss < best_tss_dist):
                best_dist = d_body
                best_tss_dist = d_tss
                nearest_gene = sym
                nearest_ensg = ensg

    # Consequence hierarchy: cds_exon > splice_20bp > utr_5_3 > promoter_2kb > intronic > intergenic
    def _in_intervals(iv_list, starts, pad=0):
        idx = bisect.bisect_right(starts, pos1 + pad)
        for k in range(max(0, idx - 80), idx):
            st, en, _ = iv_list[k]
            if st - pad <= pos1 <= en + pad:
                return True
        return False

    def _near_exon_boundary(iv_list, starts, pad=20):
        idx = bisect.bisect_right(starts, pos1 + pad)
        for k in range(max(0, idx - 80), idx):
            st, en, _ = iv_list[k]
            if (st - pad <= pos1 <= st + 3) or (en - 3 <= pos1 <= en + pad):
                return True
        return False

    if _in_intervals(gidx["cds"][chrom], gidx["cds_starts"][chrom], 0):
        csq = "cds_exon"
    elif _near_exon_boundary(gidx["exons"][chrom], gidx["exons_starts"][chrom], 20):
        csq = "splice_20bp"
    elif _in_intervals(gidx["utrs"][chrom], gidx["utrs_starts"][chrom], 0):
        csq = "utr_5_3"
    elif best_tss_dist <= 2000:
        csq = "promoter_2kb"
    elif overlap_ensgs:
        csq = "intronic"
    else:
        csq = "intergenic"

    return {
        "nearest_gene": nearest_gene,
        "nearest_ensg": nearest_ensg,
        "overlapping_genes": ";".join(dict.fromkeys(overlap_syms)),
        "overlapping_ensgs": ";".join(dict.fromkeys(overlap_ensgs)),
        "body_dist": int(best_dist),
        "tss_dist": int(best_tss_dist),
        "consequence_gencode": csq,
    }


def _safe_float(s: str):
    if not s or s == "NA" or s == "nan" or s == "NaN" or s == ".":
        return math.nan
    try:
        v = float(s)
        return v if math.isfinite(v) else math.nan
    except Exception:
        return math.nan


def parse_gwas_even_sig(gz_path: Path, disease_id: str, default_n: int, p_keep: float = 1e-2) -> pd.DataFrame:
    """Fast streaming parse of an EBI harmonised .h.tsv.gz keeping even-chr non-HLA biallelic SNVs with p < p_keep."""
    t0 = time.time()
    proc = subprocess.Popen(["gzip", "-dc", str(gz_path)], stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    hdr_line = proc.stdout.readline()
    if not hdr_line:
        proc.wait()
        return pd.DataFrame()
    hdr = hdr_line.rstrip("\r\n").split("\t")
    col = {h: i for i, h in enumerate(hdr)}

    # Detect EBI v1 (hm_chrom/hm_pos) vs EBI v2 (chromosome/base_pair_location)
    use_hm = ("hm_chrom" in col) and ("hm_pos" in col) and ("hm_effect_allele" in col) and ("hm_other_allele" in col)
    i_chr = col["hm_chrom"] if use_hm else col["chromosome"]
    i_pos = col["hm_pos"] if use_hm else col["base_pair_location"]
    i_ea  = col["hm_effect_allele"] if use_hm else col["effect_allele"]
    i_oa  = col["hm_other_allele"] if use_hm else col["other_allele"]
    i_raw_ea = col.get("effect_allele", -1)
    i_rs  = col.get("hm_rsid", col.get("rsid", col.get("variant_id", -1)))
    i_hb  = col.get("hm_beta", -1) if use_hm else -1
    i_b   = col.get("beta", -1)
    i_se  = col.get("standard_error", -1)
    i_hor = col.get("hm_odds_ratio", -1) if use_hm else -1
    i_or  = col.get("odds_ratio", -1)
    i_z   = col.get("z", -1)
    i_p   = col.get("p_value", -1)
    i_hc  = col.get("hm_code", -1)
    i_n   = col.get("n", col.get("sample_size", -1))

    EVEN_STR = {"2", "4", "6", "8", "10", "12", "14", "16", "18", "20", "22",
                "chr2", "chr4", "chr6", "chr8", "chr10", "chr12", "chr14", "chr16", "chr18", "chr20", "chr22"}
    BASES = {"A", "C", "G", "T"}
    FLIP_HM_CODES = {"11", "13", "3", "4", "6"}  # EBI harmoniser codes where effect/other allele were swapped vs raw

    rows = []
    n_total = 0
    for line in proc.stdout:
        n_total += 1
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) <= max(i_chr, i_pos, i_ea, i_oa, i_p):
            continue
        c_s = parts[i_chr]
        if c_s not in EVEN_STR:
            continue
        p_val = _safe_float(parts[i_p])
        if math.isnan(p_val) or p_val <= 0.0 or p_val > p_keep:
            # Handle exact p_value == 0.0 (extremely strong hits, e.g. APOE/TCF7L2!) via beta/se
            if not (p_val == 0.0):
                continue
        ea = parts[i_ea].upper()
        oa = parts[i_oa].upper()
        if ea not in BASES or oa not in BASES or ea == oa:
            continue
        try:
            ch = int(c_s[3:]) if c_s.startswith("chr") else int(c_s)
            pos = int(float(parts[i_pos]))
        except Exception:
            continue
        if ch == 6 and HLA_START <= pos <= HLA_END:
            continue
        if ch == 4 and HTT_START <= pos <= HTT_END:
            continue

        # Compute signed Z-score strictly oriented to (hm_)effect_allele
        z_ea = math.nan
        beta_v = _safe_float(parts[i_hb]) if i_hb >= 0 else (_safe_float(parts[i_b]) if i_b >= 0 else math.nan)
        se_v = _safe_float(parts[i_se]) if i_se >= 0 else math.nan

        if (not math.isnan(beta_v)) and (not math.isnan(se_v)) and se_v > 0:
            z_ea = beta_v / se_v
        else:
            or_v = _safe_float(parts[i_hor]) if i_hor >= 0 else (_safe_float(parts[i_or]) if i_or >= 0 else math.nan)
            if (not math.isnan(or_v)) and or_v > 0 and or_v != 1.0 and p_val >= 0:
                sgn = 1.0 if or_v > 1.0 else -1.0
                z_mag = float(stats.norm.isf(max(p_val, 1e-300) / 2.0))
                z_ea = sgn * z_mag
            elif i_z >= 0:
                zv = _safe_float(parts[i_z])
                if not math.isnan(zv):
                    hc = parts[i_hc] if i_hc >= 0 else ""
                    if use_hm and hc in FLIP_HM_CODES:
                        zv = -zv
                    elif use_hm and hc not in {"10", "12", "1", "2", "5"} and i_raw_ea >= 0:
                        # Skip ambiguous hm_code if z-only
                        continue
                    z_ea = zv
        if math.isnan(z_ea) or abs(z_ea) < 2.57 or abs(z_ea) > 120.0:
            continue
        # Recompute exact two-sided p from |z_ea| if p_val==0
        if p_val == 0.0:
            p_val = float(2.0 * stats.norm.sf(abs(z_ea)))
            if p_val == 0.0:
                p_val = 1e-300

        rsid = parts[i_rs] if (i_rs >= 0 and parts[i_rs] not in ("NA", "", ".")) else f"chr{ch}:{pos}:{oa}:{ea}"
        nv = _safe_float(parts[i_n]) if i_n >= 0 else math.nan
        n_samp = int(nv) if (not math.isnan(nv) and nv > 100) else default_n

        rows.append((ch, pos, oa, ea, z_ea, p_val, rsid, n_samp))

    proc.wait()
    df = pd.DataFrame(rows, columns=["chrom", "pos1", "oa", "ea", "z_ea", "p_value", "rsid", "n_gwas"])
    if len(df) > 0:
        # Deduplicate exact (chrom, pos1, oa, ea) keeping max |z|
        df["abs_z"] = df["z_ea"].abs()
        df = df.sort_values("abs_z", ascending=False).drop_duplicates(subset=["chrom", "pos1", "oa", "ea"], keep="first")
        df = df.sort_values(["chrom", "pos1"]).reset_index(drop=True)
    print(f"  [parse] {disease_id:22s}: scanned {n_total/1e6:.2f}M rows -> kept {len(df):6d} even-chr SNVs (p<{p_keep}) in {time.time()-t0:.1f}s", flush=True)
    return df


def load_unrelated_eur(ped_path: Path) -> set:
    ped = pd.read_csv(ped_path, sep=r"\s+", dtype=str)
    return set(ped.loc[(ped["Superpopulation"] == "EUR") & (ped["FatherID"] == "0") & (ped["MotherID"] == "0"), "SampleID"])


def build_signed_eur_ld(chrom: int, loc_df: pd.DataFrame, tbi_dir: Path, eur_founders: set):
    """Exact diploid signed 1000G EUR LD matrix R + ALT-oriented z_alt (mirrors step4d_build_signed_ld.py)."""
    import pysam

    vcf_url = VCF_TMPL.format(chrom=chrom)
    tbi_path = tbi_dir / f"chr{chrom}.vcf.gz.tbi"

    for attempt in range(3):
        try:
            tab = pysam.TabixFile(vcf_url, index=str(tbi_path))
            sample_line = next(h for h in tab.header if h.startswith("#CHROM"))
            sample_names = sample_line.split("\t")[9:]
            eur_indices = [i for i, s in enumerate(sample_names) if s in eur_founders]

            target_by_pos = {}
            for r in loc_df.itertuples():
                target_by_pos.setdefault(int(r.pos1), []).append((r.Index, str(r.oa).upper(), str(r.ea).upper(), float(r.z_ea)))

            min_pos, max_pos = int(loc_df["pos1"].min()), int(loc_df["pos1"].max())
            haps = {}       # row_idx -> (hap_vec, v_ref, v_alt, z_alt)
            for line in tab.fetch(f"chr{chrom}", max(0, min_pos - 2), max_pos + 2):
                parts = line.split("\t", 9)
                pos = int(parts[1])
                if pos not in target_by_pos:
                    continue
                v_ref = parts[3].upper()
                v_alts = [a.upper() for a in parts[4].split(",")]
                gt_idx = parts[8].split(":").index("GT")
                matched = []
                for ridx, oa, ea, z_ea in target_by_pos[pos]:
                    if v_ref == oa and ea in v_alts:
                        matched.append((ridx, v_alts.index(ea) + 1, v_ref, ea, +z_ea))
                    elif v_ref == ea and oa in v_alts:
                        matched.append((ridx, v_alts.index(oa) + 1, v_ref, oa, -z_ea))
                if not matched:
                    continue
                samples_fields = parts[9].split("\t")
                for ridx, alt_code, ref_b, alt_b, z_alt in matched:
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
                        af = float(vals.mean())
                        if 0.005 <= af <= 0.995:  # polymorphic in 1000G EUR (MAF >= 0.5%)
                            haps[ridx] = (vals, ref_b, alt_b, z_alt, af)
            tab.close()
            break
        except Exception as e:
            if attempt == 2:
                print(f"    [ld][warn] pysam failed chr{chrom}:{loc_df['pos1'].min()}: {e}", flush=True)
                return None
            time.sleep(2 * (attempt + 1))

    kept_idx = [ridx for ridx in loc_df.index if ridx in haps]
    if len(kept_idx) < 10:
        return None

    H = np.stack([haps[i][0] for i in kept_idx], axis=0).astype(np.float64)
    G = H[:, 0::2] + H[:, 1::2]  # [N, M] diploid {0,1,2}
    Gc = G - G.mean(axis=1, keepdims=True)
    sd = np.sqrt((Gc ** 2).mean(axis=1, keepdims=True))
    # Drop zero-sd diploid rows if any
    good = (sd[:, 0] > 1e-12)
    if good.sum() < 10:
        return None
    kept_idx = [kept_idx[i] for i in range(len(kept_idx)) if good[i]]
    Gc = Gc[good]
    sd = sd[good]
    R = (Gc @ Gc.T) / (G.shape[1] * (sd @ sd.T))
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    R = np.clip(R, -1.0, 1.0)

    z_alt = np.array([haps[i][3] for i in kept_idx], dtype=np.float64)
    af_eur = np.array([haps[i][4] for i in kept_idx], dtype=np.float64)
    refs = [haps[i][1] for i in kept_idx]
    alts = [haps[i][2] for i in kept_idx]

    # Check allele-orientation sign consistency on strong-LD pairs (|R| > 0.8 and both |z| >= 2.5)
    iu = np.triu_indices(len(kept_idx), k=1)
    strong = (np.abs(R[iu]) > 0.8) & (np.abs(z_alt[iu[0]]) >= 2.5) & (np.abs(z_alt[iu[1]]) >= 2.5)
    if strong.sum() >= 3:
        agree = float(((z_alt[iu[0]][strong] * z_alt[iu[1]][strong] * R[iu][strong]) > 0).mean())
    else:
        agree = 1.0

    # Check tight-LD condition: >= 2 other SNVs with r^2 >= 0.5 to lead
    lead_i = int(np.argmax(np.abs(z_alt)))
    r2_lead = R[lead_i] ** 2
    n_r2_05 = int((r2_lead >= 0.5).sum()) - 1

    return {
        "kept_idx": kept_idx,
        "refs": refs,
        "alts": alts,
        "z_alt": z_alt,
        "af_eur": af_eur,
        "R": R,
        "agree": agree,
        "n_strong_pairs": int(strong.sum()),
        "n_r2_05": n_r2_05,
        "lead_abs_z": float(np.abs(z_alt[lead_i])),
        "n_eur": len(eur_indices),
    }


def select_disease_loci(
    disease_id: str,
    gcst_id: str,
    organ_axis: str,
    system: str,
    default_n: int,
    df_sig: pd.DataFrame,
    ot_dis: pd.DataFrame,
    tbi_dir: Path,
    eur_founders: set,
    gidx: dict,
    max_loci: int = 3,
    max_snps_per_locus: int = 58,
) -> list:
    """Select up to max_loci clean, tight-LD, verified-LD even-chr loci for one disease."""
    if len(df_sig) == 0:
        return []

    # Candidate peaks: p < 5e-8 (|z| >= 5.4513), fallback to p < 1e-6 (|z| >= 4.89) if needed
    peaks_all = df_sig[df_sig["abs_z"] >= 5.4513].sort_values("abs_z", ascending=False)
    if len(peaks_all) < 3:
        peaks_all = df_sig[df_sig["abs_z"] >= 4.89].sort_values("abs_z", ascending=False)
    if len(peaks_all) == 0:
        return []

    # Greedy 1 Mb clumping (lead SNPs >= 1 Mb apart)
    clumped = []
    for r in peaks_all.itertuples():
        if any(r.chrom == c.chrom and abs(r.pos1 - c.pos1) < 1_000_000 for c in clumped):
            continue
        clumped.append(r)
        if len(clumped) >= 25:
            break

    # Tag which candidate peaks overlap an Open Targets gold-standard sentinel (±250 kb)
    ot_by_chr = {}
    for orow in ot_dis.itertuples():
        ot_by_chr.setdefault(int(orow.chrom), []).append(orow)

    scored_cands = []
    for peak in clumped:
        ot_hits = []
        for orow in ot_by_chr.get(int(peak.chrom), []):
            if abs(int(peak.pos1) - int(orow.pos)) <= 250_000:
                ot_hits.append(orow)
        # Priority: (has_exact_ot, has_any_ot, abs_z) — ZERO look at any variant predictor!
        has_exact = int(any(h.ot_match_type == "exact_study" for h in ot_hits))
        has_ot = int(len(ot_hits) > 0)
        scored_cands.append((has_exact, has_ot, float(peak.abs_z), peak, ot_hits))

    scored_cands.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

    verified = []
    for has_exact, has_ot, peak_z, peak, ot_hits in scored_cands:
        if len(verified) >= max_loci:
            break
        win = df_sig[
            (df_sig["chrom"] == peak.chrom)
            & (df_sig["pos1"] >= peak.pos1 - 250_000)
            & (df_sig["pos1"] <= peak.pos1 + 250_000)
            & (df_sig["abs_z"] >= 3.29)  # p < 1e-3
        ].copy()
        if len(win) < 10:
            continue
        # Require tight-LD cluster: at least 3 SNVs with |z| >= 0.65 * |z_lead|
        if int((win["abs_z"] >= 0.65 * peak_z).sum()) < 3:
            continue

        # Sort by |z| desc and keep top max_snps_per_locus (always keep lead + tight-LD partners)
        win = win.sort_values("abs_z", ascending=False).head(max_snps_per_locus).sort_values("pos1").reset_index(drop=True)

        ld = build_signed_eur_ld(int(peak.chrom), win, tbi_dir, eur_founders)
        if ld is None:
            continue
        if ld["agree"] < 0.95:
            print(f"    [reject-sign] {disease_id} chr{peak.chrom}:{peak.pos1} agree={ld['agree']:.3f} (pairs={ld['n_strong_pairs']})", flush=True)
            continue
        if ld["n_r2_05"] < 2:
            print(f"    [reject-notightld] {disease_id} chr{peak.chrom}:{peak.pos1} n_r2_05={ld['n_r2_05']}", flush=True)
            continue
        if ld["lead_abs_z"] < 4.89:
            continue

        sub = win.loc[ld["kept_idx"]].copy().reset_index(drop=True)
        sub["ref"] = ld["refs"]
        sub["alt"] = ld["alts"]
        sub["z_alt"] = ld["z_alt"]
        sub["af_eur"] = ld["af_eur"]
        sub["variant_id"] = [f"chr{int(r.chrom)}:{int(r.pos1)}:{r.ref}:{r.alt}" for r in sub.itertuples()]

        ot_ensgs = sorted({h.ensg for h in ot_hits})
        ot_syms = [gidx["ensg_to_sym"].get(e, e) for e in ot_ensgs]
        ot_mtype = "exact_study" if has_exact else ("same_disease_efo" if has_ot else "none")
        loc_num = len(verified) + 1
        locus_id = f"{disease_id}_L{loc_num}_chr{int(peak.chrom)}_{int(peak.pos1)//1000}k"

        verified.append({
            "locus_id": locus_id,
            "disease": disease_id,
            "gcst_id": gcst_id,
            "organ_axis": organ_axis,
            "system": system,
            "chrom": int(peak.chrom),
            "lead_pos1": int(peak.pos1),
            "lead_abs_z": ld["lead_abs_z"],
            "n_snps": len(sub),
            "n_r2_05": ld["n_r2_05"],
            "sign_agree": ld["agree"],
            "n_strong_pairs": ld["n_strong_pairs"],
            "n_gwas": int(np.median(sub["n_gwas"].values)),
            "n_eur": ld["n_eur"],
            "ot_match_type": ot_mtype,
            "ot_gold_ensgs": ";".join(ot_ensgs),
            "ot_gold_genes": ";".join(ot_syms),
            "snps_df": sub,
            "R": ld["R"],
            "z_alt": ld["z_alt"],
            "af_eur": ld["af_eur"],
        })
        print(
            f"    [KEEP] {locus_id:42s} | n={len(sub):2d} | r2>=0.5:{ld['n_r2_05']:2d} | "
            f"|z|={ld['lead_abs_z']:5.1f} | sign={ld['agree']:.3f} | OT={ot_mtype}:{','.join(ot_syms)}",
            flush=True,
        )

    return verified


def fetch_cadd_v17_fast(df_u: pd.DataFrame, max_workers: int = 12) -> pd.DataFrame:
    """Fast pooled-session CADD v1.7 GRCh38 API fetcher for unique SNVs."""
    keys = sorted({(str(r.chrom).replace("chr", ""), int(r.pos1)) for r in df_u.itertuples()})
    print(f"[cadd] Fetching CADD v1.7 GRCh38 for {len(keys)} unique positions ({max_workers} workers)...", flush=True)
    t0 = time.time()

    # Split keys across workers so each worker reuses a persistent TLS requests.Session
    chunks = [keys[i::max_workers] for i in range(max_workers)]

    def _worker(sub_keys):
        sess = requests.Session()
        local = {}
        for chrom, pos1 in sub_keys:
            url = f"https://cadd.gs.washington.edu/api/v1.0/GRCh38-v1.7/{chrom}:{pos1}"
            res = {}
            for attempt in range(4):
                try:
                    r = sess.get(url, timeout=15)
                    if r.status_code == 200:
                        for row in r.json():
                            if isinstance(row, dict):
                                res[(str(row["Ref"]).upper(), str(row["Alt"]).upper())] = (
                                    float(row["RawScore"]),
                                    float(row["PHRED"]),
                                )
                        break
                except Exception:
                    pass
                time.sleep(0.4 * (attempt + 1))
            local[(chrom, pos1)] = res
        return local

    cache = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for part in ex.map(_worker, chunks):
            cache.update(part)

    raws, phreds = [], []
    for r in df_u.itertuples():
        k = (str(r.chrom).replace("chr", ""), int(r.pos1))
        val = cache.get(k, {}).get((str(r.ref).upper(), str(r.alt).upper()))
        raws.append(val[0] if val else np.nan)
        phreds.append(val[1] if val else np.nan)
    out = pd.DataFrame({"cadd_v17_raw": raws, "cadd_v17_phred": phreds})
    print(f"[cadd] Done in {time.time()-t0:.1f}s | coverage={out['cadd_v17_phred'].notna().sum()}/{len(df_u)}", flush=True)
    return out


def fetch_ucsc_phylop447(df_u: pd.DataFrame, max_workers: int = 8) -> np.ndarray:
    """Fetch exact 1-bp UCSC hg38 phyloP447way grouped into <=20 kb ranges."""
    by_chrom = {}
    for r in df_u.itertuples():
        ch = "chr" + str(r.chrom).replace("chr", "")
        by_chrom.setdefault(ch, set()).add(int(r.pos1))

    queries = []
    for ch, pset in sorted(by_chrom.items()):
        pts = sorted(pset)
        cur_s = cur_e = pts[0]
        for p in pts[1:]:
            if p - cur_s <= 20_000:
                cur_e = p
            else:
                queries.append((ch, cur_s - 1, cur_e))
                cur_s = cur_e = p
        queries.append((ch, cur_s - 1, cur_e))

    print(f"[phylop447] Fetching UCSC phyloP447way ({len(queries)} range queries)...", flush=True)
    t0 = time.time()

    def _one(q):
        ch, s0, e0 = q
        url = f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track=phyloP447way;chrom={ch};start={s0};end={e0}"
        need = by_chrom[ch]
        out_map = {}
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=25)
                if r.status_code == 200:
                    items = r.json().get("phyloP447way", [])
                    for it in items:
                        st, en, val = int(it["start"]), int(it["end"]), float(it["value"])
                        if en - st == 1:
                            p1 = st + 1
                            if p1 in need:
                                out_map[(ch, p1)] = val
                        else:
                            for p1 in range(st + 1, en + 1):
                                if p1 in need:
                                    out_map[(ch, p1)] = val
                    return out_map
            except Exception:
                pass
            time.sleep(0.5 * (attempt + 1))
        return out_map

    vals_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for m in ex.map(_one, queries):
            vals_map.update(m)

    arr = np.array(
        [vals_map.get(("chr" + str(r.chrom).replace("chr", ""), int(r.pos1)), np.nan) for r in df_u.itertuples()],
        dtype=np.float64,
    )
    print(f"[phylop447] Done in {time.time()-t0:.1f}s | coverage={np.isfinite(arr).sum()}/{len(arr)}", flush=True)
    return arr


def gcs_cp(src: str, dst: str):
    r = subprocess.run(f"gcloud storage cp {src} {dst}", shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[gcs][warn] failed: {src} -> {dst}: {r.stderr[-250:]}", flush=True)
        return False
    return True


def run_phase1(work_dir: Path, out_dir: Path, bucket_prefix: str):
    done_flag = out_dir / "PHASE1_DONE"
    unique_path = out_dir / "20diseases_unique_snvs.tsv"
    if done_flag.exists() and unique_path.exists():
        print(f"[phase1] Already complete, skipping: {unique_path}", flush=True)
        return

    print("\n================ PHASE 1: 20-DISEASE LOCUS SELECTION + SIGNED EUR LD + BASELINES ================", flush=True)
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ld_dir = out_dir / "ld_matrices"
    ld_dir.mkdir(parents=True, exist_ok=True)
    tbi_dir = work_dir / "1000g_tbi"
    tbi_dir.mkdir(parents=True, exist_ok=True)
    gwas_tmp = work_dir / "gwas_tmp"
    gwas_tmp.mkdir(parents=True, exist_ok=True)

    # 1. Parallel download of 11 even-chr 1000G .tbi files + GENCODE v44 GTF
    def _dl_tbi(c):
        download_if_missing(VCF_TMPL.format(chrom=c) + ".tbi", tbi_dir / f"chr{c}.vcf.gz.tbi", min_bytes=50_000)
    with concurrent.futures.ThreadPoolExecutor(max_workers=11) as ex:
        list(ex.map(_dl_tbi, sorted(EVEN_CHROMS_INT)))
    print("[1000g] All 11 even-chr .tbi indices ready.", flush=True)

    gidx = build_gencode_index(work_dir / "gencode.v44.basic.annotation.gtf.gz")
    url_map = load_ebi_url_map(work_dir / "ebi_harmonised_list.txt")
    ot_df = load_open_targets_gs(work_dir / "ot_gwas_gold_standards.tsv", work_dir / "otg_gs_230511.json")
    eur_founders = load_unrelated_eur(work_dir / "1000g_3202_ped.txt")
    print(f"[1000g] Unrelated EUR founders: {len(eur_founders)}", flush=True)

    # 2. Download & process each disease (download in batches of 4, parse, build signed LD, clean up tmp gz)
    def _process_one_disease(spec):
        disease_id, gcst_id, organ_axis, system, default_n, ot_kws, efo_ids = spec
        url = url_map.get(gcst_id)
        if not url:
            print(f"  [MISS] {disease_id} {gcst_id} not in EBI harmonised list!", flush=True)
            return []
        gz_path = gwas_tmp / f"{disease_id}_{gcst_id}.h.tsv.gz"
        t0 = time.time()
        try:
            download_if_missing(url, gz_path, min_bytes=100_000)
            mb = gz_path.stat().st_size / 1e6
            print(f"  [dl] {disease_id:22s} ({gcst_id}): {mb:.1f} MB in {time.time()-t0:.1f}s", flush=True)
            df_sig = parse_gwas_even_sig(gz_path, disease_id, default_n, p_keep=1e-2)
            ot_dis = match_disease_ot_gs(ot_df, gcst_id, ot_kws, efo_ids)
            loci = select_disease_loci(
                disease_id, gcst_id, organ_axis, system, default_n,
                df_sig, ot_dis, tbi_dir, eur_founders, gidx,
                max_loci=3, max_snps_per_locus=58,
            )
            return loci
        except Exception as e:
            print(f"  [ERR] {disease_id} ({gcst_id}): {e}", flush=True)
            return []
        finally:
            if gz_path.exists():
                gz_path.unlink()

    all_loci = []
    # 4 parallel workers (each downloads, scans, and fetches 1000G tabix cleanly without choking EBI FTP)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_process_one_disease, spec) for spec in DISEASE_ROSTER]
        for fut in futs:
            all_loci.extend(fut.result())

    n_dis_ok = len({l["disease"] for l in all_loci})
    if n_dis_ok < 20:
        print(f"[phase1] Got {n_dis_ok}/20 diseases from primary roster; checking fallbacks...", flush=True)
        for spec in FALLBACK_ROSTER:
            if n_dis_ok >= 20:
                break
            loci_fb = _process_one_disease(spec)
            if loci_fb:
                all_loci.extend(loci_fb)
                n_dis_ok = len({l["disease"] for l in all_loci})

    assert len(all_loci) >= 20, f"Too few verified loci: {len(all_loci)}"

    # 3. Save LD matrices + locus manifest + full locus-SNV table
    manifest_rows = []
    snv_frames = []
    for loc in all_loci:
        lid = loc["locus_id"]
        sub = loc["snps_df"].copy()
        sub["locus_id"] = lid
        sub["disease"] = loc["disease"]
        sub["gcst_id"] = loc["gcst_id"]
        sub["organ_axis"] = loc["organ_axis"]
        sub["system"] = loc["system"]
        snv_frames.append(sub)

        np.savez_compressed(
            ld_dir / f"{lid}_eur_signed_r.npz",
            variant_ids=sub["variant_id"].values,
            R=loc["R"].astype(np.float64),
            z_alt=loc["z_alt"].astype(np.float64),
            af_eur=loc["af_eur"].astype(np.float64),
            n_gwas=float(loc["n_gwas"]),
            n_eur=int(loc["n_eur"]),
        )
        manifest_rows.append({k: v for k, v in loc.items() if k not in ("snps_df", "R", "z_alt", "af_eur")})

    df_manifest = pd.DataFrame(manifest_rows)
    df_all_snvs = pd.concat(snv_frames, ignore_index=True)

    # Deduplicate unique SNVs for CADD, PhyloP-447, GENCODE, and Evo 2 20B scoring
    df_u = (
        df_all_snvs[["variant_id", "chrom", "pos1", "ref", "alt", "rsid"]]
        .drop_duplicates(subset=["variant_id"])
        .sort_values(["chrom", "pos1", "ref", "alt"])
        .reset_index(drop=True)
    )
    print(
        f"\n[phase1] SELECTED {len(df_manifest)} tight-LD loci across {df_manifest['disease'].nunique()} diseases | "
        f"{len(df_all_snvs)} locus-SNV rows -> {len(df_u)} UNIQUE SNVs | "
        f"OT gold-standard loci={int((df_manifest['ot_match_type'] != 'none').sum())}",
        flush=True,
    )

    # 4. Annotate unique SNVs: GENCODE v44 + CADD v1.7 + UCSC PhyloP-447
    g_ann = [annotate_snv_gencode(int(r.chrom), int(r.pos1), gidx) for r in df_u.itertuples()]
    df_u = pd.concat([df_u, pd.DataFrame(g_ann)], axis=1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_cadd = ex.submit(fetch_cadd_v17_fast, df_u, 12)
        fut_ph = ex.submit(fetch_ucsc_phylop447, df_u, 8)
        cadd_df = fut_cadd.result()
        ph_arr = fut_ph.result()

    df_u["cadd_v17_raw"] = cadd_df["cadd_v17_raw"].values
    df_u["cadd_v17_phred"] = cadd_df["cadd_v17_phred"].values
    df_u["phyloP447way"] = ph_arr

    # Also tag whether each locus's OT gold-standard gene actually contains/maps to any candidate SNV in the locus
    snv_gene_map = df_u.set_index("variant_id")[["nearest_gene", "nearest_ensg", "overlapping_genes", "overlapping_ensgs", "tss_dist", "consequence_gencode", "cadd_v17_raw", "cadd_v17_phred", "phyloP447way"]]
    df_all_snvs = df_all_snvs.join(snv_gene_map, on="variant_id")

    df_manifest.to_csv(out_dir / "20diseases_loci_manifest.tsv", sep="\t", index=False)
    df_all_snvs.to_csv(out_dir / "20diseases_snvs_annotated.tsv", sep="\t", index=False)
    df_u.to_csv(unique_path, sep="\t", index=False)

    # Tar LD matrices for single fast GCS sync
    subprocess.run(["tar", "-czf", str(out_dir / "ld_matrices.tar.gz"), "-C", str(out_dir), "ld_matrices"], check=True)
    done_flag.write_text(f"DONE {time.ctime()} | loci={len(df_manifest)} | unique_snvs={len(df_u)}\n")

    if bucket_prefix:
        for fn in ["20diseases_loci_manifest.tsv", "20diseases_snvs_annotated.tsv", "20diseases_unique_snvs.tsv", "ld_matrices.tar.gz", "PHASE1_DONE"]:
            gcs_cp(f"'{out_dir / fn}'", f"'{bucket_prefix}/phase1/{fn}'")
        print(f"[phase1] Synced Phase 1 bundle to {bucket_prefix}/phase1/ ({time.time()-t_all:.1f}s total)", flush=True)


def run_phase2(work_dir: Path, out_dir: Path, sae_ckpt: Path, fasta_even_dir: Path, bucket_prefix: str, batch_pairs: int = 4):
    print("\n================ PHASE 2: EVO 2 20B 61M BIDIRECTIONAL 2,049 BP SCORING ================", flush=True)
    sys.path.insert(0, str(work_dir))
    import torch
    import step6c_train_evo2_20b_human_sae as s6c
    import step6e_colab_score_20b_sae as s6e

    unique_path = out_dir / "20diseases_unique_snvs.tsv"
    assert unique_path.exists(), f"Missing {unique_path}; run phase1 first!"
    df_u = pd.read_csv(unique_path, sep="\t")
    print(f"[phase2] Unique even-chr SNVs to score: {len(df_u)}", flush=True)

    # Pull frozen 61M SAE checkpoint from GCS if needed
    if not sae_ckpt.exists():
        sae_ckpt.parent.mkdir(parents=True, exist_ok=True)
        src = "gs://evo2-sae-wk-20261129-ckpts/run3_60m/sae_evo2_20b_b19_61M_infer.pt"
        print(f"[phase2] Pulling {src}...", flush=True)
        subprocess.run(f"gcloud storage cp '{src}' '{sae_ckpt}'", shell=True, check=True)

    device = torch.device("cuda:0")
    sae = s6e.InferJumpReLUSAE(sae_ckpt, device)
    model, tokenizer = s6c.load_truncated_evo2_20b(sae.target_block, sae.hook_sub, sae.mmaemu_blocks, device)
    even_fastas = s6e.load_chrom_fastas(EVEN_CHROMS_STR, fasta_even_dir)

    out_prefix = out_dir / "stage7_20b_61m_20diseases_sparse"
    s6e.score_variant_set(
        "stage7_20diseases",
        df_u,
        "pos1",
        even_fastas,
        model,
        tokenizer,
        sae,
        out_prefix,
        device,
        win_len=2049,
        batch_pairs=batch_pairs,
        bidirectional=True,
    )

    done_flag = out_dir / "STEP7_DONE"
    done_flag.write_text(f"DONE {time.ctime()} | n_unique={len(df_u)}\n")
    if bucket_prefix:
        for fn in [
            "stage7_20b_61m_20diseases_sparse.npz",
            "stage7_20b_61m_20diseases_sparse.tsv",
            "STEP7_DONE",
        ]:
            gcs_cp(f"'{out_dir / fn}'", f"'{bucket_prefix}/{fn}'")
        print(f"[phase2] Synced Phase 2 outputs + STEP7_DONE to {bucket_prefix}/", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--sae-ckpt", type=str, required=True)
    ap.add_argument("--fasta-even-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, default="gs://evo2-sae-wk-20261129-ckpts/multi_disease_20")
    ap.add_argument("--phase", type=str, default="all", choices=["phase1", "phase2", "all"])
    ap.add_argument("--batch-pairs", type=int, default=4)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)

    if args.phase in ("phase1", "all"):
        run_phase1(work_dir, out_dir, args.bucket_prefix)
    if args.phase in ("phase2", "all"):
        run_phase2(work_dir, out_dir, Path(args.sae_ckpt), Path(args.fasta_even_dir), args.bucket_prefix, args.batch_pairs)


if __name__ == "__main__":
    main()
