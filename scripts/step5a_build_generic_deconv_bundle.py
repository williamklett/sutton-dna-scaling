"""Step 5a (Local, Fast Parallel): Build strictly odd-chromosome calibration bundle for Principled
Generic SAE Deconvolution (~40s total):
  1. Parallel 7-chromosome 1000G EUR AF in [0.05, 0.95] common SNP sampler (excluding ±2 Mb around ALL 14 HD loci!)
     - pool='uniform': ~950 uniformly scattered odd-chr common SNPs (100% annotation-free, >=4 kb spacing)
     - pool='panel':   ~250 common SNPs drawn from our 512 odd-chr reference windows (tagged separately)
  2. Exact base-level PhyloP-447way & PhastCons-100way arrays [512, 2049] for all 512 odd-chr reference windows.
  3. Bundles everything + HD 940 + TraitGym 2,250 + frozen theta_ref into step5_bundle.tar.gz.
"""
import concurrent.futures
import json
import tarfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
import requests

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
DATA = BASE / "data"
TBI_DIR = DATA / "1000g_tbi"
OUT_DIR = DATA / "step5_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VCF_TMPL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/1kGP_high_coverage_Illumina.chr{chrom}.filtered.SNV_INDEL_SV_phased_panel.vcf.gz"

ODD_CHROM_BOUNDS = {
    1: (2_000_000, 245_000_000),
    3: (2_000_000, 196_000_000),
    5: (2_000_000, 179_000_000),
    7: (2_000_000, 157_000_000),
    11: (2_000_000, 133_000_000),
    15: (22_000_000, 100_000_000),
    19: (2_000_000, 56_000_000),
}


def load_hd_exclusion_zones(buffer_bp: int = 2_000_000) -> dict:
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    zones = {}
    for ch, g in hd.groupby("chrom"):
        ch = int(ch)
        zones.setdefault(ch, []).append((int(g["pos1"].min()) - buffer_bp, int(g["pos1"].max()) + buffer_bp))
    return zones


def overlaps_exclusion(ch: int, pos: int, zones: dict) -> bool:
    for lo, hi in zones.get(ch, []):
        if lo <= pos <= hi:
            return True
    return False


def parse_af_eur(info_str: str) -> float:
    for field in info_str.split(";"):
        if field.startswith("AF_EUR="):
            try:
                return float(field.split("=", 1)[1].split(",")[0])
            except Exception:
                return np.nan
    return np.nan


def fetch_one_chrom(args):
    ch, lo, hi, panel_wins, excl_zones = args
    rng = np.random.default_rng(2026 + ch * 17)
    vcf_url = VCF_TMPL.format(chrom=ch)
    tbi_path = TBI_DIR / f"chr{ch}.vcf.gz.tbi"
    if not tbi_path.exists():
        return ch, [], set()
    t0 = time.time()
    tab = pysam.TabixFile(vcf_url, index=str(tbi_path))
    pset = set()
    snps = []

    # 1. Uniform pool: ~12 large 120-kb blocks (keep up to 13 SNPs >= 4kb apart per block -> ~135 SNPs in ~12 fetches!)
    u_count = 0
    target_u = 140
    attempts = 0
    while u_count < target_u and attempts < 24:
        attempts += 1
        st = int(rng.integers(lo, hi - 150_000))
        en = st + 120_000
        if overlaps_exclusion(ch, st, excl_zones) or overlaps_exclusion(ch, en, excl_zones):
            continue
        cand = []
        try:
            for line in tab.fetch(f"chr{ch}", st, en):
                parts = line.split("\t", 8)
                pos1 = int(parts[1])
                ref = parts[3].upper()
                alt = parts[4].upper()
                pset.add(pos1)
                if len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT":
                    af = parse_af_eur(parts[7])
                    if np.isfinite(af) and 0.05 <= af <= 0.95:
                        cand.append((pos1, ref, alt, af))
        except Exception:
            continue
        if not cand:
            continue
        rng.shuffle(cand)
        kept = []
        for pos1, ref, alt, af in cand:
            if len(kept) >= 13 or u_count >= target_u:
                break
            if all(abs(pos1 - p0) >= 4000 for p0 in kept):
                kept.append(pos1)
                snps.append({"chrom": str(ch), "pos1": pos1, "ref": ref, "alt": alt, "af_eur": af, "pool": "uniform"})
                u_count += 1

    # 2. Panel pool: up to 35 common SNPs from odd-chr reference panel windows (merge nearby or sample 35)
    p_wins = list(panel_wins)
    rng.shuffle(p_wins)
    p_count = 0
    target_p = 35
    for st, en in p_wins[:50]:
        if p_count >= target_p:
            break
        cand = []
        try:
            for line in tab.fetch(f"chr{ch}", max(0, st - 500), en + 500):
                parts = line.split("\t", 8)
                pos1 = int(parts[1])
                ref = parts[3].upper()
                alt = parts[4].upper()
                pset.add(pos1)
                if st <= pos1 <= en and len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT":
                    af = parse_af_eur(parts[7])
                    if np.isfinite(af) and 0.05 <= af <= 0.95:
                        cand.append((pos1, ref, alt, af))
        except Exception:
            continue
        if cand:
            pos1, ref, alt, af = cand[int(rng.integers(0, len(cand)))]
            snps.append({"chrom": str(ch), "pos1": pos1, "ref": ref, "alt": alt, "af_eur": af, "pool": "panel"})
            p_count += 1

    tab.close()
    print(f"  chr{ch:2d} done in {time.time()-t0:.1f}s: uniform={u_count}, panel={p_count}, poly_tracked={len(pset):,}", flush=True)
    return ch, snps, pset


def fetch_ucsc_window_track(args):
    idx, ch, start0, end0, track = args
    L = end0 - start0
    arr = np.full(L, np.nan, dtype=np.float32)
    url = f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track={track};chrom={ch};start={start0};end={end0}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                items = r.json().get(track, [])
                for it in items:
                    s = max(int(it["start"]) - start0, 0)
                    e = min(int(it["end"]) - start0, L)
                    if e > s:
                        arr[s:e] = float(it["value"])
                return idx, arr
        except Exception:
            pass
        time.sleep(0.3 * (attempt + 1))
    return idx, arr


def main():
    t_start = time.time()
    with open(DATA / "gpu_bundle/ref_panel_seqs.jsonl") as f:
        disc_windows = [json.loads(line) for line in f if json.loads(line).get("split") == "discovery"]
    assert len(disc_windows) == 512

    excl_zones = load_hd_exclusion_zones(buffer_bp=2_000_000)
    panel_by_ch = {}
    for r in disc_windows:
        ch_s = str(r["chromosome"]).replace("chr", "")
        if ch_s.isdigit() and int(ch_s) in ODD_CHROM_BOUNDS:
            ch = int(ch_s)
            if not overlaps_exclusion(ch, int(r["start0"]), excl_zones):
                panel_by_ch.setdefault(ch, []).append((int(r["start0"]), int(r["end0"])))

    print("Fetching 1000G odd-chr common SNPs across 7 chromosomes in parallel...", flush=True)
    tasks_ch = [(ch, lo, hi, panel_by_ch.get(ch, []), excl_zones) for ch, (lo, hi) in ODD_CHROM_BOUNDS.items()]
    all_snps = []
    poly_pos = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
        for ch, snps, pset in ex.map(fetch_one_chrom, tasks_ch):
            all_snps.extend(snps)
            poly_pos[str(ch)] = pset

    df_snps = pd.DataFrame(all_snps).drop_duplicates(subset=["chrom", "pos1"]).reset_index(drop=True)
    print(f"Collected {len(df_snps)} odd-chr common SNPs (uniform={(df_snps['pool']=='uniform').sum()}, panel={(df_snps['pool']=='panel').sum()}) in {time.time()-t_start:.1f}s", flush=True)
    df_snps.to_csv(OUT_DIR / "odd_common_snps.tsv", sep="\t", index=False)
    np.savez_compressed(
        OUT_DIR / "odd_poly_positions.npz",
        **{f"chr{k}": np.array(sorted(v), dtype=np.int32) for k, v in poly_pos.items()},
    )

    # Fetch UCSC PhyloP-447way & PhastCons-100way across 512 odd-chr reference windows
    N, L = len(disc_windows), len(disc_windows[0]["sequence"])
    phylop = np.full((N, L), np.nan, dtype=np.float32)
    phast = np.full((N, L), np.nan, dtype=np.float32)
    for track, mat in [("phyloP447way", phylop), ("phastCons100way", phast)]:
        t0 = time.time()
        tasks_u = [(i, r["chromosome"], int(r["start0"]), int(r["end0"]), track) for i, r in enumerate(disc_windows)]
        print(f"Fetching UCSC {track} for 512 odd-chr windows...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            for done, (i, arr) in enumerate(ex.map(fetch_ucsc_window_track, tasks_u), 1):
                mat[i] = arr
                if done % 128 == 0 or done == N:
                    print(f"  {track} [{done}/{N}] ({time.time()-t0:.1f}s) finite={np.isfinite(mat[:done]).mean()*100:.1f}%", flush=True)

    np.savez_compressed(
        OUT_DIR / "odd_ref_512_conservation.npz",
        context_ids=np.array([r["context_id"] for r in disc_windows]),
        phyloP447way=phylop,
        phastCons100way=phast,
    )
    with open(OUT_DIR / "odd_ref_512_seqs.jsonl", "w") as f:
        for r in disc_windows:
            f.write(json.dumps(r) + "\n")

    tar_path = DATA / "step5_bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in [
            OUT_DIR / "odd_common_snps.tsv",
            OUT_DIR / "odd_poly_positions.npz",
            OUT_DIR / "odd_ref_512_conservation.npz",
            OUT_DIR / "odd_ref_512_seqs.jsonl",
        ]:
            tf.add(p, arcname=p.name)
        tf.add(DATA / "gpu_bundle/hd_snv_windows.jsonl", arcname="hd_snv_windows.jsonl")
        tf.add(DATA / "traitgym/traitgym_even_eval_manifest.tsv", arcname="traitgym_even_eval_manifest.tsv")
        tf.add(BASE / "results/colab_raw/sae_feature_atlas.npz", arcname="sae_feature_atlas.npz")
    print(f"DONE in {time.time()-t_start:.1f}s -> {tar_path} ({tar_path.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
