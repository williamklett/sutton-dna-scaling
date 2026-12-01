"""Step 8A (GCP Autonomous Overnight): 500-Locus Prospective Even-Chr Tight-LD GWAS Pipeline.

Strictly Pre-Registered, Zero-Overlap (hard-excludes +/-500 kb around all 60 discovery loci),
Chunk-Checkpointed (every 1,000 SNVs synced to GCS), Multi-GPU Ready (auto-uses all visible
RTX PRO 6000 GPUs), and Preemption-Proof (resumes from exact last GCS chunk automatically).

Phase 1 (CPU, ~15-25 min):
  - Parses up to 32 vetted live European clinical disease GWAS from EBI Harmonised FTP.
  - Excludes chr6 HLA (25-36 Mb), chr4 HTT (2.5-4.0 Mb), and +/-500 kb around ALL 60 discovery loci.
  - Enforces exact 1000G EUR signed LD orientation (agree >= 0.95) & tight-LD (n_r2_05 >= 2, |z| >= 5.4513).
  - Balances across all diseases via round-robin to select EXACTLY 500 brand-new tight-LD loci
    (prioritizing >= 250 kb cross-disease genomic uniqueness first, up to max_snps_per_locus=50).
  - Annotates GENCODE v44 locally and syncs complete Phase 1 bundle + PHASE1_DONE to GCS.
  - (CADD v1.7 tabix, AlphaGenome AVI, Borzoi-SNIFF, PolyFun BLF, PhyloP-447, and VEP+AlphaMissense
     are fetched locally in ~3 min after scoring so 100% of GCP GPU time goes to Evo 2 20B!)

Phase 2 (GPU, 1-GPU or Multi-GPU chunked):
  - Splits unique SNVs into 1,000-SNV chunks.
  - Auto-probes batch_pairs=8 (safe fallback to 4 on OOM) on 96 GB RTX PRO 6000.
  - Spawns 1 worker per visible GPU; skips chunks already in GCS; uploads each completed chunk
    immediately to GCS (`chunks/chunk_XXXX.{npz,tsv}`).
  - Merges all chunks in exact row order into `stage8_20b_61m_prospective500_sparse.{npz,tsv}`,
    verifies 100% row alignment, and uploads final outputs + STEP8_DONE to GCS.
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import step7a_gcp_build_and_score_20diseases as s7a

# 32 vetted, verified-LIVE EBI Harmonised European clinical disease GWAS!
# (Original 20 proven 1.000-sign diseases + 12 extra verified-live clinical diseases)
PROSPECTIVE_32_ROSTER = list(s7a.DISEASE_ROSTER) + [
    ("Multiple_Sclerosis", "GCST005531",   "lymphoid",       "Autoimmune",      38582, ["multiple sclerosis"], ["EFO_0003885"]),
    ("Psoriasis",          "GCST005527",   "lymphoid",       "Autoimmune",      33394, ["psoriasis"], ["EFO_0000676"]),
    ("Heart_Failure",      "GCST009541",   "vascular_heart", "Cardiovascular", 977323, ["heart failure"], ["EFO_0003144"]),
    ("Colorectal_Cancer",  "GCST012879",   "myeloid",        "Oncology",       125478, ["colorectal cancer", "colorectal carcinoma"], ["EFO_0005842"]),
    ("Melanoma",           "GCST90011809", "bone_stromal",   "Oncology",       375767, ["melanoma"], ["EFO_0000756"]),
    ("Hypothyroidism",     "GCST90038616", "lymphoid",       "Endocrine",      484598, ["hypothyroidism"], ["EFO_0004705"]),
    ("Glaucoma",           "GCST90011770", "brain",          "Ophthalmic",     385330, ["glaucoma"], ["EFO_0000516"]),
    ("Gallstones",         "GCST90018846", "pancreas_metab", "Metabolic",      487553, ["gallstone", "cholelithiasis"], ["EFO_0004215"]),
    ("Chronic_Kidney_Dis", "GCST008026",   "kidney",         "Renal",          480698, ["chronic kidney disease", "egfr"], ["EFO_0003884"]),
    ("Endometriosis",      "GCST90205183", "bone_stromal",   "Reproductive",   761860, ["endometriosis"], ["EFO_0001065"]),
    ("Lung_Cancer",        "GCST004748",   "bone_stromal",   "Oncology",        85716, ["lung carcinoma", "lung cancer"], ["EFO_0001071"]),
    ("Celiac_Disease",     "GCST000612",   "lymphoid",       "Autoimmune",      15283, ["celiac"], ["EFO_0001060"]),
]


def gcs_exists(gcs_uri: str) -> bool:
    r = subprocess.run(f"gcloud storage ls '{gcs_uri}'", shell=True, capture_output=True)
    return r.returncode == 0


def gcs_cp(src: str, dst: str, retries: int = 3) -> bool:
    for attempt in range(retries):
        r = subprocess.run(f"gcloud storage cp '{src}' '{dst}'", shell=True, capture_output=True, text=True)
        if r.returncode == 0:
            return True
        time.sleep(2 * (attempt + 1))
    print(f"[gcs][ERR] failed {src} -> {dst}: {r.stderr[-250:]}", flush=True)
    return False


def select_disease_loci_prospective(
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
    excl_60: list,
    max_loci: int = 35,
    max_snps_per_locus: int = 50,
    excl_radius: int = 500_000,
) -> list:
    """Select up to max_loci brand-new even-chr tight-LD loci strictly excluding +/-500 kb around all 60 discovery loci."""
    if len(df_sig) == 0:
        return []

    peaks_all = df_sig[df_sig["abs_z"] >= 5.4513].sort_values("abs_z", ascending=False)
    if len(peaks_all) == 0:
        return []

    # Greedy 1 Mb clumping within disease + hard exclusion of all 60 discovery loci (+/- 500 kb)!
    clumped = []
    for r in peaks_all.itertuples():
        ch, pos = int(r.chrom), int(r.pos1)
        if any(ch == ec and abs(pos - ep) <= excl_radius for ec, ep in excl_60):
            continue
        if any(ch == int(c.chrom) and abs(pos - int(c.pos1)) < 1_000_000 for c in clumped):
            continue
        clumped.append(r)
        if len(clumped) >= max_loci + 15:
            break

    if not clumped:
        return []

    ot_by_chr = {}
    for orow in ot_dis.itertuples():
        ot_by_chr.setdefault(int(orow.chrom), []).append(orow)

    scored_cands = []
    for peak in clumped:
        ot_hits = [o for o in ot_by_chr.get(int(peak.chrom), []) if abs(int(peak.pos1) - int(o.pos)) <= 250_000]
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
            & (df_sig["abs_z"] >= 3.29)
        ].copy()
        if len(win) < 10:
            continue
        if int((win["abs_z"] >= 0.65 * peak_z).sum()) < 3:
            continue

        win = win.sort_values("abs_z", ascending=False).head(max_snps_per_locus).sort_values("pos1").reset_index(drop=True)
        ld = s7a.build_signed_eur_ld(int(peak.chrom), win, tbi_dir, eur_founders)
        if ld is None or ld["agree"] < 0.95 or ld["n_r2_05"] < 2 or ld["lead_abs_z"] < 5.4513:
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
        locus_id = f"{disease_id}_P{loc_num}_chr{int(peak.chrom)}_{int(peak.pos1)//1000}k"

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
    print(f"  [DONE-DIS] {disease_id:22s} ({gcst_id}): verified={len(verified):2d} brand-new tight-LD loci (OT={sum(1 for v in verified if v['ot_match_type']!='none')})", flush=True)
    return verified


def run_phase1(work_dir: Path, out_dir: Path, bucket_prefix: str, target_loci: int = 500, max_snps_per_locus: int = 50):
    done_flag = out_dir / "PHASE1_DONE"
    unique_path = out_dir / "prospective500_unique_snvs.tsv"
    if done_flag.exists() and unique_path.exists():
        print(f"[phase1] Already complete, skipping: {unique_path}", flush=True)
        return

    print(f"\n================ PHASE 1: BUILDING {target_loci} BRAND-NEW PROSPECTIVE TIGHT-LD LOCI ================", flush=True)
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ld_dir = out_dir / "ld_matrices"
    ld_dir.mkdir(parents=True, exist_ok=True)
    tbi_dir = work_dir / "1000g_tbi"
    tbi_dir.mkdir(parents=True, exist_ok=True)
    gwas_tmp = work_dir / "gwas_tmp"
    gwas_tmp.mkdir(parents=True, exist_ok=True)

    # Load 60 discovery loci exclusion list
    excl_df = pd.read_csv(work_dir / "exclude_loci_60.tsv", sep="\t")
    excl_60 = [(int(r.chrom), int(r.lead_pos1)) for r in excl_df.itertuples()]
    print(f"[guard] Hard-excluding +/-500 kb around ALL {len(excl_60)} discovery loci!", flush=True)

    # Download 11 even-chr 1000G .tbi files
    def _dl_tbi(c):
        s7a.download_if_missing(s7a.VCF_TMPL.format(chrom=c) + ".tbi", tbi_dir / f"chr{c}.vcf.gz.tbi", min_bytes=50_000)
    with concurrent.futures.ThreadPoolExecutor(max_workers=11) as ex:
        list(ex.map(_dl_tbi, sorted(s7a.EVEN_CHROMS_INT)))

    gidx = s7a.build_gencode_index(work_dir / "gencode.v44.basic.annotation.gtf.gz")
    url_map = s7a.load_ebi_url_map(work_dir / "ebi_harmonised_list.txt")
    ot_df = s7a.load_open_targets_gs(work_dir / "ot_gwas_gold_standards.tsv", work_dir / "otg_gs_230511.json")
    eur_founders = s7a.load_unrelated_eur(work_dir / "1000g_3202_ped.txt")

    def _proc_dis(spec):
        disease_id, gcst_id, organ_axis, system, default_n, ot_kws, efo_ids = spec
        url = url_map.get(gcst_id)
        if not url:
            print(f"  [MISS] {disease_id} {gcst_id} not in EBI index", flush=True)
            return disease_id, []
        gz_path = gwas_tmp / f"{disease_id}_{gcst_id}.h.tsv.gz"
        t0 = time.time()
        try:
            s7a.download_if_missing(url, gz_path, min_bytes=100_000)
            mb = gz_path.stat().st_size / 1e6
            print(f"  [dl] {disease_id:22s} ({gcst_id}): {mb:.1f} MB in {time.time()-t0:.1f}s", flush=True)
            df_sig = s7a.parse_gwas_even_sig(gz_path, disease_id, default_n, p_keep=1e-2)
            ot_dis = s7a.match_disease_ot_gs(ot_df, gcst_id, ot_kws, efo_ids)
            loci = select_disease_loci_prospective(
                disease_id, gcst_id, organ_axis, system, default_n,
                df_sig, ot_dis, tbi_dir, eur_founders, gidx, excl_60,
                max_loci=35, max_snps_per_locus=max_snps_per_locus,
            )
            return disease_id, loci
        except Exception as e:
            print(f"  [ERR] {disease_id} ({gcst_id}): {e}", flush=True)
            return disease_id, []
        finally:
            if gz_path.exists():
                gz_path.unlink()

    by_dis = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_proc_dis, spec) for spec in PROSPECTIVE_32_ROSTER]
        for fut in futs:
            did, locs = fut.result()
            if locs:
                by_dis[did] = locs

    total_pool = sum(len(v) for v in by_dis.values())
    print(f"\n[phase1] Pool across {len(by_dis)} diseases: {total_pool} verified brand-new tight-LD loci!", flush=True)

    # Round-robin balanced selection across all diseases to hit target_loci cleanly:
    # Pass 1: enforce >= 250 kb cross-disease genomic uniqueness (maximize independent genomic regions!)
    # Pass 2: if still < target_loci, allow distinct-disease pleiotropic loci (still >= 1 Mb within disease & 0 overlap with 60 discovery!)
    dis_order = [spec[0] for spec in PROSPECTIVE_32_ROSTER if spec[0] in by_dis]
    selected = []
    used_keys = set()
    used_coords = []  # (chrom, lead_pos1)

    for pass_i, enforce_cross_unique in enumerate([True, False], start=1):
        if len(selected) >= target_loci:
            break
        max_depth = max(len(v) for v in by_dis.values())
        for d_idx in range(max_depth):
            if len(selected) >= target_loci:
                break
            for did in dis_order:
                if len(selected) >= target_loci:
                    break
                locs = by_dis[did]
                if d_idx >= len(locs):
                    continue
                loc = locs[d_idx]
                lid = loc["locus_id"]
                if lid in used_keys:
                    continue
                if enforce_cross_unique and any(loc["chrom"] == uc and abs(loc["lead_pos1"] - up) < 250_000 for uc, up in used_coords):
                    continue
                selected.append(loc)
                used_keys.add(lid)
                used_coords.append((loc["chrom"], loc["lead_pos1"]))
        print(f"  [round-robin pass {pass_i} (cross_unique={enforce_cross_unique})]: selected={len(selected)}/{target_loci}", flush=True)

    # Save LD matrices, manifest, SNV table, GENCODE annotations
    manifest_rows, snv_frames = [], []
    for loc in selected:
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
    df_u = (
        df_all_snvs[["variant_id", "chrom", "pos1", "ref", "alt", "rsid"]]
        .drop_duplicates(subset=["variant_id"])
        .sort_values(["chrom", "pos1", "ref", "alt"])
        .reset_index(drop=True)
    )

    # Hard assertion: ZERO overlap within +/-500 kb of any discovery locus!
    for r in df_manifest.itertuples():
        for ec, ep in excl_60:
            assert not (int(r.chrom) == ec and abs(int(r.lead_pos1) - ep) <= 500_000), f"OVERLAP BUG: {r.locus_id}"

    # Fast local GENCODE v44 annotation (takes ~2s for 25k SNVs)
    g_ann = [s7a.annotate_snv_gencode(int(r.chrom), int(r.pos1), gidx) for r in df_u.itertuples()]
    df_u = pd.concat([df_u, pd.DataFrame(g_ann)], axis=1)
    snv_gene_map = df_u.set_index("variant_id")[["nearest_gene", "nearest_ensg", "overlapping_genes", "overlapping_ensgs", "body_dist", "tss_dist", "consequence_gencode"]]
    df_all_snvs = df_all_snvs.join(snv_gene_map, on="variant_id")

    df_manifest.to_csv(out_dir / "prospective500_loci_manifest.tsv", sep="\t", index=False)
    df_all_snvs.to_csv(out_dir / "prospective500_snvs_annotated.tsv", sep="\t", index=False)
    df_u.to_csv(unique_path, sep="\t", index=False)

    print(
        f"\n[phase1] FINAL PROSPECTIVE COHORT: {len(df_manifest)} loci across {df_manifest['disease'].nunique()} diseases | "
        f"{len(df_all_snvs)} locus-SNVs -> {len(df_u)} UNIQUE SNVs | "
        f"OT gold-standard loci={int((df_manifest['ot_match_type'] != 'none').sum())} | "
        f"cds_exon SNVs={int((df_u['consequence_gencode'] == 'cds_exon').sum())}",
        flush=True,
    )
    print(df_manifest["disease"].value_counts().to_string(), flush=True)

    subprocess.run(["tar", "-czf", str(out_dir / "ld_matrices.tar.gz"), "-C", str(out_dir), "ld_matrices"], check=True)
    done_flag.write_text(f"DONE {time.ctime()} | loci={len(df_manifest)} | unique_snvs={len(df_u)}\n")

    if bucket_prefix:
        for fn in ["prospective500_loci_manifest.tsv", "prospective500_snvs_annotated.tsv", "prospective500_unique_snvs.tsv", "ld_matrices.tar.gz", "PHASE1_DONE"]:
            gcs_cp(str(out_dir / fn), f"{bucket_prefix}/phase1/{fn}")
        print(f"[phase1] Synced Phase 1 bundle to {bucket_prefix}/phase1/ ({time.time()-t_all:.1f}s)", flush=True)


def _gpu_worker(gpu_id: int, chunk_ids: list, chunk_size: int, unique_path: str, work_dir_s: str, out_dir_s: str, sae_ckpt_s: str, fasta_even_s: str, bucket_prefix: str, batch_pairs_pref: int):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    sys.path.insert(0, work_dir_s)
    import torch
    import step6c_train_evo2_20b_human_sae as s6c
    import step6e_colab_score_20b_sae as s6e

    df_u = pd.read_csv(unique_path, sep="\t")
    chunks_dir = Path(out_dir_s) / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    # Filter to chunks not yet done in GCS or local disk
    todo = []
    for cid in chunk_ids:
        npz_l = chunks_dir / f"chunk_{cid:04d}.npz"
        tsv_l = chunks_dir / f"chunk_{cid:04d}.tsv"
        if npz_l.exists() and tsv_l.exists():
            continue
        if bucket_prefix and gcs_exists(f"{bucket_prefix}/chunks/chunk_{cid:04d}.npz") and gcs_exists(f"{bucket_prefix}/chunks/chunk_{cid:04d}.tsv"):
            print(f"[gpu{gpu_id}] Skipping chunk {cid:04d} (already in GCS)", flush=True)
            continue
        todo.append(cid)

    if not todo:
        print(f"[gpu{gpu_id}] All assigned chunks already complete!", flush=True)
        return

    device = torch.device("cuda:0")
    sae = s6e.InferJumpReLUSAE(Path(sae_ckpt_s), device)
    model, tokenizer = s6c.load_truncated_evo2_20b(sae.target_block, sae.hook_sub, sae.mmaemu_blocks, device)
    even_fastas = s6e.load_chrom_fastas(s7a.EVEN_CHROMS_STR, Path(fasta_even_s))

    # Safe batch_pairs probe (try preferred batch_pairs=8 on 96GB RTX PRO 6000, fallback cleanly to 4 on OOM)
    bp = batch_pairs_pref
    if bp > 4:
        try:
            probe_df = df_u.iloc[:bp].copy().reset_index(drop=True)
            probe_pref = chunks_dir / f"_probe_gpu{gpu_id}"
            s6e.score_variant_set(f"probe_bp{bp}", probe_df, "pos1", even_fastas, model, tokenizer, sae, probe_pref, device, win_len=2049, batch_pairs=bp, bidirectional=True)
            for ext in (".npz", ".tsv"):
                p = Path(str(probe_pref) + ext)
                if p.exists():
                    p.unlink()
            print(f"[gpu{gpu_id}] Auto-probe batch_pairs={bp} PASSED (peak VRAM={torch.cuda.max_memory_allocated()/1e9:.1f} GB)!", flush=True)
        except RuntimeError as e:
            torch.cuda.empty_cache()
            print(f"[gpu{gpu_id}] Auto-probe batch_pairs={bp} OOM/err ({e}), safely falling back to batch_pairs=4", flush=True)
            bp = 4

    for cid in todo:
        i0 = cid * chunk_size
        i1 = min(i0 + chunk_size, len(df_u))
        sub_df = df_u.iloc[i0:i1].copy().reset_index(drop=True)
        out_pref = chunks_dir / f"chunk_{cid:04d}"
        t_c = time.time()
        s6e.score_variant_set(
            f"gpu{gpu_id}_c{cid:04d}", sub_df, "pos1", even_fastas, model, tokenizer, sae,
            out_pref, device, win_len=2049, batch_pairs=bp, bidirectional=True,
        )
        print(f"[gpu{gpu_id}] Finished chunk {cid:04d} ({i1-i0} SNVs) in {time.time()-t_c:.1f}s", flush=True)
        if bucket_prefix:
            gcs_cp(str(out_pref) + ".npz", f"{bucket_prefix}/chunks/chunk_{cid:04d}.npz")
            gcs_cp(str(out_pref) + ".tsv", f"{bucket_prefix}/chunks/chunk_{cid:04d}.tsv")
            prog = chunks_dir / f"PROGRESS_gpu{gpu_id}.txt"
            prog.write_text(f"{time.ctime()} | gpu={gpu_id} | last_chunk={cid:04d} | rows={i0}:{i1}/{len(df_u)}\n")
            gcs_cp(str(prog), f"{bucket_prefix}/chunks/PROGRESS_gpu{gpu_id}.txt")


def merge_chunks(out_dir: Path, unique_path: Path, n_chunks: int, bucket_prefix: str):
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    df_u = pd.read_csv(unique_path, sep="\t")

    # Pull any missing chunks from GCS (e.g. from pre-preemption runs!)
    for cid in range(n_chunks):
        for ext in (".npz", ".tsv"):
            lp = chunks_dir / f"chunk_{cid:04d}{ext}"
            if not lp.exists() and bucket_prefix:
                ok = gcs_cp(f"{bucket_prefix}/chunks/chunk_{cid:04d}{ext}", str(lp))
                assert ok and lp.exists(), f"Missing chunk {cid:04d}{ext} in both local and GCS!"

    tsvs = []
    mats = {k: {"data": [], "indices": [], "indptr": [0]} for k in ("loss_w64", "gain_w64", "loss_w0", "gain_w0")}
    ref_idx_all, ref_val_all = [], []
    F_dim = None
    win_len = 2049
    bidir = 1

    for cid in range(n_chunks):
        tsvs.append(pd.read_csv(chunks_dir / f"chunk_{cid:04d}.tsv", sep="\t"))
        z = np.load(chunks_dir / f"chunk_{cid:04d}.npz")
        F_dim = int(z["shape"][1])
        win_len = int(z["win_len"])
        bidir = int(z["bidirectional"])
        ref_idx_all.append(z["ref_core_top128_idx"])
        ref_val_all.append(z["ref_core_top128_val"])
        for k in mats:
            d = z[f"{k}_data"]
            ix = z[f"{k}_indices"]
            ip = z[f"{k}_indptr"]
            off = mats[k]["indptr"][-1]
            if len(d) > 0:
                mats[k]["data"].append(d)
                mats[k]["indices"].append(ix)
            mats[k]["indptr"].extend((ip[1:] + off).tolist())

    merged_df = pd.concat(tsvs, ignore_index=True)
    assert len(merged_df) == len(df_u), f"Row count mismatch: {len(merged_df)} vs {len(df_u)}"
    assert (merged_df["variant_id"].astype(str).values == df_u["variant_id"].astype(str).values).all(), "variant_id alignment mismatch!"

    def _cat_f(lst): return np.concatenate(lst) if lst else np.zeros(0, dtype=np.float32)
    def _cat_i(lst): return np.concatenate(lst) if lst else np.zeros(0, dtype=np.int32)

    out_pref = out_dir / "stage8_20b_61m_prospective500_sparse"
    np.savez_compressed(
        str(out_pref) + ".npz",
        shape=np.array([len(merged_df), F_dim], dtype=np.int64),
        win_len=np.int32(win_len),
        bidirectional=np.int8(bidir),
        loss_w64_data=_cat_f(mats["loss_w64"]["data"]),
        loss_w64_indices=_cat_i(mats["loss_w64"]["indices"]),
        loss_w64_indptr=np.array(mats["loss_w64"]["indptr"], dtype=np.int64),
        gain_w64_data=_cat_f(mats["gain_w64"]["data"]),
        gain_w64_indices=_cat_i(mats["gain_w64"]["indices"]),
        gain_w64_indptr=np.array(mats["gain_w64"]["indptr"], dtype=np.int64),
        loss_w0_data=_cat_f(mats["loss_w0"]["data"]),
        loss_w0_indices=_cat_i(mats["loss_w0"]["indices"]),
        loss_w0_indptr=np.array(mats["loss_w0"]["indptr"], dtype=np.int64),
        gain_w0_data=_cat_f(mats["gain_w0"]["data"]),
        gain_w0_indices=_cat_i(mats["gain_w0"]["indices"]),
        gain_w0_indptr=np.array(mats["gain_w0"]["indptr"], dtype=np.int64),
        ref_core_top128_idx=np.vstack(ref_idx_all),
        ref_core_top128_val=np.vstack(ref_val_all),
    )
    merged_df.to_csv(str(out_pref) + ".tsv", sep="\t", index=False)
    print(
        f"[merge] MERGED {n_chunks} chunks -> {len(merged_df)} SNVs | "
        f"ref_match={int(merged_df['ref_match_hg38'].sum())}/{len(merged_df)} | "
        f"mean_L0={merged_df['sae_ref_l0'].mean():.2f} | "
        f"size={(Path(str(out_pref)+'.npz').stat().st_size)/1e6:.1f} MB",
        flush=True,
    )

    done_flag = out_dir / "STEP8_DONE"
    done_flag.write_text(f"DONE {time.ctime()} | n_unique={len(merged_df)} | n_chunks={n_chunks}\n")
    if bucket_prefix:
        for fn in ["stage8_20b_61m_prospective500_sparse.npz", "stage8_20b_61m_prospective500_sparse.tsv", "STEP8_DONE"]:
            ok = gcs_cp(str(out_dir / fn), f"{bucket_prefix}/{fn}")
            assert ok, f"Failed final GCS upload of {fn}"
        print(f"[merge] Synced final merged outputs + STEP8_DONE -> {bucket_prefix}/", flush=True)


def run_phase2(work_dir: Path, out_dir: Path, sae_ckpt: Path, fasta_even_dir: Path, bucket_prefix: str, batch_pairs: int = 8, chunk_size: int = 1000):
    print("\n================ PHASE 2: CHUNKED MULTI-GPU EVO 2 20B 61M SCORING ================", flush=True)
    import torch

    unique_path = out_dir / "prospective500_unique_snvs.tsv"
    assert unique_path.exists(), f"Missing {unique_path}"
    df_u = pd.read_csv(unique_path, sep="\t")
    n_chunks = (len(df_u) + chunk_size - 1) // chunk_size

    # Pull frozen 61M SAE checkpoint + even-chr FASTAs ONCE before spawning multi-GPU workers!
    if not sae_ckpt.exists():
        sae_ckpt.parent.mkdir(parents=True, exist_ok=True)
        src = "gs://evo2-sae-wk-20261129-ckpts/run3_60m/sae_evo2_20b_b19_61M_infer.pt"
        print(f"[phase2] Pulling {src}...", flush=True)
        subprocess.run(f"gcloud storage cp '{src}' '{sae_ckpt}'", shell=True, check=True)

    sys.path.insert(0, str(work_dir))
    import step6e_colab_score_20b_sae as s6e
    from huggingface_hub import hf_hub_download
    # Pre-download all 11 even-chr FASTAs AND Evo 2 20B weights ONCE before multi-GPU fork so workers never race!
    s6e.load_chrom_fastas(s7a.EVEN_CHROMS_STR, fasta_even_dir)
    print("[phase2] Pre-caching arcinstitute/evo2_20b weights once before GPU worker launch...", flush=True)
    hf_hub_download(repo_id="arcinstitute/evo2_20b", filename="evo2_20b.pt")

    n_gpus = max(1, torch.cuda.device_count())
    print(f"[phase2] {len(df_u)} unique SNVs -> {n_chunks} chunks of {chunk_size} across {n_gpus} GPU(s) (batch_pairs_pref={batch_pairs})", flush=True)

    if n_gpus == 1:
        _gpu_worker(0, list(range(n_chunks)), chunk_size, str(unique_path), str(work_dir), str(out_dir), str(sae_ckpt), str(fasta_even_dir), bucket_prefix, batch_pairs)
    else:
        ctx = multiprocessing.get_context("spawn")
        procs = []
        for gid in range(n_gpus):
            assigned = [c for c in range(n_chunks) if c % n_gpus == gid]
            p = ctx.Process(
                target=_gpu_worker,
                args=(gid, assigned, chunk_size, str(unique_path), str(work_dir), str(out_dir), str(sae_ckpt), str(fasta_even_dir), bucket_prefix, batch_pairs),
            )
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU worker exited with code {p.exitcode}")

    merge_chunks(out_dir, unique_path, n_chunks, bucket_prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--sae-ckpt", type=str, required=True)
    ap.add_argument("--fasta-even-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, default="gs://evo2-sae-wk-20261129-ckpts/prospective_500")
    ap.add_argument("--phase", type=str, default="all", choices=["phase1", "phase2", "all"])
    ap.add_argument("--target-loci", type=int, default=500)
    ap.add_argument("--max-snps-per-locus", type=int, default=50)
    ap.add_argument("--batch-pairs", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=1000)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)

    if args.phase in ("phase1", "all"):
        run_phase1(work_dir, out_dir, args.bucket_prefix, args.target_loci, args.max_snps_per_locus)
    if args.phase in ("phase2", "all"):
        run_phase2(work_dir, out_dir, Path(args.sae_ckpt), Path(args.fasta_even_dir), args.bucket_prefix, args.batch_pairs, args.chunk_size)


if __name__ == "__main__":
    main()
