"""Stage 3.1 & 3.2 (Colab G4/H100): Build 65,536-Feature Odd-Chr Organ+Motif+Conservation Atlas
and Score HD GWAS (940), Dev TraitGym (2,250), and Sealed Prospective Holdout (4,200)
using our trained Evo 2 20B blocks.19 Human SAE.

Strictly Zero-Leakage Design:
  - Stages 1-3 (Atlas): ONLY odd chromosomes (chr1,3,5,7,9,11,13,15,17,19,21).
      * Stage 1: odd_ref_512 -> PhyloP-447, PhastCons-100, sharpness (run_cont), genomic strata,
        and 28 canonical human TF + RBP/splicing consensus motifs (conservation-free!).
      * Stage 2: odd_dhs_12k -> 10 ENCODE+Meuleman organ lineages (1,000 summits/organ + 2,000
        closed-chromatin controls), 16 Meuleman components, 28 human motifs, plus compact CSR
        matrix (12,000 x 65,536) for high-SNR sequence-only organ-router training on Mac.
      * Stage 3: odd_common_snps_2952 -> neutral-IDF / common-SNP mutation background (ref vs alt).
  - Stages 4-6 (Variant Scoring, exact sparse CSR loss/gain w64 & w0 + top-128 ref core + dense L2):
      * Stage 4: HD GWAS 940 SNVs.
      * Stage 5: Dev TraitGym 2,250 SNVs (1,510 even-chr Complex + 740 even-chr Mendelian).
      * Stage 6: Sealed Prospective Holdout 4,200 untouched even-chr UKBB Complex SNVs
        (saved to a separate sealed file; ZERO labels/traits exist in the input manifest).

Every stage skips cleanly if its output file already exists (safe resume).
"""

import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse

# Reuse exact bit-parity backbone loader from step6c
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c

EVEN_CHROMS = ["chr2", "chr4", "chr6", "chr8", "chr10", "chr12", "chr14", "chr16", "chr18", "chr20", "chr22"]
ORGAN_AXES = [
    "liver", "erythroid", "myeloid", "lymphoid", "bone_stromal",
    "kidney", "pancreas_metab", "vascular_heart", "brain", "adipose",
]

# 28 canonical human TF & RBP/splicing sequence-grammar motifs (conservation-free!)
# Format: (name, regex_pattern, both_strands)
MOTIF_SPECS = [
    # Hepatic / Metabolic TFs
    ("TF_HNF4A", r"AGGTCA|TGACCT", False),
    ("TF_FOXA", r"[AG]TAAA[CT]A|T[AG]TTTA[CT]", False),
    ("TF_CEBP", r"TTGC[AG][CT]AA", False),
    ("TF_SREBF", r"ATCAC[CG]CC|GG[CG]GTGAT", False),
    ("TF_HNF1", r"GTTAAT[ACGT]ATTAAC", False),
    # Erythroid / Megakaryocyte TFs
    ("TF_GATA", r"[AT]GATA[AG]|[CT]TATC[AT]", False),
    ("TF_KLF_CACCC", r"CC[AC]CCC|GGG[GT]GG", False),
    ("TF_TAL1_EBOX", r"CA[CG][AT]TG", False),
    ("TF_NFE2_AP1", r"TGA[CG]TCA", False),
    # Lymphoid / Myeloid / Immune TFs
    ("TF_ETS_SPI1", r"[AC]GGAA[GT]|[AC]TTCC[GT]", False),
    ("TF_RUNX", r"TGTGG[CT]|ACCACA", False),
    ("TF_IRF", r"GAAA[CG]GAAA|TTTC[CG]TTTC", False),
    ("TF_NFKB", r"GGG[AG][ACGT][CT][CT]CC|GG[AG][AG][ACGT][CT]CCC", False),
    ("TF_TCF7", r"CTTTG[AT][AT]|[AT][AT]CAAAG", False),
    # Structural / Broad Promoter / Bone / Renal / Neural / Islet TFs
    ("TF_CTCF_CORE", r"CC[AG]C[CT]AG[AG]GG|CC[CT]CT[AG]G[CT]GG", False),
    ("TF_SP1_GC", r"GGGCGG|CCGCCC", False),
    ("TF_CREB_ATF", r"TGACGT[AC]A|T[GT]ACGTCA", False),
    ("TF_NFY_CCAAT", r"CCAAT|ATTGG", False),
    ("TF_YY1", r"CCAT[ACGT]TT|AA[ACGT]ATGG", False),
    ("TF_SOX", r"[AT]TTGT[AT]|[AT]ACAA[AT]", False),
    ("TF_RFX", r"GT[CT][AG]CC|GG[CT][AG]AC", False),
    ("TF_PDX1_HOMEODOM", r"CTAATG|CATTAG|TTAATTAA", False),
    # Splicing, Translation & Post-Transcriptional RBP Motifs
    ("RNA_SPLICE_5SS", r"[AC]AGGTA[AG]GT|AC[CT]TACCT[GT]", False),
    ("RNA_SPLICE_3SS", r"[CT]{6,}[ACGT][CT]AGG|CCT[AG][ACGT][AG]{6,}", False),
    ("RNA_RBFOX", r"TGCATG|CATGCA", False),
    ("RNA_PTBP1_PPT", r"TCTCT|AGAGA|CTTCT|AGAAG", False),
    ("RNA_POLYA", r"AATAAA|TTTATT", False),
    ("RNA_KOZAK_ATG", r"[AG]CCATGG|CCATGG[CT]", False),
]
MOTIF_COMPILED = [(name, re.compile(pat)) for name, pat, _ in MOTIF_SPECS]


def scan_motifs_mask(seq_upper: str) -> np.ndarray:
    """Return [L, M] float32 indicator marking positions overlapped by each motif."""
    L = len(seq_upper)
    M = len(MOTIF_COMPILED)
    mask = np.zeros((L, M), dtype=np.float32)
    for mi, (_, rx) in enumerate(MOTIF_COMPILED):
        for m in rx.finditer(seq_upper):
            mask[m.start() : m.end(), mi] = 1.0
    return mask


def load_chrom_fastas(chrom_names: list, fasta_dir: Path) -> dict:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for ch in chrom_names:
        ch_key = ch if ch.startswith("chr") else f"chr{ch}"
        gz_path = fasta_dir / f"{ch_key}.fa.gz"
        if not gz_path.exists() or gz_path.stat().st_size < 1_000_000:
            url = f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{ch_key}.fa.gz"
            print(f"[fasta] Downloading {url}...", flush=True)
            tmp = gz_path.with_suffix(".gz.tmp")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(gz_path)
        t0 = time.time()
        parts = []
        with gzip.open(gz_path, "rt") as f:
            for line in f:
                if not line.startswith(">"):
                    parts.append(line.strip())
        seqs[ch_key] = "".join(parts)
        print(f"[fasta] Loaded {ch_key}: {len(seqs[ch_key])/1e6:.2f} Mbp ({time.time()-t0:.1f}s)", flush=True)
    return seqs


class InferJumpReLUSAE:
    """Exact inference wrapper matching FrontierBatchTopKSAE.eval_batch() JumpReLU(theta)."""

    def __init__(self, ckpt_path: Path, device: torch.device):
        st = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.d_in = int(st["d_in"])
        self.d_hidden = int(st["d_hidden"])
        self.k = int(st["k"])
        self.tied = bool(st["tied"])
        self.target_block = int(st["target_block"])
        self.hook_sub = str(st["hook_sub"])
        self.mmaemu_blocks = str(st["mmaemu_blocks"])
        self.act_scale = float(st["act_scale"])
        self.theta = float(st["theta"])

        W_dec = st["W_dec"].to(device=device, dtype=torch.bfloat16)
        W_enc = W_dec.T.contiguous() if self.tied else st["W_enc"].to(device=device, dtype=torch.bfloat16)
        # F.linear expects [out_features, in_features] = [d_hidden, d_in]
        self.W_enc_T = W_enc.T.contiguous()
        self.b_enc = st["b_enc"].to(device=device, dtype=torch.bfloat16)
        self.b_dec = st["b_dec"].to(device=device, dtype=torch.float32)
        del W_dec, W_enc
        print(
            f"[sae] Loaded {ckpt_path.name}: d_in={self.d_in}, d_hidden={self.d_hidden}, "
            f"block={self.target_block}, theta={self.theta:.5f}, act_scale={self.act_scale:.5f}",
            flush=True,
        )

    @torch.inference_mode()
    def encode(self, x_raw: torch.Tensor) -> torch.Tensor:
        """x_raw: [N, d_in] bf16/fp32 -> z: [N, d_hidden] fp32 JumpReLU activations."""
        x = (x_raw.float() * self.act_scale) - self.b_dec
        pre = F.linear(x.to(torch.bfloat16), self.W_enc_T, self.b_enc).float()
        return torch.where(pre > self.theta, pre, torch.zeros_like(pre))


@torch.inference_mode()
def forward_backbone_full(model, tok_ids: torch.Tensor, target_block: int, hook_sub: str) -> torch.Tensor:
    """Return full [B, L, d_model] bf16 activations at target_block (NO warmup strip)."""
    x = model.embedding_layer(tok_ids)
    captured = None
    handle = None
    if hook_sub:
        mod = model.blocks[target_block]
        for part in hook_sub.split("."):
            mod = getattr(mod, part)

        def _hk(_m, _in, out):
            nonlocal captured
            captured = out[0] if isinstance(out, tuple) else out

        handle = mod.register_forward_hook(_hk)
    try:
        for blk in model.blocks:
            x, _ = blk(x, inference_params=None, padding_mask=None)
    finally:
        if handle is not None:
            handle.remove()
    return (captured if hook_sub else x).contiguous()


def run_stage1_odd_cons_motif(model, tokenizer, sae: InferJumpReLUSAE, bundle_dir: Path, out_dir: Path, device: torch.device):
    out_path = out_dir / "stage1_20b_odd_cons_motif_atlas.npz"
    if out_path.exists():
        print(f"[stage1] Exists, skipping: {out_path}", flush=True)
        return

    print("\n=== STAGE 1: Odd-Chr Conservation, Sharpness, Stratum & 28-Motif Atlas (512 x 2049 bp) ===", flush=True)
    t0 = time.time()
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]    # (512, 2049)
    phast_all = cons_npz["phastCons100way"]  # (512, 2049)

    records = []
    with open(bundle_dir / "odd_ref_512_seqs.jsonl") as f:
        for line in f:
            records.append(json.loads(line))
    N = len(records)
    strata_names = sorted({r.get("sampling_stratum", "other") for r in records})
    strat_to_i = {s: i for i, s in enumerate(strata_names)}
    F_dim = sae.d_hidden
    M = len(MOTIF_SPECS)

    feat_cnt = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_sum_sq = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_run_cont = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_max = torch.zeros(F_dim, device=device, dtype=torch.float32)

    feat_ph_cnt = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_ph_bin_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_ph_w_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_pc_cnt = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_pc_bin_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
    feat_pc_w_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)

    feat_motif_sum = torch.zeros((F_dim, M), device=device, dtype=torch.float32)
    feat_motif_bin = torch.zeros((F_dim, M), device=device, dtype=torch.float32)
    motif_tok_cnt = np.zeros(M, dtype=np.float64)

    feat_strat_sum = torch.zeros((F_dim, len(strata_names)), device=device, dtype=torch.float32)
    strat_tok_cnt = np.zeros(len(strata_names), dtype=np.float64)

    warmup = 64
    total_tokens = 0
    bs = 8
    ph_valid_vals, pc_valid_vals = [], []

    for i0 in range(0, N, bs):
        batch = records[i0 : i0 + bs]
        seqs = [r["sequence"].upper() for r in batch]
        L = len(seqs[0])
        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        h = forward_backbone_full(model, ids, sae.target_block, sae.hook_sub)  # [B, L, d]

        for bi, rec in enumerate(batch):
            idx = i0 + bi
            hb = h[bi, warmup:, :]  # [L-w, d]
            Lw = hb.shape[0]
            z = sae.encode(hb)      # [Lw, F]
            act_bin = (z > 0).to(torch.float32)

            feat_cnt += act_bin.sum(dim=0, dtype=torch.float64)
            feat_sum += z.sum(dim=0, dtype=torch.float64)
            feat_sum_sq += (z * z).sum(dim=0, dtype=torch.float64)
            feat_max = torch.maximum(feat_max, z.max(dim=0).values)
            # Run continuity (sharpness = 1 - run_cont / cnt)
            feat_run_cont += (act_bin[1:] * act_bin[:-1]).sum(dim=0, dtype=torch.float64)

            # Conservation
            ph = phylop_all[idx, warmup:L]
            ph_ok = np.isfinite(ph)
            if ph_ok.any():
                ph_valid_vals.append(ph[ph_ok])
                ph_t = torch.tensor(np.where(ph_ok, ph, 0.0), device=device, dtype=torch.float32)
                ok_t = torch.tensor(ph_ok.astype(np.float32), device=device, dtype=torch.float32)
                feat_ph_cnt += (ok_t[:, None] * act_bin).sum(dim=0, dtype=torch.float64)
                feat_ph_bin_sum += (ph_t[:, None] * act_bin).sum(dim=0, dtype=torch.float64)
                feat_ph_w_sum += (ph_t[:, None] * z).sum(dim=0, dtype=torch.float64)

            pc = phast_all[idx, warmup:L]
            pc_ok = np.isfinite(pc)
            if pc_ok.any():
                pc_valid_vals.append(pc[pc_ok])
                pc_t = torch.tensor(np.where(pc_ok, pc, 0.0), device=device, dtype=torch.float32)
                ok_t = torch.tensor(pc_ok.astype(np.float32), device=device, dtype=torch.float32)
                feat_pc_cnt += (ok_t[:, None] * act_bin).sum(dim=0, dtype=torch.float64)
                feat_pc_bin_sum += (pc_t[:, None] * act_bin).sum(dim=0, dtype=torch.float64)
                feat_pc_w_sum += (pc_t[:, None] * z).sum(dim=0, dtype=torch.float64)

            # 28 Human TF + RBP/Splicing Motifs
            mm = scan_motifs_mask(seqs[bi])[warmup:L]  # [Lw, M]
            motif_tok_cnt += mm.sum(axis=0)
            mm_t = torch.tensor(mm, device=device, dtype=torch.float32)
            feat_motif_sum += z.T @ mm_t
            feat_motif_bin += act_bin.T @ mm_t

            # Genomic stratum
            si = strat_to_i[rec.get("sampling_stratum", "other")]
            feat_strat_sum[:, si] += z.sum(dim=0)
            strat_tok_cnt[si] += Lw
            total_tokens += Lw

        if (i0 // bs) % 16 == 0:
            print(f"  [stage1] {min(i0+bs, N)}/{N} seqs ({time.time()-t0:.1f}s)", flush=True)

    ph_cat = np.concatenate(ph_valid_vals)
    pc_cat = np.concatenate(pc_valid_vals)
    np.savez_compressed(
        out_path,
        total_tokens=np.int64(total_tokens),
        phylop_mean=np.float64(ph_cat.mean()),
        phylop_sd=np.float64(ph_cat.std()),
        phast_mean=np.float64(pc_cat.mean()),
        feat_cnt=feat_cnt.cpu().numpy(),
        feat_sum=feat_sum.cpu().numpy(),
        feat_sum_sq=feat_sum_sq.cpu().numpy(),
        feat_run_cont=feat_run_cont.cpu().numpy(),
        feat_max_act=feat_max.cpu().numpy(),
        feat_phylop_cnt=feat_ph_cnt.cpu().numpy(),
        feat_phylop_bin_sum=feat_ph_bin_sum.cpu().numpy(),
        feat_phylop_w_sum=feat_ph_w_sum.cpu().numpy(),
        feat_phast_cnt=feat_pc_cnt.cpu().numpy(),
        feat_phast_bin_sum=feat_pc_bin_sum.cpu().numpy(),
        feat_phast_w_sum=feat_pc_w_sum.cpu().numpy(),
        motif_names=np.array([m[0] for m in MOTIF_SPECS]),
        motif_tok_cnt=motif_tok_cnt,
        feat_motif_sum=feat_motif_sum.cpu().numpy(),
        feat_motif_bin=feat_motif_bin.cpu().numpy(),
        strata_names=np.array(strata_names),
        strat_tok_cnt=strat_tok_cnt,
        feat_strat_sum=feat_strat_sum.cpu().numpy(),
    )
    print(f"[stage1] Saved {out_path.name} ({out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def run_stage2_odd_dhs_12k(model, tokenizer, sae: InferJumpReLUSAE, odd_seqs: dict, bundle_dir: Path, out_dir: Path, device: torch.device):
    out_path = out_dir / "stage2_20b_odd_dhs_12k_atlas.npz"
    if out_path.exists():
        print(f"[stage2] Exists, skipping: {out_path}", flush=True)
        return

    print("\n=== STAGE 2: Odd-Chr 12,000-Locus 10-Organ Lineage & 28-Motif Atlas (512 bp windows) ===", flush=True)
    t0 = time.time()
    df = pd.read_csv(bundle_dir / "odd_dhs_12k.tsv", sep="\t")
    N = len(df)
    F_dim = sae.d_hidden
    K = len(ORGAN_AXES)
    M = len(MOTIF_SPECS)

    meul_comps = sorted(df["meuleman_comp"].astype(str).unique())
    comp_to_i = {c: i for i, c in enumerate(meul_comps)}
    C = len(meul_comps)

    org_mat = np.column_stack([df[f"org_{ax}"].values.astype(np.float32) for ax in ORGAN_AXES])  # (N, 10)
    enc_mat = np.column_stack([df[f"enc_{ax}"].values.astype(np.float32) for ax in ORGAN_AXES])  # (N, 10)
    is_dhs = df["is_dhs"].values.astype(np.float32)
    comp_ids = np.array([comp_to_i[str(c)] for c in df["meuleman_comp"].values], dtype=np.int32)

    feat_org_sum = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_org_cnt = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_org_tok_cnt = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_org_run_cont = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_enc_sum = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_enc_cnt = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
    feat_bg_sum = torch.zeros(F_dim, device=device, dtype=torch.float32)
    feat_bg_cnt = torch.zeros(F_dim, device=device, dtype=torch.float32)
    feat_bg_tok_cnt = torch.zeros(F_dim, device=device, dtype=torch.float32)
    feat_bg_run_cont = torch.zeros(F_dim, device=device, dtype=torch.float32)
    feat_comp_sum = torch.zeros((F_dim, C), device=device, dtype=torch.float32)
    feat_motif_sum = torch.zeros((F_dim, M), device=device, dtype=torch.float32)
    motif_tok_cnt = np.zeros(M, dtype=np.float64)

    # Also build compact sparse CSR matrix (12,000 x 65,536) storing top-128 pooled core activations per locus!
    # 12,000 x 128 = 1.54M entries (~9 MB compressed!) -> enables fast exact L2-LogReg/Ridge on Mac!
    TOP_K_SAVE = 128
    csr_indices = np.zeros((N, TOP_K_SAVE), dtype=np.int32)
    csr_data = np.zeros((N, TOP_K_SAVE), dtype=np.float16)

    win = 512
    half = win // 2
    core_lo, core_hi = half - 64, half + 64  # central 128bp summit core
    bs = 32
    valid_rows = np.ones(N, dtype=np.bool_)

    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        seqs = []
        for idx in range(i0, i1):
            ch = "chr" + str(df["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(df["pos1"].iloc[idx]) - 1
            s_ch = odd_seqs[ch]
            st = max(0, min(p0 - half, len(s_ch) - win))
            seq = s_ch[st : st + win].upper()
            if len(seq) != win or seq.count("N") > 25:
                seq = "A" * win
                valid_rows[idx] = False
            seqs.append(seq)

        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        h = forward_backbone_full(model, ids, sae.target_block, sae.hook_sub)  # [B, 512, d]
        h_core = h[:, core_lo:core_hi, :]  # [B, 128, d]
        B_cur = h_core.shape[0]
        z_flat = sae.encode(h_core.reshape(-1, sae.d_in))  # [B*128, F]
        z_b = z_flat.reshape(B_cur, core_hi - core_lo, F_dim)  # [B, 128, F]

        # Mean pooled activation + per-organ run continuity (organ-conditioned sharpness!) over 128bp core
        z_mean = z_b.mean(dim=1)  # [B, F]
        z_pres = (z_mean > 0.05).to(torch.float32)
        ab_b = (z_b > 0).to(torch.float32)
        tok_cnt_b = ab_b.sum(dim=1)                              # [B, F]
        run_cont_b = (ab_b[:, 1:, :] * ab_b[:, :-1, :]).sum(dim=1)  # [B, F]
        del ab_b

        # Save top-128 features per locus
        tv, ti = torch.topk(z_mean, k=TOP_K_SAVE, dim=-1, sorted=False)
        csr_indices[i0:i1] = ti.cpu().numpy().astype(np.int32)
        csr_data[i0:i1] = tv.cpu().numpy().astype(np.float16)

        # Accumulate organ & background profiles (mask invalid N-heavy rows)
        vm = torch.tensor(valid_rows[i0:i1].astype(np.float32), device=device)[:, None]
        om_t = torch.tensor(org_mat[i0:i1], device=device) * vm
        em_t = torch.tensor(enc_mat[i0:i1], device=device) * vm
        bg_t = torch.tensor((1.0 - is_dhs[i0:i1])[:, None], device=device) * vm

        feat_org_sum += z_mean.T @ om_t
        feat_org_cnt += z_pres.T @ om_t
        feat_org_tok_cnt += tok_cnt_b.T @ om_t
        feat_org_run_cont += run_cont_b.T @ om_t
        feat_enc_sum += z_mean.T @ em_t
        feat_enc_cnt += z_pres.T @ em_t
        feat_bg_sum += (z_mean * bg_t).sum(dim=0)
        feat_bg_cnt += (z_pres * bg_t).sum(dim=0)
        feat_bg_tok_cnt += (tok_cnt_b * bg_t).sum(dim=0)
        feat_bg_run_cont += (run_cont_b * bg_t).sum(dim=0)

        # Meuleman component accumulation
        c_oh = F.one_hot(torch.tensor(comp_ids[i0:i1], device=device, dtype=torch.long), num_classes=C).to(torch.float32) * vm
        feat_comp_sum += z_mean.T @ c_oh

        # 28 Human TF/RBP motif scan across central 128bp core tokens
        mm_batch = np.stack([scan_motifs_mask(s)[core_lo:core_hi] for s in seqs], axis=0)  # [B, 128, M]
        mm_batch *= valid_rows[i0:i1, None, None]
        motif_tok_cnt += mm_batch.sum(axis=(0, 1))
        mm_t = torch.tensor(mm_batch.reshape(-1, M), device=device, dtype=torch.float32)
        feat_motif_sum += z_flat.T @ mm_t

        if (i0 // bs) % 40 == 0:
            tps = (i1 * win) / max(time.time() - t0, 1e-3)
            print(f"  [stage2] {i1}/{N} DHS loci ({time.time()-t0:.1f}s, {tps:.0f} tok/s)", flush=True)

    np.savez_compressed(
        out_path,
        organ_axes=np.array(ORGAN_AXES),
        meuleman_comps=np.array(meul_comps),
        motif_names=np.array([m[0] for m in MOTIF_SPECS]),
        valid_rows=valid_rows,
        n_org_valid=(org_mat * valid_rows[:, None]).sum(axis=0),
        n_enc_valid=(enc_mat * valid_rows[:, None]).sum(axis=0),
        n_bg_valid=float(((1.0 - is_dhs) * valid_rows).sum()),
        motif_tok_cnt=motif_tok_cnt,
        feat_org_sum=feat_org_sum.cpu().numpy(),
        feat_org_cnt=feat_org_cnt.cpu().numpy(),
        feat_org_tok_cnt=feat_org_tok_cnt.cpu().numpy(),
        feat_org_run_cont=feat_org_run_cont.cpu().numpy(),
        feat_enc_sum=feat_enc_sum.cpu().numpy(),
        feat_enc_cnt=feat_enc_cnt.cpu().numpy(),
        feat_bg_sum=feat_bg_sum.cpu().numpy(),
        feat_bg_cnt=feat_bg_cnt.cpu().numpy(),
        feat_bg_tok_cnt=feat_bg_tok_cnt.cpu().numpy(),
        feat_bg_run_cont=feat_bg_run_cont.cpu().numpy(),
        feat_comp_sum=feat_comp_sum.cpu().numpy(),
        feat_motif_sum=feat_motif_sum.cpu().numpy(),
        top128_indices=csr_indices,
        top128_values=csr_data,
    )
    print(f"[stage2] Saved {out_path.name} ({out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def score_variant_set(
    name: str,
    df: pd.DataFrame,
    pos_col: str,
    fastas: dict,
    model,
    tokenizer,
    sae: InferJumpReLUSAE,
    out_prefix: Path,
    device: torch.device,
    win_len: int = 2049,
    batch_pairs: int = 2,
    bidirectional: bool = True,
):
    """Score ref vs alt for every SNV in df (exact bidirectional fwd+revcomp causal deltas by default),
    saving sparse CSR loss/gain (causal downstream w64=[0..64] & w0=[0..4] averaged over strands),
    top-128 bidirectional ref-core activations (for pure sequence-only organ routing!),
    dense L2 norms, and SAE L0 (to monitor context-length calibration).
    """
    npz_path = out_prefix.with_suffix(".npz")
    tsv_path = out_prefix.with_suffix(".tsv")
    if npz_path.exists() and tsv_path.exists():
        print(f"[{name}] Exists, skipping: {npz_path.name}", flush=True)
        return

    # Enforce odd win_len so index `half` is the exact SNP center on BOTH fwd and revcomp!
    if win_len % 2 == 0:
        win_len += 1
    half = win_len // 2
    N = len(df)
    n_strands = 2 if bidirectional else 1
    print(
        f"\n=== SCORING {name}: {N:,} SNVs (win={win_len} bp, strands={n_strands}, batch_pairs={batch_pairs}) ===",
        flush=True,
    )
    t0 = time.time()
    F_dim = sae.d_hidden

    loss64_data, loss64_idx, loss64_ptr = [], [], [0]
    gain64_data, gain64_idx, gain64_ptr = [], [], [0]
    loss0_data, loss0_idx, loss0_ptr = [], [], [0]
    gain0_data, gain0_idx, gain0_ptr = [], [], [0]

    TOP_REF = 128
    ref_core_idx = np.zeros((N, TOP_REF), dtype=np.int32)
    ref_core_val = np.zeros((N, TOP_REF), dtype=np.float16)

    dense_l2_w0 = np.zeros(N, dtype=np.float32)
    dense_l2_w64 = np.zeros(N, dtype=np.float32)
    dense_cos_w0 = np.zeros(N, dtype=np.float32)
    sae_ref_l0 = np.zeros(N, dtype=np.float32)
    ref_match_ok = np.zeros(N, dtype=np.int8)

    # Strictly causal model: delta is nonzero ONLY at [half .. half+64]; ref_core uses [-32 .. +32]
    # Encode [half-32 : half+65] (97 bp) for ref (covers both core & causal downstream) and [half : half+65] (65 bp) for alt!
    ref_lo, ref_hi = half - 32, half + 65  # 97 bp; downstream [0..64] sits at slice [32:97], core sits at [0:65]
    alt_lo, alt_hi = half, half + 65       # 65 bp; exact causal downstream [0..64]

    for i0 in range(0, N, batch_pairs):
        i1 = min(i0 + batch_pairs, N)
        B = i1 - i0
        fwd_refs, fwd_alts, rc_refs, rc_alts = [], [], [], []
        for idx in range(i0, i1):
            ch = "chr" + str(df["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(df[pos_col].iloc[idx]) - 1
            ref_b = str(df["ref"].iloc[idx]).upper()
            alt_b = str(df["alt"].iloc[idx]).upper()
            s_ch = fastas[ch]
            seq_r = s_ch[p0 - half : p0 + half + 1].upper()
            assert len(seq_r) == win_len, f"Boundary error at {ch}:{p0} (len={len(seq_r)})"
            if seq_r[half] == ref_b:
                ref_match_ok[idx] = 1
            else:
                seq_r = seq_r[:half] + ref_b + seq_r[half + 1 :]
            seq_a = seq_r[:half] + alt_b + seq_r[half + 1 :]
            fwd_refs.append(seq_r)
            fwd_alts.append(seq_a)
            if bidirectional:
                rc_refs.append(s6c.revcomp(seq_r))
                rc_alts.append(s6c.revcomp(seq_a))

        if bidirectional:
            all_seqs = fwd_refs + fwd_alts + rc_refs + rc_alts  # [4*B, win_len]
        else:
            all_seqs = fwd_refs + fwd_alts                      # [2*B, win_len]

        ids = torch.tensor([tokenizer.tokenize(s) for s in all_seqs], dtype=torch.long, device=device)
        h_all = forward_backbone_full(model, ids, sae.target_block, sae.hook_sub)

        loss64_acc = torch.zeros((B, F_dim), device=device, dtype=torch.float32)
        gain64_acc = torch.zeros((B, F_dim), device=device, dtype=torch.float32)
        loss0_acc = torch.zeros((B, F_dim), device=device, dtype=torch.float32)
        gain0_acc = torch.zeros((B, F_dim), device=device, dtype=torch.float32)
        ref_core_acc = torch.zeros((B, F_dim), device=device, dtype=torch.float32)
        dl2_64_acc = np.zeros(B, dtype=np.float32)
        dl2_0_acc = np.zeros(B, dtype=np.float32)
        dcos_0_acc = np.zeros(B, dtype=np.float32)
        l0_acc = np.zeros(B, dtype=np.float32)

        strand_slices = [(0, B), (2 * B, 3 * B)] if bidirectional else [(0, B)]
        w_strand = 1.0 / len(strand_slices)

        for r_off, a_off in strand_slices:
            h_ref = h_all[r_off : r_off + B]
            h_alt = h_all[a_off : a_off + B]

            dh_w64 = h_alt[:, alt_lo:alt_hi, :].float() - h_ref[:, alt_lo:alt_hi, :].float()
            dl2_64_acc += w_strand * dh_w64.norm(dim=-1).mean(dim=-1).cpu().numpy()
            hr0 = h_ref[:, half, :].float()
            ha0 = h_alt[:, half, :].float()
            dl2_0_acc += w_strand * (ha0 - hr0).norm(dim=-1).cpu().numpy()
            dcos_0_acc += w_strand * F.cosine_similarity(hr0, ha0, dim=-1).cpu().numpy()

            # Encode ref [half-32 : half+65] (97 bp) and alt [half : half+65] (65 bp)
            zr_97 = sae.encode(h_ref[:, ref_lo:ref_hi, :].reshape(-1, sae.d_in)).reshape(B, 97, F_dim)
            za_65 = sae.encode(h_alt[:, alt_lo:alt_hi, :].reshape(-1, sae.d_in)).reshape(B, 65, F_dim)
            zr_65 = zr_97[:, 32:97, :]  # exact causal downstream [half .. half+64]
            dz = za_65 - zr_65          # [B, 65, F]

            loss64_acc += w_strand * F.relu(-dz).sum(dim=1)
            gain64_acc += w_strand * F.relu(dz).sum(dim=1)
            loss0_acc += w_strand * F.relu(-dz[:, :5, :]).sum(dim=1)
            gain0_acc += w_strand * F.relu(dz[:, :5, :]).sum(dim=1)
            ref_core_acc += w_strand * zr_97[:, :65, :].mean(dim=1)  # centered [-32 .. +32]
            l0_acc += w_strand * (zr_65 > 0).float().sum(dim=-1).mean(dim=-1).cpu().numpy()

        dense_l2_w64[i0:i1] = dl2_64_acc
        dense_l2_w0[i0:i1] = dl2_0_acc
        dense_cos_w0[i0:i1] = dcos_0_acc
        sae_ref_l0[i0:i1] = l0_acc

        rv, ri = torch.topk(ref_core_acc, k=TOP_REF, dim=-1, sorted=False)
        ref_core_idx[i0:i1] = ri.cpu().numpy().astype(np.int32)
        ref_core_val[i0:i1] = rv.cpu().numpy().astype(np.float16)

        for bi in range(B):
            for mat, d_lst, i_lst, p_lst in [
                (loss64_acc[bi], loss64_data, loss64_idx, loss64_ptr),
                (gain64_acc[bi], gain64_data, gain64_idx, gain64_ptr),
                (loss0_acc[bi], loss0_data, loss0_idx, loss0_ptr),
                (gain0_acc[bi], gain0_data, gain0_idx, gain0_ptr),
            ]:
                nz = torch.nonzero(mat > 1e-3, as_tuple=False).squeeze(-1)
                if nz.numel() > 0:
                    i_lst.append(nz.cpu().numpy().astype(np.int32))
                    d_lst.append(mat[nz].cpu().numpy().astype(np.float32))
                p_lst.append(p_lst[-1] + int(nz.numel()))

        if (i0 // batch_pairs) % 25 == 0 or i1 == N:
            tps = (2 * n_strands * i1 * win_len) / max(time.time() - t0, 1e-3)
            print(
                f"  [{name}] {i1}/{N} SNVs ({time.time()-t0:.1f}s, {tps:.0f} tok/s, mean_L0={sae_ref_l0[:i1].mean():.1f})",
                flush=True,
            )

    def _cat_i(lst):
        return np.concatenate(lst) if lst else np.zeros(0, dtype=np.int32)

    def _cat_f(lst):
        return np.concatenate(lst) if lst else np.zeros(0, dtype=np.float32)

    np.savez_compressed(
        npz_path,
        shape=np.array([N, F_dim], dtype=np.int64),
        win_len=np.int32(win_len),
        bidirectional=np.int8(1 if bidirectional else 0),
        loss_w64_data=_cat_f(loss64_data),
        loss_w64_indices=_cat_i(loss64_idx),
        loss_w64_indptr=np.array(loss64_ptr, dtype=np.int64),
        gain_w64_data=_cat_f(gain64_data),
        gain_w64_indices=_cat_i(gain64_idx),
        gain_w64_indptr=np.array(gain64_ptr, dtype=np.int64),
        loss_w0_data=_cat_f(loss0_data),
        loss_w0_indices=_cat_i(loss0_idx),
        loss_w0_indptr=np.array(loss0_ptr, dtype=np.int64),
        gain_w0_data=_cat_f(gain0_data),
        gain_w0_indices=_cat_i(gain0_idx),
        gain_w0_indptr=np.array(gain0_ptr, dtype=np.int64),
        ref_core_top128_idx=ref_core_idx,
        ref_core_top128_val=ref_core_val,
    )

    out_df = df.copy()
    out_df["ref_match_hg38"] = ref_match_ok
    out_df["dense_l2_w0"] = dense_l2_w0
    out_df["dense_l2_w64"] = dense_l2_w64
    out_df["dense_cos_w0"] = dense_cos_w0
    out_df["sae_ref_l0"] = sae_ref_l0
    out_df.to_csv(tsv_path, sep="\t", index=False)
    print(
        f"[{name}] DONE in {time.time()-t0:.1f}s | ref_match={int(ref_match_ok.sum())}/{N} | "
        f"mean_L0={sae_ref_l0.mean():.2f} | saved {npz_path.name} ({npz_path.stat().st_size/1e6:.2f} MB)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae-ckpt", type=str, required=True)
    ap.add_argument("--bundle-dir", type=str, default="/content/step6e_bundle")
    ap.add_argument("--fasta-odd-dir", type=str, default="/content/hg38_odd")
    ap.add_argument("--fasta-even-dir", type=str, default="/content/hg38_even")
    ap.add_argument("--out-dir", type=str, default="/content/step6e_20b_scored")
    ap.add_argument("--variant-win-len", type=int, default=2049)
    ap.add_argument("--batch-pairs", type=int, default=2)
    ap.add_argument("--single-strand", action="store_true", help="Disable bidirectional fwd+revcomp averaging")
    ap.add_argument("--stages", type=str, default="1,2,3,4,5,6")
    args = ap.parse_args()

    bidirectional = not args.single_strand
    stages = {int(x) for x in args.stages.split(",") if x.strip()}
    bundle_dir = Path(args.bundle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    print("=== STEP 6E: EVO 2 20B BLOCKS.19 65K SAE ATLAS & VARIANT SCORING ===", flush=True)
    sae = InferJumpReLUSAE(Path(args.sae_ckpt), device)
    model, tokenizer = s6c.load_truncated_evo2_20b(sae.target_block, sae.hook_sub, sae.mmaemu_blocks, device)

    # Load odd-chr FASTAs (already cached on Colab from step6c!)
    odd_fastas = load_chrom_fastas(s6c.ODD_CHROMS, Path(args.fasta_odd_dir))

    if 1 in stages:
        run_stage1_odd_cons_motif(model, tokenizer, sae, bundle_dir, out_dir, device)

    if 2 in stages:
        run_stage2_odd_dhs_12k(model, tokenizer, sae, odd_fastas, bundle_dir, out_dir, device)

    if 3 in stages:
        df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
        score_variant_set(
            "stage3_odd_2952", df_odd, "pos1", odd_fastas, model, tokenizer, sae,
            out_dir / "stage3_20b_odd_2952_sparse", device, args.variant_win_len, args.batch_pairs, bidirectional
        )

    # Load even-chr FASTAs only when needed (Stages 4, 5, 6)
    if stages & {4, 5, 6}:
        even_fastas = load_chrom_fastas(EVEN_CHROMS, Path(args.fasta_even_dir))
        all_fastas = {**odd_fastas, **even_fastas}

        if 4 in stages:
            df_hd = pd.read_csv(bundle_dir / "hd_940.tsv", sep="\t")
            score_variant_set(
                "stage4_hd_940", df_hd, "pos1", all_fastas, model, tokenizer, sae,
                out_dir / "stage4_20b_hd_940_sparse", device, args.variant_win_len, args.batch_pairs, bidirectional
            )

        if 5 in stages:
            df_dev = pd.read_csv(bundle_dir / "dev_tg_2250.tsv", sep="\t")
            score_variant_set(
                "stage5_dev_tg_2250", df_dev, "pos", all_fastas, model, tokenizer, sae,
                out_dir / "stage5_20b_dev_tg_2250_sparse", device, args.variant_win_len, args.batch_pairs, bidirectional
            )

        if 6 in stages:
            df_sealed = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
            score_variant_set(
                "stage6_sealed_tg_4200", df_sealed, "pos", all_fastas, model, tokenizer, sae,
                out_dir / "stage6_20b_sealed_tg_4200_sparse", device, args.variant_win_len, args.batch_pairs, bidirectional
            )

    print("\n=== STEP 6E COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
