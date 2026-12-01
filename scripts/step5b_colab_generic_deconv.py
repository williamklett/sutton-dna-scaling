"""Step 5b (Colab A100): Extract complete sparse 32,768-dim Evo 2 Layer-26 SAE representations
for Principled Generic Deconvolution (Methods 1, 2, 3) + HD 940 + Even-Chr TraitGym 2,250.

Stages:
  1. 512 odd-chr reference windows (~2 min):
     - Base-level PhyloP-447way & PhastCons-100way sufficient stats + streaming multi-feature Ridge (Method 3)
     - Intrinsic annotation-free spatial sharpness / run-length / firing stats (Method 2)
  2. Odd-chr Purifying-Selection calibration (~22 min):
     - ~1,200 odd-chr 1000G EUR AF>5% SNPs paired with exact local (±[40..450] bp) 3-mer-matched
       non-polymorphic de novo twins (shared reference window -> 3 passes/pair!)
     - + 600 global odd-chr 3-mer-matched non-polymorphic de novo mutations
     - Saves exact full sparse 32,768-dim (loss_exp, gain_exp, loss_w64, gain_w64) CSR matrices!
  3. Full Evaluation Benchmark Sparse Extraction (dual-strand averaged, ~53 min):
     - All 940 HD GWAS SNVs -> hd_sparse_sae.npz
     - All 2,250 strictly held-out even-chr TraitGym variants -> traitgym_sparse_sae.npz
"""
import argparse
import gzip
import json
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

REV_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
WINDOW_LEN = 2049
HALF = WINDOW_LEN // 2  # 1024
WARMUP = 128


def revcomp(seq: str) -> str:
    return seq.translate(REV_COMP)[::-1]


class BatchTopKTiedSAE(torch.nn.Module):
    def __init__(self, d_in: int, d_hidden: int, k: int, device, dtype):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.W = torch.nn.Parameter(torch.empty((d_in, d_hidden)))
        self.b_enc = torch.nn.Parameter(torch.zeros(d_hidden))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_in))
        self.to(device=device, dtype=dtype)

    def encode_jumprelu(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        f = F.relu(x @ self.W + self.b_enc)
        return torch.where(f >= threshold, f, torch.zeros_like(f))


def load_goodfire_sae(device, dtype=torch.bfloat16) -> BatchTopKTiedSAE:
    path = hf_hub_download(
        repo_id="Goodfire/Evo-2-Layer-26-Mixed",
        filename="sae-layer26-mixed-expansion_8-k_64.pt",
        repo_type="model",
    )
    sd = torch.load(path, weights_only=True, map_location="cpu")
    clean = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    sae = BatchTopKTiedSAE(d_in=4096, d_hidden=32768, k=64, device=device, dtype=dtype)
    sae.load_state_dict(clean)
    sae.eval().requires_grad_(False)
    print(f"Loaded Goodfire Layer-26 SAE: d_in={sae.d_in}, d_hidden={sae.d_hidden}", flush=True)
    return sae


def forward_evo2_with_block26(evo2_model, seq: str, device):
    toks = torch.tensor([evo2_model.tokenizer.tokenize(seq)], dtype=torch.long, device=device)
    captured = {}

    def hook(_module, _inp, out):
        t = out[0] if isinstance(out, tuple) else out
        captured["b26"] = t.detach()

    handle = evo2_model.model.blocks[26].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            out = evo2_model.model(toks)
            logits = out[0] if isinstance(out, tuple) else out
    finally:
        handle.remove()
    return logits, captured["b26"], toks


def compute_logprobs(logits: torch.Tensor, toks: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = toks[:, 1:].unsqueeze(-1)
    return lp.gather(-1, target).squeeze(-1)  # [1, L-1]


def download_and_load_chroms(chroms: list, fasta_dir: Path) -> dict:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for ch in sorted(set(str(c) for c in chroms), key=lambda x: int(x)):
        gz_path = fasta_dir / f"chr{ch}.fa.gz"
        if not gz_path.exists() or gz_path.stat().st_size < 100000:
            url = f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/chr{ch}.fa.gz"
            print(f"Downloading {url} ...", flush=True)
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url, gz_path)
                    break
                except Exception as e:
                    print(f"  retry {attempt+1} for chr{ch}: {e}", flush=True)
                    time.sleep(3)
        t0 = time.time()
        parts = []
        with gzip.open(gz_path, "rt") as f:
            for line in f:
                if not line.startswith(">"):
                    parts.append(line.strip().upper())
        seqs[str(ch)] = "".join(parts)
        print(f"  Loaded chr{ch}: {len(seqs[str(ch)]):,} bp ({time.time()-t0:.1f}s)", flush=True)
    return seqs


class SparseRowBuilder:
    """Accumulate sparse 32,768-dim float32 rows and finalize to scipy CSR."""

    def __init__(self, n_cols: int = 32768):
        self.n_cols = n_cols
        self.indptr = [0]
        self.indices = []
        self.data = []

    def append(self, vec_t: torch.Tensor, min_val: float = 1e-4):
        nz = torch.nonzero(vec_t > min_val, as_tuple=False).squeeze(-1)
        if nz.numel() > 0:
            idx_np = nz.cpu().numpy().astype(np.int32)
            val_np = vec_t[nz].cpu().numpy().astype(np.float32)
            self.indices.append(idx_np)
            self.data.append(val_np)
            self.indptr.append(self.indptr[-1] + len(idx_np))
        else:
            self.indptr.append(self.indptr[-1])

    def to_csr(self) -> sp.csr_matrix:
        idx = np.concatenate(self.indices) if self.indices else np.zeros(0, dtype=np.int32)
        dat = np.concatenate(self.data) if self.data else np.zeros(0, dtype=np.float32)
        return sp.csr_matrix((dat, idx, np.array(self.indptr, dtype=np.int64)), shape=(len(self.indptr) - 1, self.n_cols))


def save_sparse_bundle(out_path: Path, meta_df: pd.DataFrame, mats: dict):
    payload = {}
    for name, mat in mats.items():
        csr = mat.to_csr() if isinstance(mat, SparseRowBuilder) else mat
        payload[f"{name}_data"] = csr.data.astype(np.float32)
        payload[f"{name}_indices"] = csr.indices.astype(np.int32)
        payload[f"{name}_indptr"] = csr.indptr.astype(np.int64)
        payload[f"{name}_shape"] = np.array(csr.shape, dtype=np.int64)
    np.savez_compressed(out_path, **payload)
    meta_df.to_csv(out_path.with_suffix(".tsv"), sep="\t", index=False)
    print(f"Saved {out_path} ({out_path.stat().st_size/1e6:.2f} MB) + TSV ({len(meta_df)} rows)", flush=True)


def extract_local_sae_deltas(h_r: torch.Tensor, h_a: torch.Tensor, center: int, sae: BatchTopKTiedSAE, theta: float, exp_w: torch.Tensor):
    """Given single-strand [1, L, 4096] ref/alt activations and SNP index `center`, compute 32,768-dim deltas."""
    s64 = slice(center - 64, center + 65)  # 129 tokens
    f_r = sae.encode_jumprelu(h_r[0, s64, :].to(sae.W.dtype), theta).float()  # [129, 32768]
    f_a = sae.encode_jumprelu(h_a[0, s64, :].to(sae.W.dtype), theta).float()
    df = f_a - f_r
    loss = F.relu(-df)  # ref > alt
    gain = F.relu(df)   # alt > ref

    loss_w64 = loss.sum(dim=0)                    # [32768]
    gain_w64 = gain.sum(dim=0)
    loss_exp = (loss * exp_w[:, None]).sum(dim=0)  # exponentially decayed around offset 0 (lambda=8bp)
    gain_exp = (gain * exp_w[:, None]).sum(dim=0)

    dh = h_a[0].float() - h_r[0].float()
    dh_l2 = torch.linalg.norm(dh, dim=-1)
    scalars = {
        "dense_l2_w0": float(dh_l2[center].item()),
        "dense_l2_mean_w64": float(dh_l2[s64].mean().item()),
        "dense_l2_mean_full": float(dh_l2[WARMUP:].mean().item()),
    }
    return loss_w64, gain_w64, loss_exp, gain_exp, scalars


def run_stage1_odd_conservation_and_sharpness(evo2_model, sae: BatchTopKTiedSAE, theta: float, bundle_dir: Path, out_dir: Path, device):
    print("\n=== STAGE 1: 512 ODD-CHR REFERENCE WINDOWS (PhyloP-447 + PhastCons + Spatial Sharpness) ===", flush=True)
    with open(bundle_dir / "odd_ref_512_seqs.jsonl") as f:
        ref_rows = [json.loads(line) for line in f]
    cons = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons["phyloP447way"]   # [512, 2049]
    phast_all = cons["phastCons100way"]  # [512, 2049]

    N = len(ref_rows)
    D = sae.d_hidden
    # Exact replay gate on window 0
    l1, h1, _ = forward_evo2_with_block26(evo2_model, ref_rows[0]["sequence"], device)
    l2, h2, _ = forward_evo2_with_block26(evo2_model, ref_rows[0]["sequence"], device)
    assert float((h1.float() - h2.float()).abs().max().item()) == 0.0
    assert float((l1.float() - l2.float()).abs().max().item()) == 0.0
    print("Gate 2A replay verified (max|dh|=0.0, max|dlogits|=0.0)", flush=True)

    feat_cnt = torch.zeros(D, dtype=torch.float64, device=device)
    feat_sum = torch.zeros(D, dtype=torch.float64, device=device)
    feat_sum_sq = torch.zeros(D, dtype=torch.float64, device=device)
    feat_run_cont = torch.zeros(D, dtype=torch.float64, device=device)
    feat_max_act = torch.zeros(D, dtype=torch.float32, device=device)

    feat_phylop_cnt = torch.zeros(D, dtype=torch.float64, device=device)
    feat_phylop_bin_sum = torch.zeros(D, dtype=torch.float64, device=device)
    feat_phylop_w_sum = torch.zeros(D, dtype=torch.float64, device=device)
    feat_phast_cnt = torch.zeros(D, dtype=torch.float64, device=device)
    feat_phast_bin_sum = torch.zeros(D, dtype=torch.float64, device=device)
    feat_phast_w_sum = torch.zeros(D, dtype=torch.float64, device=device)

    # Also train 3 online Ridge linear probes on GPU directly from F[t] -> PhyloP447 (384 train / 128 val odd-chr split!)
    # Optimize Ridge objective across 1 streaming pass (or 2 epochs on cached top-k? Even cleaner: AdamW on standardized PhyloP!)
    p_valid_global = phylop_all[:, WARMUP:]
    p_mean = float(np.nanmean(p_valid_global))
    p_sd = float(np.nanstd(p_valid_global) + 1e-8)
    pc_mean = float(np.nanmean(phast_all[:, WARMUP:]))
    print(f"Global odd-chr steady-state PhyloP447 mean={p_mean:.4f}, sd={p_sd:.4f} | PhastCons mean={pc_mean:.4f}", flush=True)

    # Multi-lambda streaming SGD/AdamW Ridge weights predicting standardized PhyloP from f_jr
    lambdas = [1e-3, 1e-2, 1e-1]
    w_ridges = [torch.zeros(D, dtype=torch.float32, device=device, requires_grad=True) for _ in lambdas]
    b_ridges = [torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True) for _ in lambdas]
    opts = [torch.optim.AdamW([w, b], lr=3e-3, weight_decay=lam) for w, b, lam in zip(w_ridges, b_ridges, lambdas)]
    val_sse = [0.0 for _ in lambdas]
    val_sst = 0.0
    val_n = 0

    tot_tokens = 0
    t0 = time.time()
    for i, rec in enumerate(ref_rows):
        _, h, _ = forward_evo2_with_block26(evo2_model, rec["sequence"], device)
        f = sae.encode_jumprelu(h[0, WARMUP:, :].to(sae.W.dtype), theta).float()  # [1921, 32768]
        fb = (f > 0).float()

        tot_tokens += f.shape[0]
        feat_cnt += fb.sum(dim=0, dtype=torch.float64)
        feat_sum += f.sum(dim=0, dtype=torch.float64)
        feat_sum_sq += (f * f).sum(dim=0, dtype=torch.float64)
        feat_run_cont += (fb[:-1] * fb[1:]).sum(dim=0, dtype=torch.float64)
        feat_max_act = torch.maximum(feat_max_act, f.max(dim=0).values)

        # PhyloP447
        yp_np = phylop_all[i, WARMUP:]
        mp = np.isfinite(yp_np)
        if mp.any():
            yp = torch.tensor(np.nan_to_num(yp_np, nan=0.0), dtype=torch.float32, device=device)
            mp_t = torch.tensor(mp.astype(np.float32), dtype=torch.float32, device=device)
            feat_phylop_cnt += (fb.T @ mp_t).double()
            feat_phylop_bin_sum += (fb.T @ (yp * mp_t)).double()
            feat_phylop_w_sum += (f.T @ (yp * mp_t)).double()

            # Streaming Ridge: first 384 windows train, last 128 windows internal odd-chr R^2 check
            y_std = (yp[mp] - p_mean) / p_sd
            f_sub = f[mp].detach()
            if i < 384:
                for w, b, opt in zip(w_ridges, b_ridges, opts):
                    opt.zero_grad()
                    pred = f_sub @ w + b
                    loss = F.mse_loss(pred, y_std)
                    loss.backward()
                    opt.step()
            else:
                with torch.no_grad():
                    val_sst += float(((y_std - y_std.mean()) ** 2).sum().item())
                    val_n += int(y_std.numel())
                    for k, (w, b) in enumerate(zip(w_ridges, b_ridges)):
                        pred = f_sub @ w + b
                        val_sse[k] += float(((y_std - pred) ** 2).sum().item())

        # PhastCons100
        yc_np = phast_all[i, WARMUP:]
        mc = np.isfinite(yc_np)
        if mc.any():
            yc = torch.tensor(np.nan_to_num(yc_np, nan=0.0), dtype=torch.float32, device=device)
            mc_t = torch.tensor(mc.astype(np.float32), dtype=torch.float32, device=device)
            feat_phast_cnt += (fb.T @ mc_t).double()
            feat_phast_bin_sum += (fb.T @ (yc * mc_t)).double()
            feat_phast_w_sum += (f.T @ (yc * mc_t)).double()

        if (i + 1) % 128 == 0 or (i + 1) == N:
            print(f"  Stage 1 [{i+1}/{N}] ({time.time()-t0:.1f}s)", flush=True)

    r2_vals = [1.0 - s / max(val_sst, 1e-8) for s in val_sse]
    for lam, r2 in zip(lambdas, r2_vals):
        print(f"  Internal odd-chr PhyloP447 Ridge R^2 (wd={lam}): {r2:.4f} (n_val_tok={val_n:,})", flush=True)

    w_dec_norm = torch.linalg.norm(sae.W.float(), dim=0).cpu().numpy().astype(np.float32)
    np.savez_compressed(
        out_dir / "stage1_odd_conservation_sharpness.npz",
        total_tokens=np.int64(tot_tokens),
        phylop_mean=np.float64(p_mean),
        phylop_sd=np.float64(p_sd),
        phast_mean=np.float64(pc_mean),
        feat_cnt=feat_cnt.cpu().numpy(),
        feat_sum=feat_sum.cpu().numpy(),
        feat_sum_sq=feat_sum_sq.cpu().numpy(),
        feat_run_cont=feat_run_cont.cpu().numpy(),
        feat_max_act=feat_max_act.cpu().numpy(),
        feat_phylop_cnt=feat_phylop_cnt.cpu().numpy(),
        feat_phylop_bin_sum=feat_phylop_bin_sum.cpu().numpy(),
        feat_phylop_w_sum=feat_phylop_w_sum.cpu().numpy(),
        feat_phast_cnt=feat_phast_cnt.cpu().numpy(),
        feat_phast_bin_sum=feat_phast_bin_sum.cpu().numpy(),
        feat_phast_w_sum=feat_phast_w_sum.cpu().numpy(),
        w_dec_norm=w_dec_norm,
        ridge_lambdas=np.array(lambdas),
        ridge_val_r2=np.array(r2_vals),
        w_ridge_phylop=np.stack([w.detach().cpu().numpy().astype(np.float32) for w in w_ridges], axis=0),
    )
    print(f"Saved Stage 1 conservation & sharpness stats ({time.time()-t0:.1f}s)", flush=True)


def run_stage2_odd_selection_calibration(evo2_model, sae: BatchTopKTiedSAE, theta: float, exp_w: torch.Tensor, bundle_dir: Path, out_dir: Path, fasta_dir: Path, device):
    print("\n=== STAGE 2: ODD-CHR PURIFYING-SELECTION CALIBRATION (AF>5% vs Local 3-mer Twins + Global De Novo) ===", flush=True)
    snps = pd.read_csv(bundle_dir / "odd_common_snps.tsv", sep="\t")
    poly_npz = np.load(bundle_dir / "odd_poly_positions.npz")
    poly_sets = {k.replace("chr", ""): set(poly_npz[k].tolist()) for k in poly_npz.files}

    odd_chroms = sorted(snps["chrom"].astype(str).unique().tolist(), key=lambda x: int(x))
    chrom_seqs = download_and_load_chroms(odd_chroms, fasta_dir)

    rng = np.random.default_rng(2026)
    pairs = []
    trimers = []
    n_skip = 0
    for idx, r in snps.iterrows():
        ch = str(r["chrom"])
        pos_c = int(r["pos1"])
        ref = str(r["ref"]).upper()
        alt = str(r["alt"]).upper()
        cseq = chrom_seqs[ch]
        if pos_c < 2000 or pos_c + 2000 >= len(cseq):
            n_skip += 1
            continue
        if cseq[pos_c - 1] != ref:
            n_skip += 1
            continue
        tri = cseq[pos_c - 2 : pos_c + 1]
        if "N" in tri:
            n_skip += 1
            continue
        pset = poly_sets.get(ch, set())
        # Find local non-polymorphic 3-mer match in ±[40..250] bp (fallback ±[40..450] bp)
        found = None
        for max_d in (250, 450):
            cands = []
            for d in range(40, max_d + 1):
                for p_t in (pos_c - d, pos_c + d):
                    if p_t not in pset and cseq[p_t - 2 : p_t + 1] == tri:
                        cands.append(p_t)
            if cands:
                found = int(cands[int(rng.integers(0, len(cands)))])
                break
        if found is None:
            n_skip += 1
            continue
        mid = (pos_c + found) // 2
        start0 = (mid - 1) - HALF
        end0 = start0 + WINDOW_LEN
        ref_win = cseq[start0:end0]
        if len(ref_win) != WINDOW_LEN or "N" in ref_win:
            n_skip += 1
            continue
        c_off = (pos_c - 1) - start0
        t_off = (found - 1) - start0
        if not (200 <= c_off <= WINDOW_LEN - 200 and 200 <= t_off <= WINDOW_LEN - 200):
            n_skip += 1
            continue
        assert ref_win[c_off] == ref and ref_win[t_off] == ref
        pairs.append({
            "pair_id": len(pairs), "chrom": ch, "pool": str(r["pool"]), "af_eur": float(r["af_eur"]),
            "pos_common": pos_c, "pos_twin": found, "ref": ref, "alt": alt, "trimer": tri,
            "ref_win": ref_win, "c_off": c_off, "t_off": t_off,
        })
        trimers.append((tri, ref, alt, ch))

    print(f"Built {len(pairs)} exact local 3-mer-matched odd-chr pairs (skipped {n_skip})", flush=True)

    # Also build 600 global 3-mer-matched non-polymorphic de novo mutations across odd chroms (strictly matching empirical 3-mer spectrum!)
    # Load HD exclusion zones from hd_snv_windows.jsonl
    hd_zones = {}
    with open(bundle_dir / "hd_snv_windows.jsonl") as f:
        for line in f:
            hr = json.loads(line)
            ch_h = str(hr["chrom"]).replace("chr", "")
            p_h = int(hr["pos1"])
            hd_zones.setdefault(ch_h, []).append(p_h)
    hd_excl = {ch: (min(ps) - 2_000_000, max(ps) + 2_000_000) for ch, ps in hd_zones.items()}

    global_denovo = []
    n_global_target = 600
    tri_idx = rng.integers(0, len(trimers), size=n_global_target * 3)
    ti_ptr = 0
    while len(global_denovo) < n_global_target and ti_ptr < len(tri_idx):
        tri, ref, alt, ch = trimers[int(tri_idx[ti_ptr])]
        ti_ptr += 1
        cseq = chrom_seqs[ch]
        pset = poly_sets.get(ch, set())
        ex = hd_excl.get(ch)
        for _ in range(30):
            p = int(rng.integers(2_000_000, len(cseq) - 2_000_000))
            if ex is not None and ex[0] <= p <= ex[1]:
                continue
            # Scan ±500 bp around random landing spot for exact 3-mer match
            sub = cseq[p - 500 : p + 500]
            if "N" in sub:
                continue
            hit = sub.find(tri)
            if hit != -1:
                pos1 = (p - 500) + hit + 2  # 1-based center of 3-mer
                if pos1 in pset:
                    continue
                s0 = (pos1 - 1) - HALF
                w = cseq[s0 : s0 + WINDOW_LEN]
                if len(w) == WINDOW_LEN and "N" not in w and w[HALF] == ref:
                    global_denovo.append({
                        "chrom": ch, "pos1": pos1, "ref": ref, "alt": alt, "trimer": tri, "ref_win": w,
                    })
                    break
    print(f"Built {len(global_denovo)} global odd-chr 3-mer-matched de novo variants", flush=True)
    del chrom_seqs

    # Score all pairs (shared ref pass -> 3 passes per pair!) + global de novo (2 passes each)
    b_l64 = SparseRowBuilder()
    b_g64 = SparseRowBuilder()
    b_lexp = SparseRowBuilder()
    b_gexp = SparseRowBuilder()
    meta_rows = []

    t0 = time.time()
    for i, pr in enumerate(pairs):
        rw = pr["ref_win"]
        c_off, t_off, alt = pr["c_off"], pr["t_off"], pr["alt"]
        alt_c_seq = rw[:c_off] + alt + rw[c_off + 1:]
        alt_t_seq = rw[:t_off] + alt + rw[t_off + 1:]

        log_r, h_r, tok_r = forward_evo2_with_block26(evo2_model, rw, device)
        lp_r = compute_logprobs(log_r, tok_r)[0]

        for role, a_seq, off, pos1 in [
            ("common_af05", alt_c_seq, c_off, pr["pos_common"]),
            ("local_denovo", alt_t_seq, t_off, pr["pos_twin"]),
        ]:
            log_a, h_a, tok_a = forward_evo2_with_block26(evo2_model, a_seq, device)
            lp_a = compute_logprobs(log_a, tok_a)[0]
            dlp = lp_a - lp_r
            c_lp = off - 1
            l64, g64, lexp, gexp, sc = extract_local_sae_deltas(h_r, h_a, off, sae, theta, exp_w)
            b_l64.append(l64)
            b_g64.append(g64)
            b_lexp.append(lexp)
            b_gexp.append(gexp)
            meta_rows.append({
                "role": role, "pair_id": pr["pair_id"], "pool": pr["pool"], "af_eur": pr["af_eur"] if role == "common_af05" else 0.0,
                "chrom": pr["chrom"], "pos1": pos1, "ref": pr["ref"], "alt": alt, "trimer": pr["trimer"],
                "dll_full": float(dlp.sum().item()),
                "dll_w64": float(dlp[c_lp - 64 : c_lp + 65].sum().item()),
                **sc,
            })

        if (i + 1) % 100 == 0 or (i + 1) == len(pairs):
            el = time.time() - t0
            rate = (i + 1) / el
            eta = (len(pairs) - (i + 1)) / max(rate, 1e-6)
            print(f"  Stage 2 pairs [{i+1}/{len(pairs)}] {el/60:.1f}m | {rate:.2f} pair/s | ETA {eta/60:.1f}m", flush=True)

    t1 = time.time()
    for i, gd in enumerate(global_denovo):
        rw = gd["ref_win"]
        a_seq = rw[:HALF] + gd["alt"] + rw[HALF + 1:]
        log_r, h_r, tok_r = forward_evo2_with_block26(evo2_model, rw, device)
        log_a, h_a, tok_a = forward_evo2_with_block26(evo2_model, a_seq, device)
        dlp = compute_logprobs(log_a, tok_a)[0] - compute_logprobs(log_r, tok_r)[0]
        l64, g64, lexp, gexp, sc = extract_local_sae_deltas(h_r, h_a, HALF, sae, theta, exp_w)
        b_l64.append(l64)
        b_g64.append(g64)
        b_lexp.append(lexp)
        b_gexp.append(gexp)
        meta_rows.append({
            "role": "global_denovo", "pair_id": -1, "pool": "global", "af_eur": 0.0,
            "chrom": gd["chrom"], "pos1": gd["pos1"], "ref": gd["ref"], "alt": gd["alt"], "trimer": gd["trimer"],
            "dll_full": float(dlp.sum().item()),
            "dll_w64": float(dlp[HALF - 65 : HALF + 64].sum().item()),
            **sc,
        })
        if (i + 1) % 150 == 0 or (i + 1) == len(global_denovo):
            print(f"  Stage 2 global de novo [{i+1}/{len(global_denovo)}] ({(time.time()-t1)/60:.1f}m)", flush=True)

    save_sparse_bundle(
        out_dir / "stage2_odd_selection_sparse.npz",
        pd.DataFrame(meta_rows),
        {"loss_w64": b_l64, "gain_w64": b_g64, "loss_exp": b_lexp, "gain_exp": b_gexp},
    )


def score_eval_dataset_dual_strand(evo2_model, sae, theta, exp_w, records: list, tag: str, out_path: Path, device):
    print(f"\n=== STAGE 3 ({tag}): {len(records)} variants (dual-strand exact sparse 32,768-dim) ===", flush=True)
    b_l64 = SparseRowBuilder()
    b_g64 = SparseRowBuilder()
    b_lexp = SparseRowBuilder()
    b_gexp = SparseRowBuilder()
    meta_rows = []
    t0 = time.time()

    for i, rec in enumerate(records):
        r_seq = rec["ref_seq"]
        a_seq = rec["alt_seq"]

        # Forward
        lr_f, hr_f, tr_f = forward_evo2_with_block26(evo2_model, r_seq, device)
        la_f, ha_f, ta_f = forward_evo2_with_block26(evo2_model, a_seq, device)
        dlp_f = compute_logprobs(la_f, ta_f)[0] - compute_logprobs(lr_f, tr_f)[0]
        l64_f, g64_f, lexp_f, gexp_f, sc_f = extract_local_sae_deltas(hr_f, ha_f, HALF, sae, theta, exp_w)

        # Reverse complement
        lr_r, hr_r, tr_r = forward_evo2_with_block26(evo2_model, revcomp(r_seq), device)
        la_r, ha_r, ta_r = forward_evo2_with_block26(evo2_model, revcomp(a_seq), device)
        dlp_r = compute_logprobs(la_r, ta_r)[0] - compute_logprobs(lr_r, tr_r)[0]
        l64_r, g64_r, lexp_r, gexp_r, sc_r = extract_local_sae_deltas(hr_r, ha_r, HALF, sae, theta, exp_w)

        b_l64.append(0.5 * (l64_f + l64_r))
        b_g64.append(0.5 * (g64_f + g64_r))
        b_lexp.append(0.5 * (lexp_f + lexp_r))
        b_gexp.append(0.5 * (gexp_f + gexp_r))

        row = {k: v for k, v in rec.items() if k not in ("ref_seq", "alt_seq")}
        row["dll_full"] = 0.5 * float(dlp_f.sum().item() + dlp_r.sum().item())
        row["dll_w64"] = 0.5 * float(dlp_f[HALF - 65 : HALF + 64].sum().item() + dlp_r[HALF - 65 : HALF + 64].sum().item())
        for sk in sc_f:
            row[sk] = 0.5 * (sc_f[sk] + sc_r[sk])
        meta_rows.append(row)

        if (i + 1) % 100 == 0 or (i + 1) == len(records):
            el = time.time() - t0
            rate = (i + 1) / el
            eta = (len(records) - (i + 1)) / max(rate, 1e-6)
            print(f"  {tag} [{i+1:4d}/{len(records)}] {el/60:.1f}m | {rate:.2f} var/s | ETA {eta/60:.1f}m", flush=True)

    save_sparse_bundle(
        out_path,
        pd.DataFrame(meta_rows),
        {"loss_w64": b_l64, "gain_w64": b_g64, "loss_exp": b_lexp, "gain_exp": b_gexp},
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fasta-dir", default="/content/hg38_chroms")
    ap.add_argument("--stages", default="1,2,3")
    args = ap.parse_args()
    stages = set(args.stages.split(","))

    bundle_dir = Path(args.bundle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_dir = Path(args.fasta_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    atlas = np.load(bundle_dir / "sae_feature_atlas.npz", allow_pickle=True)
    theta = float(atlas["theta_ref"])
    print(f"Loaded frozen theta_ref={theta:.6f}", flush=True)

    # Exponential spatial decay weights over [-64..+64] with lambda=8bp (normalized so center=1)
    offs = torch.arange(-64, 65, dtype=torch.float32, device=device).abs()
    exp_w = torch.exp(-offs / 8.0)

    print("Loading Evo 2 7B (evo2_7b_262k) ...", flush=True)
    from evo2 import Evo2
    evo2_model = Evo2("evo2_7b_262k")
    sae = load_goodfire_sae(device=device, dtype=torch.bfloat16)

    t_all = time.time()
    # Stage 1: Odd-chr base-level conservation + intrinsic sharpness
    if "1" in stages:
        run_stage1_odd_conservation_and_sharpness(evo2_model, sae, theta, bundle_dir, out_dir, device)

    # Stage 2: Odd-chr purifying-selection pairs + global de novo
    if "2" in stages:
        run_stage2_odd_selection_calibration(evo2_model, sae, theta, exp_w, bundle_dir, out_dir, fasta_dir, device)

    # Stage 3A: All 940 HD GWAS SNVs
    if "3" in stages:
        hd_records = []
        with open(bundle_dir / "hd_snv_windows.jsonl") as f:
            for line in f:
                r = json.loads(line)
                ref_b = str(r["ref"]).upper()
                alt_b = str(r["alt"]).upper()
                s_early = r["early_seq"]
                s_late = r["late_seq"]
                if s_early[HALF] == ref_b and s_late[HALF] == alt_b:
                    ref_seq, alt_seq = s_early, s_late
                elif s_late[HALF] == ref_b and s_early[HALF] == alt_b:
                    ref_seq, alt_seq = s_late, s_early
                else:
                    raise AssertionError(f"Ref/alt mismatch for {r['variant_id']}: ref={ref_b}, alt={alt_b}, e={s_early[HALF]}, l={s_late[HALF]}")
                hd_records.append({
                    "variant_id": r["variant_id"], "rsid": r.get("rsid", ""),
                    "chrom": str(r["chrom"]), "pos1": int(r["pos1"]), "ref": ref_b, "alt": alt_b,
                    "ref_seq": ref_seq, "alt_seq": alt_seq,
                })
        score_eval_dataset_dual_strand(evo2_model, sae, theta, exp_w, hd_records, "HD_940", out_dir / "stage3_hd_940_sparse.npz", device)

        # Stage 3B: All 2,250 even-chr TraitGym variants
        tg_man = pd.read_csv(bundle_dir / "traitgym_even_eval_manifest.tsv", sep="\t")
        even_chroms = sorted(tg_man["chrom"].astype(str).unique().tolist(), key=lambda x: int(x))
        even_seqs = download_and_load_chroms(even_chroms, fasta_dir)
        tg_records = []
        for _, r in tg_man.iterrows():
            ch = str(r["chrom"])
            pos1 = int(r["pos"])
            ref_b = str(r["ref"]).upper()
            alt_b = str(r["alt"]).upper()
            s0 = (pos1 - 1) - HALF
            w = even_seqs[ch][s0 : s0 + WINDOW_LEN]
            assert len(w) == WINDOW_LEN and w[HALF] == ref_b, f"TG mismatch {ch}:{pos1}"
            tg_records.append({
                "var_uid": r["var_uid"], "dataset": r["dataset"], "orig_idx": int(r["orig_idx"]),
                "chrom": ch, "pos": pos1, "ref": ref_b, "alt": alt_b,
                "label": int(r["label"]), "consequence": r["consequence"], "match_group": r["match_group"],
                "ref_seq": w, "alt_seq": w[:HALF] + alt_b + w[HALF + 1:],
            })
        del even_seqs
        score_eval_dataset_dual_strand(evo2_model, sae, theta, exp_w, tg_records, "TraitGym_2250", out_dir / "stage3_traitgym_2250_sparse.npz", device)

    print(f"\nREQUESTED STAGES ({args.stages}) COMPLETE in {(time.time()-t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
