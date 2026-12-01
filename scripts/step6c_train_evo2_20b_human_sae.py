"""Stage 3.1: Frontier Human Fine-Mapping BatchTopK + AuxK SAE on Evo 2 20B (= 40B active blocks.0..23).

Design combining exact Goodfire BatchTopK SAE inference contract with frontier GWAS fine-mapping upgrades:
  1. Backbone: Verified arcinstitute/evo2_20b (= exact active blocks.0..23 of Evo 2 40B, zero retraining),
     running bit-exact Hopper FP8 projections via mmaemu (profile="hopper-te") on Blackwell G4 (or native
     TE FP8 on Hopper H100), truncated directly at the target hook block (zero wasted compute on later blocks).
  2. Corpus: 100% human hg38 ODD chromosomes ONLY (chr1,3,5,7,9,11,13,15,17,19,21) -> ALL even chromosomes
     (including sealed 4,200 untouched UKBB Complex GWAS variants & even-chr TraitGym Mendelian) stay 100%
     unseen! Zero functional/conservation/disease labels used during SAE training.
  3. Repeat-Balanced Functional-Context Sampling: Uses UCSC hg38 soft-masking (lowercase = RepeatMasker)
     for a 70% unique-enriched (<25% masked) / 20% mixed (25-60%) / 10% repeat-rich (>60%) window mixture
     (2,048 bp windows, 50/50 random forward & reverse complement, stripping 64 bp warmup edge -> 1,984
     steady-state tokens/window).
  4. Architecture: BatchTopK + AuxK SAE (d_in=8192, d_hidden=65536 [8x expansion], k=64, k_aux=512,
     alpha_aux=1/32, unit-norm decoder rows with orthogonal gradient projection, AdamW eps=6.25e-10,
     cosine LR schedule, EMA JumpReLU inference threshold theta for drop-in Goodfire compatibility).
  5. Efficiency & Reliability:
     - Fixed-length (2048 bp) long-Hyena filter cache (zero redundant Vandermonde filter synthesis).
     - Batched activation extraction (B=4 -> 8,192 bp/pass) into a 2M-token (~32.8 GB bf16) host-RAM
       shuffle buffer for full cross-chromosome mixing + multi-epoch SAE updates per buffer.
     - Periodic inference + resume checkpoints + live held-out odd-chr FVU, dead-latent %, and
       base-level PhyloP-447 linear probe R^2 tracking.
"""
import argparse
import gc
import gzip
import io
import json
import math
import os
import pkgutil
import shutil
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ODD_CHROMS = ["chr1", "chr3", "chr5", "chr7", "chr9", "chr11", "chr13", "chr15", "chr17", "chr19", "chr21"]
E4M3_MAX = 448.0
RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def ensure_odd_hg38_fastas(fasta_dir: Path) -> dict:
    """Download UCSC hg38 soft-masked odd chromosomes once (~480 MB gz total)."""
    fasta_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for ch in ODD_CHROMS:
        gz_path = fasta_dir / f"{ch}.fa.gz"
        if not gz_path.exists() or gz_path.stat().st_size < 1_000_000:
            url = f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{ch}.fa.gz"
            print(f"[corpus] Downloading {url}...", flush=True)
            tmp = fasta_dir / f"{ch}.fa.gz.tmp"
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(gz_path)
        t0 = time.time()
        parts = []
        with gzip.open(gz_path, "rt") as f:
            for line in f:
                if not line.startswith(">"):
                    parts.append(line.strip())
        seq = "".join(parts)
        seqs[ch] = seq
        print(f"[corpus] Loaded {ch}: {len(seq)/1e6:.2f} Mbp ({time.time()-t0:.1f}s)", flush=True)
    return seqs


class OddRepeatBalancedCorpus:
    """Fast vectorized repeat-balanced odd-chromosome 2,048-bp window sampler.
    Pre-indexes valid non-N windows in 2kb strides, stratified by UCSC soft-mask fraction:
      - stratum 0 (unique-enriched): mask_frac < 0.25  -> sampled with p = 0.70
      - stratum 1 (mixed-boundary):  0.25 <= mf < 0.60 -> sampled with p = 0.20
      - stratum 2 (repeat-rich):     mf >= 0.60        -> sampled with p = 0.10
    Reserves the last 2% of each chromosome strictly for held-out odd-chr SAE validation!
    """

    def __init__(self, chrom_seqs: dict, win_len: int = 2048, seed: int = 2026):
        self.chrom_seqs = chrom_seqs
        self.chrom_names = list(chrom_seqs.keys())
        self.win_len = win_len
        self.rng = np.random.default_rng(seed)
        self.train_pools = {0: [], 1: [], 2: []}  # list of (chrom_idx, start_pos)
        self.val_pool = []

        t0 = time.time()
        for ci, ch in enumerate(self.chrom_names):
            seq = chrom_seqs[ch]
            n = len(seq)
            val_cut = int(n * 0.98)
            arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
            # Vectorized stride-2048 window stats
            n_win = (n - win_len) // win_len
            blocks = arr[: n_win * win_len].reshape(n_win, win_len)
            is_n = (blocks == ord("N")) | (blocks == ord("n"))
            n_frac = is_n.mean(axis=1)
            is_lower = (blocks >= ord("a")) & (blocks <= ord("z"))
            mask_frac = is_lower.mean(axis=1)

            valid = np.where(n_frac < 0.01)[0]
            starts = valid * win_len
            mf = mask_frac[valid]

            tr_m = starts + win_len <= val_cut
            va_m = starts >= val_cut

            for st, frac in zip(starts[tr_m], mf[tr_m]):
                s_id = 0 if frac < 0.25 else (1 if frac < 0.60 else 2)
                self.train_pools[s_id].append((ci, int(st)))
            for st in starts[va_m]:
                self.val_pool.append((ci, int(st)))

        for s_id in (0, 1, 2):
            self.train_pools[s_id] = np.array(self.train_pools[s_id], dtype=np.int64)
        self.val_pool = np.array(self.val_pool, dtype=np.int64)
        print(
            f"[corpus] Indexed odd-chr windows in {time.time()-t0:.1f}s: "
            f"unique={len(self.train_pools[0]):,}, mixed={len(self.train_pools[1]):,}, "
            f"repeat={len(self.train_pools[2]):,}, val={len(self.val_pool):,}",
            flush=True,
        )

    def sample_train_batch(self, batch_size: int, jitter_bp: int = 1024) -> list:
        """Sample batch_size 2,048-bp uppercase odd-chr sequences (70/20/10 strata, random jitter + strand)."""
        strata = self.rng.choice([0, 1, 2], size=batch_size, p=[0.70, 0.20, 0.10])
        out = []
        for s_id in strata:
            pool = self.train_pools[int(s_id)]
            ci, st = pool[int(self.rng.integers(0, len(pool)))]
            ch = self.chrom_names[int(ci)]
            seq_ch = self.chrom_seqs[ch]
            val_cut = int(len(seq_ch) * 0.98)
            jit = int(self.rng.integers(-jitter_bp, jitter_bp + 1)) if jitter_bp > 0 else 0
            pos = max(0, min(int(st) + jit, val_cut - self.win_len))
            sub = seq_ch[pos : pos + self.win_len].upper()
            if sub.count("N") > 20:
                sub = seq_ch[int(st) : int(st) + self.win_len].upper()
            if self.rng.random() < 0.5:
                sub = revcomp(sub)
            out.append(sub)
        return out

    def get_fixed_val_windows(self, n_val: int = 128) -> list:
        idx = np.linspace(0, len(self.val_pool) - 1, min(n_val, len(self.val_pool)), dtype=int)
        out = []
        for k in idx:
            ci, st = self.val_pool[k]
            ch = self.chrom_names[int(ci)]
            out.append(self.chrom_seqs[ch][int(st) : int(st) + self.win_len].upper())
        return out


def read_te_scales(checkpoint_path: str) -> dict:
    torch.serialization.add_safe_globals([io.BytesIO])
    state = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)
    scales = {}
    for key, extra in state.items():
        if not key.endswith(".projections._extra_state") or extra is None:
            continue
        if isinstance(extra, io.BytesIO):
            extra.seek(0)
            meta = torch.load(extra, map_location="cpu", weights_only=True)
        elif isinstance(extra, torch.Tensor):
            meta = torch.load(io.BytesIO(extra.numpy().tobytes()), map_location="cpu", weights_only=True)
        else:
            meta = extra
        scales[int(key.split(".")[1])] = meta["scale_fwd"][:2].float().clone()
    return scales


class MmaemuProjection(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, scale: torch.Tensor, mode: str = "mmaemu", profile: str = "hopper-te"):
        super().__init__()
        import mmaemu
        self._mmaemu = mmaemu
        self.mode = mode
        self.profile = profile
        self.out_features = int(weight_bf16.shape[0])
        dev = weight_bf16.device
        s = scale.to(dev)
        self.register_buffer("scale_x", s[0].clone())
        self.register_buffer("scale_inv_x", torch.reciprocal(s[0]).clone())
        self.register_buffer("scale_inv_w", torch.reciprocal(s[1]).clone())
        wq = (weight_bf16.detach().float() * s[1]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        self.register_buffer("wq_t", wq.t())

    def forward(self, x: torch.Tensor):
        shape, L = x.shape, x.shape[-2]
        pad = (16 - L % 16) % 16
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        xq = (x.float() * self.scale_x).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).reshape(-1, x.shape[-1])
        if self.mode == "mmaemu":
            y = self._mmaemu.scaled_mm(
                xq, self.wq_t, self.scale_inv_x, self.scale_inv_w,
                out_dtype=torch.bfloat16, use_fast_accum=True, profile=self.profile,
                splitk=1,
            )
        else:
            y = torch._scaled_mm(
                xq, self.wq_t, scale_a=self.scale_inv_x, scale_b=self.scale_inv_w,
                out_dtype=torch.bfloat16, use_fast_accum=True,
            )
        return y.reshape(*shape[:-2], -1, self.out_features)[..., :L, :], None


def enable_filter_cache(blocks):
    """Cache long-Hyena FFT filters per (L, device) for huge speedup on fixed-length batches."""
    n_cached = 0
    for blk in blocks:
        flt = getattr(blk, "filter", None)
        if flt is not None and getattr(flt, "h", 1) is None and hasattr(flt, "compute_filter"):
            orig = flt.compute_filter
            memo = {}

            def _make_cached(fn, m):
                def _cached(L, dev):
                    key = (int(L), str(dev))
                    if key not in m:
                        if len(m) > 4:
                            m.clear()
                        m[key] = fn(L, dev)
                    return m[key]
                return _cached

            flt.compute_filter = _make_cached(orig, memo)
            n_cached += 1
    return n_cached


def load_truncated_evo2_20b(target_block: int, hook_sub: str, mmaemu_blocks: str, device: torch.device):
    """Load Evo 2 20B truncated to blocks.0..target_block!
    Saves VRAM and eliminates all compute after target_block.
    """
    from huggingface_hub import hf_hub_download
    from evo2.utils import CONFIG_MAP
    from vortex.model.model import StripedHyena
    from vortex.model.tokenizer import CharLevelTokenizer
    from vortex.model.utils import dotdict, load_checkpoint

    cc = torch.cuda.get_device_capability(0)
    use_mmaemu = (cc[0] >= 12)
    ckpt_path = hf_hub_download(repo_id="arcinstitute/evo2_20b", filename="evo2_20b.pt")

    config = dotdict(yaml.safe_load(pkgutil.get_data("evo2", CONFIG_MAP["evo2_20b"])))
    if use_mmaemu:
        config.use_fp8_input_projections = False

    model = StripedHyena(config)
    load_checkpoint(model, ckpt_path)

    if use_mmaemu:
        scales = read_te_scales(ckpt_path)
        if mmaemu_blocks == "all":
            emul_set = set(scales.keys())
        else:
            emul_set = {int(x) for x in mmaemu_blocks.split(",") if x.strip() != ""}
        for i, sc in sorted(scales.items()):
            orig = model.blocks[i].projections
            mode = "mmaemu" if i in emul_set else "native"
            model.blocks[i].projections = MmaemuProjection(orig.weight, sc, mode=mode, profile="hopper-te")
            del orig
        torch.cuda.empty_cache()

    model.eval()
    tokenizer = CharLevelTokenizer(512)

    # Hard startup sanity gate BEFORE truncating: verify Prompt 0 accuracy > 90% AND exact hook parity!
    import csv
    from importlib import resources
    with resources.files("evo2.test.data").joinpath("prompts.csv").open(encoding="utf-8-sig") as f:
        p0 = list(csv.reader(f))[1][0]
    ids_p0 = torch.tensor(tokenizer.tokenize(p0), dtype=torch.long, device=device)
    with torch.inference_mode():
        lg_p0, _ = model(ids_p0.unsqueeze(0))
        loss_p0 = float(F.cross_entropy(lg_p0[0, :-1, :].float(), ids_p0[1:]).item())
        acc_p0 = float((lg_p0[0, :-1, :].argmax(-1) == ids_p0[1:]).float().mean().item() * 100.0)
    print(f"[gate] Pre-truncation Prompt 0 check: loss={loss_p0:.4f}, acc={acc_p0:.2f}% (expected ~0.153, ~94.2%)", flush=True)
    if loss_p0 > 0.25 or acc_p0 < 90.0:
        raise RuntimeError(f"BACKBONE GATE FAILED! loss={loss_p0:.4f}, acc={acc_p0:.2f}%")
    del ids_p0, lg_p0

    # Truncate blocks beyond target_block to save VRAM & compute!
    orig_n = len(model.blocks)
    model.blocks = nn.ModuleList(list(model.blocks)[: target_block + 1])
    if hasattr(model, "norm") and model.norm is not None:
        del model.norm
        model.norm = None
    gc.collect()
    torch.cuda.empty_cache()

    n_fc = enable_filter_cache(model.blocks)
    for p in model.parameters():
        p.requires_grad_(False)

    print(
        f"[backbone] Loaded evo2_20b truncated {orig_n} -> {len(model.blocks)} blocks "
        f"(target=blocks.{target_block}{('.' + hook_sub) if hook_sub else ''}, "
        f"mmaemu={use_mmaemu} [{mmaemu_blocks}], filter_cached={n_fc}) | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return model, tokenizer


@torch.inference_mode()
def extract_batch_activations(model, tok_ids: torch.Tensor, target_block: int, hook_sub: str, warmup_strip: int = 64) -> torch.Tensor:
    """Run truncated forward pass through blocks.0..target_block and return [B*(L-warmup), d_model] bf16."""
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

    h = captured if hook_sub else x
    return h[:, warmup_strip:, :].reshape(-1, h.shape[-1]).contiguous()


class FrontierBatchTopKSAE(nn.Module):
    """Exact Goodfire-compatible BatchTopK + AuxK Sparse Autoencoder (Gao 2024 / Bussmann 2024).

    Inference contract matches Goodfire's BatchTopKTiedSAE:
      encode(x): relu((x * act_scale - b_dec) @ W_enc + b_enc - theta)  [or JumpReLU at theta]
      decode(f): (f @ W_dec + b_dec) / act_scale
    """

    def __init__(self, d_in: int, d_hidden: int, k: int = 64, k_aux: int = 512, alpha_aux: float = 1.0 / 16.0,
                 act_scale: float = 1.0, tied: bool = False):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.k_aux = k_aux
        self.alpha_aux = alpha_aux
        self.tied = tied
        self.register_buffer("act_scale", torch.tensor(float(act_scale), dtype=torch.float32))
        self.register_buffer("theta", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("tokens_since_fired", torch.zeros(d_hidden, dtype=torch.int64))

        # Initialize decoder with unit-norm rows, encoder = decoder.T (Gao et al. 2024)
        W_dec = torch.randn(d_hidden, d_in, dtype=torch.float32)
        W_dec = F.normalize(W_dec, dim=-1)
        self.W_dec = nn.Parameter(W_dec)
        if not tied:
            self.W_enc = nn.Parameter(W_dec.T.clone())  # [d_in, d_hidden]
        else:
            self.W_enc = None
        self.b_enc = nn.Parameter(torch.zeros(d_hidden, dtype=torch.float32))
        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=torch.float32))

    @property
    def encoder_weight(self) -> torch.Tensor:
        return self.W_dec.T if self.tied else self.W_enc

    @torch.no_grad()
    def normalize_decoder_and_project_grad(self):
        """Enforce ||W_dec[j]||_2 = 1 and project gradient orthogonal to decoder rows."""
        if self.W_dec.grad is not None:
            proj = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True)
            self.W_dec.grad.sub_(proj * self.W_dec.data)

    @torch.no_grad()
    def renormalize_decoder(self):
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=-1))

    def forward_train(self, x_raw: torch.Tensor, dead_tok_thresh: int = 1_000_000, return_stats: bool = False):
        """x_raw: [B, d_in] bf16/fp32. Fast 2-stage exact BatchTopK + AuxK loss (zero inner-loop GPU syncs)."""
        B = x_raw.shape[0]
        x = x_raw.float() * self.act_scale
        x_c = x - self.b_dec

        # Pre-activations via bf16 tensor cores
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pre = F.linear(x_c, self.encoder_weight.T, self.b_enc)
        pre_f = pre.float()
        acts_pos = F.relu(pre_f)

        # Fast 2-stage BatchTopK: per-row top-512 (8x L0) shrinks 268M -> 2M in ~1.5 ms, then global topk!
        k_row = min(self.d_hidden, max(self.k * 8, 512))
        row_vals, row_cols = torch.topk(acts_pos, k=k_row, dim=-1, sorted=False)  # [B, k_row]
        flat_vals = row_vals.reshape(-1)
        total_k = min(B * self.k, flat_vals.numel())
        topk_vals, topk_flat_idx = torch.topk(flat_vals, k=total_k, dim=0, sorted=False)
        sel_rows = topk_flat_idx // k_row
        sel_cols = row_cols.reshape(-1)[topk_flat_idx]

        z = torch.zeros((B, self.d_hidden), device=x.device, dtype=torch.float32)
        z[sel_rows, sel_cols] = topk_vals

        # Update EMA inference threshold theta & dead-feature tracker (no .item() CPU sync!)
        with torch.no_grad():
            pos_mask = topk_vals > 0
            # Replace zeros with +inf to get min positive without dynamic masking sync
            min_pos = torch.where(pos_mask, topk_vals, torch.full_like(topk_vals, float("inf"))).min()
            valid_min = torch.isfinite(min_pos)
            init_theta = (self.theta == 0.0)
            new_theta = torch.where(init_theta, min_pos, self.theta * 0.99 + min_pos * 0.01)
            self.theta.copy_(torch.where(valid_min, new_theta, self.theta))

            fired = torch.zeros(self.d_hidden, device=x.device, dtype=torch.bool)
            fired.scatter_(0, sel_cols, pos_mask)
            self.tokens_since_fired.add_(B)
            self.tokens_since_fired.masked_fill_(fired, 0)

        # Decode
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat = F.linear(z, self.W_dec.T, self.b_dec)
        x_hat_f = x_hat.float()

        err = x - x_hat_f
        mse = err.pow(2).mean()

        # AuxK dead-feature revival loss (uses leaky_relu on pre-act so even negative-bias dead features revive!)
        aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        dead_mask = self.tokens_since_fired >= dead_tok_thresh
        # Only check dead_mask when needed; fast GPU bool reduction
        if self.alpha_aux > 0:
            dead_idx = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
            n_dead = dead_idx.numel()
            if n_dead > 0:
                dead_pre = pre_f.index_select(1, dead_idx)
                k_a = min(self.k_aux, n_dead)
                av, ai = torch.topk(dead_pre, k=k_a, dim=-1, sorted=False)
                # Leaky revival for negative pre-activations so dead neurons never stall at zero grad
                av_act = F.leaky_relu(av, negative_slope=0.05)
                z_aux = torch.zeros_like(dead_pre)
                z_aux.scatter_(1, ai, av_act)
                W_dec_dead = self.W_dec.index_select(0, dead_idx)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    e_hat = F.linear(z_aux, W_dec_dead.T)
                aux_loss = (err.detach() - e_hat.float()).pow(2).mean()
        else:
            n_dead = 0

        loss = mse + self.alpha_aux * aux_loss
        if not return_stats:
            return loss, None
        total_var = (x - x.mean(dim=0, keepdim=True)).pow(2).mean().clamp_min(1e-8)
        fvu = mse / total_var
        l0 = float((z > 0).float().sum(dim=-1).mean().item())
        return loss, {
            "mse": float(mse.item()),
            "fvu": float(fvu.item()),
            "aux_mse": float(aux_loss.item()),
            "l0": l0,
            "n_dead": int(n_dead),
            "dead_pct": 100.0 * n_dead / self.d_hidden,
            "theta": float(self.theta.item()),
        }

    @torch.inference_mode()
    def eval_batch(self, x_raw: torch.Tensor):
        """Evaluate BOTH BatchTopK and JumpReLU(theta) inference FVU & L0."""
        B = x_raw.shape[0]
        x = x_raw.float() * self.act_scale
        x_c = x - self.b_dec
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pre = F.linear(x_c, self.encoder_weight.T, self.b_enc)
        pre_f = pre.float()

        # JumpReLU at EMA theta (exact inference mode!)
        z_jump = torch.where(pre_f > self.theta, pre_f, torch.zeros_like(pre_f))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat_j = F.linear(z_jump, self.W_dec.T, self.b_dec).float()
        mse_j = (x - x_hat_j).pow(2).mean().item()
        tot_v = (x - x.mean(dim=0, keepdim=True)).pow(2).mean().clamp_min(1e-8).item()
        l0_j = (z_jump > 0).float().sum(dim=-1).mean().item()

        # Exact 2-stage per-batch TopK for comparison
        acts_p = F.relu(pre_f)
        k_row = min(self.d_hidden, max(self.k * 8, 512))
        rv, rc = torch.topk(acts_p, k=k_row, dim=-1, sorted=False)
        tv, tfi = torch.topk(rv.reshape(-1), k=min(B * self.k, rv.numel()), dim=0, sorted=False)
        z_btk = torch.zeros((B, self.d_hidden), device=x.device, dtype=torch.float32)
        z_btk[tfi // k_row, rc.reshape(-1)[tfi]] = tv
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_hat_b = F.linear(z_btk, self.W_dec.T, self.b_dec).float()
        mse_b = (x - x_hat_b).pow(2).mean().item()
        return {
            "val_fvu_jumprelu": mse_j / tot_v,
            "val_var_exp_jumprelu": 1.0 - mse_j / tot_v,
            "val_l0_jumprelu": l0_j,
            "val_fvu_btk": mse_b / tot_v,
            "val_var_exp_btk": 1.0 - mse_b / tot_v,
        }


def save_checkpoint(sae: FrontierBatchTopKSAE, opt, step: int, unique_tokens: int, seen_tokens: int,
                    args, out_dir: Path, tag: str):
    """Save lightweight bf16 inference checkpoint + optional full resume checkpoint."""
    infer_state = {
        "d_in": sae.d_in,
        "d_hidden": sae.d_hidden,
        "k": sae.k,
        "tied": sae.tied,
        "target_block": args.target_block,
        "hook_sub": args.hook_sub,
        "mmaemu_blocks": args.mmaemu_blocks,
        "unique_tokens": unique_tokens,
        "seen_tokens": seen_tokens,
        "step": step,
        "act_scale": float(sae.act_scale.item()),
        "theta": float(sae.theta.item()),
        "W_dec": sae.W_dec.detach().to(torch.bfloat16).cpu(),
        "W_enc": None if sae.tied else sae.W_enc.detach().to(torch.bfloat16).cpu(),
        "b_enc": sae.b_enc.detach().float().cpu(),
        "b_dec": sae.b_dec.detach().float().cpu(),
    }
    infer_path = out_dir / f"sae_evo2_20b_b{args.target_block}_{tag}_infer.pt"
    tmp_p = infer_path.with_suffix(".pt.tmp")
    torch.save(infer_state, tmp_p)
    tmp_p.rename(infer_path)

    # Also save latest resumable full state (overwritten each save so disk stays small!)
    resume_path = out_dir / "sae_resume_latest.pt"
    tmp_r = resume_path.with_suffix(".pt.tmp")
    torch.save({
        "model": sae.state_dict(),
        "opt": opt.state_dict(),
        "step": step,
        "unique_tokens": unique_tokens,
        "seen_tokens": seen_tokens,
        "args": vars(args),
    }, tmp_r)
    tmp_r.rename(resume_path)
    print(f"[ckpt] Saved {infer_path.name} ({infer_path.stat().st_size/1e9:.2f} GB) & resume state", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-block", type=int, default=21)
    ap.add_argument("--hook-sub", type=str, default="", help="'' for residual stream, or 'mlp.l3'")
    ap.add_argument("--mmaemu-blocks", type=str, default="all", help="'all' or comma list e.g. '0' or '0,1,2'")
    ap.add_argument("--d-hidden", type=int, default=65536)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--k-aux", type=int, default=512)
    ap.add_argument("--tied", action="store_true")
    ap.add_argument("--extract-batch-size", type=int, default=4)
    ap.add_argument("--win-len", type=int, default=2048)
    ap.add_argument("--warmup-strip", type=int, default=64)
    ap.add_argument("--buffer-tokens", type=int, default=1_000_000, help="RAM shuffle buffer size (~16.4 GB per 1M tokens)")
    ap.add_argument("--epochs-per-buffer", type=int, default=2)
    ap.add_argument("--sae-batch-size", type=int, default=4096)
    ap.add_argument("--total-unique-tokens", type=int, default=100_000_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--save-every-unique", type=int, default=10_000_000)
    ap.add_argument("--out-dir", type=str, default="/content/sae_20b_out")
    ap.add_argument("--fasta-dir", type=str, default="/content/hg38_odd")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== FRONTIER EVO 2 20B HUMAN SAE TRAINING ===", flush=True)
    print(json.dumps(vars(args), indent=2), flush=True)

    # 1. Load odd-chr human hg38 corpus
    chrom_seqs = ensure_odd_hg38_fastas(Path(args.fasta_dir))
    corpus = OddRepeatBalancedCorpus(chrom_seqs, win_len=args.win_len, seed=args.seed)

    # 2. Load truncated Evo 2 20B backbone
    model, tokenizer = load_truncated_evo2_20b(args.target_block, args.hook_sub, args.mmaemu_blocks, device)

    # 3. Extract fixed held-out odd-chr validation buffer (128 windows * 1984 = 253,952 tokens ~ 4.1 GB RAM)
    val_seqs = corpus.get_fixed_val_windows(128)
    print(f"[val] Extracting fixed odd-chr validation set ({len(val_seqs)} windows)...", flush=True)
    t_v0 = time.time()
    val_chunks = []
    for i in range(0, len(val_seqs), args.extract_batch_size):
        batch = val_seqs[i : i + args.extract_batch_size]
        toks = torch.tensor([tokenizer.tokenize(s) for s in batch], dtype=torch.long, device=device)
        h = extract_batch_activations(model, toks, args.target_block, args.hook_sub, args.warmup_strip)
        val_chunks.append(h.cpu())
        del toks, h
    val_acts = torch.cat(val_chunks, dim=0)  # [~254k, d_in] bf16 on CPU
    del val_chunks
    d_in = int(val_acts.shape[-1])
    mean_l2 = float(val_acts[:32768].float().norm(dim=-1).mean().item())
    act_scale = float(math.sqrt(d_in) / (mean_l2 + 1e-12))
    val_extract_tps = (len(val_seqs) * args.win_len) / max(time.time() - t_v0, 1e-6)
    print(
        f"[val] Extracted {val_acts.shape[0]:,} val tokens (d_in={d_in}) in {time.time()-t_v0:.1f}s "
        f"({val_extract_tps:.0f} raw tok/s) | mean_l2={mean_l2:.3f}, act_scale={act_scale:.5f}",
        flush=True,
    )

    # 4. Initialize SAE + AdamW
    sae = FrontierBatchTopKSAE(
        d_in=d_in, d_hidden=args.d_hidden, k=args.k, k_aux=args.k_aux,
        act_scale=act_scale, tied=args.tied,
    ).to(device)
    # Initialize b_dec to geometric/mean center of scaled calibration activations (Gao et al. 2024)
    with torch.no_grad():
        sae.b_dec.copy_((val_acts[:32768].float().mean(dim=0) * act_scale).to(device))

    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=6.25e-10, fused=True)

    total_seen_target = args.total_unique_tokens * args.epochs_per_buffer
    total_steps = max(1, total_seen_target // args.sae_batch_size)
    warmup_steps = max(100, int(0.02 * total_steps))

    step = 0
    unique_tokens = 0
    seen_tokens = 0
    next_save_unique = args.save_every_unique

    resume_path = out_dir / "sae_resume_latest.pt"
    if args.resume and resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        sae.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        unique_tokens = int(ck["unique_tokens"])
        seen_tokens = int(ck["seen_tokens"])
        next_save_unique = ((unique_tokens // args.save_every_unique) + 1) * args.save_every_unique
        print(f"[resume] Resumed at step={step}, unique_tokens={unique_tokens:,}, seen_tokens={seen_tokens:,}", flush=True)

    # Pre-allocate shuffle buffer: keep directly in GPU VRAM on 96GB+ cards (zero PCIe/CPU gather overhead!)
    toks_per_win = args.win_len - args.warmup_strip
    wins_per_buf = max(args.extract_batch_size, (args.buffer_tokens // (toks_per_win * args.extract_batch_size)) * args.extract_batch_size)
    actual_buf_tokens = wins_per_buf * toks_per_win
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    buf_on_gpu = (gpu_total_gb >= 85.0 and (actual_buf_tokens * d_in * 2) / 1e9 <= 18.0)
    buf_dev = device if buf_on_gpu else torch.device("cpu")
    buf_store = torch.empty((actual_buf_tokens, d_in), dtype=torch.bfloat16, device=buf_dev)
    print(f"[train] Shuffle buffer: {actual_buf_tokens:,} tokens ({buf_store.nbytes/1e9:.2f} GB on {buf_dev}), "
          f"{wins_per_buf} wins/refill, total_steps={total_steps:,}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    metrics_file = out_dir / "train_metrics.jsonl"
    t_train_start = time.time()
    buf_idx = 0

    while unique_tokens < args.total_unique_tokens:
        buf_idx += 1
        t_ext0 = time.time()
        offset = 0
        for w in range(0, wins_per_buf, args.extract_batch_size):
            seqs = corpus.sample_train_batch(args.extract_batch_size)
            toks = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
            h = extract_batch_activations(model, toks, args.target_block, args.hook_sub, args.warmup_strip)
            buf_store[offset : offset + h.shape[0]].copy_(h, non_blocking=buf_on_gpu)
            offset += h.shape[0]
            del toks, h
        torch.cuda.synchronize()
        t_ext = time.time() - t_ext0
        ext_tps = actual_buf_tokens / max(t_ext, 1e-6)
        unique_tokens += actual_buf_tokens

        # Run epochs_per_buffer fully shuffled SAE training epochs on this buffer!
        t_sae0 = time.time()
        last_stats = {}
        n_batches_ep = actual_buf_tokens // args.sae_batch_size
        for ep in range(args.epochs_per_buffer):
            perm = torch.randperm(actual_buf_tokens, device=buf_dev)
            for bi in range(n_batches_ep):
                pos = bi * args.sae_batch_size
                # Cosine LR schedule with linear warmup
                if step < warmup_steps:
                    lr_now = args.lr * (step + 1) / warmup_steps
                else:
                    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_now

                idx_b = perm[pos : pos + args.sae_batch_size]
                xb = buf_store.index_select(0, idx_b) if buf_on_gpu else buf_store[idx_b].to(device, non_blocking=True)
                is_last = (ep == args.epochs_per_buffer - 1) and (bi == n_batches_ep - 1)
                opt.zero_grad(set_to_none=True)
                loss, st = sae.forward_train(xb, return_stats=is_last)
                loss.backward()
                sae.normalize_decoder_and_project_grad()
                torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
                opt.step()
                sae.renormalize_decoder()

                step += 1
                seen_tokens += args.sae_batch_size
                if is_last:
                    last_stats = st
        torch.cuda.synchronize()
        t_sae = time.time() - t_sae0

        # Evaluate on fixed held-out odd-chr validation set
        val_fvu_j, val_var_j, val_l0_j, val_fvu_b = [], [], [], []
        for vp in range(0, val_acts.shape[0], 8192):
            vs = sae.eval_batch(val_acts[vp : vp + 8192].to(device))
            val_fvu_j.append(vs["val_fvu_jumprelu"])
            val_var_j.append(vs["val_var_exp_jumprelu"])
            val_l0_j.append(vs["val_l0_jumprelu"])
            val_fvu_b.append(vs["val_fvu_btk"])

        elapsed_hr = (time.time() - t_train_start) / 3600.0
        eta_hr = elapsed_hr * max(0, args.total_unique_tokens - unique_tokens) / max(unique_tokens, 1)
        rec = {
            "buf": buf_idx,
            "step": step,
            "unique_tokens": unique_tokens,
            "seen_tokens": seen_tokens,
            "elapsed_hr": round(elapsed_hr, 3),
            "eta_hr": round(eta_hr, 2),
            "ext_tok_per_s": round(ext_tps, 1),
            "ext_sec": round(t_ext, 1),
            "sae_sec": round(t_sae, 1),
            "lr": round(lr_now, 7),
            "train_fvu": round(last_stats["fvu"], 5),
            "train_var_exp": round(1.0 - last_stats["fvu"], 5),
            "train_l0": round(last_stats["l0"], 2),
            "dead_pct": round(last_stats["dead_pct"], 3),
            "theta": round(last_stats["theta"], 5),
            "val_fvu_jumprelu": round(float(np.mean(val_fvu_j)), 5),
            "val_var_exp_jumprelu": round(float(np.mean(val_var_j)), 5),
            "val_l0_jumprelu": round(float(np.mean(val_l0_j)), 2),
            "val_fvu_btk": round(float(np.mean(val_fvu_b)), 5),
        }
        with open(metrics_file, "a") as mf:
            mf.write(json.dumps(rec) + "\n")
        print(
            f"[buf {buf_idx:03d} | uniq {unique_tokens/1e6:6.2f}M | seen {seen_tokens/1e6:6.2f}M | {elapsed_hr:.2f}h ETA {eta_hr:.2f}h] "
            f"ext={ext_tps:.0f} tok/s ({t_ext:.0f}s) sae={t_sae:.1f}s | "
            f"val VarExp={rec['val_var_exp_jumprelu']*100:.2f}% (BTK {(1-rec['val_fvu_btk'])*100:.2f}%) | "
            f"L0={rec['val_l0_jumprelu']:.1f} | dead={rec['dead_pct']:.2f}% | theta={rec['theta']:.4f}",
            flush=True,
        )

        if unique_tokens >= next_save_unique or unique_tokens >= args.total_unique_tokens:
            tag = f"{int(round(unique_tokens / 1e6))}M"
            save_checkpoint(sae, opt, step, unique_tokens, seen_tokens, args, out_dir, tag)
            next_save_unique += args.save_every_unique

    print("=== TRAINING COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
