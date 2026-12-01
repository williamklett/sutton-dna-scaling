"""Step 6h (Colab L4/A100/G4): Controlled Context-Length Ablation on Evo 2 7B (262k)
+ Frozen Goodfire Layer-26 SAE across [513, 2049, 8193, 16385] bp centered bidirectional windows.

For EVERY context length, keeps the local causal readout fixed at [0..64] downstream (averaged
over fwd + revcomp) and records BOTH:
  - Fixed JumpReLU(theta_ref = 0.7109375) -> tests threshold calibration across context lengths
  - Exact per-token TopK(k = 64)          -> isolates pure backbone context representation gain!
  - Activation diagnostics: h_ref_norm, sae_ref_l0, dense_l2_w64, dense_l2_w0.

Saves one TSV per context length and prints live comparative AP_cw / AUROC / Mean Pct / Top-1!
"""

import argparse
import gc
import gzip
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

REV_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(REV_COMP)[::-1]


class BatchTopKTiedSAE(nn.Module):
    def __init__(self, d_in: int, d_hidden: int, k: int, device, dtype):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.W = nn.Parameter(torch.empty((d_in, d_hidden)))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.to(device=device, dtype=dtype)

    def encode_both(self, x: torch.Tensor, theta: float):
        """Return (z_jump, z_topk) both [N, 32768] float32 from a single encoder matmul!"""
        pre = F.relu(x @ self.W + self.b_enc).float()
        z_jump = torch.where(pre >= theta, pre, torch.zeros_like(pre))
        tv, ti = torch.topk(pre, k=self.k, dim=-1, sorted=False)
        z_topk = torch.zeros_like(pre)
        z_topk.scatter_(-1, ti, tv)
        return z_jump, z_topk


def load_goodfire_sae(device, dtype=torch.bfloat16) -> BatchTopKTiedSAE:
    path = hf_hub_download(
        repo_id="Goodfire/Evo-2-Layer-26-Mixed",
        filename="sae-layer26-mixed-expansion_8-k_64.pt",
        repo_type="model",
    )
    sd = torch.load(path, weights_only=True, map_location="cpu")
    clean = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    sae = BatchTopKTiedSAE(4096, 32768, 64, device=device, dtype=dtype)
    sae.load_state_dict(clean)
    sae.eval().requires_grad_(False)
    return sae


def load_chrom_fastas(chroms: list, fasta_dir: Path) -> dict:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for ch in chroms:
        ch_key = ch if ch.startswith("chr") else f"chr{ch}"
        gz_path = fasta_dir / f"{ch_key}.fa.gz"
        if not gz_path.exists() or gz_path.stat().st_size < 1_000_000:
            url = f"https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes/{ch_key}.fa.gz"
            print(f"[fasta] Downloading {ch_key}...", flush=True)
            tmp = gz_path.with_suffix(".gz.tmp")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(gz_path)
        parts = []
        with gzip.open(gz_path, "rt") as f:
            for line in f:
                if not line.startswith(">"):
                    parts.append(line.strip())
        seqs[ch_key] = "".join(parts)
    print(f"[fasta] Loaded {len(seqs)} chromosomes", flush=True)
    return seqs


@torch.inference_mode()
def forward_to_block26(model, tok_ids: torch.Tensor) -> torch.Tensor:
    x = model.embedding_layer(tok_ids)
    for blk in model.blocks:
        x, _ = blk(x, inference_params=None, padding_mask=None)
    return x


def quick_eval_summary(df: pd.DataFrame, win_len: int):
    from sklearn.metrics import average_precision_score, roc_auc_score

    print(f"\n--- LIVE SUMMARY @ win_len={win_len} bp ---", flush=True)
    print(
        f"  Diagnostics: h_ref_norm={df['h_ref_norm'].mean():.3f} | "
        f"JumpReLU_L0={df['sae_ref_l0'].mean():.2f} (sd={df['sae_ref_l0'].std():.2f})",
        flush=True,
    )
    for ds in sorted(df["dataset"].unique()):
        sub = df[df["dataset"] == ds]
        y = sub["label"].values.astype(int)
        groups = sub["group_id"].values
        chroms = sub["chrom"].astype(str).values
        print(f"  [{ds}] (n={len(sub)}, groups={sub['group_id'].nunique()}):", flush=True)
        for col in (
            "j_dels_share", "t_dels_share",
            "j_m4_loss", "t_m4_loss",
            "j_func_l1", "t_func_l1",
            "j_m2_loss", "dense_l2_w64",
        ):
            s = sub[col].values
            auroc = float(roc_auc_score(y, s))
            ap_gl = float(average_precision_score(y, s))
            # Chrom-weighted AP
            tw, acc = 0.0, 0.0
            for ch in np.unique(chroms):
                m = chroms == ch
                if y[m].sum() > 0 and y[m].sum() < m.sum():
                    acc += float(m.sum()) * average_precision_score(y[m], s[m])
                    tw += float(m.sum())
            ap_cw = acc / tw if tw > 0 else ap_gl
            pcts, top1, top3 = [], 0, 0
            for g in np.unique(groups):
                m = groups == g
                yg, sg = y[m], s[m]
                pi = np.where(yg == 1)[0]
                if len(pi) != 1:
                    continue
                t = sg[pi[0]]
                rk = float(np.sum(sg > t) + 0.5 * (np.sum(sg == t) + 1.0))
                pcts.append(1.0 - (rk - 1.0) / max(len(sg) - 1.0, 1.0))
                if rk <= 1.001:
                    top1 += 1
                if rk <= 3.001:
                    top3 += 1
            print(
                f"    {col:14s}: AP_cw={ap_cw:.4f} AP_gl={ap_gl:.4f} AUROC={auroc:.4f} "
                f"Pct={np.mean(pcts)*100:.1f}% Top1={top1}/{len(pcts)} Top3={top3}/{len(pcts)}",
                flush=True,
            )


def score_at_length(
    win_len: int,
    df: pd.DataFrame,
    fastas: dict,
    model,
    tokenizer,
    sae: BatchTopKTiedSAE,
    W_mat: torch.Tensor,
    w_names: list,
    theta_ref: float,
    out_dir: Path,
    device: torch.device,
):
    out_tsv = out_dir / f"ctx7b_len{win_len}_scores.tsv"
    if out_tsv.exists():
        print(f"[len={win_len}] Exists, loading summary: {out_tsv.name}", flush=True)
        quick_eval_summary(pd.read_csv(out_tsv, sep="\t"), win_len)
        return

    half = win_len // 2
    N = len(df)
    # Pick safe batch size for 24 GB L4 (4 sequences per SNV: fwd_ref, fwd_alt, rc_ref, rc_alt)
    if win_len <= 1025:
        snv_bs = 2   # 8 seqs/fwd
    elif win_len <= 4097:
        snv_bs = 1   # 4 seqs/fwd
    else:
        snv_bs = 1   # chunk 2 seqs/fwd at 8k+ so 24 GB L4 never OOMs!
    seq_chunk = 4 if win_len <= 4097 else (2 if win_len <= 8193 else 1)

    M = len(w_names)
    j_l1 = np.zeros((N, M), dtype=np.float32)
    j_loss = np.zeros((N, M), dtype=np.float32)
    t_l1 = np.zeros((N, M), dtype=np.float32)
    t_loss = np.zeros((N, M), dtype=np.float32)
    dense_l2_w64 = np.zeros(N, dtype=np.float32)
    dense_l2_w0 = np.zeros(N, dtype=np.float32)
    h_ref_norm = np.zeros(N, dtype=np.float32)
    sae_ref_l0 = np.zeros(N, dtype=np.float32)

    print(f"\n=== SCORING win_len={win_len} bp ({N} SNVs, snv_bs={snv_bs}, seq_chunk={seq_chunk}) ===", flush=True)
    t0 = time.time()

    for i0 in range(0, N, snv_bs):
        i1 = min(i0 + snv_bs, N)
        B = i1 - i0
        seqs = []
        for idx in range(i0, i1):
            ch = "chr" + str(df["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(df["pos"].iloc[idx]) - 1
            ref_b = str(df["ref"].iloc[idx]).upper()
            alt_b = str(df["alt"].iloc[idx]).upper()
            s_ch = fastas[ch]
            sr = s_ch[p0 - half : p0 + half + 1].upper()
            if len(sr) != win_len:
                raise RuntimeError(f"Boundary error {ch}:{p0} len={len(sr)} vs {win_len}")
            if sr[half] != ref_b:
                sr = sr[:half] + ref_b + sr[half + 1 :]
            sa = sr[:half] + alt_b + sr[half + 1 :]
            seqs.extend([sr, sa, revcomp(sr), revcomp(sa)])

        # Run backbone in memory-safe seq_chunk slices, keeping ONLY the causal downstream [half:half+65] slice!
        h_slices = []
        for s0 in range(0, len(seqs), seq_chunk):
            sub_s = seqs[s0 : s0 + seq_chunk]
            ids = torch.tensor([tokenizer.tokenize(s) for s in sub_s], dtype=torch.long, device=device)
            h = forward_to_block26(model, ids)  # [C, L, 4096] bf16
            h_slices.append(h[:, half : half + 65, :].contiguous())
            del ids, h
        h_cat = torch.cat(h_slices, dim=0)  # [4*B, 65, 4096]
        del h_slices

        for bi in range(B):
            idx = i0 + bi
            jl1_acc = torch.zeros(M, device=device, dtype=torch.float32)
            jlo_acc = torch.zeros(M, device=device, dtype=torch.float32)
            tl1_acc = torch.zeros(M, device=device, dtype=torch.float32)
            tlo_acc = torch.zeros(M, device=device, dtype=torch.float32)
            dl64, dl0, hn, l0v = 0.0, 0.0, 0.0, 0.0

            for st_off in (0, 2):  # 0=fwd, 2=rc
                hr = h_cat[4 * bi + st_off]      # [65, 4096] bf16
                ha = h_cat[4 * bi + st_off + 1]  # [65, 4096] bf16
                dh = (ha.float() - hr.float())
                dl64 += 0.5 * float(dh.norm(dim=-1).mean().item())
                dl0 += 0.5 * float(dh[0].norm().item())
                hn += 0.5 * float(hr.float().norm(dim=-1).mean().item())

                zr_j, zr_t = sae.encode_both(hr, theta_ref)
                za_j, za_t = sae.encode_both(ha, theta_ref)
                l0v += 0.5 * float((zr_j > 0).float().sum(dim=-1).mean().item())

                dz_j = za_j - zr_j
                dz_t = za_t - zr_t
                jl1_acc += 0.5 * (W_mat @ dz_j.abs().sum(dim=0))
                jlo_acc += 0.5 * (W_mat @ F.relu(-dz_j).sum(dim=0))
                tl1_acc += 0.5 * (W_mat @ dz_t.abs().sum(dim=0))
                tlo_acc += 0.5 * (W_mat @ F.relu(-dz_t).sum(dim=0))

            j_l1[idx] = jl1_acc.cpu().numpy()
            j_loss[idx] = jlo_acc.cpu().numpy()
            t_l1[idx] = tl1_acc.cpu().numpy()
            t_loss[idx] = tlo_acc.cpu().numpy()
            dense_l2_w64[idx] = dl64
            dense_l2_w0[idx] = dl0
            h_ref_norm[idx] = hn
            sae_ref_l0[idx] = l0v

        del h_cat
        if (i0 // snv_bs) % 50 == 0 or i1 == N:
            tps = (4 * i1 * win_len) / max(time.time() - t0, 1e-3)
            print(
                f"  [len={win_len}] {i1}/{N} SNVs ({time.time()-t0:.1f}s, {tps:.0f} tok/s, "
                f"L0={sae_ref_l0[:i1].mean():.1f}, norm={h_ref_norm[:i1].mean():.2f})",
                flush=True,
            )

    out_df = df.copy()
    out_df["win_len"] = win_len
    out_df["dense_l2_w64"] = dense_l2_w64
    out_df["dense_l2_w0"] = dense_l2_w0
    out_df["h_ref_norm"] = h_ref_norm
    out_df["sae_ref_l0"] = sae_ref_l0
    for mi, wn in enumerate(w_names):
        short = wn.replace("w_", "")
        out_df[f"j_{short}_l1"] = j_l1[:, mi]
        out_df[f"j_{short}_loss"] = j_loss[:, mi]
        out_df[f"t_{short}_l1"] = t_l1[:, mi]
        out_df[f"t_{short}_loss"] = t_loss[:, mi]
    # Derived enhancer-share scores (our #1 Dev Complex 7B formula!)
    out_df["j_dels_share"] = out_df["j_dels_l1"] / (out_df["j_unfilt_l1"] + 100.0)
    out_df["t_dels_share"] = out_df["t_dels_l1"] / (out_df["t_unfilt_l1"] + 100.0)

    out_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[len={win_len}] Saved {out_tsv.name} in {time.time()-t0:.1f}s", flush=True)
    quick_eval_summary(out_df, win_len)
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, default="/content/step6h_ctx_bundle")
    ap.add_argument("--out-dir", type=str, default="/content/step6h_ctx_out")
    ap.add_argument("--fasta-dir", type=str, default="/content/hg38_all")
    ap.add_argument("--lengths", type=str, default="513,2049,8193,16385")
    args = ap.parse_args()

    bundle_dir = Path(args.bundle_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)", flush=True)

    df = pd.read_csv(bundle_dir / "ctx_manifest_1095.tsv", sep="\t")
    w_npz = np.load(bundle_dir / "ctx_weights_7b.npz")
    theta_ref = float(w_npz["theta_ref"])
    w_names = ["w_unfilt", "w_dels", "w_ccre_enh", "w_ccre_any", "w_func", "w_nonrep_act", "w_rep", "w_m4", "w_m2"]
    W_mat = torch.tensor(np.stack([w_npz[k] for k in w_names], axis=0), device=device, dtype=torch.float32)  # [M, 32768]

    chroms = sorted(df["chrom"].astype(str).unique().tolist(), key=lambda x: int(x))
    fastas = load_chrom_fastas(chroms, Path(args.fasta_dir))

    print("Loading Evo 2 7B (evo2_7b_262k) truncated to blocks.0..26...", flush=True)
    from evo2 import Evo2
    evo2_model = Evo2("evo2_7b_262k")
    model = evo2_model.model
    tokenizer = evo2_model.tokenizer
    model.blocks = nn.ModuleList(list(model.blocks)[:27])
    if hasattr(model, "norm") and model.norm is not None:
        del model.norm
        model.norm = None
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    gc.collect()
    torch.cuda.empty_cache()

    sae = load_goodfire_sae(device=device, dtype=torch.bfloat16)
    print(f"Loaded truncated Evo 2 7B (27 blocks) + Goodfire SAE | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    for wlen in [int(x) for x in args.lengths.split(",") if x.strip()]:
        score_at_length(wlen, df, fastas, model, tokenizer, sae, W_mat, w_names, theta_ref, out_dir, device)

    print("\n=== STEP 6H CONTEXT-LENGTH ABLATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
