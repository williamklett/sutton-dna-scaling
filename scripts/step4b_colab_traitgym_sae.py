"""Step 4b (Colab A100): Score 2,250 strictly held-out even-chromosome TraitGym variants
(740 Mendelian + 1,510 stratified Complex GWAS) with Evo 2 7B + Goodfire Layer-26 SAE
using the FROZEN odd-chromosome feature atlas (sae_feature_atlas.npz).

Zero leakage:
- All SAE thresholds (theta_ref = 0.7109375), feature standard deviations (disc_sd),
  and feature masks (repeat, functional, coding/splice, reg/UTR, cCRE enhancer/promoter)
  come STRICTLY from odd chromosomes in sae_feature_atlas.npz.
- All 2,250 evaluated TraitGym variants lie STRICTLY on even chromosomes (2,4,...,22).
- Exact Vortex batch_size=1, scale=1.0, 2,049 bp centered windows, both alleles x both strands.
"""
import argparse
import gzip
import json
import os
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


REV_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
WINDOW_LEN = 2049
HALF = WINDOW_LEN // 2  # 1024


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

    def encode_relu(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x @ self.W + self.b_enc)

    def encode_jumprelu(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        f = self.encode_relu(x)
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
    print(f"Loaded Goodfire Layer-26 SAE: d_in={sae.d_in}, d_hidden={sae.d_hidden}, k={sae.k}", flush=True)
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


def download_and_load_even_chroms(chroms: list, fasta_dir: Path) -> dict:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    seqs = {}
    for ch in sorted(chroms, key=lambda x: int(x)):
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


def build_variant_windows(manifest: pd.DataFrame, chrom_seqs: dict):
    ref_seqs, alt_seqs = [], []
    n_mismatch = 0
    for _, row in manifest.iterrows():
        ch = str(row["chrom"])
        pos1 = int(row["pos"])
        ref = str(row["ref"]).upper()
        alt = str(row["alt"]).upper()
        cseq = chrom_seqs[ch]
        idx0 = pos1 - 1
        start = idx0 - HALF
        end = idx0 + HALF + 1
        assert start >= 0 and end <= len(cseq), f"Out of bounds chr{ch}:{pos1}"
        w = cseq[start:end]
        if w[HALF] != ref:
            n_mismatch += 1
            if n_mismatch <= 5:
                print(f"MISMATCH chr{ch}:{pos1} expected {ref} got {w[HALF]}", flush=True)
        w_alt = w[:HALF] + alt + w[HALF + 1:]
        assert len(w) == WINDOW_LEN and len(w_alt) == WINDOW_LEN
        ref_seqs.append(w)
        alt_seqs.append(w_alt)
    print(f"Extracted {len(ref_seqs)} windows (len={WINDOW_LEN}); ref mismatches={n_mismatch}", flush=True)
    assert n_mismatch == 0, f"Found {n_mismatch} reference mismatches!"
    return ref_seqs, alt_seqs


def build_odd_chr_masks(atlas_path: Path, device):
    """Build strictly odd-chromosome-derived masks from frozen HD-v2 sae_feature_atlas.npz."""
    a = np.load(atlas_path, allow_pickle=True)
    theta_ref = float(a["theta_ref"])
    tracks = [str(x) for x in a["track_names"]]
    track_to_i = {t: i for i, t in enumerate(tracks)}

    tot_tok = float(a["discovery_total_tokens"])
    t_tok = a["discovery_track_tokens"].astype(np.float64)
    f_act = a["discovery_feat_active"].astype(np.float64)
    ft_act = a["discovery_feat_track_active"].astype(np.float64)
    disc_sd = a["disc_sd"].astype(np.float32)

    # Frozen HD-v2 masks
    m_active = a["mask_active_human"].astype(bool)
    m_func = a["mask_func_all"].astype(bool)
    m_cs = a["mask_coding_splice"].astype(bool)
    m_ru = a["mask_reg_utr"].astype(bool)
    m_rep = a["mask_repeat"].astype(bool)

    # Pure repeat-deconvolved masks (zero functional labels used!)
    m_nonrep_all = ~m_rep
    m_nonrep_active = m_active & (~m_rep)
    m_unmapped_nonrep = m_active & (~m_rep) & (~m_func)
    m_nonrep_noncoding = m_active & (~m_rep) & (~m_cs)

    # Per-track >=2.0x odd-chr enrichment masks (f_act >= 20)
    track_masks = {}
    track_folds = np.zeros((len(f_act), len(tracks)), dtype=np.float32)
    for i, name in enumerate(tracks):
        base_rate = max(t_tok[i] / tot_tok, 1e-12)
        fold = np.where(f_act >= 20, (ft_act[:, i] / np.maximum(f_act, 1.0)) / base_rate, 0.0)
        track_folds[:, i] = fold.astype(np.float32)
        track_masks[name] = (f_act >= 20) & (fold >= 2.0)

    # Strictly odd-chr regulatory cCRE masks (excluding repeat_artifact)
    m_ccre_any = m_nonrep_active & (
        track_masks["ccre_PLS"] | track_masks["ccre_pELS"] | track_masks["ccre_dELS"]
        | track_masks["ccre_CTCF_bound"] | track_masks["promoter"] | track_masks["cpg_island"]
    )
    m_ccre_enh = m_nonrep_active & (track_masks["ccre_pELS"] | track_masks["ccre_dELS"])
    m_ccre_prom_utr = m_nonrep_active & (
        track_masks["ccre_PLS"] | track_masks["promoter"] | track_masks["cpg_island"] | track_masks["UTR"]
    )
    m_func_plus_ccre = m_func | m_ccre_any

    # Continuous odd-chr regulatory enrichment weight (log1p max fold across functional/cCRE tracks, 0 on repeat)
    reg_cols = [track_to_i[t] for t in [
        "CDS", "cds_start_3bp", "cds_end_3bp", "splice_donor", "splice_acceptor",
        "UTR", "lncRNA_exon", "promoter", "ccre_PLS", "ccre_pELS", "ccre_dELS", "ccre_CTCF_bound", "cpg_island"
    ]]
    noncod_reg_cols = [track_to_i[t] for t in [
        "UTR", "lncRNA_exon", "promoter", "ccre_PLS", "ccre_pELS", "ccre_dELS", "ccre_CTCF_bound", "cpg_island"
    ]]
    w_func_fold = np.where(m_nonrep_active, np.log1p(track_folds[:, reg_cols].max(axis=1)), 0.0).astype(np.float32)
    w_ncreg_fold = np.where(m_nonrep_active, np.log1p(track_folds[:, noncod_reg_cols].max(axis=1)), 0.0).astype(np.float32)
    inv_sd = np.where(disc_sd > 1e-4, 1.0 / np.maximum(disc_sd, 0.1), 0.0).astype(np.float32)

    named_masks = {
        "unfilt": np.ones(len(m_active), dtype=bool),
        "rep": m_rep,
        "nonrep_all": m_nonrep_all,
        "nonrep_act": m_nonrep_active,
        "func": m_func,
        "cs": m_cs,
        "ru": m_ru,
        "unmap_nr": m_unmapped_nonrep,
        "nr_nc": m_nonrep_noncoding,
        "ccre_any": m_ccre_any,
        "ccre_enh": m_ccre_enh,
        "ccre_putr": m_ccre_prom_utr,
        "func_ccre": m_func_plus_ccre,
    }
    print(f"Loaded odd-chr atlas (theta_ref={theta_ref:.6f}):", flush=True)
    for k, m in named_masks.items():
        print(f"  mask {k:12s}: {int(m.sum()):5d} features", flush=True)

    # Convert to GPU tensors for ultra-fast masked reductions
    t_masks = {k: torch.tensor(v, dtype=torch.bool, device=device) for k, v in named_masks.items()}
    # Track-level matrix [21, 32768] float32 (non-repeat gated for non-repeat tracks; raw for repeat tracks)
    t_track_mat = np.zeros((len(tracks), len(m_active)), dtype=np.float32)
    for i, name in enumerate(tracks):
        if name.startswith("repeat_"):
            t_track_mat[i] = track_masks[name].astype(np.float32)
        else:
            t_track_mat[i] = (track_masks[name] & (~m_rep)).astype(np.float32)
    t_track_mat_gpu = torch.tensor(t_track_mat, dtype=torch.float32, device=device)  # [21, 32768]

    return {
        "theta_ref": theta_ref,
        "tracks": tracks,
        "t_masks": t_masks,
        "t_track_mat": t_track_mat_gpu,
        "inv_sd": torch.tensor(inv_sd, dtype=torch.float32, device=device),
        "w_func_fold": torch.tensor(w_func_fold, dtype=torch.float32, device=device),
        "w_ncreg_fold": torch.tensor(w_ncreg_fold, dtype=torch.float32, device=device),
    }


def score_strand_pair(evo2_model, sae, ref_seq: str, alt_seq: str, ctx: dict, device):
    """Run exact batch_size=1 ref and alt passes on one strand and extract all metrics."""
    log_r, h_r, tok_r = forward_evo2_with_block26(evo2_model, ref_seq, device)
    log_a, h_a, tok_a = forward_evo2_with_block26(evo2_model, alt_seq, device)

    lp_r = compute_logprobs(log_r, tok_r)[0]  # [2048]
    lp_a = compute_logprobs(log_a, tok_a)[0]
    dlp = lp_a - lp_r  # signed logP(alt) - logP(ref)

    # Note: position `HALF` (1024) in token space corresponds to index `HALF-1` (1023) in lp (predicting token 1024)
    c_lp = HALF - 1
    out = {
        "dll_full": float(dlp.sum().item()),
        "dll_w0": float(dlp[c_lp].item()),
        "dll_w16": float(dlp[c_lp - 16 : c_lp + 17].sum().item()),
        "dll_w64": float(dlp[c_lp - 64 : c_lp + 65].sum().item()),
    }

    # Dense Layer-26 shifts (steady-state pos >= 128)
    dh = (h_a[0].float() - h_r[0].float())  # [2049, 4096]
    dh_l2 = torch.linalg.norm(dh, dim=-1)  # [2049]
    out["dense_l2_w0"] = float(dh_l2[HALF].item())
    out["dense_l2_mean_w16"] = float(dh_l2[HALF - 16 : HALF + 17].mean().item())
    out["dense_l2_mean_w64"] = float(dh_l2[HALF - 64 : HALF + 65].mean().item())
    out["dense_l2_max_w64"] = float(dh_l2[HALF - 64 : HALF + 65].max().item())
    out["dense_l2_mean_full"] = float(dh_l2[128:].mean().item())

    # SAE encoding ONLY on the local window [HALF - 64 : HALF + 65] (129 tokens, massive speedup & exact!)
    # Wait: let's check w64 = [960 : 1089] (129 tokens; all >= 128 steady state!)
    s64 = slice(HALF - 64, HALF + 65)
    f_r64 = sae.encode_jumprelu(h_r[0, s64, :].to(sae.W.dtype), ctx["theta_ref"]).float()  # [129, 32768]
    f_a64 = sae.encode_jumprelu(h_a[0, s64, :].to(sae.W.dtype), ctx["theta_ref"]).float()
    df64 = f_a64 - f_r64  # [129, 32768]
    adf64 = df64.abs()
    loss64 = F.relu(-df64)  # ref > alt (loss of feature)
    gain64 = F.relu(df64)   # alt > ref (gain of feature)
    flips64 = ((f_r64 > 0) ^ (f_a64 > 0)).float()

    # Pre-aggregate across tokens for w64 (all 129), w16 ([48:81], 33 tok), and w0 (index 64)
    adf_sum_w64 = adf64.sum(dim=0)      # [32768]
    adf_max_w64 = adf64.max(dim=0).values
    loss_sum_w64 = loss64.sum(dim=0)
    gain_sum_w64 = gain64.sum(dim=0)
    flips_sum_w64 = flips64.sum(dim=0)

    adf_sum_w16 = adf64[48:81].sum(dim=0)
    loss_sum_w16 = loss64[48:81].sum(dim=0)
    adf_w0 = adf64[64]
    loss_w0 = loss64[64]

    inv_sd = ctx["inv_sd"]
    z_sum_w64 = adf_sum_w64 * inv_sd
    z_loss_w64 = loss_sum_w64 * inv_sd

    for name, mask in ctx["t_masks"].items():
        out[f"sae_{name}_l1_w64"] = float(adf_sum_w64[mask].sum().item())
        out[f"sae_{name}_loss_w64"] = float(loss_sum_w64[mask].sum().item())
        out[f"sae_{name}_gain_w64"] = float(gain_sum_w64[mask].sum().item())
        out[f"sae_{name}_z_w64"] = float(z_sum_w64[mask].sum().item())
        out[f"sae_{name}_zloss_w64"] = float(z_loss_w64[mask].sum().item())
        out[f"sae_{name}_max_w64"] = float(adf_max_w64[mask].max().item()) if mask.any() else 0.0
        out[f"sae_{name}_flips_w64"] = float(flips_sum_w64[mask].sum().item())
        out[f"sae_{name}_l1_w16"] = float(adf_sum_w16[mask].sum().item())
        out[f"sae_{name}_loss_w16"] = float(loss_sum_w16[mask].sum().item())
        out[f"sae_{name}_l1_w0"] = float(adf_w0[mask].sum().item())
        out[f"sae_{name}_loss_w0"] = float(loss_w0[mask].sum().item())

    # Continuous fold-weighted non-repeat scores (no hard threshold cutoff!)
    out["sae_wfunc_l1_w64"] = float((adf_sum_w64 * ctx["w_func_fold"]).sum().item())
    out["sae_wfunc_loss_w64"] = float((loss_sum_w64 * ctx["w_func_fold"]).sum().item())
    out["sae_wfunc_z_w64"] = float((z_sum_w64 * ctx["w_func_fold"]).sum().item())
    out["sae_wncreg_l1_w64"] = float((adf_sum_w64 * ctx["w_ncreg_fold"]).sum().item())
    out["sae_wncreg_loss_w64"] = float((loss_sum_w64 * ctx["w_ncreg_fold"]).sum().item())
    out["sae_wncreg_z_w64"] = float((z_sum_w64 * ctx["w_ncreg_fold"]).sum().item())

    # 21 per-track SAE group L1 & loss vectors at w64 (for chromosome-CV interpretable regression!)
    tr_l1 = (ctx["t_track_mat"] @ adf_sum_w64).cpu().numpy()   # [21]
    tr_loss = (ctx["t_track_mat"] @ loss_sum_w64).cpu().numpy()  # [21]
    tr_z = (ctx["t_track_mat"] @ z_sum_w64).cpu().numpy()       # [21]

    # Top-20 shifted SAE features (non-repeat active & overall)
    top_vals, top_idx = torch.topk(adf_sum_w64, 20)
    signed_top = df64.sum(dim=0)[top_idx]
    return out, tr_l1, tr_loss, tr_z, top_idx.cpu().numpy().astype(np.int32), signed_top.cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fasta-dir", default="/content/hg38_even")
    ap.add_argument("--checkpoint-every", type=int, default=150)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    manifest = pd.read_csv(args.manifest, sep="\t")
    print(f"Loaded manifest: {len(manifest)} variants ({int(manifest['label'].sum())} pos)", flush=True)

    chroms = sorted(manifest["chrom"].astype(str).unique().tolist(), key=lambda x: int(x))
    chrom_seqs = download_and_load_even_chroms(chroms, Path(args.fasta_dir))
    ref_seqs, alt_seqs = build_variant_windows(manifest, chrom_seqs)
    del chrom_seqs  # free RAM

    print("Loading Evo 2 7B (evo2_7b_262k) ...", flush=True)
    from evo2 import Evo2
    evo2_model = Evo2("evo2_7b_262k")
    sae = load_goodfire_sae(device=device, dtype=torch.bfloat16)
    ctx = build_odd_chr_masks(Path(args.atlas), device=device)

    # Quick Gate 2A deterministic replay check on variant 0
    l1, h1, _ = forward_evo2_with_block26(evo2_model, ref_seqs[0], device)
    l2, h2, _ = forward_evo2_with_block26(evo2_model, ref_seqs[0], device)
    dh_rep = float((h1.float() - h2.float()).abs().max().item())
    dl_rep = float((l1.float() - l2.float()).abs().max().item())
    print(f"Gate 2A replay check (batch_size=1): max|dh|={dh_rep:.2e}, max|dlogits|={dl_rep:.2e}", flush=True)
    assert dh_rep == 0.0 and dl_rep == 0.0, "Replay mismatch!"

    n = len(manifest)
    rows = []
    tr_l1_all = np.zeros((n, len(ctx["tracks"])), dtype=np.float32)
    tr_loss_all = np.zeros((n, len(ctx["tracks"])), dtype=np.float32)
    tr_z_all = np.zeros((n, len(ctx["tracks"])), dtype=np.float32)
    top_idx_fwd = np.zeros((n, 20), dtype=np.int32)
    top_signed_fwd = np.zeros((n, 20), dtype=np.float32)

    t_start = time.time()
    for i in range(n):
        r_seq = ref_seqs[i]
        a_seq = alt_seqs[i]
        m_fwd, tl1_f, tlo_f, tz_f, ti_f, ts_f = score_strand_pair(evo2_model, sae, r_seq, a_seq, ctx, device)
        m_rc, tl1_r, tlo_r, tz_r, _, _ = score_strand_pair(evo2_model, sae, revcomp(r_seq), revcomp(a_seq), ctx, device)

        rec = {
            "var_uid": manifest.loc[i, "var_uid"],
            "dataset": manifest.loc[i, "dataset"],
            "orig_idx": int(manifest.loc[i, "orig_idx"]),
            "chrom": str(manifest.loc[i, "chrom"]),
            "pos": int(manifest.loc[i, "pos"]),
            "ref": str(manifest.loc[i, "ref"]),
            "alt": str(manifest.loc[i, "alt"]),
            "label": int(manifest.loc[i, "label"]),
            "consequence": str(manifest.loc[i, "consequence"]),
            "match_group": str(manifest.loc[i, "match_group"]),
        }
        # Average fwd and rc cleanly, plus preserve abs_dll
        for k in m_fwd.keys():
            val = 0.5 * (m_fwd[k] + m_rc[k])
            rec[k] = val
            if k.startswith("dll_"):
                rec["abs_" + k] = abs(val)
                rec["mean_abs_" + k] = 0.5 * (abs(m_fwd[k]) + abs(m_rc[k]))
        rec["dll_full_fwd"] = m_fwd["dll_full"]
        rec["dll_full_rc"] = m_rc["dll_full"]
        rows.append(rec)

        tr_l1_all[i] = 0.5 * (tl1_f + tl1_r)
        tr_loss_all[i] = 0.5 * (tlo_f + tlo_r)
        tr_z_all[i] = 0.5 * (tz_f + tz_r)
        top_idx_fwd[i] = ti_f
        top_signed_fwd[i] = ts_f

        if (i + 1) % 50 == 0 or (i + 1) == n:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (n - (i + 1)) / max(rate, 1e-6)
            print(f"[{i+1:4d}/{n}] {elapsed/60:.1f}m elapsed | {rate:.2f} var/s | ETA {eta/60:.1f}m", flush=True)

        if (i + 1) % args.checkpoint_every == 0:
            pd.DataFrame(rows).to_csv(out_dir / "traitgym_sae_scores_partial.tsv", sep="\t", index=False)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "traitgym_sae_scores.tsv", sep="\t", index=False)
    np.savez_compressed(
        out_dir / "traitgym_sae_track_profiles.npz",
        var_uid=df_out["var_uid"].values,
        tracks=np.array(ctx["tracks"]),
        tr_l1_w64=tr_l1_all,
        tr_loss_w64=tr_loss_all,
        tr_z_w64=tr_z_all,
        top_idx_fwd=top_idx_fwd,
        top_signed_fwd=top_signed_fwd,
    )
    meta = {
        "n_variants": n,
        "elapsed_sec": time.time() - t_start,
        "theta_ref": ctx["theta_ref"],
        "gate2a_replay_dh": dh_rep,
        "gate2a_replay_dl": dl_rep,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(out_dir / "traitgym_run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"DONE! Scored {n} TraitGym variants in {(time.time()-t_start)/60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
