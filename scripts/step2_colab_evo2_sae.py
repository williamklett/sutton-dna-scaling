"""Step 2 (Colab GPU): Evo 2 7B + Goodfire Layer-26 SAE verification, 32,768-feature token-level atlas,
and scoring of all 940 HD GWAS SNVs + 400 matched control substitutions.
"""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


REV_COMP = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(seq: str) -> str:
    return seq.translate(REV_COMP)[::-1]


class BatchTopKTiedSAE(torch.nn.Module):
    """Exact BatchTopKTiedSAE architecture from ArcInstitute/evo2 sparse_autoencoder.ipynb."""

    def __init__(self, d_in: int, d_hidden: int, k: int, device, dtype):
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.k = k
        self.W = torch.nn.Parameter(torch.empty((d_in, d_hidden)))
        self.b_enc = torch.nn.Parameter(torch.zeros(d_hidden))
        self.b_dec = torch.nn.Parameter(torch.zeros(d_in))
        self.to(device=device, dtype=dtype)

    def encoder_pre(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W + self.b_enc

    def encode_relu(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder_pre(x))

    def encode_batch_topk(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encode_relu(x)
        flat = f.flatten()
        numel = self.k * (flat.numel() // self.d_hidden)
        vals, idx = torch.topk(flat, numel, dim=-1)
        out = torch.zeros_like(flat)
        out.scatter_(-1, idx, vals)
        return out.reshape(f.shape)

    def encode_jumprelu(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        f = self.encode_relu(x)
        return torch.where(f >= threshold, f, torch.zeros_like(f))

    def encode_per_token_topk(self, x: torch.Tensor) -> torch.Tensor:
        f = self.encode_relu(x)
        vals, idx = torch.topk(f, self.k, dim=-1)
        out = torch.zeros_like(f)
        out.scatter_(-1, idx, vals)
        return out

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W.T + self.b_dec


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
    print(f"Loaded Goodfire Layer-26 SAE from {path}: d_in={sae.d_in}, d_hidden={sae.d_hidden}, k={sae.k}")
    return sae


def forward_evo2_with_block26(evo2_model, seqs: list, device):
    """Run one forward pass returning (logits [B, L, V], block26 [B, L, 4096], token_ids [B, L])."""
    tok_list = [evo2_model.tokenizer.tokenize(s) for s in seqs]
    L = len(tok_list[0])
    assert all(len(t) == L for t in tok_list), "Variable lengths in batch"
    toks = torch.tensor(tok_list, dtype=torch.long, device=device)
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
    """Per-position next-token log-probabilities [B, L-1] in float32."""
    # logits[:, :-1] predicts toks[:, 1:]
    lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = toks[:, 1:].unsqueeze(-1)
    return lp.gather(-1, target).squeeze(-1)


def fve_and_cos(x: torch.Tensor, x_hat: torch.Tensor):
    xf = x.float().reshape(-1, x.shape[-1])
    xh = x_hat.float().reshape(-1, x_hat.shape[-1])
    mse = ((xf - xh) ** 2).mean().item()
    var = ((xf - xf.mean(dim=0, keepdim=True)) ** 2).mean().item()
    fve = 1.0 - mse / var
    cos = F.cosine_similarity(xf, xh, dim=-1).mean().item()
    return fve, cos


def gate2a_verify(evo2_model, sae: BatchTopKTiedSAE, ref_seqs: list, device, out_dir: Path):
    print("\n=== GATE 2A: SAE RECONSTRUCTION, REPLAY & THROUGHPUT VERIFICATION (batch_size=1) ===")
    test_seqs = [r["sequence"] for r in ref_seqs[:8]]
    t0 = time.time()
    logits_a, h_a, toks_a = forward_evo2_with_block26(evo2_model, [test_seqs[0]], device)
    dt_one = time.time() - t0
    logits_b, h_b, _ = forward_evo2_with_block26(evo2_model, [test_seqs[0]], device)
    replay_h_diff = float((h_a.float() - h_b.float()).abs().max().item())
    replay_l_diff = float((logits_a.float() - logits_b.float()).abs().max().item())
    print(f"Single-seq shapes: logits={tuple(logits_a.shape)}, block26={tuple(h_a.shape)}, dt={dt_one:.3f}s")
    print(f"Exact identical-input replay check: max|dh|={replay_h_diff:.2e}, max|dlogits|={replay_l_diff:.2e}")
    assert replay_h_diff == 0.0 and replay_l_diff == 0.0, "Non-deterministic forward pass!"

    # Evaluate SAE reconstruction strictly on steady-state tokens pos >= 128 (past Hyena medium filter warmup)
    h_ss_list = []
    t0 = time.time()
    for s in test_seqs:
        _, h_i, _ = forward_evo2_with_block26(evo2_model, [s], device)
        h_ss_list.append(h_i[:, 128:, :])
    dt_8 = time.time() - t0
    h_ss = torch.cat(h_ss_list, dim=0)  # [8, 1921, 4096]
    print(f"Steady-state (pos>=128) throughput: {dt_8/len(test_seqs):.3f}s/seq ({len(test_seqs)/dt_8:.1f} seq/s)")

    scale_results = {}
    for sc in [1.0, 2.742088556289673]:
        h_sc = (h_ss * sc).to(sae.W.dtype)
        f_bt = sae.encode_batch_topk(h_sc)
        fve_bt, cos_bt = fve_and_cos(h_sc, sae.decode(f_bt))
        f_pt = sae.encode_per_token_topk(h_sc)
        fve_pt, cos_pt = fve_and_cos(h_sc, sae.decode(f_pt))
        scale_results[str(sc)] = dict(
            batch_topk_fve=fve_bt, batch_topk_cos=cos_bt,
            per_token_topk_fve=fve_pt, per_token_topk_cos=cos_pt,
        )
        print(
            f"  scale={sc:.4f} (pos>=128) -> BatchTopK FVE={fve_bt:.4f} cos={cos_bt:.4f} | "
            f"PerTokTopK FVE={fve_pt:.4f} cos={cos_pt:.4f}"
        )

    best_scale = 1.0 if scale_results["1.0"]["batch_topk_fve"] >= scale_results["2.742088556289673"]["batch_topk_fve"] else 2.742088556289673
    best_fve = scale_results[str(best_scale)]["batch_topk_fve"]
    best_cos = scale_results[str(best_scale)]["batch_topk_cos"]
    print(f"Selected activation scale={best_scale} (steady-state FVE={best_fve:.4f}, cos={best_cos:.4f})")

    # Pilot JumpReLU threshold on steady-state tokens
    h_sc = (h_ss * best_scale).to(sae.W.dtype)
    f_relu = sae.encode_relu(h_sc)
    flat_f = f_relu.float().flatten()
    k_tot = 64 * h_sc.shape[0] * h_sc.shape[1]
    theta_est = float(torch.topk(flat_f, k_tot).values[-1].item())
    f_jr = sae.encode_jumprelu(h_sc, theta_est)
    fve_jr, cos_jr = fve_and_cos(h_sc, sae.decode(f_jr))
    print(f"JumpReLU pilot threshold={theta_est:.4f}: FVE={fve_jr:.4f}, cos={cos_jr:.4f}, mean active/tok={(f_jr>0).float().sum(-1).mean().item():.1f}")

    # Strictly use batch_size=1 because Vortex evo2_7b_262k config sets max_batch_size=1
    batch_size = 1
    report = dict(
        scale_results=scale_results,
        selected_scale=best_scale,
        selected_fve_pos128=best_fve,
        selected_cos_pos128=best_cos,
        batch_size=batch_size,
        replay_h_diff=replay_h_diff,
        replay_logits_diff=replay_l_diff,
        sec_per_seq=dt_8 / len(test_seqs),
        pilot_jumprelu_theta=theta_est,
        pilot_jumprelu_fve=fve_jr,
        pilot_jumprelu_cos=cos_jr,
    )
    (out_dir / "gate2a_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if best_fve < 0.40 or best_cos < 0.70:
        raise RuntimeError(f"Gate 2A FAILED: steady-state SAE FVE={best_fve:.4f}, cos={best_cos:.4f}")
    return best_scale, batch_size


def stage_b_build_atlas(evo2_model, sae: BatchTopKTiedSAE, ref_seqs: list, tracks_npz, scale: float, batch_size: int, device, out_dir: Path):
    print("\n=== STAGE B: 32,768-FEATURE SINGLE-NUCLEOTIDE BIOLOGICAL ATLAS (1,024 HG38 WINDOWS, pos>=128) ===")
    warmup = 128
    packed = tracks_npz["tracks"]
    n_tracks = int(tracks_npz["n_tracks"])
    track_names = list(tracks_npz["track_names"])
    splits = list(tracks_npz["splits"])[: len(ref_seqs)]
    tracks_unpacked = np.unpackbits(packed[: len(ref_seqs)], axis=-1)[:, :, :n_tracks]  # [N, 2049, 21]
    N, L, T = tracks_unpacked.shape
    L_ss = L - warmup
    D = sae.d_hidden
    assert N == len(ref_seqs)

    # Pass 1: calibrate JumpReLU threshold theta_ref on first 64 discovery windows (steady-state pos>=128)
    disc_idx = [i for i, s in enumerate(splits) if s == "discovery"]
    cal_idx = disc_idx[:64]
    cal_thresholds = []
    for j in cal_idx:
        _, h, _ = forward_evo2_with_block26(evo2_model, [ref_seqs[j]["sequence"]], device)
        f_relu = sae.encode_relu((h[:, warmup:, :] * scale).to(sae.W.dtype))
        flat = f_relu.float().flatten()
        k_tot = 64 * L_ss
        cal_thresholds.append(float(torch.topk(flat, k_tot).values[-1].item()))
    theta_ref = float(np.median(cal_thresholds))
    print(f"Calibrated fixed JumpReLU threshold theta_ref={theta_ref:.5f} (median over {len(cal_thresholds)} discovery windows, range [{min(cal_thresholds):.5f}, {max(cal_thresholds):.5f}])")

    # Pass 2: accumulate exact token-level statistics on GPU across all 1,024 windows (pos>=128)
    stats = {}
    for sp in ("discovery", "validation"):
        stats[sp] = dict(
            total_tokens=0,
            track_tokens=torch.zeros(T, dtype=torch.float64, device=device),
            feat_active=torch.zeros(D, dtype=torch.float64, device=device),
            feat_sum=torch.zeros(D, dtype=torch.float64, device=device),
            feat_sum_sq=torch.zeros(D, dtype=torch.float64, device=device),
            feat_track_active=torch.zeros((D, T), dtype=torch.float64, device=device),
            feat_track_sum=torch.zeros((D, T), dtype=torch.float64, device=device),
            fve_num=0.0,
            fve_den=0.0,
        )

    t0 = time.time()
    for global_j in range(N):
        _, h, _ = forward_evo2_with_block26(evo2_model, [ref_seqs[global_j]["sequence"]], device)
        h_sc = (h[:, warmup:, :] * scale).to(sae.W.dtype)
        f_jr = sae.encode_jumprelu(h_sc, theta_ref)
        x_hat = sae.decode(f_jr)

        sp = splits[global_j]
        st = stats[sp]
        F_mat = f_jr[0].float()  # [L_ss, D]
        F_bin = (F_mat > 0).float()
        M_mat = torch.from_numpy(tracks_unpacked[global_j, warmup:, :]).to(device=device, dtype=torch.float32)

        st["total_tokens"] += L_ss
        st["track_tokens"] += M_mat.sum(dim=0, dtype=torch.float64)
        st["feat_active"] += F_bin.sum(dim=0, dtype=torch.float64)
        st["feat_sum"] += F_mat.sum(dim=0, dtype=torch.float64)
        st["feat_sum_sq"] += (F_mat * F_mat).sum(dim=0, dtype=torch.float64)
        st["feat_track_active"] += (F_bin.T @ M_mat).double()
        st["feat_track_sum"] += (F_mat.T @ M_mat).double()

        xf = h_sc[0].float()
        xh = x_hat[0].float()
        st["fve_num"] += float(((xf - xh) ** 2).sum().item())
        st["fve_den"] += float(((xf - xf.mean(dim=0, keepdim=True)) ** 2).sum().item())

        if ((global_j + 1) % 128 == 0) or (global_j + 1) == N:
            elapsed = time.time() - t0
            print(f"  Atlas progress: {global_j + 1}/{N} windows ({elapsed:.1f}s)")

    # Move sufficient statistics to CPU numpy
    atlas = dict(theta_ref=theta_ref, track_names=np.array(track_names))
    for sp in ("discovery", "validation"):
        st = stats[sp]
        fve = (1.0 - st["fve_num"] / st["fve_den"]) if st["fve_den"] > 0 else float("nan")
        mean_k = float(st["feat_active"].sum().item() / max(st["total_tokens"], 1))
        print(f"  Split '{sp}': tokens={st['total_tokens']:,}, mean_active_k={mean_k:.2f}, JumpReLU FVE={fve:.4f}")
        atlas[f"{sp}_total_tokens"] = np.int64(st["total_tokens"])
        atlas[f"{sp}_fve"] = np.float64(fve)
        atlas[f"{sp}_track_tokens"] = st["track_tokens"].cpu().numpy()
        atlas[f"{sp}_feat_active"] = st["feat_active"].cpu().numpy()
        atlas[f"{sp}_feat_sum"] = st["feat_sum"].cpu().numpy()
        atlas[f"{sp}_feat_sum_sq"] = st["feat_sum_sq"].cpu().numpy()
        atlas[f"{sp}_feat_track_active"] = st["feat_track_active"].cpu().numpy()
        atlas[f"{sp}_feat_track_sum"] = st["feat_track_sum"].cpu().numpy()

    # Check Goodfire's 4 published showcase features immediately!
    print("\n=== POSITIVE CONTROL: GOODFIRE PUBLISHED SHOWCASE FEATURES ON HELD-OUT VALIDATION SPLIT ===")
    val_tot = float(atlas["validation_total_tokens"])
    val_tr = atlas["validation_track_tokens"]
    val_fa = atlas["validation_feat_active"]
    val_fta = atlas["validation_feat_track_active"]
    for fid, expected in [(15680, "CDS / coding exon"), (28339, "intron / genic_nonexonic"), (1050, "exon start"), (25666, "exon end")]:
        cnt = val_fa[fid]
        if cnt > 0:
            prec = val_fta[fid] / cnt
            base = val_tr / val_tot
            fold = np.where(base > 0, prec / base, 0.0)
            top3 = np.argsort(-fold)[:3]
            desc = ", ".join(f"{track_names[m]}={fold[m]:.1f}x (prec={prec[m]:.2f})" for m in top3)
        else:
            desc = "INACTIVE"
        print(f"  f/{fid:5d} (expected: {expected:24s}) | val_active={int(cnt):7d} | {desc}")

    # Build LEAK-FREE feature category masks strictly from odd-chr 'discovery' split!
    disc_tot = float(atlas["discovery_total_tokens"])
    disc_tr = atlas["discovery_track_tokens"]
    disc_fa = atlas["discovery_feat_active"]
    disc_fta = atlas["discovery_feat_track_active"]
    disc_mean = atlas["discovery_feat_sum"] / disc_tot
    disc_var = np.maximum(atlas["discovery_feat_sum_sq"] / disc_tot - disc_mean * disc_mean, 0.0)
    disc_sd = np.sqrt(disc_var)

    # Precision and enrichment fold-change on discovery split
    base_rate = disc_tr / disc_tot  # [T]
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(disc_fa[:, None] > 0, disc_fta / disc_fa[:, None], 0.0)  # [D, T]
        fold = np.where(base_rate[None, :] > 0, prec / base_rate[None, :], 0.0)

    tidx = {name: i for i, name in enumerate(track_names)}
    coding_splice_cols = [tidx[c] for c in ["CDS", "cds_start_3bp", "cds_end_3bp", "splice_donor", "splice_acceptor"]]
    reg_utr_cols = [tidx[c] for c in ["UTR", "lncRNA_exon", "promoter", "ccre_PLS", "ccre_pELS", "ccre_dELS", "ccre_CTCF_bound", "cpg_island"]]
    repeat_cols = [tidx[c] for c in ["repeat_SINE", "repeat_LINE", "repeat_LTR", "repeat_DNA", "repeat_Simple_low"]]
    func_cols = coding_splice_cols + reg_utr_cols

    max_cs_fold = fold[:, coding_splice_cols].max(axis=1)
    max_ru_fold = fold[:, reg_utr_cols].max(axis=1)
    max_func_fold = fold[:, func_cols].max(axis=1)
    max_rep_fold = fold[:, repeat_cols].max(axis=1)
    intron_fold = fold[:, tidx["genic_nonexonic"]]

    # Clean, non-circular discovery-defined masks:
    mask_active_human = disc_fa >= 20
    mask_coding_splice = (disc_fa >= 30) & (max_cs_fold >= 2.5) & (max_cs_fold > max_rep_fold)
    mask_reg_utr = (disc_fa >= 30) & (~mask_coding_splice) & (max_ru_fold >= 2.0) & (max_ru_fold > max_rep_fold)
    mask_func_all = mask_coding_splice | mask_reg_utr
    mask_repeat = (disc_fa >= 30) & (max_rep_fold >= 2.0) & (max_rep_fold >= max_func_fold)
    mask_intron = (disc_fa >= 30) & (~mask_func_all) & (~mask_repeat) & (intron_fold >= 1.3)

    print("\n=== DISCOVERY-DEFINED SAE FEATURE CATEGORY COUNTS (OUT OF 32,768) ===")
    for name, m in [
        ("active_human (cnt>=20)", mask_active_human),
        ("functional_all", mask_func_all),
        ("coding_splice", mask_coding_splice),
        ("regulatory_utr", mask_reg_utr),
        ("intron", mask_intron),
        ("repeat_artifact", mask_repeat),
    ]:
        print(f"  {name:24s}: {int(m.sum()):6d}")

    atlas["disc_sd"] = disc_sd
    atlas["mask_active_human"] = mask_active_human
    atlas["mask_func_all"] = mask_func_all
    atlas["mask_coding_splice"] = mask_coding_splice
    atlas["mask_reg_utr"] = mask_reg_utr
    atlas["mask_intron"] = mask_intron
    atlas["mask_repeat"] = mask_repeat
    np.savez_compressed(out_dir / "sae_feature_atlas.npz", **atlas)
    print(f"Saved complete 32,768-feature atlas to {out_dir / 'sae_feature_atlas.npz'}")
    return atlas


def score_variant_dataset(
    evo2_model,
    sae: BatchTopKTiedSAE,
    records: list,
    id_field: str,
    atlas: dict,
    scale: float,
    batch_size: int,
    device,
    label: str,
    out_dir: Path,
):
    print(f"\n=== STAGE C ({label}): SCORING {len(records)} PAIRED SNVs (BOTH ALLELES x BOTH STRANDS) ===")
    theta_ref = float(atlas["theta_ref"])
    D = sae.d_hidden
    snp = 1024
    windows = [0, 16, 64, 128, 1024]  # 1024 means full downstream [1024..2048]
    top_k_save = 40

    # Preload GPU masks & inverse SD weights
    m_active = torch.from_numpy(atlas["mask_active_human"]).to(device=device)
    m_func = torch.from_numpy(atlas["mask_func_all"]).to(device=device)
    m_cs = torch.from_numpy(atlas["mask_coding_splice"]).to(device=device)
    m_ru = torch.from_numpy(atlas["mask_reg_utr"]).to(device=device)
    m_rep = torch.from_numpy(atlas["mask_repeat"]).to(device=device)
    disc_sd = torch.from_numpy(atlas["disc_sd"]).to(device=device, dtype=torch.float32)
    inv_sd = torch.where(disc_sd > 1e-4, 1.0 / disc_sd, torch.zeros_like(disc_sd))

    rows_out = []
    N = len(records)
    top_feat_ids = np.zeros((N, top_k_save), dtype=np.int32)
    top_fwd_signed = np.zeros((N, top_k_save), dtype=np.float32)
    top_rc_signed = np.zeros((N, top_k_save), dtype=np.float32)
    top_max_abs = np.zeros((N, top_k_save), dtype=np.float32)
    top_sum_abs = np.zeros((N, top_k_save), dtype=np.float32)
    top_peak_off_fwd = np.zeros((N, top_k_save), dtype=np.int16)
    top_peak_off_rc = np.zeros((N, top_k_save), dtype=np.int16)
    top_flipped_fwd = np.zeros((N, top_k_save), dtype=np.int8)
    top_flipped_rc = np.zeros((N, top_k_save), dtype=np.int8)

    # Strictly batch_size=1 per forward pass (respecting Vortex max_batch_size=1 contract)
    t0 = time.time()

    for idx in range(N):
        r = records[idx]
        ef = r["early_seq"]
        lf = r["late_seq"]
        pair_seqs = [ef, lf, revcomp(ef), revcomp(lf)]

        lps, hs, f_jrs = [], [], []
        for s in pair_seqs:
            lg, h_one, tk = forward_evo2_with_block26(evo2_model, [s], device)
            lps.append(compute_logprobs(lg, tk)[0])
            hs.append(h_one[0])
            # Only encode downstream [snp:] through SAE — exact causal invariance and 2x faster!
            h_down = (h_one[:, snp:, :] * scale).to(sae.W.dtype)
            f_jrs.append(sae.encode_jumprelu(h_down, theta_ref)[0].float())

        # --- 1. Zero-shot log-likelihood baseline ---
        # lp index t predicts token t+1, so token 1024 is predicted at lp[1023]
        lp_ef, lp_lf, lp_er, lp_lr = lps[0], lps[1], lps[2], lps[3]
        dll_full_f = float((lp_lf - lp_ef).sum().item())
        dll_full_r = float((lp_lr - lp_er).sum().item())
        dll_full_mean = 0.5 * (dll_full_f + dll_full_r)

        dll_loc = {}
        for w in (0, 16, 64, 128):
            # tokens [1024 .. 1024+w] -> lp indices [1023 .. 1023+w] inclusive
            df_w = float((lp_lf[snp - 1 : snp + w] - lp_ef[snp - 1 : snp + w]).sum().item())
            dr_w = float((lp_lr[snp - 1 : snp + w] - lp_er[snp - 1 : snp + w]).sum().item())
            dll_loc[w] = (df_w, dr_w, 0.5 * (df_w + dr_w))

        # --- 2. Dense Layer-26 hidden state deltas ---
        dh_f = (hs[1][snp:].float() - hs[0][snp:].float())  # [1025, 4096]
        dh_r = (hs[3][snp:].float() - hs[2][snp:].float())  # [1025, 4096]
        l2_f = torch.linalg.norm(dh_f, dim=-1)  # [1025]
        l2_r = torch.linalg.norm(dh_r, dim=-1)  # [1025]

        # --- 3. Layer-26 JumpReLU SAE deltas (strictly causal on [1024..2048]) ---
        fe_f, fl_f, fe_r, fl_r = f_jrs[0], f_jrs[1], f_jrs[2], f_jrs[3]

        df_f = fl_f - fe_f  # [1025, D]
        df_r = fl_r - fe_r  # [1025, D]
        adf_f = df_f.abs()
        adf_r = df_r.abs()

        # Feature flips (binary ON/OFF changes)
        be_f, bl_f = (fe_f > 0), (fl_f > 0)
        be_r, bl_r = (fe_r > 0), (fl_r > 0)
        flip_f = (be_f ^ bl_f)  # [1025, D] bool
        flip_r = (be_r ^ bl_r)
        inter_f = (be_f & bl_f).sum(dim=-1).float()
        union_f = (be_f | bl_f).sum(dim=-1).float().clamp(min=1.0)
        jacc_f = 1.0 - inter_f / union_f
        inter_r = (be_r & bl_r).sum(dim=-1).float()
        union_r = (be_r | bl_r).sum(dim=-1).float().clamp(min=1.0)
        jacc_r = 1.0 - inter_r / union_r

        rec_out = {
            id_field: r[id_field],
            "dll_full_fwd": dll_full_f,
            "dll_full_rc": dll_full_r,
            "dll_full_mean": dll_full_mean,
            "abs_dll_full_mean": abs(dll_full_mean),
            "dll_strand_agree": int(np.sign(dll_full_f) == np.sign(dll_full_r)),
        }
        for w in (0, 16, 64, 128):
            rec_out[f"dll_loc{w}_mean"] = dll_loc[w][2]
            rec_out[f"abs_dll_loc{w}_mean"] = abs(dll_loc[w][2])

        # Windowed dense & unfiltered SAE metrics
        for w in windows:
            sl = slice(0, w + 1)
            wtag = "full" if w == 1024 else f"w{w}"

            # Dense L2
            rec_out[f"dense_max_l2_{wtag}"] = float(0.5 * (l2_f[sl].max() + l2_r[sl].max()).item())
            rec_out[f"dense_mean_l2_{wtag}"] = float(0.5 * (l2_f[sl].mean() + l2_r[sl].mean()).item())

            # Unfiltered SAE
            ma_f = adf_f[sl].max()
            ma_r = adf_r[sl].max()
            rec_out[f"sae_max_abs_{wtag}"] = float(0.5 * (ma_f + ma_r).item())
            rec_out[f"sae_max_abs_either_{wtag}"] = float(max(ma_f.item(), ma_r.item()))

            l1_tok_f = adf_f[sl].sum(dim=-1)
            l1_tok_r = adf_r[sl].sum(dim=-1)
            rec_out[f"sae_l1_max_{wtag}"] = float(0.5 * (l1_tok_f.max() + l1_tok_r.max()).item())
            rec_out[f"sae_l1_sum_{wtag}"] = float(0.5 * (l1_tok_f.sum() + l1_tok_r.sum()).item())

            l2_tok_f = torch.linalg.norm(df_f[sl], dim=-1)
            l2_tok_r = torch.linalg.norm(df_r[sl], dim=-1)
            rec_out[f"sae_l2_max_{wtag}"] = float(0.5 * (l2_tok_f.max() + l2_tok_r.max()).item())
            rec_out[f"sae_l2_sum_{wtag}"] = float(0.5 * (l2_tok_f.sum() + l2_tok_r.sum()).item())

            fl_tok_f = flip_f[sl].sum(dim=-1).float()
            fl_tok_r = flip_r[sl].sum(dim=-1).float()
            rec_out[f"sae_flips_max_{wtag}"] = float(0.5 * (fl_tok_f.max() + fl_tok_r.max()).item())
            rec_out[f"sae_flips_sum_{wtag}"] = float(0.5 * (fl_tok_f.sum() + fl_tok_r.sum()).item())
            rec_out[f"sae_jacc_max_{wtag}"] = float(0.5 * (jacc_f[sl].max() + jacc_r[sl].max()).item())

        # Peak offset & winning feature ID in W=64
        sl64 = slice(0, 65)
        fmax_f, argt_f = adf_f[sl64].max(dim=0)  # [D], [D]
        fmax_r, argt_r = adf_r[sl64].max(dim=0)  # [D], [D]
        fsum_f = adf_f[sl64].sum(dim=0)
        fsum_r = adf_r[sl64].sum(dim=0)
        fcomb_max = 0.5 * (fmax_f + fmax_r)
        fcomb_either = torch.maximum(fmax_f, fmax_r)
        fcomb_sum = 0.5 * (fsum_f + fsum_r)

        win_f = int(torch.argmax(fmax_f).item())
        win_r = int(torch.argmax(fmax_r).item())
        rec_out["sae_top_feat_fwd_w64"] = win_f
        rec_out["sae_top_feat_rc_w64"] = win_r
        rec_out["sae_peak_off_fwd_w64"] = int(argt_f[win_f].item())
        rec_out["sae_peak_off_rc_w64"] = int(argt_r[win_r].item())

        # Category-masked SAE scores (EXACT over ALL 32,768 features, W=16 and W=64!)
        for w_cat in (16, 64):
            slc = slice(0, w_cat + 1)
            af = adf_f[slc]
            ar = adf_r[slc]
            ff = flip_f[slc]
            fr = flip_r[slc]
            for cname, mask in [
                ("active", m_active),
                ("func", m_func),
                ("cs", m_cs),
                ("ru", m_ru),
                ("rep", m_rep),
            ]:
                if not mask.any():
                    for suf in ("max", "max_either", "l1_sum", "l1_max", "flips_sum"):
                        rec_out[f"sae_{cname}_{suf}_w{w_cat}"] = 0.0
                    continue
                af_m = af[:, mask]
                ar_m = ar[:, mask]
                rec_out[f"sae_{cname}_max_w{w_cat}"] = float(0.5 * (af_m.max() + ar_m.max()).item())
                rec_out[f"sae_{cname}_max_either_w{w_cat}"] = float(max(af_m.max().item(), ar_m.max().item()))
                rec_out[f"sae_{cname}_l1_sum_w{w_cat}"] = float(0.5 * (af_m.sum() + ar_m.sum()).item())
                rec_out[f"sae_{cname}_l1_max_w{w_cat}"] = float(0.5 * (af_m.sum(-1).max() + ar_m.sum(-1).max()).item())
                rec_out[f"sae_{cname}_flips_sum_w{w_cat}"] = float(0.5 * (ff[:, mask].sum() + fr[:, mask].sum()).item())

            # Z-scored (standardized by discovery reference SD)
            zf = af * inv_sd[None, :]
            zr = ar * inv_sd[None, :]
            rec_out[f"sae_z_max_w{w_cat}"] = float(0.5 * (zf[:, m_active].max() + zr[:, m_active].max()).item()) if m_active.any() else 0.0
            rec_out[f"sae_z_func_max_w{w_cat}"] = float(0.5 * (zf[:, m_func].max() + zr[:, m_func].max()).item()) if m_func.any() else 0.0
            rec_out[f"sae_z_func_sum_w{w_cat}"] = float(0.5 * (zf[:, m_func].sum() + zr[:, m_func].sum()).item()) if m_func.any() else 0.0
            rec_out[f"sae_z_cs_max_w{w_cat}"] = float(0.5 * (zf[:, m_cs].max() + zr[:, m_cs].max()).item()) if m_cs.any() else 0.0

        # Per-token TopK-64 robustness check on [1024..1024+64]
        pe_f = sae.encode_per_token_topk((hs[0][snp : snp + 65] * scale).to(sae.W.dtype)).float()
        pl_f = sae.encode_per_token_topk((hs[1][snp : snp + 65] * scale).to(sae.W.dtype)).float()
        pe_r = sae.encode_per_token_topk((hs[2][snp : snp + 65] * scale).to(sae.W.dtype)).float()
        pl_r = sae.encode_per_token_topk((hs[3][snp : snp + 65] * scale).to(sae.W.dtype)).float()
        rec_out["tok64_max_abs_w64"] = float(0.5 * ((pl_f - pe_f).abs().max() + (pl_r - pe_r).abs().max()).item())
        rec_out["tok64_l1_sum_w64"] = float(0.5 * ((pl_f - pe_f).abs().sum() + (pl_r - pe_r).abs().sum()).item())
        rec_out["tok64_flips_sum_w64"] = float(0.5 * (((pl_f > 0) ^ (pe_f > 0)).sum() + ((pl_r > 0) ^ (pe_r > 0)).sum()).item())

        # Save Top-40 shifted SAE features (ranked by max across either strand in W=64)
        top_vals, top_idx = torch.topk(fcomb_either, top_k_save)
        top_feat_ids[idx] = top_idx.cpu().numpy().astype(np.int32)
        top_max_abs[idx] = fcomb_max[top_idx].cpu().numpy()
        top_sum_abs[idx] = fcomb_sum[top_idx].cpu().numpy()
        tf_off = argt_f[top_idx]
        tr_off = argt_r[top_idx]
        top_peak_off_fwd[idx] = tf_off.cpu().numpy().astype(np.int16)
        top_peak_off_rc[idx] = tr_off.cpu().numpy().astype(np.int16)
        top_fwd_signed[idx] = df_f[tf_off, top_idx].cpu().numpy()
        top_rc_signed[idx] = df_r[tr_off, top_idx].cpu().numpy()
        top_flipped_fwd[idx] = flip_f[sl64][:, top_idx].any(dim=0).cpu().numpy().astype(np.int8)
        top_flipped_rc[idx] = flip_r[sl64][:, top_idx].any(dim=0).cpu().numpy().astype(np.int8)

        rows_out.append(rec_out)

        if ((idx + 1) % 50 == 0) or (idx + 1) == N:
            elapsed = time.time() - t0
            rate = (idx + 1) / max(elapsed, 1e-6)
            eta = (N - idx - 1) / max(rate, 1e-6)
            print(f"  {label}: {idx + 1}/{N} pairs ({elapsed:.1f}s elapsed, ETA {eta:.1f}s)")

    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(out_dir / f"scores_{label}.tsv", sep="\t", index=False)
    np.savez_compressed(
        out_dir / f"top_sae_features_{label}.npz",
        ids=np.array([r[id_field] for r in records]),
        feat_ids=top_feat_ids,
        fwd_signed=top_fwd_signed,
        rc_signed=top_rc_signed,
        max_abs=top_max_abs,
        sum_abs=top_sum_abs,
        peak_off_fwd=top_peak_off_fwd,
        peak_off_rc=top_peak_off_rc,
        flipped_fwd=top_flipped_fwd,
        flipped_rc=top_flipped_rc,
    )
    print(f"Saved {label} scores ({len(out_df)} rows) and top-{top_k_save} SAE features to {out_dir}")
    return out_df


def stage_d_feature_exemplars(
    evo2_model,
    sae: BatchTopKTiedSAE,
    ref_seqs: list,
    tracks_npz,
    top_hd_npz_path: Path,
    atlas: dict,
    scale: float,
    batch_size: int,
    device,
    out_dir: Path,
    n_exemplars: int = 8,
):
    """Collect top max-activating 25-bp validation sequences for all SAE features appearing in Top-5 of any HD SNV."""
    z = np.load(top_hd_npz_path, allow_pickle=True)
    # Unique features appearing in top-5 of any HD SNV + the 4 Goodfire showcase features
    target_feats = sorted(set(z["feat_ids"][:, :5].ravel().tolist()) | {15680, 28339, 1050, 25666})
    print(f"\n=== STAGE D: COLLECTING MAX-ACTIVATING 25-BP CONTEXTS FOR {len(target_feats)} HD-RELEVANT SAE FEATURES ===")
    feat_idx_t = torch.tensor(target_feats, dtype=torch.long, device=device)
    theta_ref = float(atlas["theta_ref"])

    packed = tracks_npz["tracks"]
    n_tracks = int(tracks_npz["n_tracks"])
    track_names = list(tracks_npz["track_names"])
    splits = list(tracks_npz["splits"])[: len(ref_seqs)]
    tracks_unpacked = np.unpackbits(packed[: len(ref_seqs)], axis=-1)[:, :, :n_tracks]

    # Use held-out validation windows (512 windows = ~1M steady-state tokens, pos >= 128)
    warmup = 128
    val_indices = [i for i, s in enumerate(splits) if s == "validation"]
    heaps = {f: [] for f in target_feats}
    W_sub = sae.W[:, feat_idx_t]
    b_sub = sae.b_enc[feat_idx_t]

    t0 = time.time()
    for global_j in val_indices:
        w = ref_seqs[global_j]
        seq = w["sequence"]
        tr = tracks_unpacked[global_j]
        _, h, _ = forward_evo2_with_block26(evo2_model, [seq], device)
        h_sc = (h[0, warmup:, :] * scale).to(sae.W.dtype)
        f_sub = F.relu(h_sc @ W_sub + b_sub)
        f_sub = torch.where(f_sub >= theta_ref, f_sub, torch.zeros_like(f_sub)).float()  # [L_ss, M]

        max_vals, arg_pos = f_sub.max(dim=0)  # [M]
        max_vals_np = max_vals.cpu().numpy()
        arg_pos_np = arg_pos.cpu().numpy() + warmup

        for mi, fid in enumerate(target_feats):
            val = float(max_vals_np[mi])
            if val <= 0.0:
                continue
            hl = heaps[fid]
            if len(hl) < n_exemplars or val > hl[-1][0]:
                pos = int(arg_pos_np[mi])
                lo = max(0, pos - 12)
                hi = min(len(seq), pos + 13)
                motif = seq[lo:hi]
                active_tr = [track_names[ti] for ti in range(n_tracks - 1) if tr[pos, ti]]
                hl.append((val, w["context_id"], w["chromosome"], int(w["start0"]) + pos + 1, pos, motif, ",".join(active_tr)))
                hl.sort(key=lambda x: -x[0])
                if len(hl) > n_exemplars:
                    hl.pop()

    rows = []
    for fid in target_feats:
        for rank, (val, cid, chrom, pos1, pos, motif, trs) in enumerate(heaps[fid], 1):
            rows.append(dict(
                feature_id=fid, exemplar_rank=rank, activation=val,
                context_id=cid, chromosome=chrom, pos1=pos1, offset0=pos,
                motif_25bp=motif, base_tracks=trs,
            ))
    ex_df = pd.DataFrame(rows)
    ex_df.to_csv(out_dir / "sae_feature_exemplars_val.tsv", sep="\t", index=False)
    print(f"Saved {len(ex_df)} validation exemplars for {len(target_feats)} features in {time.time()-t0:.1f}s.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("/content/gpu_bundle"))
    p.add_argument("--out", type=Path, default=Path("/content/results_v2"))
    p.add_argument("--model-name", type=str, default="evo2_7b_262k")
    p.add_argument("--use-kernels", action="store_true")
    p.add_argument("--limit-ref", type=int, default=0)
    p.add_argument("--limit-hd", type=int, default=0)
    p.add_argument("--limit-ctrl", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Loading Evo2('{args.model_name}', use_kernels={args.use_kernels})...")

    from evo2 import Evo2
    evo2_model = Evo2(args.model_name, use_kernels=args.use_kernels)
    evo2_model.model.eval().requires_grad_(False)
    sae = load_goodfire_sae(device=device, dtype=torch.bfloat16)

    ref_seqs = [json.loads(line) for line in open(args.bundle / "ref_panel_seqs.jsonl")]
    tracks_npz = np.load(args.bundle / "ref_panel_token_tracks.npz", allow_pickle=True)
    hd_records = [json.loads(line) for line in open(args.bundle / "hd_snv_windows.jsonl")]
    ctrl_records = [json.loads(line) for line in open(args.bundle / "matched_controls.jsonl")]

    if args.limit_ref:
        ref_seqs = ref_seqs[: args.limit_ref]
    if args.limit_hd:
        hd_records = hd_records[: args.limit_hd]
    if args.limit_ctrl:
        ctrl_records = ctrl_records[: args.limit_ctrl]

    scale, batch_size = gate2a_verify(evo2_model, sae, ref_seqs, device, args.out)
    atlas = stage_b_build_atlas(evo2_model, sae, ref_seqs, tracks_npz, scale, batch_size, device, args.out)
    score_variant_dataset(evo2_model, sae, hd_records, "variant_id", atlas, scale, batch_size, device, "hd_snvs", args.out)
    score_variant_dataset(evo2_model, sae, ctrl_records, "control_id", atlas, scale, batch_size, device, "matched_controls", args.out)
    stage_d_feature_exemplars(
        evo2_model, sae, ref_seqs, tracks_npz, args.out / "top_sae_features_hd_snvs.npz",
        atlas, scale, batch_size, device, args.out
    )

    meta = dict(
        model_name=args.model_name,
        sae_repo="Goodfire/Evo-2-Layer-26-Mixed",
        sae_file="sae-layer26-mixed-expansion_8-k_64.pt",
        gpu=torch.cuda.get_device_name(0),
        selected_scale=scale,
        batch_size=batch_size,
        theta_ref=float(atlas["theta_ref"]),
        n_ref=len(ref_seqs),
        n_hd=len(hd_records),
        n_ctrl=len(ctrl_records),
        completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (args.out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\nALL STEP 2 GPU STAGES COMPLETE!")


if __name__ == "__main__":
    main()
