"""Step 9G (GCP GPU): Fair Odd-Chromosome Dense Linear Probe Control (NO SAE!).

Directly tests the Smith & Nanda (GDM March 2025) / Kantamneni et al. (ICML 2025) critique:
  Given 100% IDENTICAL odd-chromosome supervision to SUTTON (odd_ref_512 PhyloP-447 + 8 genomic
  strata/CDS, odd_dhs_12k pan-tissue & 10-organ DHS, odd_common_snps_2952 neutral scaling —
  ZERO GWAS labels, ZERO even chromosomes), can dense linear probes fit directly on the raw
  residual stream h in R^d (NO SAE!) match SUTTON on Sealed TraitGym (4,200) and 494 Prospective
  Tight-LD Disease Loci (p500, 21,715 SNVs)?

Fits 3 progressively stronger Dense Linear Probe baselines strictly on odd chromosomes:
  1. DP1_lin:     Single-direction linear projections |w_ph^T dh| * P_cds (Track 1) and
                  |w_dhs^T dh| * max(y_ph, 0) * (1 - P_cds) (Track 2), normalized by (||dh||_2 + med).
  2. DP2_sub12:   Strongest multi-direction linear subspace norm: orthonormalized QR basis
                  Q_cd (2D: [w_ph, w_cds]) and Q_nc (12D: [w_ph, w_dhs, W_org10] orthogonalized
                  against w_cds!), measuring ||Q^T dh||_2 / (||dh||_2 + med) so opposing motif
                  shifts across organs/axes do not cancel!
  3. DP3_raw:     Unnormalized predicted functional delta |w_ph^T dh| * P_cds (Track 1) and
                  (|w_dhs^T dh| + |w_ph_nc^T dh|) * (1 - P_cds) (Track 2).
Plus pure single-probe controls (dp_ph_only, dp_dhs_only, dp_sub12_unwt, dense_l2_w64).
All 3 families are saved cleanly for exact SUTTON OR-gate & LODO EB-SuSiE evaluation locally!
"""

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c
import step6e_colab_score_20b_sae as s6e
import step9a_gcp_evo2_scaling as s9a


def gcs_exists(uri: str) -> bool:
    return subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def gcs_cp(src: str, dst: str) -> bool:
    return subprocess.run(["gcloud", "storage", "cp", src, dst, "--quiet"]).returncode == 0


def solve_ridge_cv(Xtr_aug: np.ndarray, Ytr: np.ndarray, Xva_aug: np.ndarray, Yva: np.ndarray, lambdas=(1e1, 1e2, 1e3, 1e4, 1e5)):
    """Exact closed-form Ridge with internal odd-chr train/val lambda selection (intercept unpenalized)."""
    D1 = Xtr_aug.shape[1]
    XtX = Xtr_aug.T @ Xtr_aug
    XtY = Xtr_aug.T @ Ytr
    eye = np.eye(D1, dtype=np.float64)
    eye[-1, -1] = 0.0  # Do not regularize bias
    best_lam, best_r2, best_W = lambdas[0], -1e9, None
    va_var = np.sum((Yva - Yva.mean(axis=0, keepdims=True)) ** 2) + 1e-12
    for lam in lambdas:
        W = np.linalg.solve(XtX + lam * eye, XtY)
        pred = Xva_aug @ W
        r2 = float(1.0 - np.sum((Yva - pred) ** 2) / va_var)
        if r2 > best_r2:
            best_r2, best_lam, best_W = r2, lam, W
    # Refit on full odd-chr (train + val) at best_lam
    X_all = np.vstack([Xtr_aug, Xva_aug])
    Y_all = np.vstack([Ytr, Yva])
    W_full = np.linalg.solve(X_all.T @ X_all + best_lam * eye, X_all.T @ Y_all)
    return W_full[:-1], W_full[-1], best_lam, best_r2


@torch.inference_mode()
def fit_odd_dense_probes(model, tokenizer, target_block: int, odd_fastas: dict, bundle_dir: Path,
                         out_dir: Path, device: torch.device, bs: int = 8):
    """Fit ALL odd-chr dense linear probes directly on blocks.target_block h in R^d (NO SAE!)."""
    probe_npz = out_dir / "odd_dense_probes.npz"
    if probe_npz.exists():
        print(f"[dp] Loaded cached probes: {probe_npz.name}", flush=True)
        return dict(np.load(probe_npz, allow_pickle=True))

    t0 = time.time()
    print(f"\n=== FITTING ODD-CHR DENSE LINEAR PROBES (block.{target_block}, NO SAE) ===", flush=True)

    # 1. Stage 1: odd_ref_512 -> subsample 64 evenly spaced tokens/window (32,768 total odd-chr tokens!)
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]  # (512, 2049)
    records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
    strata_names = sorted({r.get("sampling_stratum", "other") for r in records})
    strat_to_i = {s: i for i, s in enumerate(strata_names)}
    n_strat = len(strata_names)
    pos_idx = np.linspace(64, 2040, 64, dtype=int)

    X_list, ph_list, st_list, wid_list = [], [], [], []
    for i0 in range(0, len(records), bs):
        batch = records[i0 : i0 + bs]
        seqs = [r["sequence"].upper() for r in batch]
        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        h = s6e.forward_backbone_full(model, ids, target_block, "")  # [B, L, d]
        for bi, rec in enumerate(batch):
            wi = i0 + bi
            X_list.append(h[bi, pos_idx, :].float().cpu().numpy())
            ph_list.append(phylop_all[wi, pos_idx].astype(np.float64))
            si = strat_to_i[rec.get("sampling_stratum", "other")]
            oh = np.zeros((len(pos_idx), n_strat), dtype=np.float64)
            oh[:, si] = 1.0
            st_list.append(oh)
            wid_list.append(np.full(len(pos_idx), wi, dtype=np.int32))
        del ids, h

    X_ref = np.concatenate(X_list, axis=0).astype(np.float64)  # [32768, d]
    y_ph = np.concatenate(ph_list, axis=0)
    Y_st = np.concatenate(st_list, axis=0)
    wids = np.concatenate(wid_list, axis=0)
    d = X_ref.shape[1]

    # Standardize dense h strictly on odd_ref_512!
    h_mu = X_ref.mean(axis=0)
    h_sd = X_ref.std(axis=0) + 1e-6
    X_ref_z = (X_ref - h_mu) / h_sd
    X_ref_aug = np.hstack([X_ref_z, np.ones((len(X_ref_z), 1), dtype=np.float64)])

    # Window-disjoint odd-chr train/val split (75% / 25%) for lambda selection
    tr_w = (wids % 4 != 0)
    ok_ph = np.isfinite(y_ph)
    tr_ph = tr_w & ok_ph
    va_ph = (~tr_w) & ok_ph

    w_ph, b_ph, lam_ph, r2_ph = solve_ridge_cv(
        X_ref_aug[tr_ph], y_ph[tr_ph, None], X_ref_aug[va_ph], y_ph[va_ph, None]
    )
    W_st, b_st, lam_st, r2_st = solve_ridge_cv(
        X_ref_aug[tr_w], Y_st[tr_w], X_ref_aug[~tr_w], Y_st[~tr_w]
    )
    # Non-CDS conservation probe strictly on non-CDS odd-chr windows
    nc_m = (Y_st[:, 0] < 0.5) & ok_ph
    w_ph_nc, b_ph_nc, lam_phnc, r2_phnc = solve_ridge_cv(
        X_ref_aug[tr_w & nc_m], y_ph[tr_w & nc_m, None], X_ref_aug[(~tr_w) & nc_m], y_ph[(~tr_w) & nc_m, None]
    )
    print(f"  [dp-st1] PhyloP R2={r2_ph:.4f} (lam={lam_ph:.0e}) | 8-Strata R2={r2_st:.4f} (lam={lam_st:.0e}) | NC-PhyloP R2={r2_phnc:.4f}", flush=True)
    del X_ref, X_ref_z, X_ref_aug

    # 2. Stage 2: odd_dhs_12k -> central 129-bp core mean activation -> Pan-DHS + 10-Organ DHS Ridge!
    df_dhs = pd.read_csv(bundle_dir / "odd_dhs_12k.tsv", sep="\t")
    N_dhs = len(df_dhs)
    K_org = len(s6e.ORGAN_AXES)
    Y_org = np.column_stack([df_dhs[f"org_{ax}"].values.astype(np.float64) for ax in s6e.ORGAN_AXES])
    y_dhs = df_dhs["is_dhs"].values.astype(np.float64)[:, None]
    X_dhs = np.zeros((N_dhs, d), dtype=np.float64)
    valid_dhs = np.ones(N_dhs, dtype=bool)
    win_dhs, half_dhs = 512, 256
    core_lo, core_hi = half_dhs - 64, half_dhs + 65

    for i0 in range(0, N_dhs, bs * 2):
        i1 = min(i0 + bs * 2, N_dhs)
        seqs = []
        for idx in range(i0, i1):
            ch = "chr" + str(df_dhs["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(df_dhs["pos1"].iloc[idx]) - 1
            s_ch = odd_fastas[ch]
            st = max(0, min(p0 - half_dhs, len(s_ch) - win_dhs))
            seq = s_ch[st : st + win_dhs].upper()
            if len(seq) != win_dhs or seq.count("N") > 25:
                seq = "A" * win_dhs
                valid_dhs[idx] = False
            seqs.append(seq)
        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        h = s6e.forward_backbone_full(model, ids, target_block, "")
        X_dhs[i0:i1] = h[:, core_lo:core_hi, :].float().mean(dim=1).cpu().numpy()
        del ids, h

    X_dhs_z = (X_dhs[valid_dhs] - h_mu) / h_sd
    X_dhs_aug = np.hstack([X_dhs_z, np.ones((len(X_dhs_z), 1), dtype=np.float64)])
    tr_d = (np.arange(len(X_dhs_aug)) % 5 != 0)
    w_dhs, b_dhs, lam_dhs, r2_dhs = solve_ridge_cv(
        X_dhs_aug[tr_d], y_dhs[valid_dhs][tr_d], X_dhs_aug[~tr_d], y_dhs[valid_dhs][~tr_d]
    )
    W_org, b_org, lam_org, r2_org = solve_ridge_cv(
        X_dhs_aug[tr_d], Y_org[valid_dhs][tr_d], X_dhs_aug[~tr_d], Y_org[valid_dhs][~tr_d]
    )
    print(f"  [dp-st2] Pan-DHS R2={r2_dhs:.4f} (lam={lam_dhs:.0e}) | 10-Organ DHS R2={r2_org:.4f} (lam={lam_org:.0e})", flush=True)

    # Build orthonormal linear subspaces in standardized h-space!
    # Q_cd: 2D basis spanning [w_ph, w_cds]
    w_cds = W_st[:, 0:1]  # [d, 1]
    Q_cd, _ = np.linalg.qr(np.hstack([w_ph, w_cds]))  # [d, 2]

    # Q_nc: 12D basis spanning [w_ph_nc, w_dhs, W_org] projected orthogonal to w_cds (dense analog of cds_enr < 1.5!)
    u_cds = w_cds / (np.linalg.norm(w_cds) + 1e-12)
    M_nc = np.hstack([w_ph_nc, w_dhs, W_org])  # [d, 12]
    M_nc_orth = M_nc - u_cds @ (u_cds.T @ M_nc)
    Q_nc, _ = np.linalg.qr(M_nc_orth)  # [d, 12]

    # 3. Stage 3: odd_common_snps_2952 -> compute neutral odd_med_dl2 & odd-chr scaling (mu, sd) for zero-shot deployment!
    df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
    m_com = (df_odd["role"] == "common_af05").values

    # Pack probe parameters on GPU
    probes = {
        "h_mu": h_mu.astype(np.float32), "h_sd": h_sd.astype(np.float32),
        "w_ph": w_ph.ravel().astype(np.float32), "b_ph": np.float32(b_ph[0]),
        "w_ph_nc": w_ph_nc.ravel().astype(np.float32), "b_ph_nc": np.float32(b_ph_nc[0]),
        "w_cds": w_cds.ravel().astype(np.float32), "b_cds": np.float32(b_st[0]),
        "w_dhs": w_dhs.ravel().astype(np.float32), "b_dhs": np.float32(b_dhs[0]),
        "Q_cd": Q_cd.astype(np.float32), "Q_nc": Q_nc.astype(np.float32),
        "r2_ph": np.float64(r2_ph), "r2_st": np.float64(r2_st), "r2_dhs": np.float64(r2_dhs), "r2_org": np.float64(r2_org),
    }

    # First pass on odd_common_snps_2952 to get exact odd_med_dl2 (in standardized h-space!)
    raw_odd = score_variants_dense_raw(model, tokenizer, target_block, probes, df_odd, "pos1", odd_fastas, device, batch_pairs=bs)
    odd_med_dl2 = float(np.median(raw_odd["dl2_z"][m_com]))
    probes["odd_med_dl2"] = np.float64(odd_med_dl2)

    # Compute exact odd-chr (mu, sd) on ALL 2,952 odd SNPs for zero-shot SUTTON-OR combination
    odd_df_sc = finalize_dense_scores(raw_odd, odd_med_dl2, df_odd["variant_id"].astype(str).values if "variant_id" in df_odd.columns else np.arange(len(df_odd)).astype(str))
    for k in ["dp1_cd", "dp1_nc", "dp2_cd", "dp2_nc", "dp2_nc_ph", "dp3_cd", "dp3_nc", "dp_static_cd", "dp_static_nc"]:
        probes[f"mu_{k}"] = np.float64(odd_df_sc[k].mean())
        probes[f"sd_{k}"] = np.float64(odd_df_sc[k].std() + 1e-8)

    np.savez_compressed(probe_npz, **probes)
    print(f"[dp] Fitted & saved {probe_npz.name} (odd_med_dl2={odd_med_dl2:.3f}) in {time.time()-t0:.1f}s", flush=True)
    return probes


@torch.inference_mode()
def score_variants_dense_raw(model, tokenizer, target_block: int, probes: dict, df_snvs: pd.DataFrame,
                             pos_col: str, fastas: dict, device: torch.device, batch_pairs: int = 8) -> dict:
    """Bidirectional [0..+64] bp dense-probe variant perturbation extraction (NO SAE!)."""
    N = len(df_snvs)
    win_len, half = 2049, 1024
    alt_lo, alt_hi = half, half + 65

    h_mu = torch.tensor(probes["h_mu"], device=device, dtype=torch.float32)
    h_sd = torch.tensor(probes["h_sd"], device=device, dtype=torch.float32)
    w_ph = torch.tensor(probes["w_ph"], device=device, dtype=torch.float32)
    b_ph = float(probes["b_ph"])
    w_ph_nc = torch.tensor(probes["w_ph_nc"], device=device, dtype=torch.float32)
    w_cds = torch.tensor(probes["w_cds"], device=device, dtype=torch.float32)
    b_cds = float(probes["b_cds"])
    w_dhs = torch.tensor(probes["w_dhs"], device=device, dtype=torch.float32)
    b_dhs = float(probes["b_dhs"])
    Q_cd = torch.tensor(probes["Q_cd"], device=device, dtype=torch.float32)  # [d, 2]
    Q_nc = torch.tensor(probes["Q_nc"], device=device, dtype=torch.float32)  # [d, 12]

    out_keys = [
        "dl2_raw", "dl2_z",
        "dp1_cd_num", "dp1_nc_num",
        "dp2_cd_num", "dp2_nc_num", "dp2_nc_ph_num",
        "dp3_cd_raw", "dp3_nc_raw",
        "dp_ph_num", "dp_dhs_num", "dp_sub12_unwt_num",
        "dp_static_cd", "dp_static_nc",
    ]
    out = {k: np.zeros(N, dtype=np.float32) for k in out_keys}
    ref_ok = np.zeros(N, dtype=np.int8)
    t0 = time.time()

    for i0 in range(0, N, batch_pairs):
        i1 = min(i0 + batch_pairs, N)
        B = i1 - i0
        f_r, f_a, r_r, r_a = [], [], [], []
        for idx in range(i0, i1):
            ch = "chr" + str(df_snvs["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(df_snvs[pos_col].iloc[idx]) - 1
            ref_b = str(df_snvs["ref"].iloc[idx]).upper()
            alt_b = str(df_snvs["alt"].iloc[idx]).upper()
            s_ch = fastas[ch]
            if p0 - half < 0 or p0 + half + 1 > len(s_ch):
                seq_r = "A" * win_len
            else:
                seq_r = s_ch[p0 - half : p0 + half + 1].upper()
            if seq_r[half] == ref_b:
                ref_ok[idx] = 1
            else:
                seq_r = seq_r[:half] + ref_b + seq_r[half + 1 :]
            seq_a = seq_r[:half] + alt_b + seq_r[half + 1 :]
            f_r.append(seq_r); f_a.append(seq_a)
            r_r.append(s6c.revcomp(seq_r)); r_a.append(s6c.revcomp(seq_a))

        ids = torch.tensor([tokenizer.tokenize(s) for s in (f_r + f_a + r_r + r_a)], dtype=torch.long, device=device)
        h_all = s6e.forward_backbone_full(model, ids, target_block, "")

        acc = {k: torch.zeros(B, device=device, dtype=torch.float32) for k in out_keys}
        for r_off, a_off in [(0, B), (2 * B, 3 * B)]:
            hr = h_all[r_off : r_off + B, alt_lo:alt_hi, :].float()
            ha = h_all[a_off : a_off + B, alt_lo:alt_hi, :].float()
            dh_raw = ha - hr
            acc["dl2_raw"] += 0.5 * dh_raw.norm(dim=-1).mean(dim=-1)

            hr_z = (hr - h_mu) / h_sd
            dh_z = dh_raw / h_sd
            acc["dl2_z"] += 0.5 * dh_z.norm(dim=-1).sum(dim=-1)

            # Predicted ref states along [0..+64]
            y_ph_ref = (hr_z @ w_ph) + b_ph                         # [B, 65]
            y_dhs_ref = (hr_z @ w_dhs) + b_dhs                      # [B, 65]
            p_cds_ref = torch.clamp((hr_z @ w_cds) + b_cds, 0.0, 1.0)
            p_nc_ref = 1.0 - p_cds_ref
            ph_pos = F.relu(y_ph_ref)
            dhs_pos = F.relu(y_dhs_ref)

            # Linear probe deltas along [0..+64]
            d_ph = (dh_z @ w_ph).abs()                              # [B, 65]
            d_ph_nc = (dh_z @ w_ph_nc).abs()
            d_dhs = (dh_z @ w_dhs).abs()
            d_qcd = (dh_z @ Q_cd).norm(dim=-1)                      # [B, 65]
            d_qnc = (dh_z @ Q_nc).norm(dim=-1)                      # [B, 65]

            acc["dp1_cd_num"]        += 0.5 * (d_ph * p_cds_ref).sum(dim=-1)
            acc["dp1_nc_num"]        += 0.5 * (d_dhs * ph_pos * p_nc_ref).sum(dim=-1)
            acc["dp2_cd_num"]        += 0.5 * (d_qcd * p_cds_ref).sum(dim=-1)
            acc["dp2_nc_num"]        += 0.5 * (d_qnc * p_nc_ref).sum(dim=-1)
            acc["dp2_nc_ph_num"]     += 0.5 * (d_qnc * ph_pos * p_nc_ref).sum(dim=-1)
            acc["dp3_cd_raw"]        += 0.5 * (d_ph * p_cds_ref).sum(dim=-1)
            acc["dp3_nc_raw"]        += 0.5 * ((d_dhs + d_ph_nc) * p_nc_ref).sum(dim=-1)
            acc["dp_ph_num"]         += 0.5 * d_ph.sum(dim=-1)
            acc["dp_dhs_num"]        += 0.5 * d_dhs.sum(dim=-1)
            acc["dp_sub12_unwt_num"] += 0.5 * d_qnc.sum(dim=-1)
            acc["dp_static_cd"]      += 0.5 * (ph_pos * p_cds_ref).mean(dim=-1)
            acc["dp_static_nc"]      += 0.5 * (dhs_pos * ph_pos * p_nc_ref).mean(dim=-1)

        for k in out_keys:
            out[k][i0:i1] = acc[k].cpu().numpy()
        if (i0 // batch_pairs) % 50 == 0 or i1 == N:
            print(f"    [dp-score] {i1}/{N} ({time.time()-t0:.1f}s)", flush=True)
    out["ref_match_hg38"] = ref_ok
    return out


def finalize_dense_scores(raw: dict, med_dl2: float, ids_arr) -> pd.DataFrame:
    denom = raw["dl2_z"].astype(np.float64) + float(med_dl2)
    return pd.DataFrame({
        "id": ids_arr,
        "ref_match_hg38": raw["ref_match_hg38"],
        "dense_l2_w64": np.log1p(np.maximum(raw["dl2_raw"].astype(np.float64), 0.0)),
        "dp1_cd": raw["dp1_cd_num"].astype(np.float64) / denom,
        "dp1_nc": np.log1p(np.maximum(raw["dp1_nc_num"].astype(np.float64) / denom, 0.0)),
        "dp2_cd": raw["dp2_cd_num"].astype(np.float64) / denom,
        "dp2_nc": np.log1p(np.maximum(raw["dp2_nc_num"].astype(np.float64) / denom, 0.0)),
        "dp2_nc_ph": np.log1p(np.maximum(raw["dp2_nc_ph_num"].astype(np.float64) / denom, 0.0)),
        "dp3_cd": raw["dp3_cd_raw"].astype(np.float64),
        "dp3_nc": np.log1p(np.maximum(raw["dp3_nc_raw"].astype(np.float64), 0.0)),
        "dp_ph_only": raw["dp_ph_num"].astype(np.float64) / denom,
        "dp_dhs_only": np.log1p(np.maximum(raw["dp_dhs_num"].astype(np.float64) / denom, 0.0)),
        "dp_sub12_unwt": np.log1p(np.maximum(raw["dp_sub12_unwt_num"].astype(np.float64) / denom, 0.0)),
        "dp_static_cd": raw["dp_static_cd"].astype(np.float64),
        "dp_static_nc": np.log1p(np.maximum(raw["dp_static_nc"].astype(np.float64), 0.0)),
    })


def run_one_dense_probe(tag: str, work_dir: Path, bucket_prefix: str, device: torch.device):
    gcs_dp = f"{bucket_prefix}/dense_probe_control/{tag}"
    if gcs_exists(f"{gcs_dp}/MODEL_DONE"):
        print(f"[dp-skip] {tag} already has dense_probe MODEL_DONE in GCS!", flush=True)
        return

    out_dir = work_dir / "out" / "dense_probe_control" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = work_dir / "step6e_bundle"

    # Determine exact target_block matching our SAE runs
    if tag == "evo2_20b":
        target_block = 19
        bs = 4  # Battle-tested in step6e (4*4=16 sequences)
    else:
        pilot_p = work_dir / "out" / tag / "odd_layer_pilot.json"
        if not pilot_p.exists() and gcs_exists(f"{bucket_prefix}/{tag}/odd_layer_pilot.json"):
            pilot_p.parent.mkdir(parents=True, exist_ok=True)
            gcs_cp(f"{bucket_prefix}/{tag}/odd_layer_pilot.json", str(pilot_p))
        if pilot_p.exists():
            target_block = int(json.loads(pilot_p.read_text())["best_block"])
        else:
            target_block = {"evo2_1b_base": 17, "evo2_7b_base": 26, "evo2_7b": 26}[tag]
        bs = s9a.MODEL_SPECS[tag]["score_bs"]

    print(f"\n================================================================", flush=True)
    print(f"[DENSE PROBE CONTROL] {tag} | block.{target_block} (NO SAE!)", flush=True)
    print(f"================================================================", flush=True)

    odd_fastas = s6c.ensure_odd_hg38_fastas(work_dir / "hg38_odd")
    even_fastas = s6e.load_chrom_fastas(s6e.EVEN_CHROMS, work_dir / "hg38_even")

    if tag == "evo2_20b":
        model, tokenizer = s6c.load_truncated_evo2_20b(target_block, "", "0", device)
    else:
        model, tokenizer, _, _ = s9a.load_full_evo2(tag, device)
        model.blocks = nn.ModuleList(list(model.blocks)[: target_block + 1])
        if hasattr(model, "norm") and model.norm is not None:
            del model.norm
            model.norm = None
        gc.collect()
        torch.cuda.empty_cache()

    probes = fit_odd_dense_probes(model, tokenizer, target_block, odd_fastas, bundle_dir, out_dir, device, bs=bs)
    gcs_cp(str(out_dir / "odd_dense_probes.npz"), f"{gcs_dp}/odd_dense_probes.npz")
    med_dl2 = float(probes["odd_med_dl2"])

    # 1. Score Sealed TraitGym 4,200
    tg_tsv = out_dir / "dense_probe_tg_4200.tsv"
    if not tg_tsv.exists():
        tg_df = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
        raw_tg = score_variants_dense_raw(model, tokenizer, target_block, probes, tg_df, "pos", even_fastas, device, batch_pairs=bs)
        df_tg = finalize_dense_scores(raw_tg, med_dl2, tg_df["var_uid"].astype(str).values).rename(columns={"id": "var_uid"})
        df_tg.to_csv(tg_tsv, sep="\t", index=False)
    gcs_cp(str(tg_tsv), f"{gcs_dp}/dense_probe_tg_4200.tsv")

    # 2. Score Prospective 494 Loci (21,715 SNVs, chunked every 4,000 SNVs)
    p500_tsv = out_dir / "dense_probe_p500.tsv"
    if not p500_tsv.exists():
        p500_snvs = pd.read_csv(work_dir / "prospective500_snvs_annotated.tsv", sep="\t")
        u_snvs = p500_snvs[["variant_id", "chrom", "pos1", "ref", "alt"]].drop_duplicates("variant_id").reset_index(drop=True)
        cdir = out_dir / "p500_chunks"
        cdir.mkdir(parents=True, exist_ok=True)
        chunk_sz = 4000
        n_ch = (len(u_snvs) + chunk_sz - 1) // chunk_sz
        dfs = []
        for ci in range(n_ch):
            cp = cdir / f"chunk_{ci:03d}.tsv"
            if not cp.exists() and gcs_exists(f"{gcs_dp}/p500_chunks/chunk_{ci:03d}.tsv"):
                gcs_cp(f"{gcs_dp}/p500_chunks/chunk_{ci:03d}.tsv", str(cp))
            if not cp.exists():
                sub = u_snvs.iloc[ci * chunk_sz : min((ci + 1) * chunk_sz, len(u_snvs))].reset_index(drop=True)
                raw_c = score_variants_dense_raw(model, tokenizer, target_block, probes, sub, "pos1", even_fastas, device, batch_pairs=bs)
                dfc = finalize_dense_scores(raw_c, med_dl2, sub["variant_id"].astype(str).values).rename(columns={"id": "variant_id"})
                dfc.to_csv(cp, sep="\t", index=False)
                gcs_cp(str(cp), f"{gcs_dp}/p500_chunks/chunk_{ci:03d}.tsv")
            dfs.append(pd.read_csv(cp, sep="\t"))
        pd.concat(dfs, ignore_index=True).to_csv(p500_tsv, sep="\t", index=False)
    gcs_cp(str(p500_tsv), f"{gcs_dp}/dense_probe_p500.tsv")

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE dense_probe {tag} block={target_block} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_dp}/MODEL_DONE")
    print(f"[DONE DENSE PROBE] {tag}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    if tag == "evo2_20b":
        hf_dir = work_dir / "hf_cache" / "hub" / "models--arcinstitute--evo2_20b"
        if hf_dir.exists():
            shutil.rmtree(hf_dir, ignore_errors=True)
            print("[dp-clean] Freed evo2_20b HF cache dir", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, required=True)
    ap.add_argument("--models", type=str, default="evo2_1b_base,evo2_20b,evo2_7b_base,evo2_7b")
    ap.add_argument("--skip-carbon-retry", action="store_true")
    args = ap.parse_args()

    # Auto-run patched Carbon-500M/3B/8B first (shards already cached on disk!) before Evo 2 dense probes
    if not args.skip_carbon_retry:
        s9h = Path(__file__).resolve().parent / "step9h_gcp_more_families.py"
        if s9h.exists():
            missing = [t for t in ["carbon_500m", "carbon_3b", "carbon_8b"] if not gcs_exists(f"{args.bucket_prefix}/{t}/MODEL_DONE")]
            if missing:
                print(f"\n[chain-carbon] Running patched step9h for {missing} before dense probes...", flush=True)
                subprocess.run([
                    sys.executable, "-u", str(s9h),
                    "--work-dir", args.work_dir,
                    "--bucket-prefix", args.bucket_prefix,
                    "--models", ",".join(missing),
                ], check=False)

    device = torch.device("cuda")
    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            run_one_dense_probe(tag, Path(args.work_dir), args.bucket_prefix, device)
        except Exception as e:
            print(f"[dp-ERROR] {tag} failed: {e}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
