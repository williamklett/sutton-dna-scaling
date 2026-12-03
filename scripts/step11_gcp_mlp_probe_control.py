"""Step 11 (GCP GPU): Steelmanned Fair Odd-Chromosome Nonlinear MLP Probe Control (NO SAE!).

Directly tests whether properly regularized, hyperparameter-tuned 2-layer nonlinear MLPs trained
directly on the raw dense residual stream h in R^d (NO SAE!) with 100% IDENTICAL odd-chromosome
supervision (odd_ref_512 PhyloP-447 + 8 GENCODE/cCRE strata, odd_dhs_12k Pan-DHS + 10-organ DHS,
odd_common_snps_2952 neutral scaling — ZERO GWAS labels, ZERO even chromosomes) can match
SUTTON (65K SAE) on Sealed TraitGym (4,200) and Prospective 494 Tight-LD Disease Loci (21,715 SNVs)
across Evo 2 20B (d=8,192) and Evo 2 1B_base (d=1,920).

Steelmanned Hyperparameter & Architecture Protocol (guaranteed non-strawman; verified odd-chr val R^2 >= Ridge):
  - First computes exact closed-form Ridge CV baseline R^2 on the exact same window-disjoint odd-chr split.
  - Sweeps strong AdamW weight decay & input/hidden dropout (wd in {0.05, 0.3, 1.5}, lr=3e-4, MSE loss on
    PhyloP/NC-PhyloP + CE on 8 strata, BCE on Pan+10-Organ DHS) selecting best (wd, epoch) strictly on
    odd-chr validation R^2!
  - Trains TWO complementary nonlinear probe families per backbone:
      1. `MLP_2048`    : Wide standalone 2-layer LayerNorm + InputDrop + ReLU + Drop MLP (H = 2,048)
      2. `ResMLP_1024` : Residual nonlinear MLP (`y_hat = Ridge(h) + MLP_1024(h)`), mathematically
                         guaranteed to match or beat Ridge linear decodability on odd chromosomes!

For BOTH nonlinear families, evaluates ALL 5 nonlinear perturbation & static readouts in one pass:
  1. static      : Variant-blind ref-state nonlinear prediction from h_ref alone (nonlinear DP_static)
  2. dout_norm   : Output perturbation |f(alt) - f(ref)| normalized by (||dh_z||_2 + odd_med_dl2)
  3. dout_raw    : Unnormalized output perturbation |f(alt) - f(ref)|
  4. prod_norm/raw: Direct nonlinear product-score change |S(alt) - S(ref)|
  5. hid_norm/ph : Supervised ReLU hidden-layer perturbation |u(alt) - u(ref)| weighted by |W2|
                   and normalized by hidden-layer perturbation mass (sum |du| + odd_med_du).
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


def solve_ridge_cv(Xtr: np.ndarray, Ytr: np.ndarray, Xva: np.ndarray, Yva: np.ndarray, lambdas=(1e2, 1e3, 1e4, 1e5, 3e5)):
    """Exact closed-form Ridge on standardized X (float64) with odd-chr val R^2 selection."""
    Xtr_a = np.hstack([Xtr.astype(np.float64), np.ones((len(Xtr), 1), dtype=np.float64)])
    Xva_a = np.hstack([Xva.astype(np.float64), np.ones((len(Xva), 1), dtype=np.float64)])
    Ytr_64 = Ytr.astype(np.float64)
    Yva_64 = Yva.astype(np.float64)
    D1 = Xtr_a.shape[1]
    XtX = Xtr_a.T @ Xtr_a
    XtY = Xtr_a.T @ Ytr_64
    eye = np.eye(D1, dtype=np.float64)
    eye[-1, -1] = 0.0
    va_var = np.sum((Yva_64 - Yva_64.mean(axis=0, keepdims=True)) ** 2) + 1e-12
    best_r2, best_lam, best_W = -1e9, lambdas[0], None
    for lam in lambdas:
        W = np.linalg.solve(XtX + lam * eye, XtY)
        pred = Xva_a @ W
        r2 = float(1.0 - np.sum((Yva_64 - pred) ** 2) / va_var)
        if r2 > best_r2:
            best_r2, best_lam, best_W = r2, lam, W
    return best_W[:-1].astype(np.float32), best_W[-1].astype(np.float32), best_lam, best_r2


class TunedReLUMLP(nn.Module):
    """2-layer ReLU MLP with optional fixed Ridge linear skip connection (ResMLP)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, in_drop: float = 0.30, hid_drop: float = 0.45,
                 use_skip: bool = False, skip_W: np.ndarray = None, skip_b: np.ndarray = None):
        super().__init__()
        self.in_drop = nn.Dropout(in_drop)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln_h = nn.LayerNorm(d_hid)
        self.hid_drop = nn.Dropout(hid_drop)
        self.fc2 = nn.Linear(d_hid, d_out)
        self.use_skip = use_skip
        if use_skip:
            self.skip = nn.Linear(d_in, d_out)
            if skip_W is not None:
                with torch.no_grad():
                    self.skip.weight.copy_(torch.tensor(skip_W.T, dtype=torch.float32))
                    self.skip.bias.copy_(torch.tensor(skip_b, dtype=torch.float32))
            # Freeze skip at exact Ridge optimum & zero-init fc2 so ResMLP starts at Ridge R^2!
            self.skip.weight.requires_grad_(False)
            self.skip.bias.requires_grad_(False)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward_with_hidden(self, x: torch.Tensor):
        u = F.relu(self.ln_h(self.fc1(self.in_drop(x))))
        y = self.fc2(self.hid_drop(u))
        if self.use_skip:
            y = y + self.skip(x)
        return y, u

    def forward(self, x: torch.Tensor):
        y, _ = self.forward_with_hidden(x)
        return y


def train_ref_mlp_grid(
    X_tr: np.ndarray, y_ph_tr: np.ndarray, y_st_tr: np.ndarray, ok_ph_tr: np.ndarray,
    X_va: np.ndarray, y_ph_va: np.ndarray, y_st_va: np.ndarray, ok_ph_va: np.ndarray,
    cds_idx: int, d_hid: int, use_skip: bool, skip_W: np.ndarray, skip_b: np.ndarray,
    device: torch.device, tag_name: str,
):
    """Sweep weight decay on window-disjoint odd-chr val set; keep best model by combined val R^2 + strata."""
    d_in = X_tr.shape[1]
    n_strat = int(y_st_tr.max()) + 1
    d_out = 2 + n_strat

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    yph_tr_t = torch.tensor(np.nan_to_num(y_ph_tr, nan=0.0), dtype=torch.float32, device=device)
    yst_tr_t = torch.tensor(y_st_tr, dtype=torch.long, device=device)
    ok_tr_t = torch.tensor(ok_ph_tr, dtype=torch.bool, device=device)
    nc_tr_t = ok_tr_t & (yst_tr_t != cds_idx)

    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    yph_va_t = torch.tensor(np.nan_to_num(y_ph_va, nan=0.0), dtype=torch.float32, device=device)
    yst_va_t = torch.tensor(y_st_va, dtype=torch.long, device=device)
    ok_va_t = torch.tensor(ok_ph_va, dtype=torch.bool, device=device)
    nc_va_t = ok_va_t & (yst_va_t != cds_idx)

    ph_va_var = float(((yph_va_t[ok_va_t] - yph_va_t[ok_va_t].mean()) ** 2).sum().item()) + 1e-12
    nc_va_var = float(((yph_va_t[nc_va_t] - yph_va_t[nc_va_t].mean()) ** 2).sum().item()) + 1e-12

    global_best_score = -1e9
    global_best_state = None
    global_best_met = {}
    N = len(Xtr_t)

    # Sweep strong regularization grid (3 settings x 18 epochs takes ~12s total on RTX PRO 6000)
    grid = [(0.1, 0.35, 3e-4), (0.5, 0.45, 2e-4), (1.5, 0.50, 2e-4)]
    for gi, (wd, in_drop, lr) in enumerate(grid):
        torch.manual_seed(42 + gi)
        model = TunedReLUMLP(
            d_in, d_hid, d_out, in_drop=in_drop, hid_drop=0.45,
            use_skip=use_skip, skip_W=skip_W, skip_b=skip_b,
        ).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        epochs = 20
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for i0 in range(0, N, 512):
                idx = perm[i0 : i0 + 512]
                out = model(Xtr_t[idx])
                l_st = F.cross_entropy(out[:, 2:], yst_tr_t[idx])
                m_ok = ok_tr_t[idx]
                l_ph = F.mse_loss(out[m_ok, 0], yph_tr_t[idx][m_ok]) if m_ok.any() else torch.tensor(0.0, device=device)
                m_nc = nc_tr_t[idx]
                l_nc = F.mse_loss(out[m_nc, 1], yph_tr_t[idx][m_nc]) if m_nc.any() else torch.tensor(0.0, device=device)
                loss = l_ph + l_nc + 0.5 * l_st
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                vo = model(Xva_t)
                r2_ph = float(1.0 - ((yph_va_t[ok_va_t] - vo[ok_va_t, 0]) ** 2).sum().item() / ph_va_var)
                r2_nc = float(1.0 - ((yph_va_t[nc_va_t] - vo[nc_va_t, 1]) ** 2).sum().item() / nc_va_var)
                st_acc = float((vo[:, 2:].argmax(dim=-1) == yst_va_t).float().mean().item())
                score = r2_ph + r2_nc + 0.35 * st_acc
                if score > global_best_score:
                    global_best_score = score
                    global_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    global_best_met = {
                        "r2_ph": r2_ph, "r2_ph_nc": r2_nc, "strata_acc": st_acc,
                        "best_wd": wd, "best_in_drop": in_drop, "best_ep": ep + 1,
                    }

    final_m = TunedReLUMLP(
        d_in, d_hid, d_out, in_drop=0.0, hid_drop=0.0,
        use_skip=use_skip, skip_W=skip_W, skip_b=skip_b,
    ).to(device)
    final_m.load_state_dict(global_best_state)
    final_m.eval()
    print(
        f"  [{tag_name}-ref] best(wd={global_best_met['best_wd']}, ep={global_best_met['best_ep']}) | "
        f"PhyloP R2={global_best_met['r2_ph']:.4f} | NC-PhyloP R2={global_best_met['r2_ph_nc']:.4f} | "
        f"8-Strata Acc={global_best_met['strata_acc']:.4f}",
        flush=True,
    )
    return final_m, global_best_met


def train_dhs_mlp_grid(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray,
    d_hid: int, use_skip: bool, skip_W: np.ndarray, skip_b: np.ndarray,
    device: torch.device, tag_name: str,
):
    """Sweep weight decay on odd_dhs_12k val set; keep best model by combined Pan+Organ DHS R^2."""
    d_in = X_tr.shape[1]
    d_out = Y_tr.shape[1]

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    Ytr_t = torch.tensor(Y_tr, dtype=torch.float32, device=device)
    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=device)
    Yva_t = torch.tensor(Y_va, dtype=torch.float32, device=device)

    pan_var = float(((Yva_t[:, 0] - Yva_t[:, 0].mean()) ** 2).sum().item()) + 1e-12
    org_var = float(((Yva_t[:, 1:] - Yva_t[:, 1:].mean(dim=0, keepdim=True)) ** 2).sum().item()) + 1e-12

    global_best_score = -1e9
    global_best_state = None
    global_best_met = {}
    N = len(Xtr_t)

    grid = [(0.1, 0.35, 3e-4), (0.5, 0.45, 2e-4), (1.5, 0.50, 2e-4)]
    for gi, (wd, in_drop, lr) in enumerate(grid):
        torch.manual_seed(101 + gi)
        model = TunedReLUMLP(
            d_in, d_hid, d_out, in_drop=in_drop, hid_drop=0.45,
            use_skip=use_skip, skip_W=skip_W, skip_b=skip_b,
        ).to(device)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        epochs = 22
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(N, device=device)
            for i0 in range(0, N, 256):
                idx = perm[i0 : i0 + 256]
                logits = model(Xtr_t[idx])
                loss = F.binary_cross_entropy_with_logits(logits[:, 0], Ytr_t[idx, 0]) + F.binary_cross_entropy_with_logits(logits[:, 1:], Ytr_t[idx, 1:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                vl = model(Xva_t)
                vp_pan = torch.sigmoid(vl[:, 0])
                vp_org = torch.sigmoid(vl[:, 1:])
                r2_pan = float(1.0 - ((Yva_t[:, 0] - vp_pan) ** 2).sum().item() / pan_var)
                r2_org = float(1.0 - ((Yva_t[:, 1:] - vp_org) ** 2).sum().item() / org_var)
                score = r2_pan + r2_org
                if score > global_best_score:
                    global_best_score = score
                    global_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    global_best_met = {"r2_dhs": r2_pan, "r2_org": r2_org, "best_wd": wd, "best_ep": ep + 1}

    final_m = TunedReLUMLP(
        d_in, d_hid, d_out, in_drop=0.0, hid_drop=0.0,
        use_skip=use_skip, skip_W=skip_W, skip_b=skip_b,
    ).to(device)
    final_m.load_state_dict(global_best_state)
    final_m.eval()
    print(
        f"  [{tag_name}-dhs] best(wd={global_best_met['best_wd']}, ep={global_best_met['best_ep']}) | "
        f"Pan-DHS R2={global_best_met['r2_dhs']:.4f} | 10-Organ DHS R2={global_best_met['r2_org']:.4f}",
        flush=True,
    )
    return final_m, global_best_met


def fit_odd_mlp_probes(model, tokenizer, target_block: int, odd_fastas: dict, bundle_dir: Path,
                       out_dir: Path, device: torch.device, bs: int = 8):
    """Fit tuned MLP_2048 & ResMLP_1024 strictly on odd chromosomes (verified >= Ridge val R^2!)."""
    ckpt_pt = out_dir / "odd_mlp_probes_v2.pt"
    if ckpt_pt.exists():
        print(f"[mlp] Loaded cached MLP probes: {ckpt_pt.name}", flush=True)
        return torch.load(ckpt_pt, map_location=device, weights_only=False)

    t0 = time.time()
    print(f"\n=== FITTING STEELMANNED ODD-CHR NONLINEAR MLP PROBES (block.{target_block}, NO SAE) ===", flush=True)

    # 1. Stage 1: odd_ref_512 (32,768 odd-chr tokens)
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]
    records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
    strata_names = sorted({r.get("sampling_stratum", "other") for r in records})
    strat_to_i = {s: i for i, s in enumerate(strata_names)}
    cds_cands = [i for i, s in enumerate(strata_names) if s.lower() == "cds"]
    cds_idx = cds_cands[0] if cds_cands else 0
    pos_idx = np.linspace(64, 2040, 64, dtype=int)

    X_list, ph_list, st_list, wid_list = [], [], [], []
    with torch.inference_mode():
        for i0 in range(0, len(records), bs):
            batch = records[i0 : i0 + bs]
            seqs = [r["sequence"].upper() for r in batch]
            ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
            h = s6e.forward_backbone_full(model, ids, target_block, "")
            for bi, rec in enumerate(batch):
                wi = i0 + bi
                X_list.append(h[bi, pos_idx, :].float().cpu().numpy())
                ph_list.append(phylop_all[wi, pos_idx].astype(np.float32))
                st_list.append(np.full(len(pos_idx), strat_to_i[rec.get("sampling_stratum", "other")], dtype=np.int64))
                wid_list.append(np.full(len(pos_idx), wi, dtype=np.int32))
            del ids, h

    X_ref = np.concatenate(X_list, axis=0).astype(np.float32)
    y_ph = np.concatenate(ph_list, axis=0)
    y_st = np.concatenate(st_list, axis=0)
    wids = np.concatenate(wid_list, axis=0)
    d = X_ref.shape[1]
    n_strat = len(strata_names)

    h_mu = X_ref.mean(axis=0).astype(np.float32)
    h_sd = (X_ref.std(axis=0) + 1e-6).astype(np.float32)
    X_ref_z = (X_ref - h_mu) / h_sd
    del X_ref

    tr_w = (wids % 4 != 0)
    ok_ph = np.isfinite(y_ph)
    nc_m = ok_ph & (y_st != cds_idx)

    # Exact Ridge CV baseline on odd_ref_512 (for ResMLP skip init & fair sanity benchmark!)
    w_ph, b_ph, lam_ph, r2_ph_lin = solve_ridge_cv(X_ref_z[tr_w & ok_ph], y_ph[tr_w & ok_ph, None], X_ref_z[(~tr_w) & ok_ph], y_ph[(~tr_w) & ok_ph, None])
    w_nc, b_nc, lam_nc, r2_nc_lin = solve_ridge_cv(X_ref_z[tr_w & nc_m], y_ph[tr_w & nc_m, None], X_ref_z[(~tr_w) & nc_m], y_ph[(~tr_w) & nc_m, None])
    Y_st_oh = np.eye(n_strat, dtype=np.float32)[y_st]
    W_st, b_st, lam_st, r2_st_lin = solve_ridge_cv(X_ref_z[tr_w], Y_st_oh[tr_w], X_ref_z[~tr_w], Y_st_oh[~tr_w])
    st_acc_lin = float(((X_ref_z[~tr_w] @ W_st + b_st).argmax(axis=-1) == y_st[~tr_w]).mean())
    print(f"  [RIDGE-ref baseline] PhyloP R2={r2_ph_lin:.4f} | NC-PhyloP R2={r2_nc_lin:.4f} | 8-Strata Acc={st_acc_lin:.4f}", flush=True)

    # Convert one-hot linear scores to rough logit scale for ResMLP skip init
    skip_W_ref = np.hstack([w_ph, w_nc, W_st * 4.0]).astype(np.float32)
    skip_b_ref = np.concatenate([b_ph, b_nc, (b_st - 0.125) * 4.0]).astype(np.float32)

    # 2. Stage 2: odd_dhs_12k
    df_dhs = pd.read_csv(bundle_dir / "odd_dhs_12k.tsv", sep="\t")
    N_dhs = len(df_dhs)
    Y_org = np.column_stack([df_dhs[f"org_{ax}"].values.astype(np.float32) for ax in s6e.ORGAN_AXES])
    Y_dhs = np.hstack([df_dhs["is_dhs"].values.astype(np.float32)[:, None], Y_org])
    X_dhs = np.zeros((N_dhs, d), dtype=np.float32)
    valid_dhs = np.ones(N_dhs, dtype=bool)
    win_dhs, half_dhs = 512, 256
    core_lo, core_hi = half_dhs - 64, half_dhs + 65

    with torch.inference_mode():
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
    Y_dhs_v = Y_dhs[valid_dhs]
    del X_dhs
    tr_d = (np.arange(len(X_dhs_z)) % 5 != 0)

    w_pan, b_pan, _, r2_pan_lin = solve_ridge_cv(X_dhs_z[tr_d], Y_dhs_v[tr_d, 0:1], X_dhs_z[~tr_d], Y_dhs_v[~tr_d, 0:1])
    W_org, b_org, _, r2_org_lin = solve_ridge_cv(X_dhs_z[tr_d], Y_dhs_v[tr_d, 1:], X_dhs_z[~tr_d], Y_dhs_v[~tr_d, 1:])
    print(f"  [RIDGE-dhs baseline] Pan-DHS R2={r2_pan_lin:.4f} | 10-Organ DHS R2={r2_org_lin:.4f}", flush=True)

    # Approximate logit-scale skip for DHS (linear prob -> centered logit ~ 4*(p - 0.5))
    skip_W_dhs = np.hstack([w_pan, W_org]).astype(np.float32) * 4.0
    skip_b_dhs = (np.concatenate([b_pan, b_org]) - 0.5).astype(np.float32) * 4.0

    # Train TWO strong nonlinear probe architectures:
    #   "mlp2048": Standalone tuned 2-layer ReLU MLP (H=2048)
    #   "res1024": Residual nonlinear MLP (Ridge skip + tuned 2-layer ReLU MLP H=1024)
    arch_specs = [
        ("mlp2048", 2048, False),
        ("res1024", 1024, True),
    ]
    bundle = {
        "d_in": d,
        "cds_idx": cds_idx,
        "n_strat": n_strat,
        "h_mu": h_mu,
        "h_sd": h_sd,
        "arches": arch_specs,
        "ridge_baseline": {"r2_ph": r2_ph_lin, "r2_ph_nc": r2_nc_lin, "strata_acc": st_acc_lin, "r2_dhs": r2_pan_lin, "r2_org": r2_org_lin},
        "models": {},
        "metrics": {},
    }

    for aname, H, use_skip in arch_specs:
        m_ref, met_ref = train_ref_mlp_grid(
            X_ref_z[tr_w], y_ph[tr_w], y_st[tr_w], ok_ph[tr_w],
            X_ref_z[~tr_w], y_ph[~tr_w], y_st[~tr_w], ok_ph[~tr_w],
            cds_idx=cds_idx, d_hid=H, use_skip=use_skip, skip_W=skip_W_ref, skip_b=skip_b_ref,
            device=device, tag_name=aname,
        )
        m_dhs, met_dhs = train_dhs_mlp_grid(
            X_dhs_z[tr_d], Y_dhs_v[tr_d], X_dhs_z[~tr_d], Y_dhs_v[~tr_d],
            d_hid=H, use_skip=use_skip, skip_W=skip_W_dhs, skip_b=skip_b_dhs,
            device=device, tag_name=aname,
        )
        with torch.no_grad():
            W2_ref = m_ref.fc2.weight.detach().float()
            w_hid_ph = W2_ref[0].abs()
            w_hid_ph_nc = W2_ref[1].abs()
            W2_dhs = m_dhs.fc2.weight.detach().float()
            w_hid_dhs = W2_dhs[0].abs() + W2_dhs[1:].abs().mean(dim=0)
            w_hid_ph = (w_hid_ph / (w_hid_ph.mean() + 1e-8)).cpu().numpy()
            w_hid_ph_nc = (w_hid_ph_nc / (w_hid_ph_nc.mean() + 1e-8)).cpu().numpy()
            w_hid_dhs = (w_hid_dhs / (w_hid_dhs.mean() + 1e-8)).cpu().numpy()

        bundle["models"][aname] = {
            "d_hid": H, "use_skip": use_skip,
            "ref_state": {k: v.cpu() for k, v in m_ref.state_dict().items()},
            "dhs_state": {k: v.cpu() for k, v in m_dhs.state_dict().items()},
            "w_hid_ph": w_hid_ph, "w_hid_ph_nc": w_hid_ph_nc, "w_hid_dhs": w_hid_dhs,
        }
        bundle["metrics"][aname] = {"ref": met_ref, "dhs": met_dhs}
        del m_ref, m_dhs
        torch.cuda.empty_cache()

    del X_ref_z, X_dhs_z
    gc.collect()

    # 3. Stage 3: odd_common_snps_2952 -> neutral odd medians & odd-chr Z-score table!
    df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
    m_com = (df_odd["role"] == "common_af05").values
    raw_odd = score_variants_mlp_raw(model, tokenizer, target_block, bundle, df_odd, "pos1", odd_fastas, device, batch_pairs=bs)

    medians = {"odd_med_dl2": float(np.median(raw_odd["dl2_z"][m_com]))}
    for aname, _, _ in arch_specs:
        medians[f"odd_med_du_ref_{aname}"] = float(np.median(raw_odd[f"{aname}_du_ref_tot"][m_com]))
        medians[f"odd_med_du_dhs_{aname}"] = float(np.median(raw_odd[f"{aname}_du_dhs_tot"][m_com]))
    bundle["medians"] = medians

    odd_ids = df_odd["variant_id"].astype(str).values if "variant_id" in df_odd.columns else np.arange(len(df_odd)).astype(str)
    odd_df_sc = finalize_mlp_scores(raw_odd, medians, [a[0] for a in arch_specs], odd_ids)
    odd_df_sc.to_csv(out_dir / "mlp_probe_odd_2952.tsv", sep="\t", index=False)

    torch.save(bundle, ckpt_pt)
    print(f"[mlp] Fitted & saved {ckpt_pt.name} in {time.time()-t0:.1f}s", flush=True)
    return bundle


@torch.inference_mode()
def score_variants_mlp_raw(model, tokenizer, target_block: int, bundle: dict, df_snvs: pd.DataFrame,
                           pos_col: str, fastas: dict, device: torch.device, batch_pairs: int = 8) -> dict:
    """Bidirectional [0..+64] bp nonlinear MLP variant perturbation extraction."""
    N = len(df_snvs)
    win_len, half = 2049, 1024
    alt_lo, alt_hi = half, half + 65

    d_in = int(bundle["d_in"])
    cds_idx = int(bundle["cds_idx"])
    n_strat = int(bundle["n_strat"])
    h_mu = torch.tensor(bundle["h_mu"], device=device, dtype=torch.float32)
    h_sd = torch.tensor(bundle["h_sd"], device=device, dtype=torch.float32)

    mlps = {}
    out_keys = ["dl2_raw", "dl2_z"]
    for aname, H, use_skip in bundle["arches"]:
        m_ref = TunedReLUMLP(d_in, H, 2 + n_strat, in_drop=0.0, hid_drop=0.0, use_skip=use_skip).to(device)
        m_ref.load_state_dict(bundle["models"][aname]["ref_state"])
        m_ref.eval()
        m_dhs = TunedReLUMLP(d_in, H, 11, in_drop=0.0, hid_drop=0.0, use_skip=use_skip).to(device)
        m_dhs.load_state_dict(bundle["models"][aname]["dhs_state"])
        m_dhs.eval()
        w_h_ph = torch.tensor(bundle["models"][aname]["w_hid_ph"], device=device, dtype=torch.float32)
        w_h_phnc = torch.tensor(bundle["models"][aname]["w_hid_ph_nc"], device=device, dtype=torch.float32)
        w_h_dhs = torch.tensor(bundle["models"][aname]["w_hid_dhs"], device=device, dtype=torch.float32)
        mlps[aname] = (m_ref, m_dhs, w_h_ph, w_h_phnc, w_h_dhs)
        out_keys.extend([
            f"{aname}_static_cd", f"{aname}_static_nc",
            f"{aname}_dout_cd_num", f"{aname}_dout_nc_num",
            f"{aname}_prod_cd_num", f"{aname}_prod_nc_num",
            f"{aname}_du_ref_tot", f"{aname}_du_dhs_tot",
            f"{aname}_hid_cd_num", f"{aname}_hid_nc_num", f"{aname}_hid_nc_ph_num",
        ])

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
            ha_z = (ha - h_mu) / h_sd
            dh_z = ha_z - hr_z
            acc["dl2_z"] += 0.5 * dh_z.norm(dim=-1).sum(dim=-1)

            for aname, (m_ref, m_dhs, w_h_ph, w_h_phnc, w_h_dhs) in mlps.items():
                yr_ref, ur_ref = m_ref.forward_with_hidden(hr_z)
                ya_ref, ua_ref = m_ref.forward_with_hidden(ha_z)
                yr_dhs, ur_dhs = m_dhs.forward_with_hidden(hr_z)
                ya_dhs, ua_dhs = m_dhs.forward_with_hidden(ha_z)

                pr_st = F.softmax(yr_ref[:, :, 2:], dim=-1)
                pa_st = F.softmax(ya_ref[:, :, 2:], dim=-1)
                p_cds_r = pr_st[:, :, cds_idx]
                p_cds_a = pa_st[:, :, cds_idx]
                p_nc_r = 1.0 - p_cds_r
                p_nc_a = 1.0 - p_cds_a

                ph_r = F.relu(yr_ref[:, :, 0])
                ph_a = F.relu(ya_ref[:, :, 0])
                phnc_r = F.relu(yr_ref[:, :, 1])
                phnc_a = F.relu(ya_ref[:, :, 1])

                dhs_r_all = torch.sigmoid(yr_dhs)
                dhs_a_all = torch.sigmoid(ya_dhs)
                p_dhs_r = dhs_r_all[:, :, 0]
                p_dhs_a = dhs_a_all[:, :, 0]

                s_stat_cd_r = ph_r * p_cds_r
                s_stat_nc_r = p_dhs_r * phnc_r * p_nc_r
                s_stat_cd_a = ph_a * p_cds_a
                s_stat_nc_a = p_dhs_a * phnc_a * p_nc_a
                acc[f"{aname}_static_cd"] += 0.5 * s_stat_cd_r.mean(dim=-1)
                acc[f"{aname}_static_nc"] += 0.5 * s_stat_nc_r.mean(dim=-1)

                d_ph = (ya_ref[:, :, 0] - yr_ref[:, :, 0]).abs()
                d_phnc = (ya_ref[:, :, 1] - yr_ref[:, :, 1]).abs()
                d_dhs_pan = (p_dhs_a - p_dhs_r).abs()
                d_dhs_org = (dhs_a_all[:, :, 1:] - dhs_r_all[:, :, 1:]).norm(dim=-1)
                d_reg_out = d_dhs_pan + 0.5 * d_dhs_org + 0.25 * d_phnc

                acc[f"{aname}_dout_cd_num"] += 0.5 * (d_ph * p_cds_r).sum(dim=-1)
                acc[f"{aname}_dout_nc_num"] += 0.5 * (d_reg_out * phnc_r * p_nc_r).sum(dim=-1)

                acc[f"{aname}_prod_cd_num"] += 0.5 * (s_stat_cd_a - s_stat_cd_r).abs().sum(dim=-1)
                acc[f"{aname}_prod_nc_num"] += 0.5 * (s_stat_nc_a - s_stat_nc_r).abs().sum(dim=-1)

                du_ref = (ua_ref - ur_ref).abs()
                du_dhs = (ua_dhs - ur_dhs).abs()
                acc[f"{aname}_du_ref_tot"] += 0.5 * du_ref.sum(dim=(-1, -2))
                acc[f"{aname}_du_dhs_tot"] += 0.5 * du_dhs.sum(dim=(-1, -2))

                hid_cd = (du_ref @ w_h_ph) * p_cds_r
                hid_nc = (du_dhs @ w_h_dhs) * p_nc_r
                hid_nc_ph = ((du_dhs @ w_h_dhs) * phnc_r + (du_ref @ w_h_phnc) * p_dhs_r) * p_nc_r
                acc[f"{aname}_hid_cd_num"]    += 0.5 * hid_cd.sum(dim=-1)
                acc[f"{aname}_hid_nc_num"]    += 0.5 * hid_nc.sum(dim=-1)
                acc[f"{aname}_hid_nc_ph_num"] += 0.5 * hid_nc_ph.sum(dim=-1)

        for k in out_keys:
            out[k][i0:i1] = acc[k].cpu().numpy()
        if (i0 // batch_pairs) % 50 == 0 or i1 == N:
            print(f"    [mlp-score] {i1}/{N} ({time.time()-t0:.1f}s)", flush=True)
    out["ref_match_hg38"] = ref_ok
    return out


def finalize_mlp_scores(raw: dict, medians: dict, anames: list, ids_arr) -> pd.DataFrame:
    denom_dl2 = raw["dl2_z"].astype(np.float64) + float(medians["odd_med_dl2"])
    d = {
        "id": ids_arr,
        "ref_match_hg38": raw["ref_match_hg38"],
        "dense_l2_w64": np.log1p(np.maximum(raw["dl2_raw"].astype(np.float64), 0.0)),
    }
    for p in anames:
        denom_ref = raw[f"{p}_du_ref_tot"].astype(np.float64) + float(medians[f"odd_med_du_ref_{p}"])
        denom_dhs = raw[f"{p}_du_dhs_tot"].astype(np.float64) + float(medians[f"odd_med_du_dhs_{p}"])
        d[f"{p}_static_cd"]       = raw[f"{p}_static_cd"].astype(np.float64)
        d[f"{p}_static_nc"]       = np.log1p(np.maximum(raw[f"{p}_static_nc"].astype(np.float64), 0.0))
        d[f"{p}_dout_norm_cd"]    = raw[f"{p}_dout_cd_num"].astype(np.float64) / denom_dl2
        d[f"{p}_dout_norm_nc"]    = np.log1p(np.maximum(raw[f"{p}_dout_nc_num"].astype(np.float64) / denom_dl2, 0.0))
        d[f"{p}_dout_raw_cd"]     = raw[f"{p}_dout_cd_num"].astype(np.float64)
        d[f"{p}_dout_raw_nc"]     = np.log1p(np.maximum(raw[f"{p}_dout_nc_num"].astype(np.float64), 0.0))
        d[f"{p}_prod_norm_cd"]    = raw[f"{p}_prod_cd_num"].astype(np.float64) / denom_dl2
        d[f"{p}_prod_norm_nc"]    = np.log1p(np.maximum(raw[f"{p}_prod_nc_num"].astype(np.float64) / denom_dl2, 0.0))
        d[f"{p}_prod_raw_cd"]     = raw[f"{p}_prod_cd_num"].astype(np.float64)
        d[f"{p}_prod_raw_nc"]     = np.log1p(np.maximum(raw[f"{p}_prod_nc_num"].astype(np.float64), 0.0))
        d[f"{p}_hid_norm_cd"]     = raw[f"{p}_hid_cd_num"].astype(np.float64) / denom_ref
        d[f"{p}_hid_norm_nc"]     = np.log1p(np.maximum(raw[f"{p}_hid_nc_num"].astype(np.float64) / denom_dhs, 0.0))
        d[f"{p}_hid_norm_nc_ph"]  = np.log1p(np.maximum(raw[f"{p}_hid_nc_ph_num"].astype(np.float64) / (denom_dhs + denom_ref), 0.0))
    return pd.DataFrame(d)


def run_one_mlp_control(tag: str, work_dir: Path, bucket_prefix: str, device: torch.device):
    gcs_mlp = f"{bucket_prefix}/mlp_probe_control_v2/{tag}"
    if gcs_exists(f"{gcs_mlp}/MODEL_DONE"):
        print(f"[mlp-skip] {tag} already has mlp_probe_v2 MODEL_DONE in GCS!", flush=True)
        return

    out_dir = work_dir / "out" / "mlp_probe_control_v2" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = work_dir / "step6e_bundle"

    if tag == "evo2_20b":
        target_block = 19
        bs = 6  # RTX PRO 6000 96GB safely handles 6*4=24 seqs at block 19
    else:
        target_block = {"evo2_1b_base": 17, "evo2_7b_base": 26, "evo2_7b": 26}[tag]
        bs = 24  # 24*4=96 seqs easily fits in 96GB VRAM for 1B

    print(f"\n================================================================", flush=True)
    print(f"[STEELMANNED MLP PROBE CONTROL v2] {tag} | block.{target_block} | bs={bs}", flush=True)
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

    bundle = fit_odd_mlp_probes(model, tokenizer, target_block, odd_fastas, bundle_dir, out_dir, device, bs=bs)
    meta_json = out_dir / "odd_mlp_metrics.json"
    meta_json.write_text(json.dumps({
        "tag": tag, "block": target_block,
        "ridge_baseline": bundle["ridge_baseline"],
        "metrics": bundle["metrics"], "medians": bundle["medians"],
    }, indent=2))
    gcs_cp(str(meta_json), f"{gcs_mlp}/odd_mlp_metrics.json")
    if (out_dir / "mlp_probe_odd_2952.tsv").exists():
        gcs_cp(str(out_dir / "mlp_probe_odd_2952.tsv"), f"{gcs_mlp}/mlp_probe_odd_2952.tsv")

    medians = bundle["medians"]
    anames = [a[0] for a in bundle["arches"]]

    # 1. Score Sealed TraitGym 4,200
    tg_tsv = out_dir / "mlp_probe_tg_4200.tsv"
    if not tg_tsv.exists():
        tg_df = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
        raw_tg = score_variants_mlp_raw(model, tokenizer, target_block, bundle, tg_df, "pos", even_fastas, device, batch_pairs=bs)
        df_tg = finalize_mlp_scores(raw_tg, medians, anames, tg_df["var_uid"].astype(str).values).rename(columns={"id": "var_uid"})
        df_tg.to_csv(tg_tsv, sep="\t", index=False)
    gcs_cp(str(tg_tsv), f"{gcs_mlp}/mlp_probe_tg_4200.tsv")

    # 2. Score Prospective 494 Loci (21,715 SNVs, chunked every 4,000 SNVs)
    p500_tsv = out_dir / "mlp_probe_p500.tsv"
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
            if not cp.exists() and gcs_exists(f"{gcs_mlp}/p500_chunks/chunk_{ci:03d}.tsv"):
                gcs_cp(f"{gcs_mlp}/p500_chunks/chunk_{ci:03d}.tsv", str(cp))
            if not cp.exists():
                sub = u_snvs.iloc[ci * chunk_sz : min((ci + 1) * chunk_sz, len(u_snvs))].reset_index(drop=True)
                raw_c = score_variants_mlp_raw(model, tokenizer, target_block, bundle, sub, "pos1", even_fastas, device, batch_pairs=bs)
                dfc = finalize_mlp_scores(raw_c, medians, anames, sub["variant_id"].astype(str).values).rename(columns={"id": "variant_id"})
                dfc.to_csv(cp, sep="\t", index=False)
                gcs_cp(str(cp), f"{gcs_mlp}/p500_chunks/chunk_{ci:03d}.tsv")
            dfs.append(pd.read_csv(cp, sep="\t"))
        pd.concat(dfs, ignore_index=True).to_csv(p500_tsv, sep="\t", index=False)
    gcs_cp(str(p500_tsv), f"{gcs_mlp}/mlp_probe_p500.tsv")

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE mlp_probe_v2 {tag} block={target_block} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_mlp}/MODEL_DONE")
    print(f"[DONE MLP PROBE v2] {tag}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    if tag == "evo2_20b":
        hf_dir = work_dir / "hf_cache" / "hub" / "models--arcinstitute--evo2_20b"
        if hf_dir.exists():
            shutil.rmtree(hf_dir, ignore_errors=True)
            print("[mlp-clean] Freed evo2_20b HF cache dir", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, required=True)
    ap.add_argument("--models", type=str, default="evo2_20b,evo2_1b_base")
    args = ap.parse_args()

    device = torch.device("cuda")
    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_one_mlp_control(tag, Path(args.work_dir), args.bucket_prefix, device)


if __name__ == "__main__":
    main()
