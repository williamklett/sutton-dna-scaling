"""Stage 3.0 (Colab Blackwell G4 96 GB): Evo 2 40B Feasibility, Memory/Speed,
Determinism, and Multi-Layer Conservation-Geometry Pilot (Strictly Odd Chromosomes!).

Measures before committing to multi-hour 40B SAE training:
  1. Disk usage, download/load time, peak VRAM headroom (GB / 96 GB) of arcinstitute/evo2_40b.
  2. Exact deterministic replay (batch_size=1 & batch_size=2 check) and throughput (tok/s)
     at L = 2049, 4096, 8192 bp.
  3. Activation statistics & exact closed-form Ridge R^2 predicting base-level PhyloP-447way
     & PhastCons-100way across 5 candidate hook points on 64 odd-chr 2,049-bp windows
     (48 train / 16 held-out odd-chr windows):
       - blocks.33.mlp.l3 (66% depth, hcm)
       - blocks.37.mlp.l3 (74% depth, hcm)
       - blocks.40.mlp.l3 (80% depth, hcm — architectural twin of 7B blocks.26.mlp.l3)
       - blocks.44.mlp.l3 (88% depth, hcm)
       - blocks.40 (residual stream output at 80% depth)
  4. 24-pair odd-chromosome common-AF>5% vs local 3-mer de novo variant-shift throughput &
     projection sanity check (zero peeking at even-chromosome TraitGym!).
"""
import gc
import json
import os
import shutil
import time
from pathlib import Path

os.environ["HF_HOME"] = "/content/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
from scipy import stats

BUNDLE = Path("/content/step5_bundle")
OUT = Path("/content/step6a_pilot_out")
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATE_LAYERS = [
    "blocks.33",
    "blocks.37",
    "blocks.40",
    "blocks.44",
    "blocks.37.mlp.l3",
    "blocks.40.mlp.l3",
    "blocks.44.mlp.l3",
]
RC_TRANS = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")


def revcomp(s: str) -> str:
    return s.translate(RC_TRANS)[::-1]


def disk_gb(path="/content"):
    st = shutil.disk_usage(path)
    return {
        "total_gb": round(st.total / 1e9, 2),
        "used_gb": round(st.used / 1e9, 2),
        "free_gb": round(st.free / 1e9, 2),
    }


def vram_gb():
    return {
        "alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    }


def get_module_by_name(root: torch.nn.Module, name: str) -> torch.nn.Module:
    mod = root
    for part in name.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def encode_seq(tokenizer, seq: str, device: torch.device) -> torch.Tensor:
    return torch.tensor(tokenizer.tokenize(seq), dtype=torch.long, device=device).unsqueeze(0)


@torch.inference_mode()
def forward_with_hooks(evo_model, tok_ids: torch.Tensor, layer_names: list):
    """Run one forward pass caching requested layer outputs (returns logits, dict[name -> tensor[B,L,D]])."""
    cache = {}
    handles = []

    def make_hook(lname):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            cache[lname] = t.detach()
        return _hook

    for ln in layer_names:
        mod = get_module_by_name(evo_model.model, ln)
        handles.append(mod.register_forward_hook(make_hook(ln)))

    try:
        out = evo_model.model(tok_ids)
        logits = out[0] if isinstance(out, tuple) else out
    finally:
        for h in handles:
            h.remove()
    return logits, cache


def seq_loglik(logits: torch.Tensor, tok_ids: torch.Tensor, start_pos: int = 64, end_pos: int = -64) -> float:
    """Mean per-token log-likelihood on steady-state interior tokens."""
    lp = torch.log_softmax(logits[0, :-1, :].float(), dim=-1)
    tgt = tok_ids[0, 1:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    if end_pos < 0:
        return float(tok_lp[start_pos:end_pos].mean().item())
    return float(tok_lp[start_pos:end_pos].mean().item())


def main():
    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== STAGE 3.0: EVO 2 40B BLACKWELL PILOT ===", flush=True)
    print(f"GPU: {gpu_name} | VRAM: {vram_gb()} | Disk before: {disk_gb()}", flush=True)

    # 1. Load Evo 2 40B
    t_load0 = time.time()
    from evo2 import Evo2
    print("Loading Evo2('evo2_40b')...", flush=True)
    evo = Evo2("evo2_40b")
    evo.model.eval()
    load_sec = time.time() - t_load0
    v_loaded = vram_gb()
    d_loaded = disk_gb()
    print(f"Loaded evo2_40b in {load_sec:.1f}s | VRAM: {v_loaded} | Disk after: {d_loaded}", flush=True)

    # Verify architecture & layer types
    n_blocks = len(evo.model.blocks)
    for ln in CANDIDATE_LAYERS:
        m = get_module_by_name(evo.model.model if hasattr(evo.model, "model") else evo.model, ln)
        print(f"  Hook verified: {ln} -> {type(m).__name__}", flush=True)

    # Load 512 odd-chr sequences & base-level conservation
    ref_rows = [json.loads(line) for line in open(BUNDLE / "odd_ref_512_seqs.jsonl")]
    cons = np.load(BUNDLE / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons["phyloP447way"]  # [512, 2049]
    phast_all = cons["phastCons100way"]  # [512, 2049]
    cids_cons = [str(x) for x in cons["context_ids"]]
    assert [r["context_id"] for r in ref_rows] == cids_cons, "Context ID alignment mismatch!"

    # 2. Determinism & Throughput Benchmark (L = 2049, 4096, 8192; batch_size=1 vs batch_size=2)
    print("\n--- Gate 3.0A: Determinism & Throughput Benchmark ---", flush=True)
    seq_2k = ref_rows[0]["sequence"].upper()
    tok_2k = encode_seq(evo.tokenizer, seq_2k, device)

    # Warmup & infer exact d_model from blocks.40.mlp.l3 output tensor
    _logits_w, _cache_w = forward_with_hooks(evo, tok_2k, ["blocks.40.mlp.l3"])
    d_model = int(_cache_w["blocks.40.mlp.l3"].shape[-1])
    print(f"Architecture verified: n_blocks={n_blocks}, d_model={d_model}, dtype={_cache_w['blocks.40.mlp.l3'].dtype}", flush=True)
    torch.cuda.synchronize()
    del _logits_w, _cache_w
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Exact deterministic replay (batch_size=1)
    lg1, c1 = forward_with_hooks(evo, tok_2k, ["blocks.40.mlp.l3"])
    lg2, c2 = forward_with_hooks(evo, tok_2k, ["blocks.40.mlp.l3"])
    max_dh_b1 = float((c1["blocks.40.mlp.l3"].float() - c2["blocks.40.mlp.l3"].float()).abs().max().item())
    max_dlg_b1 = float((lg1.float() - lg2.float()).abs().max().item())
    print(f"Replay batch_size=1 (L=2049): max|dh|={max_dh_b1:.3e}, max|dlogits|={max_dlg_b1:.3e}", flush=True)
    del lg1, lg2, c1, c2

    # Check batch_size=2 determinism & VRAM (safe try/except in case Vortex rejects B=2)
    b2_info = {"supported": False}
    try:
        seq_2k_b = ref_rows[1]["sequence"].upper()
        tok_b = encode_seq(evo.tokenizer, seq_2k_b, device)
        _, c_ref0 = forward_with_hooks(evo, tok_2k, ["blocks.40.mlp.l3"])
        _, c_ref1 = forward_with_hooks(evo, tok_b, ["blocks.40.mlp.l3"])
        tok_pair = torch.cat([tok_2k, tok_b], dim=0)
        torch.cuda.synchronize()
        tb0 = time.time()
        _, c_pair = forward_with_hooks(evo, tok_pair, ["blocks.40.mlp.l3"])
        torch.cuda.synchronize()
        tb_sec = time.time() - tb0
        dh_b2_0 = float((c_pair["blocks.40.mlp.l3"][0].float() - c_ref0["blocks.40.mlp.l3"][0].float()).abs().max().item())
        dh_b2_1 = float((c_pair["blocks.40.mlp.l3"][1].float() - c_ref1["blocks.40.mlp.l3"][0].float()).abs().max().item())
        b2_info = {
            "supported": True,
            "sec_for_2x2049": round(tb_sec, 4),
            "tok_per_s": round(4098 / tb_sec, 1),
            "max_dh_vs_b1_item0": dh_b2_0,
            "max_dh_vs_b1_item1": dh_b2_1,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        del c_ref0, c_ref1, c_pair, tok_pair, tok_b
        torch.cuda.empty_cache()
    except Exception as e:
        b2_info = {"supported": False, "error": str(e)[:200]}
    print(f"Batch_size=2 check: {b2_info}", flush=True)

    # Throughput across L = 2049, 4096, 8192 (batch_size=1)
    throughput = {}
    seq_4k = (ref_rows[0]["sequence"] + ref_rows[1]["sequence"])[:4096].upper()
    seq_8k = (ref_rows[0]["sequence"] + ref_rows[1]["sequence"] + ref_rows[2]["sequence"] + ref_rows[3]["sequence"])[:8192].upper()
    for L_name, sq in [("2049", seq_2k), ("4096", seq_4k), ("8192", seq_8k)]:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t_in = encode_seq(evo.tokenizer, sq, device)
            # 1 warmup + 3 timed
            _, _ = forward_with_hooks(evo, t_in, ["blocks.40.mlp.l3"])
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t1 = time.time()
                _, _ = forward_with_hooks(evo, t_in, ["blocks.40.mlp.l3"])
                torch.cuda.synchronize()
                ts.append(time.time() - t1)
            med_s = float(np.median(ts))
            throughput[L_name] = {
                "median_sec": round(med_s, 4),
                "tok_per_s": round(len(sq) / med_s, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            del t_in
            torch.cuda.empty_cache()
        except Exception as e:
            throughput[L_name] = {"error": str(e)[:200]}
        print(f"  Throughput L={L_name} (B=1): {throughput[L_name]}", flush=True)

    # 3. Gate 3.0B: Multi-Layer Activation Stats + Exact Closed-Form PhyloP-447 & PhastCons-100 Ridge R^2
    # Select 64 stratified odd-chr windows (48 train / 16 held-out val across strata)
    print("\n--- Gate 3.0B: 64 Odd-Chr Windows Multi-Layer Conservation Geometry (5 Layers) ---", flush=True)
    idx_64 = np.linspace(0, len(ref_rows) - 1, 64, dtype=int)
    # Deterministic interleaved train/val split (every 4th window -> val, 48 train / 16 val)
    is_val = np.array([(i % 4 == 3) for i in range(64)], dtype=bool)
    n_train_w, n_val_w = int((~is_val).sum()), int(is_val.sum())

    # Accumulate exact normal equations on GPU in float64? 8192x8192 fp64 = 536 MB x 5 = 2.7 GB -> fits easily!
    # Wait: keep XtX in fp64 on CPU (2.7 GB RAM, zero VRAM pressure!) and compute X.T @ X on GPU per window (64 MB)!
    XtX = {ln: np.zeros((d_model, d_model), dtype=np.float64) for ln in CANDIDATE_LAYERS}
    X_sum = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    X_ssq = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    Xty_ph = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    Xty_pc = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    l2_norms = {ln: [] for ln in CANDIDATE_LAYERS}
    max_abs = {ln: 0.0 for ln in CANDIDATE_LAYERS}

    # Store validation window activations in fp16 on CPU (~16 * 1921 * 8192 * 2B = 503 MB per layer = 2.5 GB total RAM!)
    val_X = {ln: [] for ln in CANDIDATE_LAYERS}
    val_y_ph, val_y_pc = [], []

    n_tr_ph, sum_tr_ph, ssq_tr_ph = 0, 0.0, 0.0
    n_tr_pc, sum_tr_pc, ssq_tr_pc = 0, 0.0, 0.0
    n_tr_tot = 0

    t_s2 = time.time()
    for k, widx in enumerate(idx_64):
        seq = ref_rows[widx]["sequence"].upper()
        tok = encode_seq(evo.tokenizer, seq, device)
        _, cache = forward_with_hooks(evo, tok, CANDIDATE_LAYERS)

        # Steady-state interior [64 : -64] -> 1921 tokens
        ph = phylop_all[widx, 64:-64].astype(np.float64)
        pc = phast_all[widx, 64:-64].astype(np.float64)
        m_ph = np.isfinite(ph)
        m_pc = np.isfinite(pc)
        m_both = m_ph & m_pc

        if not is_val[k]:
            n_tr_tot += int(m_both.sum())
            n_tr_ph += int(m_both.sum())
            sum_tr_ph += float(ph[m_both].sum())
            ssq_tr_ph += float((ph[m_both] ** 2).sum())
            n_tr_pc += int(m_both.sum())
            sum_tr_pc += float(pc[m_both].sum())
            ssq_tr_pc += float((pc[m_both] ** 2).sum())

            y_ph_t = torch.tensor(ph[m_both], dtype=torch.float32, device=device)
            y_pc_t = torch.tensor(pc[m_both], dtype=torch.float32, device=device)
            m_both_t = torch.tensor(m_both, dtype=torch.bool, device=device)

            for ln in CANDIDATE_LAYERS:
                H = cache[ln][0, 64:-64, :].float()  # [1921, 8192]
                Hv = H[m_both_t]
                norms = torch.linalg.norm(Hv, dim=-1)
                l2_norms[ln].append(norms.cpu().numpy())
                max_abs[ln] = max(max_abs[ln], float(Hv.abs().max().item()))

                X_sum[ln] += Hv.sum(dim=0).double().cpu().numpy()
                X_ssq[ln] += (Hv * Hv).sum(dim=0).double().cpu().numpy()
                # GPU GEMM [8192, N] @ [N, 8192] -> fast!
                gram = (Hv.T @ Hv).double().cpu().numpy()
                XtX[ln] += gram
                Xty_ph[ln] += (Hv.T @ y_ph_t).double().cpu().numpy()
                Xty_pc[ln] += (Hv.T @ y_pc_t).double().cpu().numpy()
                del H, Hv, gram
        else:
            val_y_ph.append(ph[m_both].astype(np.float32))
            val_y_pc.append(pc[m_both].astype(np.float32))
            m_both_t = torch.tensor(m_both, dtype=torch.bool, device=device)
            for ln in CANDIDATE_LAYERS:
                Hv = cache[ln][0, 64:-64, :][m_both_t]
                # CRITICAL: store as torch bfloat16 (NOT fp16!) to preserve full fp32 exponent range!
                val_X[ln].append(Hv.to(torch.bfloat16).cpu())

        del cache, tok
        if (k + 1) % 16 == 0:
            torch.cuda.empty_cache()
            print(f"  Windows {k+1}/64 done ({time.time() - t_s2:.1f}s)", flush=True)

    y_val_ph = np.concatenate(val_y_ph)
    y_val_pc = np.concatenate(val_y_pc)
    mu_y_ph = sum_tr_ph / n_tr_ph
    mu_y_pc = sum_tr_pc / n_tr_pc
    print(f"Train tokens={n_tr_tot}, Val tokens={len(y_val_ph)} | PhyloP mean={mu_y_ph:.4f}, PhastCons mean={mu_y_pc:.4f}", flush=True)

    # Solve standardized Ridge via exact SPD linear solve (100% immune to ill-conditioning across layers!)
    layer_results = {}
    ridge_weights_40 = {}
    lambdas = [1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6]

    for ln in CANDIDATE_LAYERS:
        norms_cat = np.concatenate(l2_norms[ln])
        mean_l2 = float(norms_cat.mean())
        rms_per_dim = float(np.sqrt(X_ssq[ln].sum() / (n_tr_tot * d_model)))
        act_scale_const = float(np.sqrt(d_model) / (mean_l2 + 1e-12))

        mu_x = X_sum[ln] / n_tr_tot
        # Centered covariance: Xc^T Xc = XtX - N * mu_x mu_x^T
        C_xx = XtX[ln] - n_tr_tot * np.outer(mu_x, mu_x)
        C_xx = 0.5 * (C_xx + C_xx.T)
        var_x = np.maximum(np.diag(C_xx) / n_tr_tot, 1e-12)
        sd_x = np.sqrt(var_x)
        inv_sd = 1.0 / sd_x

        c_xy_ph = Xty_ph[ln] - n_tr_tot * mu_x * mu_y_ph
        c_xy_pc = Xty_pc[ln] - n_tr_tot * mu_x * mu_y_pc

        # Scale-invariant standardized Gram matrix: Z^T Z (diag = n_tr_tot)
        ZtZ = (C_xx * inv_sd[:, None]) * inv_sd[None, :]
        Zty_ph = c_xy_ph * inv_sd
        Zty_pc = c_xy_pc * inv_sd

        Xv_np = torch.cat(val_X[ln], dim=0).float().numpy()  # [~30k, 8192]
        Zv_np = (Xv_np - mu_x.astype(np.float32)[None, :]) * inv_sd.astype(np.float32)[None, :]

        # Solve SPD Ridge systems directly on GPU float64 (Cholesky/LU — blazing fast & unconditionally stable!)
        best_ph = {"r2": -1e9, "spearman": 0.0, "lambda": float(lambdas[0])}
        best_pc = {"r2": -1e9, "spearman": 0.0, "lambda": float(lambdas[0])}
        best_w_ph_raw = np.zeros(d_model, dtype=np.float32)

        ZtZ_t = torch.tensor(ZtZ, dtype=torch.float64, device=device)
        rhs_t = torch.stack([
            torch.tensor(Zty_ph, dtype=torch.float64, device=device),
            torch.tensor(Zty_pc, dtype=torch.float64, device=device),
        ], dim=1)  # [8192, 2]
        diag_idx = torch.arange(d_model, device=device)

        for lam in lambdas:
            A_t = ZtZ_t.clone()
            A_t[diag_idx, diag_idx] += float(lam)
            W_z = torch.linalg.solve(A_t, rhs_t).cpu().numpy()  # [8192, 2]
            del A_t
            w_z_ph = W_z[:, 0].astype(np.float32)
            w_z_pc = W_z[:, 1].astype(np.float32)

            pred_ph = mu_y_ph + Zv_np @ w_z_ph
            pred_pc = mu_y_pc + Zv_np @ w_z_pc
            if np.all(np.isfinite(pred_ph)):
                ss_res_ph = float(np.sum((y_val_ph - pred_ph) ** 2))
                ss_tot_ph = float(np.sum((y_val_ph - y_val_ph.mean()) ** 2))
                r2_ph = 1.0 - ss_res_ph / ss_tot_ph
                rho_ph = float(stats.spearmanr(y_val_ph, pred_ph).statistic)
                if r2_ph > best_ph["r2"]:
                    best_ph = {"r2": round(r2_ph, 5), "spearman": round(rho_ph, 5), "lambda": lam}
                    best_w_ph_raw = (w_z_ph * inv_sd.astype(np.float32)).copy()
            if np.all(np.isfinite(pred_pc)):
                ss_res_pc = float(np.sum((y_val_pc - pred_pc) ** 2))
                ss_tot_pc = float(np.sum((y_val_pc - y_val_pc.mean()) ** 2))
                r2_pc = 1.0 - ss_res_pc / ss_tot_pc
                rho_pc = float(stats.spearmanr(y_val_pc, pred_pc).statistic)
                if r2_pc > best_pc["r2"]:
                    best_pc = {"r2": round(r2_pc, 5), "spearman": round(rho_pc, 5), "lambda": lam}

        # Effective rank via eigenvalues of standardized correlation matrix ZtZ/N (guaranteed well-conditioned!)
        R_corr = ZtZ_t / float(n_tr_tot)
        try:
            evals_r = torch.clamp(torch.linalg.eigvalsh(R_corr), min=0.0).cpu().numpy()
        except Exception:
            evals_r = np.maximum(np.linalg.eigvalsh(ZtZ / float(n_tr_tot)), 0.0)
        p_ev = evals_r / (evals_r.sum() + 1e-12)
        eff_rank = float(1.0 / np.sum(p_ev ** 2))
        top10_var = float(np.sort(p_ev)[-10:].sum())
        top100_var = float(np.sort(p_ev)[-100:].sum())

        layer_results[ln] = {
            "mean_l2": round(mean_l2, 4),
            "p99_l2": round(float(np.quantile(norms_cat, 0.99)), 4),
            "rms_per_dim": round(rms_per_dim, 6),
            "act_scale_const": round(act_scale_const, 5),
            "max_abs": round(max_abs[ln], 4),
            "corr_eff_rank": round(eff_rank, 2),
            "corr_top10_var_frac": round(top10_var, 4),
            "corr_top100_var_frac": round(top100_var, 4),
            "phylop_val": best_ph,
            "phastcons_val": best_pc,
        }
        ridge_weights_40[ln] = best_w_ph_raw
        print(
            f"  {ln:18s} | L2={mean_l2:8.2f} | max={max_abs[ln]:8.1f} | scale={act_scale_const:.4f} | effRank={eff_rank:6.1f} | "
            f"PhyloP R²={best_ph['r2']:.4f} (ρ={best_ph['spearman']:.4f}, λ={best_ph['lambda']:.0e}) | "
            f"PhastCons R²={best_pc['r2']:.4f} (ρ={best_pc['spearman']:.4f})",
            flush=True,
        )
        del ZtZ_t, rhs_t, R_corr, Xv_np, Zv_np, ZtZ
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Gate 3.0C: 24-Pair Odd-Chr Common vs Local 3-mer De Novo Micro-Pilot (Dual-Strand Timing & Signal!)
    print("\n--- Gate 3.0C: 24 Odd-Chr Matched Pairs Variant-Shift Micro-Pilot ---", flush=True)
    import urllib.request

    def fetch_hg38_window(chrom_str: str, pos1: int, half: int = 1024) -> str:
        c = chrom_str if chrom_str.startswith("chr") else f"chr{chrom_str}"
        st0 = pos1 - 1 - half
        en0 = pos1 - 1 + half + 1
        url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={c};start={st0};end={en0}"
        with urllib.request.urlopen(url, timeout=20) as resp:
            return json.loads(resp.read().decode())["dna"].upper()

    com_df = pd.read_csv(BUNDLE / "odd_common_snps.tsv", sep="\t")
    com_df = com_df[com_df["pool"] == "uniform"].head(24).reset_index(drop=True)
    poly = np.load(BUNDLE / "odd_poly_positions.npz", allow_pickle=True)
    poly_sets = {str(k).replace("chr", ""): set(poly[k].tolist()) for k in poly.files}

    # Build 24 local 3-mer twins inside the exact same 2,049-bp ref window!
    rng = np.random.default_rng(42)
    pair_rows = []
    t_v0 = time.time()
    best_ln = max(CANDIDATE_LAYERS, key=lambda l: layer_results[l]["phylop_val"]["r2"])
    w_best = torch.tensor(ridge_weights_40[best_ln], dtype=torch.float32, device=device)

    for idx, r in com_df.iterrows():
        chrom = str(r["chrom"]).replace("chr", "")
        pos1 = int(r["pos1"])
        ref_b, alt_b = str(r["ref"]).upper(), str(r["alt"]).upper()
        try:
            ref_seq = fetch_hg38_window(chrom, pos1, half=1024)
        except Exception as e_u:
            print(f"  UCSC fetch skip {chrom}:{pos1}: {e_u}", flush=True)
            continue
        center = len(ref_seq) // 2
        if len(ref_seq) != 2049 or ref_seq[center] != ref_b:
            continue
        tri = ref_seq[center - 1 : center + 2]
        pset = poly_sets.get(chrom, set())

        # Find local non-polymorphic 3-mer twin offset in ±[40..450]
        cands = []
        for off in range(-450, 451):
            if abs(off) < 40:
                continue
            p = center + off
            if ref_seq[p - 1 : p + 2] == tri and (pos1 + off) not in pset:
                cands.append(off)
        if not cands:
            continue
        off = int(rng.choice(cands))
        twin_seq = ref_seq[: center + off] + alt_b + ref_seq[center + off + 1 :]
        com_seq = ref_seq[:center] + alt_b + ref_seq[center + 1 :]

        # Score forward strand (ref, common_alt, local_denovo_alt) on best layer + Layer 40 mlp.l3
        score_layers = sorted(set([best_ln, "blocks.40.mlp.l3"]))
        t_ref = encode_seq(evo.tokenizer, ref_seq, device)
        t_com = encode_seq(evo.tokenizer, com_seq, device)
        t_dnv = encode_seq(evo.tokenizer, twin_seq, device)

        lg_r, cr = forward_with_hooks(evo, t_ref, score_layers)
        lg_c, cc = forward_with_hooks(evo, t_com, score_layers)
        lg_d, cd = forward_with_hooks(evo, t_dnv, score_layers)

        ll_r = seq_loglik(lg_r, t_ref)
        dll_com = ll_r - seq_loglik(lg_c, t_com)
        dll_dnv = ll_r - seq_loglik(lg_d, t_dnv)

        # Predicted conservation drop & L2 shift in ±32 bp window around each mutation site
        def shift_metrics(c_ref, c_alt, mut_pos):
            s0, s1 = mut_pos - 32, mut_pos + 33
            dh = (c_alt[best_ln][0, s0:s1, :].float() - c_ref[best_ln][0, s0:s1, :].float())
            l2 = float(torch.linalg.norm(dh, dim=-1).sum().item())
            # Predicted PhyloP drop = -(w^T dh) averaged over window
            d_ph = float((-(dh @ w_best)).sum().item())
            abs_d_ph = float((dh @ w_best).abs().sum().item())
            return l2, d_ph, abs_d_ph

        l2_c, dph_c, adph_c = shift_metrics(cr, cc, center)
        l2_d, dph_d, adph_d = shift_metrics(cr, cd, center + off)
        pair_rows.append({
            "pair": idx, "dll_com": dll_com, "dll_dnv": dll_dnv,
            "l2_com": l2_c, "l2_dnv": l2_d,
            "dph_com": dph_c, "dph_dnv": dph_d,
            "adph_com": adph_c, "adph_dnv": adph_d,
        })
        del lg_r, lg_c, lg_d, cr, cc, cd, t_ref, t_com, t_dnv

    v_sec = time.time() - t_v0
    pdf = pd.DataFrame(pair_rows)
    n_pairs = len(pdf)
    pair_summary = {
        "n_pairs": n_pairs,
        "best_layer_used": best_ln,
        "total_sec_3passes_per_pair": round(v_sec, 2),
        "sec_per_single_pass_2049": round(v_sec / max(3 * n_pairs, 1), 4),
        "dnv_gt_com_dll_frac": round(float((pdf["dll_dnv"] > pdf["dll_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_l2_frac": round(float((pdf["l2_dnv"] > pdf["l2_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_abs_dph_frac": round(float((pdf["adph_dnv"] > pdf["adph_com"]).mean()), 3) if n_pairs else None,
    }
    print(f"24-pair micro-pilot: {pair_summary}", flush=True)

    summary = {
        "gpu": gpu_name,
        "load_sec": round(load_sec, 2),
        "total_pilot_sec": round(time.time() - t0, 2),
        "vram_after_load": v_loaded,
        "vram_peak_final": vram_gb(),
        "disk_after_load": d_loaded,
        "n_blocks": n_blocks,
        "d_model": d_model,
        "replay_b1_max_dh": max_dh_b1,
        "replay_b1_max_dlogits": max_dlg_b1,
        "batch2_check": b2_info,
        "throughput_b1": throughput,
        "layer_results": layer_results,
        "best_phylop_layer": best_ln,
        "pair_micro_pilot": pair_summary,
    }
    with open(OUT / "step6a_40b_pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        OUT / "step6a_40b_ridge_weights.npz",
        **{f"w_{ln.replace('.', '_')}": w for ln, w in ridge_weights_40.items()},
    )
    print("\n=== STAGE 3.0 PILOT COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
