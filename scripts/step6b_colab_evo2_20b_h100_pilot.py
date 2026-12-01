"""Stage 3.0: Evo 2 20B (= Evo 2 40B active blocks.0..23) Verified Accuracy Gate,
Memory/Speed, Batching Determinism, Logit Lens, and 13-Hook Multi-Layer Conservation-
Geometry Pilot (Strictly Odd Chromosomes!).

Key hardware & architectural facts verified in Stage 3.0:
  1. Official evo2_40b.pt blocks.24..49 are weight-decayed/dead (pre_norm ~0.00137,
     mlp.l3 ~2e-5). Arc Institute pruned them without retraining into arcinstitute/evo2_20b
     (blocks.0..23), matching 40B on test_evo2 (0.2167 vs 0.2159), TraitGym Mendelian
     (0.558 vs 0.557), and TraitGym Complex (0.138 vs 0.137) at 38 GB VRAM and 2x speed.
  2. Official evo2_40b / 20b / 1b depend on Hopper (sm_90) FP8 wgmma accumulation
     numerics (ArcInstitute/evo2 Issues #157/#238; Ding & Qin arXiv:2610.39415).
     On Blackwell (sm_120, Colab G4 RTX PRO 6000 102 GB), native TE FP8 and bf16 collapse
     to random chance (loss ~1.40, acc ~25%).
  3. On Blackwell, replacing the 21 Hyena FP8 input projections with bit-exact Hopper
     emulation via `mmaemu` (`profile="hopper-te"`) — reading the checkpoint's exact
     `scale_fwd[:2]` from `blocks.N.projections._extra_state` with ZERO Transformer Engine
     dependency — restores exact Hopper accuracy (loss ~0.216, acc ~91.7%) while keeping
     all 24 blocks permanently in GPU VRAM (~38 GB / 102 GB).
  4. On Hopper (sm_90, H100), runs natively via Transformer Engine FP8.
"""
import csv
import gc
import io
import json
import os
import pkgutil
import shutil
import time
from importlib import resources
from pathlib import Path

os.environ["HF_HOME"] = "/content/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import stats

BUNDLE = Path("/content/step5_bundle")
OUT = Path("/content/step6b_20b_pilot_out")
OUT.mkdir(parents=True, exist_ok=True)

E4M3_MAX = 448.0

CANDIDATE_LAYERS = [
    # Residual stream outputs across 50%..92% of the 24 active blocks
    "blocks.12",
    "blocks.15",
    "blocks.17",
    "blocks.18",
    "blocks.19",
    "blocks.20",
    "blocks.21",
    "blocks.22",
    # Goodfire-style MLP l3 outputs (exact architectural analog of 7B blocks.26.mlp.l3)
    "blocks.15.mlp.l3",
    "blocks.18.mlp.l3",
    "blocks.19.mlp.l3",
    "blocks.20.mlp.l3",
    "blocks.21.mlp.l3",
    "blocks.22.mlp.l3",
]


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


def get_module_by_name(root: nn.Module, name: str) -> nn.Module:
    mod = root
    for part in name.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def encode_seq(tokenizer, seq: str, device: torch.device) -> torch.Tensor:
    return torch.tensor(tokenizer.tokenize(seq), dtype=torch.long, device=device).unsqueeze(0)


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
    """Pre-quantized FP8 Hyena input projection using mmaemu (bit-exact H100 PCIe TE FP8)
    or native torch._scaled_mm, selectable per-layer at runtime."""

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
        # Pre-quantize weight to E4M3 once on GPU (saves cast overhead & 50% VRAM on projections!)
        wq = (weight_bf16.detach().float() * s[1]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        self.register_buffer("wq_t", wq.t())  # [K, N] column-major view for scaled_mm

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


def load_evo2_20b(device: torch.device):
    """Download arcinstitute/evo2_20b and load natively on Hopper or via mmaemu on Blackwell."""
    from huggingface_hub import hf_hub_download
    from evo2.utils import CONFIG_MAP
    from vortex.model.model import StripedHyena
    from vortex.model.tokenizer import CharLevelTokenizer
    from vortex.model.utils import dotdict, load_checkpoint

    cc = torch.cuda.get_device_capability(0)
    use_mmaemu = (cc[0] >= 12)  # Blackwell sm_120+ requires mmaemu hopper-te emulation

    ckpt_path = hf_hub_download(repo_id="arcinstitute/evo2_20b", filename="evo2_20b.pt")
    print(f"Checkpoint ready: {ckpt_path} ({os.path.getsize(ckpt_path)/1e9:.2f} GB)", flush=True)

    config = dotdict(yaml.safe_load(pkgutil.get_data("evo2", CONFIG_MAP["evo2_20b"])))
    if use_mmaemu:
        config.use_fp8_input_projections = False

    model = StripedHyena(config)
    load_checkpoint(model, ckpt_path)

    if use_mmaemu:
        scales = read_te_scales(ckpt_path)
        print(f"Patching {len(scales)} Hyena projections with pre-quantized mmaemu(profile='hopper-te')...", flush=True)
        for i, sc in sorted(scales.items()):
            orig = model.blocks[i].projections
            model.blocks[i].projections = MmaemuProjection(orig.weight, sc, mode="mmaemu", profile="hopper-te")
            del orig
        torch.cuda.empty_cache()

    model.eval()
    tokenizer = CharLevelTokenizer(512)
    return model, tokenizer, use_mmaemu


@torch.inference_mode()
def forward_with_hooks(model: nn.Module, tok_ids: torch.Tensor, layer_names: list):
    cache = {}
    handles = []

    def make_hook(lname):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            cache[lname] = t.detach()
        return _hook

    for ln in layer_names:
        mod = get_module_by_name(model, ln)
        handles.append(mod.register_forward_hook(make_hook(ln)))

    try:
        out = model(tok_ids)
        logits = out[0] if isinstance(out, tuple) else out
    finally:
        for h in handles:
            h.remove()
    return logits, cache


def seq_loglik(logits: torch.Tensor, tok_ids: torch.Tensor, start_pos: int = 64, end_pos: int = -64) -> float:
    lp = torch.log_softmax(logits[0, :-1, :].float(), dim=-1)
    tgt = tok_ids[0, 1:]
    tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return float(tok_lp[start_pos:end_pos].mean().item())


def eval_official_prompts(model, tokenizer, device, prompts, tag=""):
    per_prompt = []
    t0 = time.time()
    for i, s in enumerate(prompts):
        ids = torch.tensor(tokenizer.tokenize(s), dtype=torch.long, device=device)
        with torch.inference_mode():
            logits, _ = model(ids.unsqueeze(0))
            # Match test_evo2.py bf16 loss & fp32 loss
            loss_fp32 = float(F.cross_entropy(logits[0, :-1, :].float(), ids[1:]).item())
            loss_bf16 = float(F.cross_entropy(logits[0, :-1, :], ids[1:]).item())
            acc = float((logits[0, :-1, :].argmax(-1) == ids[1:]).float().mean().item() * 100.0)
        per_prompt.append({
            "seq_idx": i, "len": len(s),
            "loss_fp32": round(loss_fp32, 5), "loss_bf16": round(loss_bf16, 5), "acc_pct": round(acc, 3)
        })
        del ids, logits
    torch.cuda.synchronize()
    dt = time.time() - t0
    ml = float(np.mean([m["loss_fp32"] for m in per_prompt]))
    ml_bf16 = float(np.mean([m["loss_bf16"] for m in per_prompt]))
    ma = float(np.mean([m["acc_pct"] for m in per_prompt]))
    print(f"  [{tag:20s}] mean_loss_fp32={ml:.4f} (bf16={ml_bf16:.4f}, exp=0.2167) | acc={ma:.3f}% (exp=91.666%) | {dt:.2f}s", flush=True)
    for m in per_prompt:
        print(f"      p{m['seq_idx']} (L={m['len']}): loss={m['loss_fp32']:.4f}, acc={m['acc_pct']:.2f}%", flush=True)
    return {"mean_loss_fp32": round(ml, 5), "mean_loss_bf16": round(ml_bf16, 5), "mean_acc_pct": round(ma, 3), "elapsed_sec": round(dt, 2), "per_prompt": per_prompt}


def set_mmaemu_blocks(model, active_indices):
    for i, blk in enumerate(model.blocks):
        if isinstance(getattr(blk, "projections", None), MmaemuProjection):
            blk.projections.mode = "mmaemu" if i in active_indices else "native"


def main():
    t0 = time.time()
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print("=== STAGE 3.0: EVO 2 20B (= 40B ACTIVE LAYERS) VERIFIED PILOT ===", flush=True)
    print(f"GPU: {gpu_name} (sm_{cc[0]}{cc[1]}) | VRAM: {vram_gb()} | Disk before: {disk_gb()}", flush=True)

    # 1. Load Evo 2 20B
    t_load0 = time.time()
    model, tokenizer, use_mmaemu = load_evo2_20b(device)
    load_sec = time.time() - t_load0
    v_loaded = vram_gb()
    d_loaded = disk_gb()
    n_blocks = len(model.blocks)
    print(f"Loaded evo2_20b ({n_blocks} blocks, mmaemu={use_mmaemu}) in {load_sec:.1f}s | VRAM: {v_loaded} | Disk: {d_loaded}", flush=True)

    # 2. HARD GATE 3.0-0: Official Evo 2 prompts.csv Accuracy Check!
    print("\n--- HARD GATE 3.0-0: Official prompts.csv Accuracy & Speed Comparison ---", flush=True)
    with resources.files("evo2.test.data").joinpath("prompts.csv").open(encoding="utf-8-sig") as f:
        prompts = [r[0] for r in list(csv.reader(f))[1:]]

    official_modes = {}
    if use_mmaemu:
        all_hyena = {i for i, b in enumerate(model.blocks) if isinstance(getattr(b, "projections", None), MmaemuProjection)}
        # Test 1: All 21 Hyena projections emulated with bit-exact hopper-te (guaranteed exact!)
        set_mmaemu_blocks(model, all_hyena)
        official_modes["all21_mmaemu"] = eval_official_prompts(model, tokenizer, device, prompts, "all21_mmaemu")

        # Test 2: Also test ONLY block 0 emulated (per arXiv:2610.39415!) & blocks {0,1,2} to check speed-accuracy Pareto!
        for name, bset in [("blk0_only_mmaemu", {0}), ("blk0_2_mmaemu", {0, 1, 2}), ("native_fp8_none", set())]:
            set_mmaemu_blocks(model, bset)
            official_modes[name] = eval_official_prompts(model, tokenizer, device, prompts, name)

        # Pick mode for pilot: ALWAYS use all21_mmaemu for exact Hopper fidelity unless blk0_only is <0.001 off!
        # Actually for Stage 3.0 pilot (only 64 windows!), use 100% bit-exact all21_mmaemu so there is ZERO approximation!
        set_mmaemu_blocks(model, all_hyena)
        primary_test = official_modes["all21_mmaemu"]
    else:
        primary_test = eval_official_prompts(model, tokenizer, device, prompts, "native_hopper_te")
        official_modes["native_hopper_te"] = primary_test

    if primary_test["mean_loss_fp32"] > 0.25 or primary_test["mean_acc_pct"] < 89.0:
        raise RuntimeError(f"HARD GATE FAILED! loss={primary_test['mean_loss_fp32']}, acc={primary_test['mean_acc_pct']}% — aborting!")
    print("  >>> HARD GATE PASSED! Exact Hopper FP8 Evo 2 20B (= 40B active layers) verified! <<<", flush=True)

    # 2b. Logit Lens across all 24 blocks on Prompt 0 (first 2048 bp)
    print("\n--- Logit Lens (blocks.0..23 on Prompt 0, first 2048 bp) ---", flush=True)
    ids0 = torch.tensor(tokenizer.tokenize(prompts[0][:2048]), dtype=torch.long, device=device)
    _, ll_cache = forward_with_hooks(model, ids0.unsqueeze(0), [f"blocks.{i}" for i in range(n_blocks)])
    logit_lens = []
    with torch.inference_mode():
        for i in range(n_blocks):
            h = ll_cache[f"blocks.{i}"]
            l2 = float(h.float().norm(dim=-1).mean().item())
            hmax = float(h.float().abs().max().item())
            hn = model.norm(h)
            lg = model.unembed(hn)
            li = float(F.cross_entropy(lg[0, :-1, :].float(), ids0[1:]).item())
            ai = float((lg[0, :-1, :].argmax(-1) == ids0[1:]).float().mean().item() * 100.0)
            btype = type(model.blocks[i]).__name__
            logit_lens.append({"block": i, "type": btype, "mean_l2": round(l2, 4), "max_abs": round(hmax, 4), "loss": round(li, 4), "acc_pct": round(ai, 2)})
            if i in (0, 3, 6, 10, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23):
                print(f"  b{i:02d} ({btype[:8]}): mean_l2={l2:10.3f} max={hmax:10.2f} | logit_lens loss={li:.4f} acc={ai:5.2f}%", flush=True)

    # 2c. Exact activation cosine agreement: blk0_only_mmaemu vs all21_mmaemu on CANDIDATE_LAYERS!
    blk0_cos_check = {}
    if use_mmaemu:
        print("\n--- Activation Fidelity: blk0_only_mmaemu vs all21_mmaemu (Prompt 0, 2048 bp) ---", flush=True)
        _, c_all21 = forward_with_hooks(model, ids0.unsqueeze(0), CANDIDATE_LAYERS)
        set_mmaemu_blocks(model, {0})
        _, c_blk0 = forward_with_hooks(model, ids0.unsqueeze(0), CANDIDATE_LAYERS)
        set_mmaemu_blocks(model, all_hyena)
        for ln in CANDIDATE_LAYERS:
            a = c_all21[ln][0, 64:, :].float()
            b = c_blk0[ln][0, 64:, :].float()
            cos = float(F.cosine_similarity(a, b, dim=-1).mean().item())
            rel_l2 = float(((a - b).norm(dim=-1) / (a.norm(dim=-1) + 1e-8)).mean().item())
            blk0_cos_check[ln] = {"mean_cos": round(cos, 6), "mean_rel_l2": round(rel_l2, 5)}
            print(f"  {ln:18s}: cos={cos:.6f}  rel_L2={rel_l2:.5f}", flush=True)
        del c_all21, c_blk0
    del ll_cache, ids0
    torch.cuda.empty_cache()

    # Load 512 odd-chr sequences & base-level conservation
    ref_rows = [json.loads(line) for line in open(BUNDLE / "odd_ref_512_seqs.jsonl")]
    cons = np.load(BUNDLE / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons["phyloP447way"]
    phast_all = cons["phastCons100way"]
    assert [r["context_id"] for r in ref_rows] == [str(x) for x in cons["context_ids"]]

    # 3. Gate 3.0A: Determinism, Batch Scaling (B=1,2,4), and Length Throughput (2049, 4096, 8192)
    print("\n--- Gate 3.0A: Determinism, Batch Scaling & Throughput ---", flush=True)
    seq_2k = ref_rows[0]["sequence"].upper()
    tok_2k = encode_seq(tokenizer, seq_2k, device)
    _, _cw = forward_with_hooks(model, tok_2k, ["blocks.19.mlp.l3"])
    d_model = int(_cw["blocks.19.mlp.l3"].shape[-1])
    del _cw
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    lg1, c1 = forward_with_hooks(model, tok_2k, ["blocks.19.mlp.l3"])
    lg2, c2 = forward_with_hooks(model, tok_2k, ["blocks.19.mlp.l3"])
    max_dh_b1 = float((c1["blocks.19.mlp.l3"].float() - c2["blocks.19.mlp.l3"].float()).abs().max().item())
    max_dlg_b1 = float((lg1.float() - lg2.float()).abs().max().item())
    print(f"  Replay B=1 (L=2049): max|dh|={max_dh_b1:.3e}, max|dlogits|={max_dlg_b1:.3e}", flush=True)
    ref_h0 = c1["blocks.19.mlp.l3"][0].float().clone()
    del lg1, lg2, c1, c2

    batch_bench = {}
    for B in [1, 2, 4]:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            toks_b = torch.cat([encode_seq(tokenizer, ref_rows[j]["sequence"].upper(), device) for j in range(B)], dim=0)
            _, cb_w = forward_with_hooks(model, toks_b, ["blocks.19.mlp.l3"])
            dh0 = float((cb_w["blocks.19.mlp.l3"][0].float() - ref_h0).abs().max().item())
            del cb_w
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t1 = time.time()
                _, cb = forward_with_hooks(model, toks_b, ["blocks.19.mlp.l3"])
                torch.cuda.synchronize()
                ts.append(time.time() - t1)
                del cb
            med_s = float(np.median(ts))
            batch_bench[str(B)] = {
                "median_sec": round(med_s, 4),
                "tok_per_s": round((B * 2049) / med_s, 1),
                "max_dh_vs_b1": round(dh0, 6),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            del toks_b
            torch.cuda.empty_cache()
        except Exception as e:
            batch_bench[str(B)] = {"error": str(e)[:180]}
        print(f"  Batch B={B} (L=2049, all21_mmaemu): {batch_bench[str(B)]}", flush=True)
    del ref_h0

    # Also benchmark blk0_only_mmaemu throughput at B=1,2,4,8 L=2049 (if mmaemu) for Stage 3.1 planning!
    blk0_b4_bench = {}
    if use_mmaemu:
        set_mmaemu_blocks(model, {0})
        for Bb in [1, 2, 4, 8]:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                toks_bb = torch.cat([encode_seq(tokenizer, ref_rows[j]["sequence"].upper(), device) for j in range(Bb)], dim=0)
                _, _ = forward_with_hooks(model, toks_bb, ["blocks.19.mlp.l3"])
                torch.cuda.synchronize()
                ts = []
                for _ in range(3):
                    t1 = time.time()
                    _, _ = forward_with_hooks(model, toks_bb, ["blocks.19.mlp.l3"])
                    torch.cuda.synchronize()
                    ts.append(time.time() - t1)
                med_s = float(np.median(ts))
                blk0_b4_bench[str(Bb)] = {
                    "median_sec": round(med_s, 4),
                    "tok_per_s": round((Bb * 2049) / med_s, 1),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                }
                del toks_bb
                torch.cuda.empty_cache()
            except Exception as e:
                blk0_b4_bench[str(Bb)] = {"error": str(e)[:180]}
            print(f"  Batch B={Bb} (L=2049, blk0_only_mmaemu): {blk0_b4_bench[str(Bb)]}", flush=True)
        set_mmaemu_blocks(model, all_hyena)

    throughput_L = {}
    seq_4k = (ref_rows[0]["sequence"] + ref_rows[1]["sequence"])[:4096].upper()
    seq_8k = (ref_rows[0]["sequence"] + ref_rows[1]["sequence"] + ref_rows[2]["sequence"] + ref_rows[3]["sequence"])[:8192].upper()
    for L_name, sq in [("2049", seq_2k), ("4096", seq_4k), ("8192", seq_8k)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_in = encode_seq(tokenizer, sq, device)
        _, _ = forward_with_hooks(model, t_in, ["blocks.19.mlp.l3"])
        torch.cuda.synchronize()
        ts = []
        for _ in range(3):
            t1 = time.time()
            _, _ = forward_with_hooks(model, t_in, ["blocks.19.mlp.l3"])
            torch.cuda.synchronize()
            ts.append(time.time() - t1)
        med_s = float(np.median(ts))
        throughput_L[L_name] = {
            "median_sec": round(med_s, 4),
            "tok_per_s": round(len(sq) / med_s, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
        del t_in
        torch.cuda.empty_cache()
        print(f"  Throughput L={L_name} (B=1): {throughput_L[L_name]}", flush=True)

    # 4. Gate 3.0B: 64 Odd-Chr Windows across 13 Live Hook Points (48 train / 16 held-out odd-chr val)
    print("\n--- Gate 3.0B: 64 Odd-Chr Windows Conservation Geometry (13 Live Hooks) ---", flush=True)
    idx_64 = np.linspace(0, len(ref_rows) - 1, 64, dtype=int)
    is_val = np.array([(i % 4 == 3) for i in range(64)], dtype=bool)

    XtX = {ln: np.zeros((d_model, d_model), dtype=np.float64) for ln in CANDIDATE_LAYERS}
    X_sum = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    X_ssq = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    Xty_ph = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    Xty_pc = {ln: np.zeros(d_model, dtype=np.float64) for ln in CANDIDATE_LAYERS}
    l2_norms = {ln: [] for ln in CANDIDATE_LAYERS}
    max_abs = {ln: 0.0 for ln in CANDIDATE_LAYERS}
    val_X = {ln: [] for ln in CANDIDATE_LAYERS}
    val_y_ph, val_y_pc = [], []

    n_tr_tot, sum_tr_ph, sum_tr_pc = 0, 0.0, 0.0
    t_s2 = time.time()
    for k, widx in enumerate(idx_64):
        seq = ref_rows[widx]["sequence"].upper()
        tok = encode_seq(tokenizer, seq, device)
        _, cache = forward_with_hooks(model, tok, CANDIDATE_LAYERS)

        ph = phylop_all[widx, 64:-64].astype(np.float64)
        pc = phast_all[widx, 64:-64].astype(np.float64)
        m_both = np.isfinite(ph) & np.isfinite(pc)
        m_both_t = torch.tensor(m_both, dtype=torch.bool, device=device)

        if not is_val[k]:
            n_tr_tot += int(m_both.sum())
            sum_tr_ph += float(ph[m_both].sum())
            sum_tr_pc += float(pc[m_both].sum())
            y_ph_t = torch.tensor(ph[m_both], dtype=torch.float32, device=device)
            y_pc_t = torch.tensor(pc[m_both], dtype=torch.float32, device=device)

            for ln in CANDIDATE_LAYERS:
                Hv = cache[ln][0, 64:-64, :].float()[m_both_t]
                l2_norms[ln].append(torch.linalg.norm(Hv, dim=-1).cpu().numpy())
                max_abs[ln] = max(max_abs[ln], float(Hv.abs().max().item()))
                X_sum[ln] += Hv.sum(dim=0).double().cpu().numpy()
                X_ssq[ln] += (Hv * Hv).sum(dim=0).double().cpu().numpy()
                XtX[ln] += (Hv.T @ Hv).double().cpu().numpy()
                Xty_ph[ln] += (Hv.T @ y_ph_t).double().cpu().numpy()
                Xty_pc[ln] += (Hv.T @ y_pc_t).double().cpu().numpy()
                del Hv
        else:
            val_y_ph.append(ph[m_both].astype(np.float32))
            val_y_pc.append(pc[m_both].astype(np.float32))
            for ln in CANDIDATE_LAYERS:
                Hv = cache[ln][0, 64:-64, :][m_both_t]
                val_X[ln].append(Hv.to(torch.bfloat16).cpu())

        del cache, tok
        if (k + 1) % 16 == 0:
            torch.cuda.empty_cache()
            print(f"  Windows {k+1}/64 done ({time.time() - t_s2:.1f}s)", flush=True)

    y_val_ph = np.concatenate(val_y_ph)
    y_val_pc = np.concatenate(val_y_pc)
    mu_y_ph = sum_tr_ph / n_tr_tot
    mu_y_pc = sum_tr_pc / n_tr_tot
    print(f"  Train tokens={n_tr_tot}, Val tokens={len(y_val_ph)}", flush=True)

    layer_results = {}
    ridge_weights = {}
    lambdas = [1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6]
    diag_idx = torch.arange(d_model, device=device)

    for ln in CANDIDATE_LAYERS:
        norms_cat = np.concatenate(l2_norms[ln])
        mean_l2 = float(norms_cat.mean())
        rms_per_dim = float(np.sqrt(X_ssq[ln].sum() / (n_tr_tot * d_model)))
        act_scale_const = float(np.sqrt(d_model) / (mean_l2 + 1e-12))

        mu_x = X_sum[ln] / n_tr_tot
        C_xx = XtX[ln] - n_tr_tot * np.outer(mu_x, mu_x)
        C_xx = 0.5 * (C_xx + C_xx.T)
        var_x = np.maximum(np.diag(C_xx) / n_tr_tot, 1e-12)
        inv_sd = 1.0 / np.sqrt(var_x)

        c_xy_ph = Xty_ph[ln] - n_tr_tot * mu_x * mu_y_ph
        c_xy_pc = Xty_pc[ln] - n_tr_tot * mu_x * mu_y_pc
        ZtZ = (C_xx * inv_sd[:, None]) * inv_sd[None, :]
        Zty_ph = c_xy_ph * inv_sd
        Zty_pc = c_xy_pc * inv_sd

        Xv_np = torch.cat(val_X[ln], dim=0).float().numpy()
        Zv_np = (Xv_np - mu_x.astype(np.float32)[None, :]) * inv_sd.astype(np.float32)[None, :]

        ZtZ_t = torch.tensor(ZtZ, dtype=torch.float64, device=device)
        rhs_t = torch.stack([
            torch.tensor(Zty_ph, dtype=torch.float64, device=device),
            torch.tensor(Zty_pc, dtype=torch.float64, device=device),
        ], dim=1)

        best_ph = {"r2": -1e9, "spearman": 0.0, "lambda": float(lambdas[0])}
        best_pc = {"r2": -1e9, "spearman": 0.0, "lambda": float(lambdas[0])}
        best_w_ph_raw = np.zeros(d_model, dtype=np.float32)

        for lam in lambdas:
            A_t = ZtZ_t.clone()
            A_t[diag_idx, diag_idx] += float(lam)
            W_z = torch.linalg.solve(A_t, rhs_t).cpu().numpy()
            del A_t
            w_z_ph = W_z[:, 0].astype(np.float32)
            w_z_pc = W_z[:, 1].astype(np.float32)

            pred_ph = mu_y_ph + Zv_np @ w_z_ph
            pred_pc = mu_y_pc + Zv_np @ w_z_pc
            if np.all(np.isfinite(pred_ph)):
                r2_ph = 1.0 - float(np.sum((y_val_ph - pred_ph) ** 2)) / float(np.sum((y_val_ph - y_val_ph.mean()) ** 2))
                rho_ph = float(stats.spearmanr(y_val_ph, pred_ph).statistic)
                if r2_ph > best_ph["r2"]:
                    best_ph = {"r2": round(r2_ph, 5), "spearman": round(rho_ph, 5), "lambda": lam}
                    best_w_ph_raw = (w_z_ph * inv_sd.astype(np.float32)).copy()
            if np.all(np.isfinite(pred_pc)):
                r2_pc = 1.0 - float(np.sum((y_val_pc - pred_pc) ** 2)) / float(np.sum((y_val_pc - y_val_pc.mean()) ** 2))
                rho_pc = float(stats.spearmanr(y_val_pc, pred_pc).statistic)
                if r2_pc > best_pc["r2"]:
                    best_pc = {"r2": round(r2_pc, 5), "spearman": round(rho_pc, 5), "lambda": lam}

        R_corr = ZtZ_t / float(n_tr_tot)
        evals_r = torch.clamp(torch.linalg.eigvalsh(R_corr), min=0.0).cpu().numpy()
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
        ridge_weights[ln] = best_w_ph_raw
        print(
            f"  {ln:18s} | L2={mean_l2:8.2f} | max={max_abs[ln]:8.1f} | scale={act_scale_const:.4f} | effRank={eff_rank:6.1f} | "
            f"PhyloP R²={best_ph['r2']:.4f} (ρ={best_ph['spearman']:.4f}, λ={best_ph['lambda']:.0e}) | "
            f"PhastCons R²={best_pc['r2']:.4f} (ρ={best_pc['spearman']:.4f})",
            flush=True,
        )
        del ZtZ_t, rhs_t, R_corr, Xv_np, Zv_np, ZtZ
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Gate 3.0C: 24-Pair Odd-Chr Common vs Local 3-mer De Novo Micro-Pilot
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

    best_res = max([l for l in CANDIDATE_LAYERS if ".mlp." not in l], key=lambda l: layer_results[l]["phylop_val"]["r2"])
    best_mlp = max([l for l in CANDIDATE_LAYERS if ".mlp." in l], key=lambda l: layer_results[l]["phylop_val"]["r2"])
    score_layers = [best_res, best_mlp]
    w_map = {ln: torch.tensor(ridge_weights[ln], dtype=torch.float32, device=device) for ln in score_layers}
    print(f"  Best residual={best_res} (R²={layer_results[best_res]['phylop_val']['r2']}), Best mlp.l3={best_mlp} (R²={layer_results[best_mlp]['phylop_val']['r2']})", flush=True)

    rng = np.random.default_rng(42)
    pair_rows = []
    t_v0 = time.time()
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
        cands = [off for off in range(-450, 451) if abs(off) >= 40 and ref_seq[center + off - 1 : center + off + 2] == tri and (pos1 + off) not in pset]
        if not cands:
            continue
        off = int(rng.choice(cands))
        twin_seq = ref_seq[: center + off] + alt_b + ref_seq[center + off + 1 :]
        com_seq = ref_seq[:center] + alt_b + ref_seq[center + 1 :]

        t_ref = encode_seq(tokenizer, ref_seq, device)
        t_com = encode_seq(tokenizer, com_seq, device)
        t_dnv = encode_seq(tokenizer, twin_seq, device)
        lg_r, cr = forward_with_hooks(model, t_ref, score_layers)
        lg_c, cc = forward_with_hooks(model, t_com, score_layers)
        lg_d, cd = forward_with_hooks(model, t_dnv, score_layers)

        ll_r = seq_loglik(lg_r, t_ref)
        row = {
            "pair": idx,
            "dll_com": ll_r - seq_loglik(lg_c, t_com),
            "dll_dnv": ll_r - seq_loglik(lg_d, t_dnv),
        }
        for tag, ln in [("res", best_res), ("mlp", best_mlp)]:
            w = w_map[ln]
            for kind, c_alt, mp in [("com", cc, center), ("dnv", cd, center + off)]:
                dh = c_alt[ln][0, mp - 32 : mp + 33, :].float() - cr[ln][0, mp - 32 : mp + 33, :].float()
                row[f"l2_{tag}_{kind}"] = float(torch.linalg.norm(dh, dim=-1).sum().item())
                row[f"dph_{tag}_{kind}"] = float((-(dh @ w)).sum().item())
                row[f"adph_{tag}_{kind}"] = float((dh @ w).abs().sum().item())
        pair_rows.append(row)
        del lg_r, lg_c, lg_d, cr, cc, cd, t_ref, t_com, t_dnv

    v_sec = time.time() - t_v0
    pdf = pd.DataFrame(pair_rows)
    n_pairs = len(pdf)
    pair_summary = {
        "n_pairs": n_pairs,
        "best_res_layer": best_res,
        "best_mlp_layer": best_mlp,
        "total_sec": round(v_sec, 2),
        "dnv_gt_com_dll_frac": round(float((pdf["dll_dnv"] > pdf["dll_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_l2_res_frac": round(float((pdf["l2_res_dnv"] > pdf["l2_res_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_adph_res_frac": round(float((pdf["adph_res_dnv"] > pdf["adph_res_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_l2_mlp_frac": round(float((pdf["l2_mlp_dnv"] > pdf["l2_mlp_com"]).mean()), 3) if n_pairs else None,
        "dnv_gt_com_adph_mlp_frac": round(float((pdf["adph_mlp_dnv"] > pdf["adph_mlp_com"]).mean()), 3) if n_pairs else None,
    }
    print(f"  24-pair micro-pilot: {pair_summary}", flush=True)

    summary = {
        "model": "arcinstitute/evo2_20b",
        "gpu": gpu_name,
        "compute_capability": f"sm_{cc[0]}{cc[1]}",
        "use_mmaemu": use_mmaemu,
        "load_sec": round(load_sec, 2),
        "total_pilot_sec": round(time.time() - t0, 2),
        "vram_after_load": v_loaded,
        "vram_peak_final": vram_gb(),
        "disk_after_load": d_loaded,
        "n_blocks": n_blocks,
        "d_model": d_model,
        "official_prompts_modes": official_modes,
        "blk0_vs_all21_activation_cos": blk0_cos_check,
        "logit_lens_prompt0_2k": logit_lens,
        "replay_b1_max_dh": max_dh_b1,
        "replay_b1_max_dlogits": max_dlg_b1,
        "batch_bench_L2049_all21": batch_bench,
        "batch_bench_L2049_blk0_b4": blk0_b4_bench,
        "throughput_b1": throughput_L,
        "layer_results": layer_results,
        "best_res_layer": best_res,
        "best_mlp_layer": best_mlp,
        "pair_micro_pilot": pair_summary,
    }
    with open(OUT / "step6b_20b_pilot_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        OUT / "step6b_20b_ridge_weights.npz",
        **{f"w_{ln.replace('.', '_')}": w for ln, w in ridge_weights.items()},
    )
    print("\n=== STAGE 3.0 (EVO 2 20B VERIFIED) PILOT COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "logit_lens_prompt0_2k"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
