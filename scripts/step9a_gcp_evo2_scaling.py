"""Step 9A (GCP GPU): Pre-Registered Evo 2 Backbone Scaling Law Pipeline
(evo2_1b_base -> evo2_7b_base -> evo2_7b, matching our completed evo2_20b/40b 61M recipe bit-for-bit).

For each specified Evo 2 backbone tag:
  Phase 0: Load full backbone (auto-detecting Hopper FP8 scales + mmaemu on Blackwell sm_120,
           with hard Prompt-0 accuracy gate comparing native vs mmaemu if FP8 scales exist!).
  Phase 1: Score raw backbone `absLLR` on Sealed TraitGym (4,200 SNVs) BEFORE truncating!
  Phase 2: Strictly odd-chromosome conservation-geometry layer pilot on `odd_ref_512`
           (chr1,3,5,7,9,11,13,15,17,19,21 ONLY — zero even-chr peeking!) across candidate
           layers in [50%..90%] depth; select best odd-chr ridge-probe phyloP>1 vs <=0 AUROC layer.
  Phase 3: Truncate backbone at `target_block` and train matched `FrontierBatchTopKSAE`
           (d_hidden=65536, k=64, k_aux=512, untied, 61M unique odd-chr human tokens, 2 epochs/buf)
           with automatic GCS checkpointing & Spot preemption resume every 10M unique tokens.
  Phase 4: Build odd-chromosome-only Stage 1 (odd_ref_512), Stage 2 (odd_dhs_12k), and Stage 3
           (odd_common_snps_2952) atlases using bit-identical `step6e` functions, and fit frozen
           odd-chr readout weights (`CDS_Ph03`, `NC_DHS*Ph+`, `NC_Ph03_enhPromCTCF`, `Orig_M4`, etc.).
  Phase 5: Score ALL 4,200 Sealed TraitGym SNVs (saving full sparse CSR + scored TSV) and ALL
           21,715 prospective 494-locus SNVs (chunked every 2,000 SNVs to GCS, saving exact
           odd-chr-weighted scores + `dense_l2_w64` at the exact same hook layer), then mark
           `MODEL_DONE` in GCS so Spot restarts skip completed models instantly!
"""

import argparse
import csv
import gc
import json
import math
import os
import pkgutil
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c
import step6e_colab_score_20b_sae as s6e

MODEL_SPECS = {
    "evo2_1b_base": {
        "hf_repo": "arcinstitute/evo2_1b_base",
        "ckpt": "evo2_1b_base.pt",
        "config_key": "evo2_1b_base",
        "cand_blocks": [13, 15, 17, 19, 21, 22],
        "extract_bs": 16,
        "score_bs": 16,
        "llr_bs": 8,
        "max_loss_gate": 0.65,
        "min_acc_gate": 75.0,
    },
    "evo2_7b_base": {
        "hf_repo": "arcinstitute/evo2_7b_base",
        "ckpt": "evo2_7b_base.pt",
        "config_key": "evo2_7b_base",
        "cand_blocks": [17, 20, 22, 24, 26, 28],
        "extract_bs": 12,
        "score_bs": 12,
        "llr_bs": 12,
        "skip_raw_llr": False,
        "max_loss_gate": 0.50,
        "min_acc_gate": 80.0,
    },
    "evo2_7b": {
        "hf_repo": "arcinstitute/evo2_7b",
        "ckpt": "evo2_7b.pt",
        "config_key": "evo2_7b",
        "cand_blocks": [17, 20, 22, 24, 26, 28],
        "extract_bs": 12,
        "score_bs": 12,
        "llr_bs": 12,
        "skip_raw_llr": True,
        "max_loss_gate": 0.50,
        "min_acc_gate": 80.0,
    },
}


def read_te_scales_safe(ckpt_path: str) -> dict:
    try:
        return s6c.read_te_scales(ckpt_path)
    except Exception as e:
        print(f"[scales] Standard read_te_scales raised {e}; trying safe fallback...", flush=True)
        import io
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        scales = {}
        for key, extra in state.items():
            if not key.endswith(".projections._extra_state") or extra is None:
                continue
            if isinstance(extra, io.BytesIO):
                extra.seek(0)
                meta = torch.load(extra, map_location="cpu", weights_only=False)
            elif isinstance(extra, torch.Tensor):
                meta = torch.load(io.BytesIO(extra.numpy().tobytes()), map_location="cpu", weights_only=False)
            else:
                meta = extra
            if isinstance(meta, dict) and "scale_fwd" in meta:
                scales[int(key.split(".")[1])] = meta["scale_fwd"][:2].float().clone()
        return scales


def gcs_exists(uri: str) -> bool:
    if not uri:
        return False
    r = subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def gcs_cp(src: str, dst: str, quiet: bool = True) -> bool:
    cmd = ["gcloud", "storage", "cp", src, dst]
    if quiet:
        cmd.append("--quiet")
    r = subprocess.run(cmd)
    return r.returncode == 0


@torch.inference_mode()
def check_prompt0(model, tokenizer, device):
    with resources.files("evo2.test.data").joinpath("prompts.csv").open(encoding="utf-8-sig") as f:
        p0 = list(csv.reader(f))[1][0]
    ids = torch.tensor(tokenizer.tokenize(p0), dtype=torch.long, device=device)
    lg, _ = model(ids.unsqueeze(0))
    loss = float(F.cross_entropy(lg[0, :-1, :].float(), ids[1:]).item())
    acc = float((lg[0, :-1, :].argmax(-1) == ids[1:]).float().mean().item() * 100.0)
    del ids, lg
    return loss, acc


def load_full_evo2(tag: str, device: torch.device):
    """Load full Evo 2 backbone with automatic Hopper FP8 scale detection + mmaemu fallback on sm_120."""
    from huggingface_hub import hf_hub_download
    from evo2.utils import CONFIG_MAP
    from vortex.model.model import StripedHyena
    from vortex.model.tokenizer import CharLevelTokenizer
    from vortex.model.utils import dotdict, load_checkpoint

    spec = MODEL_SPECS[tag]
    cc = torch.cuda.get_device_capability(0)
    ckpt_path = hf_hub_download(repo_id=spec["hf_repo"], filename=spec["ckpt"])
    scales = read_te_scales_safe(ckpt_path)
    has_fp8_scales = len(scales) > 0
    use_mmaemu = has_fp8_scales and (cc[0] >= 12 or cc[0] < 9)
    print(f"[load:{tag}] cc={cc} | ckpt={ckpt_path} | fp8_scales={len(scales)} | use_mmaemu={use_mmaemu}", flush=True)

    config = dotdict(yaml.safe_load(pkgutil.get_data("evo2", CONFIG_MAP[spec["config_key"]])))
    if use_mmaemu or not has_fp8_scales:
        config.use_fp8_input_projections = False
    config.max_batch_size = max(int(getattr(config, "max_batch_size", 64)), 64)

    model = StripedHyena(config)
    load_checkpoint(model, ckpt_path)

    mmaemu_label = "none"
    if use_mmaemu:
        for i, sc in sorted(scales.items()):
            orig = model.blocks[i].projections
            model.blocks[i].projections = s6c.MmaemuProjection(orig.weight, sc, mode="mmaemu", profile="hopper-te")
            del orig
        torch.cuda.empty_cache()

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    s6c.enable_filter_cache(model.blocks)
    tokenizer = CharLevelTokenizer(512)

    loss0, acc0 = check_prompt0(model, tokenizer, device)
    print(f"[gate:{tag}] Prompt-0 reference (use_mmaemu={use_mmaemu}): loss={loss0:.4f}, acc={acc0:.2f}%", flush=True)

    # Auto-gated blk0_only fast Blackwell FP8 optimization (exact same parity gate as Evo 2 20B: ~3.9x faster!)
    if use_mmaemu and len(scales) > 1:
        loss_ref, acc_ref = loss0, acc0
        mmaemu_label = "all"
        for cand_label, cand_set in [("0", {0}), ("0,1,2", {0, 1, 2})]:
            for i in scales:
                model.blocks[i].projections.mode = "mmaemu" if i in cand_set else "native"
            l_c, a_c = check_prompt0(model, tokenizer, device)
            print(f"[gate:{tag}] Parity check mmaemu_blocks={cand_label}: loss={l_c:.4f} (d={l_c-loss_ref:+.4f}), acc={a_c:.2f}%", flush=True)
            if abs(l_c - loss_ref) <= 0.015 and a_c >= acc_ref - 0.5:
                loss0, acc0, mmaemu_label = l_c, a_c, cand_label
                print(f"[gate:{tag}] LOCKED fast mmaemu_blocks={cand_label} (passes parity gate!)", flush=True)
                break
        else:
            for i in scales:
                model.blocks[i].projections.mode = "mmaemu"
            print(f"[gate:{tag}] Keeping full mmaemu_blocks=all for strict parity", flush=True)

    # If native failed and fp8 scales exist, switch to mmaemu automatically!
    if (loss0 > spec["max_loss_gate"] or acc0 < spec["min_acc_gate"]) and has_fp8_scales and not use_mmaemu:
        print(f"[gate:{tag}] Native failed gate, switching to mmaemu...", flush=True)
        for i, sc in sorted(scales.items()):
            orig = model.blocks[i].projections
            model.blocks[i].projections = s6c.MmaemuProjection(orig.weight, sc, mode="mmaemu", profile="hopper-te")
            del orig
        torch.cuda.empty_cache()
        loss0, acc0 = check_prompt0(model, tokenizer, device)
        use_mmaemu = True
        mmaemu_label = "all"
        print(f"[gate:{tag}] Retry mmaemu Prompt-0: loss={loss0:.4f}, acc={acc0:.2f}%", flush=True)

    if loss0 > spec["max_loss_gate"] or acc0 < spec["min_acc_gate"]:
        raise RuntimeError(f"BACKBONE GATE FAILED for {tag}: loss={loss0:.4f}, acc={acc0:.2f}%")

    # Verify batching works cleanly (B=2)
    with torch.inference_mode():
        t2 = torch.tensor([tokenizer.tokenize("ACGT" * 64)] * 2, dtype=torch.long, device=device)
        lg2, _ = model(t2)
        assert lg2.shape[0] == 2, f"Batch shape mismatch: {lg2.shape}"
        del t2, lg2

    return model, tokenizer, mmaemu_label, {"loss0": loss0, "acc0": acc0, "n_blocks": len(model.blocks), "d_model": int(config.hidden_size)}


@torch.inference_mode()
def score_sealed_tg_raw_llr(model, tokenizer, tg_df: pd.DataFrame, even_fastas: dict, out_tsv: Path, device: torch.device, batch_pairs: int = 8):
    """Score exact bidirectional raw backbone log-likelihood ratio (LLR & absLLR) on Sealed TraitGym 4,200."""
    if out_tsv.exists():
        print(f"[llr] Exists, skipping: {out_tsv.name}", flush=True)
        return
    t0 = time.time()
    N = len(tg_df)
    win_len = 2049
    half = win_len // 2
    llr_out = np.zeros(N, dtype=np.float32)
    abs_llr_out = np.zeros(N, dtype=np.float32)

    for i0 in range(0, N, batch_pairs):
        i1 = min(i0 + batch_pairs, N)
        B = i1 - i0
        f_r, f_a, r_r, r_a = [], [], [], []
        for idx in range(i0, i1):
            ch = "chr" + str(tg_df["chrom"].iloc[idx]).replace("chr", "")
            p0 = int(tg_df["pos"].iloc[idx]) - 1
            ref_b = str(tg_df["ref"].iloc[idx]).upper()
            alt_b = str(tg_df["alt"].iloc[idx]).upper()
            seq_r = even_fastas[ch][p0 - half : p0 + half + 1].upper()
            if seq_r[half] != ref_b:
                seq_r = seq_r[:half] + ref_b + seq_r[half + 1 :]
            seq_a = seq_r[:half] + alt_b + seq_r[half + 1 :]
            f_r.append(seq_r); f_a.append(seq_a)
            r_r.append(s6c.revcomp(seq_r)); r_a.append(s6c.revcomp(seq_a))
        seqs = f_r + f_a + r_r + r_a
        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        logits, _ = model(ids)  # [4B, L, V]
        # Exact sequence log-likelihood difference over causal downstream [half .. L-1] (identical to full seq diff!)
        logp = F.log_softmax(logits[:, half - 1 : -1, :].float(), dim=-1)
        tgt = ids[:, half:]
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # [4B]
        llr_fwd = (tok_lp[B : 2 * B] - tok_lp[0:B]).cpu().numpy()
        llr_rev = (tok_lp[3 * B : 4 * B] - tok_lp[2 * B : 3 * B]).cpu().numpy()
        llr = 0.5 * (llr_fwd + llr_rev)
        llr_out[i0:i1] = llr
        abs_llr_out[i0:i1] = np.abs(llr)
        if (i0 // batch_pairs) % 50 == 0 or i1 == N:
            print(f"  [llr] {i1}/{N} ({time.time()-t0:.1f}s)", flush=True)

    pd.DataFrame({"var_uid": tg_df["var_uid"].values, "raw_llr": llr_out, "raw_abs_llr": abs_llr_out}).to_csv(out_tsv, sep="\t", index=False)
    print(f"[llr] Saved {out_tsv.name} in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def run_odd_layer_pilot(model, tokenizer, cand_blocks: list, bundle_dir: Path, out_json: Path, device: torch.device, bs: int = 8):
    """Strictly odd-chromosome conservation-geometry pilot on odd_ref_512 (zero even-chr data!)."""
    if out_json.exists():
        res = json.loads(out_json.read_text())
        print(f"[pilot] Restored existing pilot: best_block={res['best_block']} (auroc={res['best_auroc']:.4f})", flush=True)
        return res

    print(f"\n=== PHASE 2: ODD-CHR LAYER PILOT across blocks {cand_blocks} ===", flush=True)
    t0 = time.time()
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]  # (512, 2049)
    records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
    # Subsample 256 odd-chr windows (split 128 train / 128 val by window index, 32 tokens/window = 8,192 tokens)
    rng = np.random.default_rng(2026)
    sel_wins = np.arange(0, len(records), 2)  # 256 balanced odd-chr windows
    pos_per_win = np.linspace(128, 1984, 32, dtype=int)

    feats_by_blk = {b: [] for b in cand_blocks}
    y_ph, w_id = [], []
    max_b = max(cand_blocks)

    for i0 in range(0, len(sel_wins), bs):
        w_batch = sel_wins[i0 : i0 + bs]
        seqs = [records[w]["sequence"].upper() for w in w_batch]
        ids = torch.tensor([tokenizer.tokenize(s) for s in seqs], dtype=torch.long, device=device)
        x = model.embedding_layer(ids)
        for bi_blk in range(max_b + 1):
            x, _ = model.blocks[bi_blk](x, inference_params=None, padding_mask=None)
            if bi_blk in feats_by_blk:
                feats_by_blk[bi_blk].append(x[:, pos_per_win, :].float().cpu().numpy().reshape(-1, x.shape[-1]))
        for wi in w_batch:
            y_ph.append(phylop_all[wi, pos_per_win])
            w_id.append(np.full(len(pos_per_win), wi, dtype=np.int32))
        del ids, x

    y_ph = np.concatenate(y_ph)
    w_id = np.concatenate(w_id)
    ok = np.isfinite(y_ph) & ((y_ph > 1.0) | (y_ph <= 0.0))
    y_bin = (y_ph[ok] > 1.0).astype(int)
    # Odd-window vs even-window split (window-disjoint!)
    tr = (w_id[ok] % 4 == 0)
    va = ~tr

    scores = {}
    for b in cand_blocks:
        X = np.concatenate(feats_by_blk[b], axis=0)[ok]
        mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0) + 1e-6
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        clf = RidgeClassifier(alpha=1e4)
        clf.fit(Xtr, y_bin[tr])
        au = float(roc_auc_score(y_bin[va], clf.decision_function(Xva)))
        scores[str(b)] = round(au, 5)
        print(f"  [pilot] block.{b:2d}: odd-chr phyloP>1 vs <=0 AUROC = {au:.4f}", flush=True)

    best_b = max(cand_blocks, key=lambda b: scores[str(b)])
    out = {"cand_blocks": cand_blocks, "odd_auroc_by_block": scores, "best_block": int(best_b), "best_auroc": scores[str(best_b)], "elapsed_s": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[pilot] Selected target_block={best_b} (odd-chr AUROC={out['best_auroc']:.4f}) in {out['elapsed_s']}s", flush=True)
    return out


def train_matched_sae(model, tokenizer, tag: str, target_block: int, mmaemu_blocks: str, odd_seqs: dict,
                      out_dir: Path, gcs_model_prefix: str, device: torch.device,
                      extract_bs: int = 8, total_unique_tokens: int = 61_000_000, d_hidden: int = 65536):
    """Bit-identical FrontierBatchTopKSAE training to step6c (65K features, k=64, 61M unique odd-chr tokens)."""
    final_infer = out_dir / f"sae_{tag}_b{target_block}_61M_infer.pt"
    gcs_final = f"{gcs_model_prefix}/{final_infer.name}"
    if final_infer.exists():
        print(f"[sae:{tag}] Final SAE already local: {final_infer.name}", flush=True)
        return final_infer
    if gcs_exists(gcs_final):
        print(f"[sae:{tag}] Restoring completed SAE from GCS: {gcs_final}", flush=True)
        gcs_cp(gcs_final, str(final_infer))
        return final_infer

    print(f"\n=== PHASE 3: TRAINING MATCHED 65K 61M-TOKEN SAE FOR {tag} (blocks.{target_block}) ===", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    win_len = 2048
    warmup_strip = 64
    buffer_tokens = 1_000_000
    epochs_per_buffer = 2
    sae_batch_size = 4096
    save_every = 10_000_000
    lr_max, lr_min = 3e-4, 3e-5

    corpus = s6c.OddRepeatBalancedCorpus(odd_seqs, win_len=win_len, seed=2026)
    val_seqs = corpus.get_fixed_val_windows(128)
    val_chunks = []
    for i in range(0, len(val_seqs), extract_bs):
        batch = val_seqs[i : i + extract_bs]
        toks = torch.tensor([tokenizer.tokenize(s) for s in batch], dtype=torch.long, device=device)
        h = s6c.extract_batch_activations(model, toks, target_block, "", warmup_strip)
        val_chunks.append(h.cpu())
        del toks, h
    val_acts = torch.cat(val_chunks, dim=0)
    del val_chunks
    d_in = int(val_acts.shape[-1])
    mean_l2 = float(val_acts[:32768].float().norm(dim=-1).mean().item())
    act_scale = float(math.sqrt(d_in) / (mean_l2 + 1e-12))
    print(f"[sae:{tag}] val_acts={tuple(val_acts.shape)}, mean_l2={mean_l2:.3f}, act_scale={act_scale:.5f}", flush=True)

    sae = s6c.FrontierBatchTopKSAE(d_in=d_in, d_hidden=d_hidden, k=64, k_aux=512, act_scale=act_scale, tied=False).to(device)
    with torch.no_grad():
        sae.b_dec.copy_((val_acts[:32768].float().mean(dim=0) * act_scale).to(device))
    opt = torch.optim.Adam(sae.parameters(), lr=lr_max, betas=(0.9, 0.999), eps=6.25e-10, fused=True)

    total_seen_target = total_unique_tokens * epochs_per_buffer
    total_steps = max(1, total_seen_target // sae_batch_size)
    warmup_steps = max(100, int(0.02 * total_steps))

    step, unique_tokens, seen_tokens = 0, 0, 0
    next_save = save_every

    # Check GCS resume state for Spot preemption recovery!
    resume_path = out_dir / "sae_resume_latest.pt"
    gcs_resume = f"{gcs_model_prefix}/sae_resume_latest.pt"
    if not resume_path.exists() and gcs_exists(gcs_resume):
        print(f"[sae:{tag}] Restoring Spot resume checkpoint from {gcs_resume}...", flush=True)
        gcs_cp(gcs_resume, str(resume_path))
    if resume_path.exists():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        sae.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        unique_tokens = int(ck["unique_tokens"])
        seen_tokens = int(ck["seen_tokens"])
        next_save = ((unique_tokens // save_every) + 1) * save_every
        corpus.rng = np.random.default_rng(2026 + step)
        print(f"[sae:{tag}] Resumed at step={step:,}, unique={unique_tokens/1e6:.2f}M", flush=True)
        del ck

    def _save_state(is_final: bool = False):
        infer_state = {
            "d_in": sae.d_in, "d_hidden": sae.d_hidden, "k": sae.k, "tied": sae.tied,
            "target_block": target_block, "hook_sub": "", "mmaemu_blocks": mmaemu_blocks,
            "unique_tokens": unique_tokens, "seen_tokens": seen_tokens, "step": step,
            "act_scale": float(sae.act_scale.item()), "theta": float(sae.theta.item()),
            "W_dec": sae.W_dec.detach().to(torch.bfloat16).cpu(),
            "W_enc": sae.W_enc.detach().to(torch.bfloat16).cpu(),
            "b_enc": sae.b_enc.detach().float().cpu(),
            "b_dec": sae.b_dec.detach().float().cpu(),
        }
        if is_final:
            tmp = final_infer.with_suffix(".pt.tmp")
            torch.save(infer_state, tmp)
            tmp.rename(final_infer)
            gcs_cp(str(final_infer), gcs_final)
            print(f"[sae:{tag}] Uploaded FINAL SAE to {gcs_final}", flush=True)
        else:
            tmp = resume_path.with_suffix(".pt.tmp")
            torch.save({"model": sae.state_dict(), "opt": opt.state_dict(), "step": step, "unique_tokens": unique_tokens, "seen_tokens": seen_tokens}, tmp)
            tmp.rename(resume_path)
            gcs_cp(str(resume_path), gcs_resume)
            print(f"[sae:{tag}] Uploaded resume state ({unique_tokens/1e6:.1f}M) to GCS", flush=True)

    t_start = time.time()
    buf_idx = 0
    while unique_tokens < total_unique_tokens:
        buf_idx += 1
        t_ext = time.time()
        n_wins_buf = max(extract_bs, (buffer_tokens // (win_len - warmup_strip)) + 1)
        seqs = corpus.sample_train_batch(n_wins_buf)
        chunks = []
        for i in range(0, len(seqs), extract_bs):
            sub_s = seqs[i : i + extract_bs]
            toks = torch.tensor([tokenizer.tokenize(s) for s in sub_s], dtype=torch.long, device=device)
            h = s6c.extract_batch_activations(model, toks, target_block, "", warmup_strip)
            chunks.append(h.cpu())
            del toks, h
        buf = torch.cat(chunks, dim=0)
        del chunks
        n_buf = int(buf.shape[0])
        unique_tokens += n_buf
        dt_ext = time.time() - t_ext

        t_tr = time.time()
        last_m = {}
        for _ in range(epochs_per_buffer):
            perm = torch.randperm(n_buf)
            for b0 in range(0, n_buf - sae_batch_size + 1, sae_batch_size):
                step += 1
                seen_tokens += sae_batch_size
                if step <= warmup_steps:
                    lr = lr_max * (step / warmup_steps)
                else:
                    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                xb = buf[perm[b0 : b0 + sae_batch_size]].to(device, non_blocking=True)
                is_last = (b0 + sae_batch_size > n_buf - sae_batch_size)
                opt.zero_grad(set_to_none=True)
                loss, st = sae.forward_train(xb, return_stats=is_last)
                loss.backward()
                sae.normalize_decoder_and_project_grad()
                torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
                opt.step()
                sae.renormalize_decoder()
                if is_last and st is not None:
                    last_m = st
        dt_tr = time.time() - t_tr
        del buf

        if buf_idx % 5 == 0 or unique_tokens >= total_unique_tokens:
            val_m = sae.eval_batch(val_acts[:8192].to(device))
            print(
                f"  [sae:{tag}] buf={buf_idx:2d} | uniq={unique_tokens/1e6:5.2f}M/{total_unique_tokens/1e6:.0f}M | "
                f"val_R2={val_m['val_var_exp_jumprelu']:.4f} | L0={val_m['val_l0_jumprelu']:.1f} | dead={last_m.get('dead_pct',0):.1f}% | "
                f"ext={dt_ext:.1f}s tr={dt_tr:.1f}s | elapsed={(time.time()-t_start)/60:.1f}m",
                flush=True,
            )

        if unique_tokens >= next_save and unique_tokens < total_unique_tokens:
            _save_state(is_final=False)
            next_save += save_every

    _save_state(is_final=True)
    if resume_path.exists():
        resume_path.unlink()
    del sae, opt, val_acts
    gc.collect()
    torch.cuda.empty_cache()
    return final_infer


def fit_frozen_odd_weights(out_dir: Path):
    """Exact bit-identical odd-chromosome weights to FROZEN_SCALING_PREREG.json & Step 7B/8C/8D!"""
    st1 = np.load(out_dir / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    st2 = np.load(out_dir / "stage2_20b_odd_dhs_12k_atlas.npz", allow_pickle=True)
    st3_npz = np.load(out_dir / "stage3_20b_odd_2952_sparse.npz", allow_pickle=True)
    st3_meta = pd.read_csv(out_dir / "stage3_20b_odd_2952_sparse.tsv", sep="\t")
    from scipy import sparse

    def _csr(pfx):
        return sparse.csr_matrix((st3_npz[f"{pfx}_data"], st3_npz[f"{pfx}_indices"], st3_npz[f"{pfx}_indptr"]), shape=tuple(st3_npz["shape"]))

    cnt = st1["feat_cnt"].astype(np.float64)
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_eb = (ph_cnt / (ph_cnt + 50.0)) * np.where(
        ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0
    )
    m_com = (st3_meta["role"] == "common_af05").values
    A_com = (_csr("loss_w64") + _csr("gain_w64"))[m_com]
    df_com = np.asarray((A_com > 0.1).sum(axis=0)).ravel().astype(np.float64)
    idf_64 = np.log((float(m_com.sum()) + 5.0) / (df_com + 5.0))
    odd_med_u = float(np.median(np.asarray(A_com.sum(axis=1)).ravel()))

    n_org = st2["n_org_valid"].astype(np.float64)
    n_bg = float(st2["n_bg_valid"])
    org_mean = st2["feat_org_sum"].astype(np.float64) / np.maximum(n_org[None, :], 1.0)
    bg_mean = st2["feat_bg_sum"].astype(np.float64) / max(n_bg, 1.0)
    dhs_fc = (org_mean.mean(axis=1) + 0.02) / (bg_mean + 0.02)
    w_dhs_enr = np.maximum(np.log(dhs_fc), 0.0)

    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr_s = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    dom_strat = enr_s.argmax(axis=1)
    cds_dom = (dom_strat == 0).astype(np.float64)
    enh_prom_ctcf = np.isin(dom_strat, [1, 3, 7]).astype(np.float64)
    reg_dom = np.isin(dom_strat, [1, 2, 3, 7]).astype(np.float64)
    cds_lt15 = (enr_s[:, 0] < 1.5).astype(np.float64)
    w_ph03 = (ph_eb > 0.3).astype(np.float64)

    return {
        "odd_med_u": odd_med_u,
        "w_cds_ph03": (w_ph03 * cds_dom).astype(np.float32),
        "w_nc_dhs": (w_dhs_enr * np.maximum(ph_eb, 0.0) * cds_lt15).astype(np.float32),
        "w_nc_enh": (w_ph03 * enh_prom_ctcf).astype(np.float32),
        "w_nc_reg": (w_ph03 * reg_dom).astype(np.float32),
        "w_ph03": w_ph03.astype(np.float32),
        "w_idf_ph_pos": (idf_64 * np.maximum(ph_eb, 0.0)).astype(np.float32),
        "w_ph_neg": np.maximum(-ph_eb, 0.0).astype(np.float32),
    }


@torch.inference_mode()
def score_p500_chunked_fast(model, tokenizer, sae: s6e.InferJumpReLUSAE, wt: dict, u_snvs: pd.DataFrame,
                            even_fastas: dict, out_dir: Path, gcs_model_prefix: str, device: torch.device,
                            batch_pairs: int = 16, chunk_size: int = 2000):
    """Score ALL 21,715 prospective 494-locus SNVs cleanly in resumable 2,000-SNV chunks!
    Computes exact frozen odd-chr SAE scores + dense_l2_w64 on GPU (zero 300 MB CSR overhead!).
    """
    final_tsv = out_dir / "p500_scores.tsv"
    gcs_final = f"{gcs_model_prefix}/p500_scores.tsv"
    if final_tsv.exists():
        print(f"[p500] Exists locally: {final_tsv.name}", flush=True)
        return
    if gcs_exists(gcs_final):
        gcs_cp(gcs_final, str(final_tsv))
        return

    chunks_dir = out_dir / "p500_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    # Stack the 7 linear weight vectors into one [F, 7] GPU matrix for instant matmul!
    w_keys = ["w_cds_ph03", "w_nc_dhs", "w_nc_enh", "w_nc_reg", "w_ph03", "w_idf_ph_pos", "w_ph_neg"]
    W_mat = torch.tensor(np.column_stack([wt[k] for k in w_keys]), device=device, dtype=torch.float32)
    med_u = float(wt["odd_med_u"])

    win_len = 2049
    half = win_len // 2
    alt_lo, alt_hi = half, half + 65
    N = len(u_snvs)
    n_chunks = (N + chunk_size - 1) // chunk_size
    t_all = time.time()

    for ci in range(n_chunks):
        c_tsv = chunks_dir / f"chunk_{ci:04d}.tsv"
        gcs_c = f"{gcs_model_prefix}/p500_chunks/chunk_{ci:04d}.tsv"
        if not c_tsv.exists() and gcs_exists(gcs_c):
            gcs_cp(gcs_c, str(c_tsv))
        if c_tsv.exists():
            continue

        c0 = ci * chunk_size
        c1 = min(c0 + chunk_size, N)
        sub_df = u_snvs.iloc[c0:c1].reset_index(drop=True)
        M = len(sub_df)
        rows = []
        t_c = time.time()

        for i0 in range(0, M, batch_pairs):
            i1 = min(i0 + batch_pairs, M)
            B = i1 - i0
            f_r, f_a, r_r, r_a = [], [], [], []
            ref_ok = np.zeros(B, dtype=np.int8)
            for bi, idx in enumerate(range(i0, i1)):
                ch = "chr" + str(sub_df["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(sub_df["pos1"].iloc[idx]) - 1
                ref_b = str(sub_df["ref"].iloc[idx]).upper()
                alt_b = str(sub_df["alt"].iloc[idx]).upper()
                seq_r = even_fastas[ch][p0 - half : p0 + half + 1].upper()
                if seq_r[half] == ref_b:
                    ref_ok[bi] = 1
                else:
                    seq_r = seq_r[:half] + ref_b + seq_r[half + 1 :]
                seq_a = seq_r[:half] + alt_b + seq_r[half + 1 :]
                f_r.append(seq_r); f_a.append(seq_a)
                r_r.append(s6c.revcomp(seq_r)); r_a.append(s6c.revcomp(seq_a))

            all_seqs = f_r + f_a + r_r + r_a
            ids = torch.tensor([tokenizer.tokenize(s) for s in all_seqs], dtype=torch.long, device=device)
            h_all = s6e.forward_backbone_full(model, ids, sae.target_block, sae.hook_sub)

            a64_acc = torch.zeros((B, sae.d_hidden), device=device, dtype=torch.float32)
            dl2_64 = np.zeros(B, dtype=np.float32)
            l0_acc = np.zeros(B, dtype=np.float32)
            for r_off, a_off in [(0, B), (2 * B, 3 * B)]:
                h_ref = h_all[r_off : r_off + B, alt_lo:alt_hi, :]
                h_alt = h_all[a_off : a_off + B, alt_lo:alt_hi, :]
                dl2_64 += 0.5 * (h_alt.float() - h_ref.float()).norm(dim=-1).mean(dim=-1).cpu().numpy()
                zr = sae.encode(h_ref.reshape(-1, sae.d_in)).reshape(B, 65, sae.d_hidden)
                za = sae.encode(h_alt.reshape(-1, sae.d_in)).reshape(B, 65, sae.d_hidden)
                dz = za - zr
                a64_acc += 0.5 * dz.abs().sum(dim=1)
                l0_acc += 0.5 * (zr > 0).float().sum(dim=-1).mean(dim=-1).cpu().numpy()

            u64 = a64_acc.sum(dim=-1).cpu().numpy()
            proj = (a64_acc @ W_mat).cpu().numpy()  # [B, 7]
            for bi in range(B):
                u_i = float(u64[bi])
                denom = u_i + med_u
                rows.append({
                    "variant_id": str(sub_df["variant_id"].iloc[i0 + bi]),
                    "ref_match_hg38": int(ref_ok[bi]),
                    "sae_ref_l0": float(l0_acc[bi]),
                    "dense_l2_w64": float(np.log1p(max(float(dl2_64[bi]), 0.0))),
                    "u64": u_i,
                    "cds_ph03": float(proj[bi, 0] / denom),
                    "nc_dhs_phpos_cdsLT15": float(np.log1p(max(float(proj[bi, 1] / denom), 0.0))),
                    "nc_ph03_enhPromCTCF": float(proj[bi, 2] / denom),
                    "nc_ph03_regDom": float(proj[bi, 3] / denom),
                    "orig_ph03": float(proj[bi, 4] / denom),
                    "orig_m4_ratio": float(np.log((proj[bi, 5] + 0.05 * med_u) / (proj[bi, 6] + 0.05 * med_u))),
                })
        pd.DataFrame(rows).to_csv(c_tsv, sep="\t", index=False)
        gcs_cp(str(c_tsv), gcs_c)
        print(f"  [p500] chunk {ci+1}/{n_chunks} ({c1}/{N} SNVs) in {time.time()-t_c:.1f}s (total {(time.time()-t_all)/60:.1f}m)", flush=True)

    dfs = [pd.read_csv(chunks_dir / f"chunk_{ci:04d}.tsv", sep="\t") for ci in range(n_chunks)]
    df_all = pd.concat(dfs, ignore_index=True)
    assert len(df_all) == N
    df_all.to_csv(final_tsv, sep="\t", index=False)
    gcs_cp(str(final_tsv), gcs_final)
    print(f"[p500] Merged & uploaded {final_tsv.name} ({len(df_all):,} SNVs) to {gcs_final}", flush=True)


def run_one_model(tag: str, work_dir: Path, bucket_prefix: str, device: torch.device):
    gcs_model = f"{bucket_prefix}/{tag}"
    if gcs_exists(f"{gcs_model}/MODEL_DONE"):
        print(f"[skip] {tag} already has MODEL_DONE in GCS!", flush=True)
        return

    out_dir = work_dir / "out" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = work_dir / "step6e_bundle"
    spec = MODEL_SPECS[tag]

    print(f"\n================================================================", flush=True)
    print(f"[START MODEL] {tag} | {spec['hf_repo']}", flush=True)
    print(f"================================================================", flush=True)

    # Ensure odd + even hg38 FASTAs cached locally (shared across all models!)
    odd_fastas = s6c.ensure_odd_hg38_fastas(work_dir / "hg38_odd")
    even_fastas = s6e.load_chrom_fastas(s6e.EVEN_CHROMS, work_dir / "hg38_even")
    all_fastas = {**odd_fastas, **even_fastas}

    # Phase 0: Load full backbone + gate
    model, tokenizer, mmaemu_blocks, gate_info = load_full_evo2(tag, device)

    # Phase 1: Sealed TraitGym 4,200 raw LLR (before truncating; skip if official TraitGym score already local!)
    tg_df = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
    llr_tsv = out_dir / "sealed_tg_raw_llr.tsv"
    if spec.get("skip_raw_llr", False):
        print(f"[llr] Skipping redundant Phase 1 raw LLR for {tag} (official TraitGym absLLR already local!)", flush=True)
    else:
        if not llr_tsv.exists() and gcs_exists(f"{gcs_model}/sealed_tg_raw_llr.tsv"):
            gcs_cp(f"{gcs_model}/sealed_tg_raw_llr.tsv", str(llr_tsv))
        score_sealed_tg_raw_llr(model, tokenizer, tg_df, even_fastas, llr_tsv, device, batch_pairs=spec["llr_bs"])
        gcs_cp(str(llr_tsv), f"{gcs_model}/sealed_tg_raw_llr.tsv")

    # Phase 2: Odd-chr-only layer selection pilot
    pilot_json = out_dir / "odd_layer_pilot.json"
    if not pilot_json.exists() and gcs_exists(f"{gcs_model}/odd_layer_pilot.json"):
        gcs_cp(f"{gcs_model}/odd_layer_pilot.json", str(pilot_json))
    pilot = run_odd_layer_pilot(model, tokenizer, spec["cand_blocks"], bundle_dir, pilot_json, device, bs=spec["extract_bs"])
    pilot["gate_info"] = gate_info
    pilot["mmaemu_blocks"] = mmaemu_blocks
    pilot_json.write_text(json.dumps(pilot, indent=2))
    gcs_cp(str(pilot_json), f"{gcs_model}/odd_layer_pilot.json")
    target_block = int(pilot["best_block"])

    # Truncate backbone to target_block!
    model.blocks = nn.ModuleList(list(model.blocks)[: target_block + 1])
    if hasattr(model, "norm") and model.norm is not None:
        del model.norm
        model.norm = None
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 3: Train matched 65K 61M-token SAE (with Spot resume!)
    sae_ckpt = train_matched_sae(
        model, tokenizer, tag, target_block, mmaemu_blocks, odd_fastas,
        out_dir, gcs_model, device, extract_bs=spec["extract_bs"],
        total_unique_tokens=61_000_000, d_hidden=65536,
    )
    sae = s6e.InferJumpReLUSAE(sae_ckpt, device)

    # Phase 4: Build Stage 1-3 odd-chr atlases (bit-identical to 20B!)
    for fname in ["stage1_20b_odd_cons_motif_atlas.npz", "stage2_20b_odd_dhs_12k_atlas.npz",
                  "stage3_20b_odd_2952_sparse.npz", "stage3_20b_odd_2952_sparse.tsv"]:
        if not (out_dir / fname).exists() and gcs_exists(f"{gcs_model}/{fname}"):
            gcs_cp(f"{gcs_model}/{fname}", str(out_dir / fname))

    s6e.run_stage1_odd_cons_motif(model, tokenizer, sae, bundle_dir, out_dir, device)
    gcs_cp(str(out_dir / "stage1_20b_odd_cons_motif_atlas.npz"), f"{gcs_model}/stage1_20b_odd_cons_motif_atlas.npz")

    s6e.run_stage2_odd_dhs_12k(model, tokenizer, sae, odd_fastas, bundle_dir, out_dir, device)
    gcs_cp(str(out_dir / "stage2_20b_odd_dhs_12k_atlas.npz"), f"{gcs_model}/stage2_20b_odd_dhs_12k_atlas.npz")

    df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
    s6e.score_variant_set(
        "stage3_odd_2952", df_odd, "pos1", all_fastas, model, tokenizer, sae,
        out_dir / "stage3_20b_odd_2952_sparse", device, win_len=2049, batch_pairs=spec["score_bs"], bidirectional=True,
    )
    gcs_cp(str(out_dir / "stage3_20b_odd_2952_sparse.npz"), f"{gcs_model}/stage3_20b_odd_2952_sparse.npz")
    gcs_cp(str(out_dir / "stage3_20b_odd_2952_sparse.tsv"), f"{gcs_model}/stage3_20b_odd_2952_sparse.tsv")

    # Fit frozen odd-chr weights
    wt = fit_frozen_odd_weights(out_dir)

    # Phase 5A: Score Sealed TraitGym 4,200 (full sparse CSR + TSV)
    for ext in [".npz", ".tsv"]:
        fn = f"stage6_sealed_tg_4200_sparse{ext}"
        if not (out_dir / fn).exists() and gcs_exists(f"{gcs_model}/{fn}"):
            gcs_cp(f"{gcs_model}/{fn}", str(out_dir / fn))
    s6e.score_variant_set(
        "stage6_sealed_tg_4200", tg_df, "pos", all_fastas, model, tokenizer, sae,
        out_dir / "stage6_sealed_tg_4200_sparse", device, win_len=2049, batch_pairs=spec["score_bs"], bidirectional=True,
    )
    gcs_cp(str(out_dir / "stage6_sealed_tg_4200_sparse.npz"), f"{gcs_model}/stage6_sealed_tg_4200_sparse.npz")
    gcs_cp(str(out_dir / "stage6_sealed_tg_4200_sparse.tsv"), f"{gcs_model}/stage6_sealed_tg_4200_sparse.tsv")

    # Phase 5B: Score ALL 21,715 prospective 494-locus SNVs (resumable chunks!)
    p500_snvs = pd.read_csv(work_dir / "prospective500_snvs_annotated.tsv", sep="\t")
    u_snvs = p500_snvs[["variant_id", "chrom", "pos1", "ref", "alt"]].drop_duplicates("variant_id").reset_index(drop=True)
    score_p500_chunked_fast(
        model, tokenizer, sae, wt, u_snvs, even_fastas, out_dir, gcs_model,
        device, batch_pairs=spec["score_bs"], chunk_size=2000,
    )

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE {tag} block={target_block} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_model}/MODEL_DONE")
    print(f"[DONE MODEL] {tag} -> uploaded MODEL_DONE to {gcs_model}", flush=True)

    # Free GPU + HF cache disk space cleanly before next model
    del model, sae
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, required=True)
    ap.add_argument("--models", type=str, default="evo2_1b_base,evo2_7b_base,evo2_7b")
    args = ap.parse_args()

    device = torch.device("cuda")
    work_dir = Path(args.work_dir)
    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        run_one_model(tag, work_dir, args.bucket_prefix, device)


if __name__ == "__main__":
    main()
