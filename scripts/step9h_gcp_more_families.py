"""Step 9H (GCP GPU): Additional DNA-LM Families for Model-Agnostic Compute-Performance Scaling.

Family 3 — Causal 6-mer Llama Decoder (Multi-Species Eukaryotes, 386B bp x 6 epochs = 386B tokens):
  - generator_1.2b: GenerTeam/GENERator-eukaryote-1.2b-base (~2.78e21 FLOPs, matches NT-v2 500M!)
  - generator_3b:   GenerTeam/GENERator-eukaryote-3b-base   (~6.95e21 FLOPs, matches Evo 2 1B_base!)

Family 4 — Single-Species Human-Only Causal 1-bp Hyena Control (hg38 only, 0 evolutionary diversity):
  - hyenadna_large_1m:    LongSafari/hyenadna-large-1m-seqlen-hf    (L=8, d=256, ~6.6M params)
  - hyenadna_medium_160k: LongSafari/hyenadna-medium-160k-seqlen-hf (L=8, d=256, ~6.6M params)

Every model follows the EXACT same zero-leakage SUTTON protocol as Steps 9A & 9B:
  Phase 1: Zero-shot raw causal bidirectional `absLLR` on Sealed TraitGym (4,200 SNVs).
  Phase 2: Strictly odd-chromosome conservation-geometry layer pilot on `odd_ref_512`.
  Phase 3: Matched 16K `FrontierBatchTopKSAE` trained on 61M bp of unique odd-chr human DNA.
  Phase 4: Odd-chromosome Stage 1 (odd_ref_512), Stage 2 (odd_dhs_12k), Stage 3 (odd_2952) atlases.
  Phase 5: Score ALL 4,200 Sealed TraitGym SNVs + ALL 21,715 prospective 494-locus SNVs (SUTTON + dense_l2_w64).
"""

import argparse
import gc
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
import transformers.modeling_utils as _tmu
from transformers import AutoModelForCausalLM, AutoTokenizer

# Patch safetensors metadata=None compatibility under transformers==4.46.3 (needed for Carbon-500M/3B/8B)
_orig_safe_open = _tmu.safe_open


class _SafeOpenMetaWrapper:
    def __init__(self, f):
        self._f = f

    def __enter__(self):
        self._ctx = self._f.__enter__()
        return self

    def __exit__(self, *a):
        return self._f.__exit__(*a)

    def metadata(self):
        return self._ctx.metadata() or {"format": "pt"}

    def __getattr__(self, k):
        return getattr(self._ctx, k)


_tmu.safe_open = lambda *a, **kw: _SafeOpenMetaWrapper(_orig_safe_open(*a, **kw))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c
import step6e_colab_score_20b_sae as s6e

FAMILY_SPECS = {
    "carbon_500m": {
        "hf_repo": "HuggingFaceBio/Carbon-500M",
        "mode": "kmer6_causal",
        "seq_prefix": "<dna>",
        "add_special_tokens": False,
        "dtype": "bf16",
        "cand_layers": [14, 17, 20, 22, 24, 26],
        "bs": 32,
        "score_bs": 24,
        "llr_bs": 8,
        "d_hidden": 16384,
        "k": 64,
        "unique_tokens": 10_200_000,  # 10.2M 6-mers = 61.2M bp
        "epochs_per_buf": 3,
        "buf_tokens": 600_000,
    },
    "carbon_3b": {
        "hf_repo": "HuggingFaceBio/Carbon-3B",
        "mode": "kmer6_causal",
        "seq_prefix": "<dna>",
        "add_special_tokens": False,
        "dtype": "bf16",
        "cand_layers": [15, 18, 21, 23, 25, 27],
        "bs": 16,
        "score_bs": 12,
        "llr_bs": 6,
        "d_hidden": 16384,
        "k": 64,
        "unique_tokens": 10_200_000,  # 10.2M 6-mers = 61.2M bp
        "epochs_per_buf": 3,
        "buf_tokens": 600_000,
    },
    "carbon_8b": {
        "hf_repo": "HuggingFaceBio/Carbon-8B",
        "mode": "kmer6_causal",
        "seq_prefix": "<dna>",
        "add_special_tokens": False,
        "dtype": "bf16",
        "cand_layers": [16, 19, 22, 24, 26, 28, 30],
        "bs": 12,
        "score_bs": 8,
        "llr_bs": 4,
        "d_hidden": 16384,
        "k": 64,
        "unique_tokens": 10_200_000,  # 10.2M 6-mers = 61.2M bp
        "epochs_per_buf": 3,
        "buf_tokens": 600_000,
    },
    "generator_1.2b": {
        "hf_repo": "GenerTeam/GENERator-eukaryote-1.2b-base",
        "mode": "kmer6_causal",
        "seq_prefix": "",
        "add_special_tokens": True,
        "dtype": "bf16",
        "cand_layers": [13, 16, 18, 20, 22, 24],
        "bs": 24,
        "score_bs": 16,
        "llr_bs": 12,
        "d_hidden": 16384,
        "k": 64,
        "unique_tokens": 10_200_000,  # 10.2M 6-mers = 61.2M bp
        "epochs_per_buf": 3,
        "buf_tokens": 600_000,
    },
    "generator_3b": {
        "hf_repo": "GenerTeam/GENERator-eukaryote-3b-base",
        "mode": "kmer6_causal",
        "seq_prefix": "",
        "add_special_tokens": True,
        "dtype": "bf16",
        "cand_layers": [15, 18, 21, 23, 25, 27],
        "bs": 16,
        "score_bs": 12,
        "llr_bs": 8,
        "d_hidden": 16384,
        "k": 64,
        "unique_tokens": 10_200_000,  # 10.2M 6-mers = 61.2M bp
        "epochs_per_buf": 3,
        "buf_tokens": 600_000,
    },
    "hyenadna_large_1m": {
        "hf_repo": "LongSafari/hyenadna-large-1m-seqlen-hf",
        "mode": "bp1_causal",
        "seq_prefix": "",
        "add_special_tokens": False,
        "dtype": "fp32",
        "cand_layers": [4, 5, 6, 7, 8],
        "bs": 64,
        "score_bs": 32,
        "llr_bs": 32,
        "d_hidden": 16384,
        "k": 32,  # k/d_in = 32/256 = 0.125 (matches NT-v2 50M 64/512)
        "unique_tokens": 61_000_000,  # 61M 1-bp tokens = 61M bp!
        "epochs_per_buf": 2,
        "buf_tokens": 2_000_000,
    },
    "hyenadna_medium_160k": {
        "hf_repo": "LongSafari/hyenadna-medium-160k-seqlen-hf",
        "mode": "bp1_causal",
        "seq_prefix": "",
        "add_special_tokens": False,
        "dtype": "fp32",
        "cand_layers": [4, 5, 6, 7, 8],
        "bs": 64,
        "score_bs": 32,
        "llr_bs": 32,
        "d_hidden": 16384,
        "k": 32,
        "unique_tokens": 61_000_000,
        "epochs_per_buf": 2,
        "buf_tokens": 2_000_000,
    },
}

_NON_ACGT = re.compile(r"[^ACGT]")


def sanitize_acgt(seq: str) -> str:
    return _NON_ACGT.sub("A", seq.upper())


def gcs_exists(uri: str) -> bool:
    if not uri:
        return False
    return subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def gcs_cp(src: str, dst: str, quiet: bool = True) -> bool:
    cmd = ["gcloud", "storage", "cp", src, dst]
    if quiet:
        cmd.append("--quiet")
    return subprocess.run(cmd).returncode == 0


def tokenize_batch(tokenizer, seqs: list, spec: dict, expected_units: int, device: torch.device):
    """Tokenize fixed-length DNA batch and return (ids [B, T], bos_off in {0, 1})."""
    prefix = spec.get("seq_prefix", "")
    add_sp = bool(spec.get("add_special_tokens", False))
    inp = [prefix + s for s in seqs] if prefix else seqs
    enc = tokenizer(inp, add_special_tokens=add_sp, return_tensors="pt", padding=False)
    ids = enc["input_ids"]
    if spec["mode"] == "kmer6_causal":
        bos_off = int(ids.shape[1]) - expected_units
        assert bos_off in (0, 1), f"Unexpected 6-mer token length {ids.shape[1]} for {expected_units} units (prefix={prefix!r})"
        return ids.to(device, non_blocking=True), bos_off
    else:
        assert ids.shape[1] == expected_units, f"Expected {expected_units} 1-bp tokens, got {ids.shape}"
        return ids.to(device, non_blocking=True), 0


@torch.inference_mode()
def forward_hidden_layer(model, ids: torch.Tensor, target_layer: int, mode: str, dtype_str: str) -> torch.Tensor:
    """Return [B, T, d] hidden state at 1-indexed layer `target_layer`."""
    if mode == "kmer6_causal":
        base = getattr(model, "model", model.base_model)
    else:
        base = getattr(model, "hyena", model.base_model)
    if dtype_str == "bf16":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = base(ids, output_hidden_states=True, return_dict=True)
    else:
        out = base(ids, output_hidden_states=True, return_dict=True)
    return out.hidden_states[target_layer].contiguous()


@torch.inference_mode()
def forward_all_hidden_states(model, ids: torch.Tensor, mode: str, dtype_str: str):
    if mode == "kmer6_causal":
        base = getattr(model, "model", model.base_model)
    else:
        base = getattr(model, "hyena", model.base_model)
    if dtype_str == "bf16":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return base(ids, output_hidden_states=True, return_dict=True).hidden_states
    else:
        return base(ids, output_hidden_states=True, return_dict=True).hidden_states


@torch.inference_mode()
def seq_logprob(model, ids: torch.Tensor, dtype_str: str) -> torch.Tensor:
    """Exact total causal log-likelihood sum_{t=0..T-2} log P(x_{t+1} | x_{<=t}) per sequence [B].
    Uses fused cross_entropy to stay memory-lean even for 156K-vocab hybrid models like Carbon-8B!
    """
    B, T = ids.shape
    if dtype_str == "bf16":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids).logits[:, :-1, :].float()
    else:
        logits = model(ids).logits[:, :-1, :].float()
    targets = ids[:, 1:].contiguous()
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(B, T - 1)
    return -nll.sum(dim=-1)


@torch.inference_mode()
def score_sealed_tg_causal_llr(model, tokenizer, spec: dict, tg_df: pd.DataFrame, even_fastas: dict, out_tsv: Path, device: torch.device):
    if out_tsv.exists():
        print(f"[llr] Exists, skipping: {out_tsv.name}", flush=True)
        return
    t0 = time.time()
    mode = spec["mode"]
    dtype_str = spec["dtype"]
    bs = spec["llr_bs"]
    N = len(tg_df)
    llr_acc = np.zeros(N, dtype=np.float32)

    if mode == "kmer6_causal":
        win_bp, exp_units, phases = 2046, 341, (0, 3)
    else:
        win_bp, exp_units, phases = 2049, 2049, (0,)

    for phase in phases:
        half_l = (1020 + phase) if mode == "kmer6_causal" else 1024
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            B = i1 - i0
            f_r, f_a, r_r, r_a = [], [], [], []
            for idx in range(i0, i1):
                ch = "chr" + str(tg_df["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(tg_df["pos"].iloc[idx]) - 1
                ref_b = str(tg_df["ref"].iloc[idx]).upper()
                alt_b = str(tg_df["alt"].iloc[idx]).upper()
                sr = sanitize_acgt(even_fastas[ch][p0 - half_l : p0 - half_l + win_bp])
                sr = sr[:half_l] + ref_b + sr[half_l + 1 :]
                sa = sr[:half_l] + alt_b + sr[half_l + 1 :]
                f_r.append(sr); f_a.append(sa)
                r_r.append(s6c.revcomp(sr)); r_a.append(s6c.revcomp(sa))
            ids, _ = tokenize_batch(tokenizer, f_r + f_a + r_r + r_a, spec, exp_units, device)
            lp = seq_logprob(model, ids, dtype_str)
            d_f = lp[B : 2 * B] - lp[0:B]
            d_r = lp[3 * B : 4 * B] - lp[2 * B : 3 * B]
            llr_acc[i0:i1] += (0.5 / len(phases)) * (d_f + d_r).cpu().numpy()

    pd.DataFrame({"var_uid": tg_df["var_uid"].values, "raw_llr": llr_acc, "raw_abs_llr": np.abs(llr_acc)}).to_csv(out_tsv, sep="\t", index=False)
    print(f"[llr] Saved {out_tsv.name} in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def run_odd_layer_pilot(model, tokenizer, spec: dict, bundle_dir: Path, out_json: Path, device: torch.device):
    if out_json.exists():
        res = json.loads(out_json.read_text())
        print(f"[pilot] Restored: best_layer={res['best_layer']} (auroc={res['best_auroc']:.4f})", flush=True)
        return res
    t0 = time.time()
    mode, dtype_str, cand_layers, bs = spec["mode"], spec["dtype"], spec["cand_layers"], spec["bs"]
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]  # (512, 2049)
    records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
    sel_wins = np.arange(0, len(records), 2)  # 256 odd-chr windows

    if mode == "kmer6_causal":
        win_bp, exp_units = 2046, 341
        unit_pos = np.linspace(20, 325, 32, dtype=int)  # 0-indexed 6-mer positions
    else:
        win_bp, exp_units = 2049, 2049
        unit_pos = np.linspace(128, 1984, 32, dtype=int)

    feats_by_l = {l: [] for l in cand_layers}
    y_ph, w_id = [], []
    for i0 in range(0, len(sel_wins), bs):
        wb = sel_wins[i0 : i0 + bs]
        seqs = [sanitize_acgt(records[w]["sequence"][:win_bp]) for w in wb]
        ids, bos_off = tokenize_batch(tokenizer, seqs, spec, exp_units, device)
        hs = forward_all_hidden_states(model, ids, mode, dtype_str)
        tok_pos = unit_pos + bos_off
        for l in cand_layers:
            feats_by_l[l].append(hs[l][:, tok_pos, :].float().cpu().numpy().reshape(-1, hs[l].shape[-1]))
        for wi in wb:
            if mode == "kmer6_causal":
                ph_t = [np.nanmean(phylop_all[wi, 6 * u : 6 * (u + 1)]) for u in unit_pos]
            else:
                ph_t = phylop_all[wi, unit_pos]
            y_ph.append(np.array(ph_t))
            w_id.append(np.full(len(unit_pos), wi, dtype=np.int32))
        del ids, hs

    y_ph = np.concatenate(y_ph)
    w_id = np.concatenate(w_id)
    ok = np.isfinite(y_ph) & ((y_ph > 1.0) | (y_ph <= 0.0))
    y_bin = (y_ph[ok] > 1.0).astype(int)
    tr = (w_id[ok] % 4 == 0)
    va = ~tr

    scores = {}
    for l in cand_layers:
        X = np.concatenate(feats_by_l[l], axis=0)[ok]
        mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0) + 1e-6
        clf = RidgeClassifier(alpha=1e4)
        clf.fit((X[tr] - mu) / sd, y_bin[tr])
        au = float(roc_auc_score(y_bin[va], clf.decision_function((X[va] - mu) / sd)))
        scores[str(l)] = round(au, 5)
        print(f"  [pilot] layer.{l:2d}: odd-chr phyloP>1 vs <=0 AUROC = {au:.4f}", flush=True)

    best_l = max(cand_layers, key=lambda l: scores[str(l)])
    out = {"cand_layers": cand_layers, "odd_auroc_by_layer": scores, "best_layer": int(best_l), "best_auroc": scores[str(best_l)], "elapsed_s": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[pilot] Selected target_layer={best_l} (AUROC={out['best_auroc']:.4f}) in {out['elapsed_s']}s", flush=True)
    return out


def train_matched_sae(model, tokenizer, tag: str, spec: dict, target_layer: int, odd_fastas: dict, out_dir: Path, gcs_model: str, device: torch.device):
    final_infer = out_dir / f"sae_{tag}_l{target_layer}_61Mbp_infer.pt"
    gcs_final = f"{gcs_model}/{final_infer.name}"
    if final_infer.exists():
        return final_infer
    if gcs_exists(gcs_final):
        gcs_cp(gcs_final, str(final_infer))
        return final_infer

    mode, dtype_str, bs = spec["mode"], spec["dtype"], spec["bs"]
    d_hidden, k_top = spec["d_hidden"], spec["k"]
    total_unique_tokens = spec["unique_tokens"]
    epochs_per_buffer = spec["epochs_per_buf"]
    buffer_tokens = spec["buf_tokens"]

    print(f"\n=== TRAINING MATCHED {d_hidden//1024}K (k={k_top}) 61M-bp SAE FOR {tag} (layer.{target_layer}) ===", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    if mode == "kmer6_causal":
        win_bp, exp_units, strip_l, strip_r = 2046, 341, 11, 11  # 319 interior 6-mers/window
    else:
        win_bp, exp_units, strip_l, strip_r = 2049, 2049, 64, 0  # 1985 interior 1-bp tokens/window (matches Evo 2!)
    kept_per_win = exp_units - strip_l - strip_r
    sae_batch_size = 4096
    lr_max, lr_min = 3e-4, 3e-5

    corpus = s6c.OddRepeatBalancedCorpus(odd_fastas, win_len=win_bp, seed=2026)
    val_seqs = [sanitize_acgt(s) for s in corpus.get_fixed_val_windows(128)]
    val_chunks = []
    for i in range(0, len(val_seqs), bs):
        ids, bos_off = tokenize_batch(tokenizer, val_seqs[i : i + bs], spec, exp_units, device)
        h = forward_hidden_layer(model, ids, target_layer, mode, dtype_str)
        h = h[:, bos_off + strip_l : bos_off + exp_units - strip_r, :].to(torch.bfloat16)
        val_chunks.append(h.reshape(-1, h.shape[-1]).cpu())
        del ids, h
    val_acts = torch.cat(val_chunks, dim=0)
    del val_chunks
    d_in = int(val_acts.shape[-1])
    mean_l2 = float(val_acts[:32768].float().norm(dim=-1).mean().item())
    act_scale = float(math.sqrt(d_in) / (mean_l2 + 1e-12))

    sae = s6c.FrontierBatchTopKSAE(d_in=d_in, d_hidden=d_hidden, k=k_top, k_aux=512, act_scale=act_scale, tied=False).to(device)
    with torch.no_grad():
        sae.b_dec.copy_((val_acts[:32768].float().mean(dim=0) * act_scale).to(device))
    opt = torch.optim.Adam(sae.parameters(), lr=lr_max, betas=(0.9, 0.999), eps=6.25e-10, fused=True)

    total_steps = max(1, (total_unique_tokens * epochs_per_buffer) // sae_batch_size)
    warmup_steps = max(100, int(0.02 * total_steps))
    step, unique_tokens, seen_tokens = 0, 0, 0
    t0 = time.time()
    buf_idx = 0

    while unique_tokens < total_unique_tokens:
        buf_idx += 1
        n_wins = max(bs, (buffer_tokens // kept_per_win) + 1)
        seqs = [sanitize_acgt(s) for s in corpus.sample_train_batch(n_wins)]
        chunks = []
        for i in range(0, len(seqs), bs):
            ids, bos_off = tokenize_batch(tokenizer, seqs[i : i + bs], spec, exp_units, device)
            h = forward_hidden_layer(model, ids, target_layer, mode, dtype_str)
            h = h[:, bos_off + strip_l : bos_off + exp_units - strip_r, :].to(torch.bfloat16)
            chunks.append(h.reshape(-1, h.shape[-1]).cpu())
            del ids, h
        buf = torch.cat(chunks, dim=0)
        del chunks
        n_buf = int(buf.shape[0])
        unique_tokens += n_buf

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
        del buf

        if buf_idx % 4 == 0 or unique_tokens >= total_unique_tokens:
            vm = sae.eval_batch(val_acts[:8192].to(device))
            print(
                f"  [sae:{tag}] buf={buf_idx:2d} | uniq={unique_tokens/1e6:5.2f}M/{total_unique_tokens/1e6:.1f}M | "
                f"R2={vm['val_var_exp_jumprelu']:.4f} | L0={vm['val_l0_jumprelu']:.1f} | dead={last_m.get('dead_pct',0):.1f}% | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    infer_state = {
        "d_in": sae.d_in, "d_hidden": sae.d_hidden, "k": sae.k, "tied": sae.tied,
        "target_block": target_layer, "hook_sub": "", "mmaemu_blocks": "none",
        "unique_tokens": unique_tokens, "seen_tokens": seen_tokens, "step": step,
        "act_scale": float(sae.act_scale.item()), "theta": float(sae.theta.item()),
        "W_dec": sae.W_dec.detach().to(torch.bfloat16).cpu(),
        "W_enc": sae.W_enc.detach().to(torch.bfloat16).cpu(),
        "b_enc": sae.b_enc.detach().float().cpu(),
        "b_dec": sae.b_dec.detach().float().cpu(),
    }
    tmp = final_infer.with_suffix(".pt.tmp")
    torch.save(infer_state, tmp)
    tmp.rename(final_infer)
    gcs_cp(str(final_infer), gcs_final)
    del sae, opt, val_acts
    gc.collect()
    torch.cuda.empty_cache()
    return final_infer


@torch.inference_mode()
def extract_causal_variant_a64(model, tokenizer, sae: s6e.InferJumpReLUSAE, spec: dict,
                               df_snvs: pd.DataFrame, pos_col: str, fastas: dict, device: torch.device,
                               W_mat: torch.Tensor = None):
    """Bidirectional causal downstream variant delta extraction (+ optional projection onto W_mat)."""
    mode, dtype_str, bs = spec["mode"], spec["dtype"], spec["score_bs"]
    target_layer = sae.target_block
    F_dim = sae.d_hidden
    N = len(df_snvs)

    if mode == "kmer6_causal":
        win_bp, exp_units, phases, span_u = 2046, 341, (0, 3), 12  # 12 6-mers = 72 bp downstream
    else:
        win_bp, exp_units, phases, span_u = 2049, 2049, (0,), 65   # 65 bp downstream (exact Evo 2!)

    a64_full = np.zeros((N, F_dim), dtype=np.float32) if W_mat is None else None
    proj_acc = np.zeros((N, W_mat.shape[1]), dtype=np.float32) if W_mat is not None else None
    dl2_acc = np.zeros(N, dtype=np.float32)
    l0_acc = np.zeros(N, dtype=np.float32)
    u64_acc = np.zeros(N, dtype=np.float32)
    ref_ok = np.zeros(N, dtype=np.int8)
    wt_ph = 0.5 / len(phases)
    t0 = time.time()

    for phase in phases:
        half_l = (1020 + phase) if mode == "kmer6_causal" else 1024
        rc_pos = (win_bp - 1 - half_l)
        u_f = (half_l // 6) if mode == "kmer6_causal" else half_l
        u_r = (rc_pos // 6) if mode == "kmer6_causal" else rc_pos

        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            B = i1 - i0
            f_r, f_a, r_r, r_a = [], [], [], []
            for idx in range(i0, i1):
                ch = "chr" + str(df_snvs["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(df_snvs[pos_col].iloc[idx]) - 1
                ref_b = str(df_snvs["ref"].iloc[idx]).upper()
                alt_b = str(df_snvs["alt"].iloc[idx]).upper()
                raw_r = fastas[ch][p0 - half_l : p0 - half_l + win_bp].upper()
                if phase == 0 and raw_r[half_l] == ref_b:
                    ref_ok[idx] = 1
                sr = sanitize_acgt(raw_r)
                sr = sr[:half_l] + ref_b + sr[half_l + 1 :]
                sa = sr[:half_l] + alt_b + sr[half_l + 1 :]
                f_r.append(sr); f_a.append(sa)
                r_r.append(s6c.revcomp(sr)); r_a.append(s6c.revcomp(sa))

            ids, bos_off = tokenize_batch(tokenizer, f_r + f_a + r_r + r_a, spec, exp_units, device)
            h_all = forward_hidden_layer(model, ids, target_layer, mode, dtype_str)

            for r_off, a_off, u_c in [(0, B, u_f), (2 * B, 3 * B, u_r)]:
                lo, hi = bos_off + u_c, bos_off + u_c + span_u
                hr = h_all[r_off : r_off + B, lo:hi, :]
                ha = h_all[a_off : a_off + B, lo:hi, :]
                dl2_acc[i0:i1] += wt_ph * (ha.float() - hr.float()).norm(dim=-1).mean(dim=-1).cpu().numpy()
                zr = sae.encode(hr.reshape(-1, sae.d_in)).reshape(B, span_u, F_dim)
                za = sae.encode(ha.reshape(-1, sae.d_in)).reshape(B, span_u, F_dim)
                a64 = (za - zr).abs().sum(dim=1)  # [B, F]
                l0_acc[i0:i1] += wt_ph * (zr > 0).float().sum(dim=-1).mean(dim=-1).cpu().numpy()
                u64_acc[i0:i1] += wt_ph * a64.sum(dim=-1).cpu().numpy()
                if W_mat is None:
                    a64_full[i0:i1] += wt_ph * a64.cpu().numpy()
                else:
                    proj_acc[i0:i1] += wt_ph * (a64 @ W_mat).cpu().numpy()
            if (i0 // bs) % 100 == 0 or i1 == N:
                print(f"    [score] phase={phase} {i1}/{N} ({time.time()-t0:.1f}s)", flush=True)

    return {"a64_full": a64_full, "proj": proj_acc, "dl2": dl2_acc, "l0": l0_acc, "u64": u64_acc, "ref_ok": ref_ok}


@torch.inference_mode()
def build_odd_atlases(model, tokenizer, sae: s6e.InferJumpReLUSAE, spec: dict, odd_fastas: dict, bundle_dir: Path, out_dir: Path, device: torch.device):
    mode, dtype_str, bs = spec["mode"], spec["dtype"], spec["bs"]
    target_layer, F_dim = sae.target_block, sae.d_hidden

    # Stage 1: odd_ref_512
    st1_path = out_dir / "stage1_odd_cons_motif_atlas.npz"
    if not st1_path.exists():
        t0 = time.time()
        cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
        phylop_all = cons_npz["phyloP447way"]
        records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
        strata_names = sorted({r.get("sampling_stratum", "other") for r in records})
        strat_to_i = {s: i for i, s in enumerate(strata_names)}

        feat_cnt = torch.zeros(F_dim, device=device, dtype=torch.float64)
        feat_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
        feat_run_cont = torch.zeros(F_dim, device=device, dtype=torch.float64)
        feat_ph_cnt = torch.zeros(F_dim, device=device, dtype=torch.float64)
        feat_ph_bin_sum = torch.zeros(F_dim, device=device, dtype=torch.float64)
        feat_strat_sum = torch.zeros((F_dim, len(strata_names)), device=device, dtype=torch.float32)
        strat_tok_cnt = np.zeros(len(strata_names), dtype=np.float64)
        ph_vals = []

        if mode == "kmer6_causal":
            win_bp, exp_units, strip_l, strip_r = 2046, 341, 11, 11
        else:
            win_bp, exp_units, strip_l, strip_r = 2049, 2049, 64, 0

        for i0 in range(0, len(records), bs):
            batch = records[i0 : i0 + bs]
            seqs = [sanitize_acgt(r["sequence"][:win_bp]) for r in batch]
            ids, bos_off = tokenize_batch(tokenizer, seqs, spec, exp_units, device)
            h = forward_hidden_layer(model, ids, target_layer, mode, dtype_str)
            for bi, rec in enumerate(batch):
                idx = i0 + bi
                hb = h[bi, bos_off + strip_l : bos_off + exp_units - strip_r, :]
                z = sae.encode(hb)
                ab = (z > 0).to(torch.float32)
                feat_cnt += ab.sum(dim=0, dtype=torch.float64)
                feat_sum += z.sum(dim=0, dtype=torch.float64)
                feat_run_cont += (ab[1:] * ab[:-1]).sum(dim=0, dtype=torch.float64)
                if mode == "kmer6_causal":
                    ph_6 = phylop_all[idx, 6 * strip_l : win_bp - 6 * strip_r].reshape(-1, 6)
                    ph_m = np.nanmean(ph_6, axis=1)
                else:
                    ph_m = phylop_all[idx, strip_l : win_bp - strip_r]
                ok = np.isfinite(ph_m)
                if ok.any():
                    ph_vals.append(ph_m[ok])
                    ph_t = torch.tensor(np.where(ok, ph_m, 0.0), device=device, dtype=torch.float32)
                    ok_t = torch.tensor(ok.astype(np.float32), device=device, dtype=torch.float32)
                    feat_ph_cnt += (ok_t[:, None] * ab).sum(dim=0, dtype=torch.float64)
                    feat_ph_bin_sum += (ph_t[:, None] * ab).sum(dim=0, dtype=torch.float64)
                si = strat_to_i[rec.get("sampling_stratum", "other")]
                feat_strat_sum[:, si] += z.sum(dim=0)
                strat_tok_cnt[si] += z.shape[0]
        ph_cat = np.concatenate(ph_vals)
        np.savez_compressed(
            st1_path,
            phylop_mean=np.float64(ph_cat.mean()),
            feat_cnt=feat_cnt.cpu().numpy(),
            feat_sum=feat_sum.cpu().numpy(),
            feat_run_cont=feat_run_cont.cpu().numpy(),
            feat_phylop_cnt=feat_ph_cnt.cpu().numpy(),
            feat_phylop_bin_sum=feat_ph_bin_sum.cpu().numpy(),
            strata_names=np.array(strata_names),
            strat_tok_cnt=strat_tok_cnt,
            feat_strat_sum=feat_strat_sum.cpu().numpy(),
        )
        print(f"  [st1] Saved {st1_path.name} in {time.time()-t0:.1f}s", flush=True)

    # Stage 2: odd_dhs_12k
    st2_path = out_dir / "stage2_odd_dhs_12k_atlas.npz"
    if not st2_path.exists():
        t0 = time.time()
        df = pd.read_csv(bundle_dir / "odd_dhs_12k.tsv", sep="\t")
        N = len(df)
        K = len(s6e.ORGAN_AXES)
        org_mat = np.column_stack([df[f"org_{ax}"].values.astype(np.float32) for ax in s6e.ORGAN_AXES])
        is_dhs = df["is_dhs"].values.astype(np.float32)
        feat_org_sum = torch.zeros((F_dim, K), device=device, dtype=torch.float32)
        feat_bg_sum = torch.zeros(F_dim, device=device, dtype=torch.float32)
        valid_rows = np.ones(N, dtype=np.bool_)

        if mode == "kmer6_causal":
            win_bp, exp_units, half, core_lo, core_hi = 510, 85, 255, 32, 53  # 21 6-mers = 126 bp
        else:
            win_bp, exp_units, half, core_lo, core_hi = 512, 512, 256, 192, 321  # 129 bp (exact Evo 2!)
        n_core = core_hi - core_lo

        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            seqs = []
            for idx in range(i0, i1):
                ch = "chr" + str(df["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(df["pos1"].iloc[idx]) - 1
                s_ch = odd_fastas[ch]
                st = max(0, min(p0 - half, len(s_ch) - win_bp))
                seq = s_ch[st : st + win_bp].upper()
                if len(seq) != win_bp or seq.count("N") > 25:
                    seq = "A" * win_bp
                    valid_rows[idx] = False
                seqs.append(sanitize_acgt(seq))
            ids, bos_off = tokenize_batch(tokenizer, seqs, spec, exp_units, device)
            h_core = forward_hidden_layer(model, ids, target_layer, mode, dtype_str)[:, bos_off + core_lo : bos_off + core_hi, :]
            B_c = h_core.shape[0]
            z_m = sae.encode(h_core.reshape(-1, sae.d_in)).reshape(B_c, n_core, F_dim).mean(dim=1)
            vm = torch.tensor(valid_rows[i0:i1].astype(np.float32), device=device)[:, None]
            om_t = torch.tensor(org_mat[i0:i1], device=device) * vm
            bg_t = torch.tensor((1.0 - is_dhs[i0:i1])[:, None], device=device) * vm
            feat_org_sum += z_m.T @ om_t
            feat_bg_sum += (z_m * bg_t).sum(dim=0)

        np.savez_compressed(
            st2_path,
            n_org_valid=(org_mat * valid_rows[:, None]).sum(axis=0).astype(np.float32),
            n_bg_valid=np.float64(((1.0 - is_dhs) * valid_rows).sum()),
            feat_org_sum=feat_org_sum.cpu().numpy(),
            feat_bg_sum=feat_bg_sum.cpu().numpy(),
        )
        print(f"  [st2] Saved {st2_path.name} in {time.time()-t0:.1f}s", flush=True)

    # Stage 3: odd_common_snps_2952 -> exact SUTTON frozen odd-chr weights
    st3_path = out_dir / "stage3_odd_weights.npz"
    if not st3_path.exists():
        t0 = time.time()
        st1 = np.load(st1_path, allow_pickle=True)
        st2 = np.load(st2_path, allow_pickle=True)
        df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
        m_com = (df_odd["role"] == "common_af05").values
        res_odd = extract_causal_variant_a64(model, tokenizer, sae, spec, df_odd, "pos1", odd_fastas, device, W_mat=None)
        a64_all = res_odd["a64_full"]

        A_com = a64_all[m_com]
        df_com = (A_com > 0.1).sum(axis=0).astype(np.float64)
        idf_64 = np.log((float(m_com.sum()) + 5.0) / (df_com + 5.0))
        odd_med_u = float(np.median(A_com.sum(axis=1)))

        ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
        ph_eb = (ph_cnt / (ph_cnt + 50.0)) * np.where(
            ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0
        )
        org_mean = st2["feat_org_sum"].astype(np.float64) / np.maximum(st2["n_org_valid"].astype(np.float64)[None, :], 1.0)
        bg_mean = st2["feat_bg_sum"].astype(np.float64) / max(float(st2["n_bg_valid"]), 1.0)
        w_dhs_enr = np.maximum(np.log((org_mean.mean(axis=1) + 0.02) / (bg_mean + 0.02)), 0.0)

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

        w_cds = (w_ph03 * cds_dom).astype(np.float32)
        w_nc_dhs = (w_dhs_enr * np.maximum(ph_eb, 0.0) * cds_lt15).astype(np.float32)
        u_odd = a64_all.sum(axis=1) + odd_med_u
        odd_cds = (a64_all @ w_cds) / u_odd
        odd_nc = np.log1p(np.maximum((a64_all @ w_nc_dhs) / u_odd, 0.0))

        np.savez_compressed(
            st3_path,
            odd_med_u=np.float64(odd_med_u),
            mu_cd_odd=np.float64(odd_cds.mean()), sd_cd_odd=np.float64(odd_cds.std() + 1e-8),
            mu_nc_odd=np.float64(odd_nc.mean()),  sd_nc_odd=np.float64(odd_nc.std() + 1e-8),
            w_cds_ph03=w_cds,
            w_nc_dhs=w_nc_dhs,
            w_nc_enh=(w_ph03 * enh_prom_ctcf).astype(np.float32),
            w_nc_reg=(w_ph03 * reg_dom).astype(np.float32),
            w_ph03=w_ph03.astype(np.float32),
            w_idf_ph_pos=(idf_64 * np.maximum(ph_eb, 0.0)).astype(np.float32),
            w_ph_neg=np.maximum(-ph_eb, 0.0).astype(np.float32),
        )
        print(f"  [st3] Saved {st3_path.name} (odd_med_u={odd_med_u:.2f}) in {time.time()-t0:.1f}s", flush=True)


def score_and_save(model, tokenizer, sae: s6e.InferJumpReLUSAE, spec: dict, wt: dict,
                   df_snvs: pd.DataFrame, id_col: str, pos_col: str, even_fastas: dict, out_tsv: Path, device: torch.device):
    if out_tsv.exists():
        print(f"[score] Exists: {out_tsv.name}", flush=True)
        return
    t0 = time.time()
    w_keys = ["w_cds_ph03", "w_nc_dhs", "w_nc_enh", "w_nc_reg", "w_ph03", "w_idf_ph_pos", "w_ph_neg"]
    W_mat = torch.tensor(np.column_stack([wt[k] for k in w_keys]), device=device, dtype=torch.float32)
    med_u = float(wt["odd_med_u"])
    res = extract_causal_variant_a64(model, tokenizer, sae, spec, df_snvs, pos_col, even_fastas, device, W_mat=W_mat)
    proj = res["proj"]
    denom = res["u64"] + med_u
    out_df = pd.DataFrame({
        id_col: df_snvs[id_col].astype(str).values,
        "ref_match_hg38": res["ref_ok"],
        "sae_ref_l0": res["l0"],
        "dense_l2_w64": np.log1p(np.maximum(res["dl2"], 0.0)),
        "u64": res["u64"],
        "cds_ph03": proj[:, 0] / denom,
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(proj[:, 1] / denom, 0.0)),
        "nc_ph03_enhPromCTCF": proj[:, 2] / denom,
        "nc_ph03_regDom": proj[:, 3] / denom,
        "orig_ph03": proj[:, 4] / denom,
        "orig_m4_ratio": np.log((proj[:, 5] + 0.05 * med_u) / (proj[:, 6] + 0.05 * med_u)),
    })
    out_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[score] Saved {out_tsv.name} ({len(df_snvs):,} SNVs) in {time.time()-t0:.1f}s", flush=True)


def run_one_model(tag: str, work_dir: Path, bucket_prefix: str, device: torch.device):
    gcs_model = f"{bucket_prefix}/{tag}"
    if gcs_exists(f"{gcs_model}/MODEL_DONE"):
        print(f"[skip] {tag} already has MODEL_DONE in GCS!", flush=True)
        return
    out_dir = work_dir / "out" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = work_dir / "step6e_bundle"
    spec = FAMILY_SPECS[tag]
    print(f"\n================================================================", flush=True)
    print(f"[START FAMILY MODEL] {tag} | {spec['hf_repo']} ({spec['mode']})", flush=True)
    print(f"================================================================", flush=True)

    odd_fastas = s6c.ensure_odd_hg38_fastas(work_dir / "hg38_odd")
    even_fastas = s6e.load_chrom_fastas(s6e.EVEN_CHROMS, work_dir / "hg38_even")

    tokenizer = AutoTokenizer.from_pretrained(spec["hf_repo"], trust_remote_code=True)
    td = torch.bfloat16 if spec["dtype"] == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(spec["hf_repo"], trust_remote_code=True, torch_dtype=td).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tg_df = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
    llr_tsv = out_dir / "sealed_tg_raw_llr.tsv"
    score_sealed_tg_causal_llr(model, tokenizer, spec, tg_df, even_fastas, llr_tsv, device)
    gcs_cp(str(llr_tsv), f"{gcs_model}/sealed_tg_raw_llr.tsv")

    pilot_json = out_dir / "odd_layer_pilot.json"
    pilot = run_odd_layer_pilot(model, tokenizer, spec, bundle_dir, pilot_json, device)
    gcs_cp(str(pilot_json), f"{gcs_model}/odd_layer_pilot.json")
    target_layer = int(pilot["best_layer"])

    sae_ckpt = train_matched_sae(model, tokenizer, tag, spec, target_layer, odd_fastas, out_dir, gcs_model, device)
    sae = s6e.InferJumpReLUSAE(sae_ckpt, device)

    build_odd_atlases(model, tokenizer, sae, spec, odd_fastas, bundle_dir, out_dir, device)
    for fn in ["stage1_odd_cons_motif_atlas.npz", "stage2_odd_dhs_12k_atlas.npz", "stage3_odd_weights.npz"]:
        gcs_cp(str(out_dir / fn), f"{gcs_model}/{fn}")

    wt = dict(np.load(out_dir / "stage3_odd_weights.npz", allow_pickle=True))
    tg_scores = out_dir / "sealed_tg_scores.tsv"
    score_and_save(model, tokenizer, sae, spec, wt, tg_df, "var_uid", "pos", even_fastas, tg_scores, device)
    gcs_cp(str(tg_scores), f"{gcs_model}/sealed_tg_scores.tsv")

    p500_snvs = pd.read_csv(work_dir / "prospective500_snvs_annotated.tsv", sep="\t")
    u_snvs = p500_snvs[["variant_id", "chrom", "pos1", "ref", "alt"]].drop_duplicates("variant_id").reset_index(drop=True)
    p500_scores = out_dir / "p500_scores.tsv"
    score_and_save(model, tokenizer, sae, spec, wt, u_snvs, "variant_id", "pos1", even_fastas, p500_scores, device)
    gcs_cp(str(p500_scores), f"{gcs_model}/p500_scores.tsv")

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE {tag} layer={target_layer} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_model}/MODEL_DONE")
    print(f"[DONE FAMILY MODEL] {tag} -> uploaded MODEL_DONE", flush=True)

    del model, sae
    gc.collect()
    torch.cuda.empty_cache()
    hf_cache_dir = work_dir / "hf_cache" / "hub" / ("models--" + spec["hf_repo"].replace("/", "--"))
    if hf_cache_dir.exists():
        shutil.rmtree(hf_cache_dir, ignore_errors=True)
        print(f"[clean] Freed HF cache for {tag}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, required=True)
    ap.add_argument("--models", type=str, default="carbon_500m,carbon_3b,carbon_8b,generator_1.2b,generator_3b,hyenadna_large_1m")
    args = ap.parse_args()
    device = torch.device("cuda")
    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            run_one_model(tag, Path(args.work_dir), args.bucket_prefix, device)
        except Exception as e:
            print(f"[9H-ERROR] {tag} failed: {e}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
