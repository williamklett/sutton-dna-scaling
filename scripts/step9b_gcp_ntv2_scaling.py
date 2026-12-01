"""Step 9B (GCP GPU): Independent Second DNA-LM Family Scaling Law Pipeline
(Nucleotide Transformer v2 Masked Transformer: 50M -> 100M -> 250M -> 500M multi-species).

Follows the EXACT same pre-registered zero-leakage protocol as Step 9A (Evo 2):
  Phase 1: Masked-LM zero-shot raw `absLLR` on Sealed TraitGym (4,200 SNVs, 2-phase averaged).
  Phase 2: Strictly odd-chromosome conservation-geometry layer pilot on `odd_ref_512`
           (chr1,3,5,7,9,11,13,15,17,19,21 ONLY — zero even-chr peeking!).
  Phase 3: Matched `FrontierBatchTopKSAE` (d_hidden=16384, k=64, k_aux=512, untied, JumpReLU)
           trained on 10.2M unique odd-chr 6-mer tokens (= 61.2M bp human genomic coverage,
           3 epochs/buffer) with GCS checkpointing.
  Phase 4: Odd-chromosome Stage 1 (odd_ref_512 mapped to exact base positions), Stage 2
           (odd_dhs_12k 510bp windows), and Stage 3 (odd_common_snps_2952, 2-phase 6-mer averaged)
           atlases -> frozen odd-chr readout weights (`CDS_Ph03`, `NC_DHS*Ph+`, `Orig_M4`, etc.).
  Phase 5: Score ALL 4,200 Sealed TraitGym SNVs + ALL 21,715 prospective 494-locus SNVs
           (2-phase 6-mer averaged over central 23 tokens = 138 bp window, matching Evo 2 +/-64 bp),
           saving both exact SAE scores and same-layer `dense_l2_w64` flat-line control.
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
from transformers import AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c
import step6e_colab_score_20b_sae as s6e

NTV2_SPECS = {
    "ntv2_50m":         {"hf_repo": "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",  "cand_layers": [6, 8, 9, 10, 11],          "bs": 64},
    "ntv2_100m":        {"hf_repo": "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species", "cand_layers": [11, 14, 16, 18, 20],       "bs": 64},
    "ntv2_250m":        {"hf_repo": "InstaDeepAI/nucleotide-transformer-v2-250m-multi-species", "cand_layers": [12, 15, 17, 19, 21, 22],   "bs": 48},
    "ntv2_500m":        {"hf_repo": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", "cand_layers": [15, 18, 21, 23, 25, 27],   "bs": 32},
    "ntv1_2500m":       {"hf_repo": "InstaDeepAI/nucleotide-transformer-2.5b-multi-species",    "cand_layers": [18, 22, 24, 26, 28, 30],   "bs": 24},
    "ntv1_2500m_1000g": {"hf_repo": "InstaDeepAI/nucleotide-transformer-2.5b-1000g",            "cand_layers": [18, 22, 24, 26, 28, 30],   "bs": 24},
}

_NON_ACGT = re.compile(r"[^ACGT]")


def sanitize_acgt(seq: str) -> str:
    return _NON_ACGT.sub("A", seq.upper())


def gcs_exists(uri: str) -> bool:
    if not uri:
        return False
    r = subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def gcs_cp(src: str, dst: str, quiet: bool = True) -> bool:
    cmd = ["gcloud", "storage", "cp", src, dst]
    if quiet:
        cmd.append("--quiet")
    return subprocess.run(cmd).returncode == 0


def tokenize_fixed_6mers(tokenizer, seqs: list, expected_len: int, device: torch.device) -> torch.Tensor:
    """Tokenize sanitized ACGT sequences of length 6*K -> exact [B, K+1] tensor (<cls> + K 6-mers)."""
    enc = tokenizer(seqs, add_special_tokens=True, return_tensors="pt", padding=False)
    ids = enc["input_ids"]
    assert ids.shape[1] == expected_len, f"Expected {expected_len} tokens, got {ids.shape}"
    return ids.to(device, non_blocking=True)


@torch.inference_mode()
def forward_ntv2_layer(model, ids: torch.Tensor, target_layer: int) -> torch.Tensor:
    """Return [B, T, d] bf16 hidden state at 1-indexed transformer layer `target_layer`."""
    base = getattr(model, "esm", model.base_model)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = base(ids, output_hidden_states=True, return_dict=True)
    return out.hidden_states[target_layer].contiguous()


@torch.inference_mode()
def score_sealed_tg_masked_llr(model, tokenizer, tg_df: pd.DataFrame, even_fastas: dict, out_tsv: Path, device: torch.device, bs: int = 32):
    """Exact 2-phase Masked-LM zero-shot LLR (|log P(alt_6mer) - log P(ref_6mer)|) on Sealed TG 4,200."""
    if out_tsv.exists():
        print(f"[nt-llr] Exists, skipping: {out_tsv.name}", flush=True)
        return
    t0 = time.time()
    N = len(tg_df)
    win_bp = 2046  # 341 x 6
    n_tok = 342    # <cls> + 341
    mask_id = int(tokenizer.mask_token_id)
    llr_acc = np.zeros(N, dtype=np.float32)

    for phase in (0, 3):
        half_l = 1020 + phase  # SNP sits at index `half_l` inside [0..2046), always inside 6-mer token 1 + (half_l // 6) = 171
        tok_c = 1 + (half_l // 6)
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            B = i1 - i0
            r_seqs, a_seqs = [], []
            for idx in range(i0, i1):
                ch = "chr" + str(tg_df["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(tg_df["pos"].iloc[idx]) - 1
                ref_b = str(tg_df["ref"].iloc[idx]).upper()
                alt_b = str(tg_df["alt"].iloc[idx]).upper()
                seq_r = sanitize_acgt(even_fastas[ch][p0 - half_l : p0 - half_l + win_bp])
                seq_r = seq_r[:half_l] + ref_b + seq_r[half_l + 1 :]
                seq_a = seq_r[:half_l] + alt_b + seq_r[half_l + 1 :]
                r_seqs.append(seq_r); a_seqs.append(seq_a)
            ids_r = tokenize_fixed_6mers(tokenizer, r_seqs, n_tok, device)
            ids_a = tokenize_fixed_6mers(tokenizer, a_seqs, n_tok, device)
            ref_tok = ids_r[:, tok_c].clone()
            alt_tok = ids_a[:, tok_c].clone()
            ids_m = ids_r.clone()
            ids_m[:, tok_c] = mask_id
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids_m).logits[:, tok_c, :].float()
            lp = F.log_softmax(logits, dim=-1)
            lp_r = lp.gather(-1, ref_tok.unsqueeze(-1)).squeeze(-1)
            lp_a = lp.gather(-1, alt_tok.unsqueeze(-1)).squeeze(-1)
            llr_acc[i0:i1] += 0.5 * (lp_a - lp_r).cpu().numpy()

    pd.DataFrame({"var_uid": tg_df["var_uid"].values, "raw_llr": llr_acc, "raw_abs_llr": np.abs(llr_acc)}).to_csv(out_tsv, sep="\t", index=False)
    print(f"[nt-llr] Saved {out_tsv.name} in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def run_odd_layer_pilot_nt(model, tokenizer, cand_layers: list, bundle_dir: Path, out_json: Path, device: torch.device, bs: int = 32):
    if out_json.exists():
        res = json.loads(out_json.read_text())
        print(f"[nt-pilot] Restored: best_layer={res['best_layer']} (auroc={res['best_auroc']:.4f})", flush=True)
        return res
    t0 = time.time()
    cons_npz = np.load(bundle_dir / "odd_ref_512_conservation.npz", allow_pickle=True)
    phylop_all = cons_npz["phyloP447way"]  # (512, 2049)
    records = [json.loads(line) for line in open(bundle_dir / "odd_ref_512_seqs.jsonl")]
    sel_wins = np.arange(0, len(records), 2)  # 256 odd-chr windows
    tok_pos = np.linspace(20, 325, 32, dtype=int)  # 1-indexed 6-mer token positions

    feats_by_l = {l: [] for l in cand_layers}
    y_ph, w_id = [], []
    for i0 in range(0, len(sel_wins), bs):
        wb = sel_wins[i0 : i0 + bs]
        seqs = [sanitize_acgt(records[w]["sequence"][:2046]) for w in wb]
        ids = tokenize_fixed_6mers(tokenizer, seqs, 342, device)
        base = getattr(model, "esm", model.base_model)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hs = base(ids, output_hidden_states=True, return_dict=True).hidden_states
        for l in cand_layers:
            feats_by_l[l].append(hs[l][:, tok_pos, :].float().cpu().numpy().reshape(-1, hs[l].shape[-1]))
        for wi in wb:
            # Mean phyloP over each 6-mer's 6 bases (token t -> bases 6*(t-1)..6*t)
            ph_t = [np.nanmean(phylop_all[wi, 6 * (t - 1) : 6 * t]) for t in tok_pos]
            y_ph.append(np.array(ph_t))
            w_id.append(np.full(len(tok_pos), wi, dtype=np.int32))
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
        print(f"  [nt-pilot] layer.{l:2d}: odd-chr phyloP>1 vs <=0 AUROC = {au:.4f}", flush=True)

    best_l = max(cand_layers, key=lambda l: scores[str(l)])
    out = {"cand_layers": cand_layers, "odd_auroc_by_layer": scores, "best_layer": int(best_l), "best_auroc": scores[str(best_l)], "elapsed_s": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(out, indent=2))
    print(f"[nt-pilot] Selected target_layer={best_l} (AUROC={out['best_auroc']:.4f}) in {out['elapsed_s']}s", flush=True)
    return out


def train_matched_sae_nt(model, tokenizer, tag: str, target_layer: int, odd_fastas: dict, out_dir: Path,
                         gcs_model: str, device: torch.device, bs: int = 32,
                         total_unique_tokens: int = 10_200_000, d_hidden: int = 16384):
    """Matched 16K FrontierBatchTopKSAE trained on 10.2M odd-chr 6-mer tokens (= 61.2M bp!)."""
    final_infer = out_dir / f"sae_{tag}_l{target_layer}_61Mbp_infer.pt"
    gcs_final = f"{gcs_model}/{final_infer.name}"
    if final_infer.exists():
        return final_infer
    if gcs_exists(gcs_final):
        gcs_cp(gcs_final, str(final_infer))
        return final_infer

    print(f"\n=== TRAINING MATCHED 16K 61M-bp SAE FOR {tag} (layer.{target_layer}) ===", flush=True)
    torch.manual_seed(2026)
    np.random.seed(2026)
    win_bp = 2046
    n_tok = 342
    strip_tok = 11  # strip 66 bp edges on both sides -> 319 interior 6-mer tokens/window
    buffer_tokens = 600_000
    epochs_per_buffer = 3
    sae_batch_size = 4096
    lr_max, lr_min = 3e-4, 3e-5

    corpus = s6c.OddRepeatBalancedCorpus(odd_fastas, win_len=win_bp, seed=2026)
    val_seqs = [sanitize_acgt(s) for s in corpus.get_fixed_val_windows(128)]
    val_chunks = []
    for i in range(0, len(val_seqs), bs):
        ids = tokenize_fixed_6mers(tokenizer, val_seqs[i : i + bs], n_tok, device)
        h = forward_ntv2_layer(model, ids, target_layer)[:, 1 + strip_tok : n_tok - strip_tok, :]
        val_chunks.append(h.reshape(-1, h.shape[-1]).cpu())
        del ids, h
    val_acts = torch.cat(val_chunks, dim=0)
    del val_chunks
    d_in = int(val_acts.shape[-1])
    mean_l2 = float(val_acts[:32768].float().norm(dim=-1).mean().item())
    act_scale = float(math.sqrt(d_in) / (mean_l2 + 1e-12))

    sae = s6c.FrontierBatchTopKSAE(d_in=d_in, d_hidden=d_hidden, k=64, k_aux=512, act_scale=act_scale, tied=False).to(device)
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
        n_wins = max(bs, (buffer_tokens // (n_tok - 1 - 2 * strip_tok)) + 1)
        seqs = [sanitize_acgt(s) for s in corpus.sample_train_batch(n_wins)]
        chunks = []
        for i in range(0, len(seqs), bs):
            ids = tokenize_fixed_6mers(tokenizer, seqs[i : i + bs], n_tok, device)
            h = forward_ntv2_layer(model, ids, target_layer)[:, 1 + strip_tok : n_tok - strip_tok, :]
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
                f"  [nt-sae:{tag}] buf={buf_idx:2d} | uniq={unique_tokens/1e6:5.2f}M/{total_unique_tokens/1e6:.1f}M 6mers | "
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
def build_odd_atlases_nt(model, tokenizer, sae: s6e.InferJumpReLUSAE, odd_fastas: dict, bundle_dir: Path, out_dir: Path, device: torch.device, bs: int = 32):
    """Build exact odd-chromosome Stage 1 (odd_ref_512), Stage 2 (odd_dhs_12k), and Stage 3 (odd_2952) atlases."""
    target_layer = sae.target_block
    F_dim = sae.d_hidden

    # Stage 1: odd_ref_512 mapped cleanly to base positions (6 bp per 6-mer)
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
        strip_t = 11  # skip 66 bp edge

        for i0 in range(0, len(records), bs):
            batch = records[i0 : i0 + bs]
            seqs = [sanitize_acgt(r["sequence"][:2046]) for r in batch]
            ids = tokenize_fixed_6mers(tokenizer, seqs, 342, device)
            h = forward_ntv2_layer(model, ids, target_layer)  # [B, 342, d]
            for bi, rec in enumerate(batch):
                idx = i0 + bi
                hb = h[bi, 1 + strip_t : 342 - strip_t, :]  # [319, d]
                z = sae.encode(hb)  # [319, F]
                ab = (z > 0).to(torch.float32)
                feat_cnt += ab.sum(dim=0, dtype=torch.float64)
                feat_sum += z.sum(dim=0, dtype=torch.float64)
                feat_run_cont += (ab[1:] * ab[:-1]).sum(dim=0, dtype=torch.float64)
                # Per-6-mer mean phyloP aligned to [6*strip_t : 2046 - 6*strip_t]
                ph_6 = phylop_all[idx, 6 * strip_t : 2046 - 6 * strip_t].reshape(-1, 6)
                ph_m = np.nanmean(ph_6, axis=1)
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
        print(f"  [nt-st1] Saved {st1_path.name} in {time.time()-t0:.1f}s", flush=True)

    # Stage 2: odd_dhs_12k (510 bp = 85 6-mers; central 21 6-mers = 126 bp summit core)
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
        win_bp = 510  # 85 x 6
        half = 255
        core_lo, core_hi = 1 + 32, 1 + 53  # central 21 6-mers = 126 bp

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
            ids = tokenize_fixed_6mers(tokenizer, seqs, 86, device)
            h_core = forward_ntv2_layer(model, ids, target_layer)[:, core_lo:core_hi, :]  # [B, 21, d]
            B_c = h_core.shape[0]
            z_m = sae.encode(h_core.reshape(-1, sae.d_in)).reshape(B_c, 21, F_dim).mean(dim=1)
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
        print(f"  [nt-st2] Saved {st2_path.name} in {time.time()-t0:.1f}s", flush=True)

    # Stage 3: odd_common_snps_2952 -> compute neutral odd_med_u + idf_64 + odd-chr reference mean/std!
    st3_path = out_dir / "stage3_odd_weights.npz"
    if not st3_path.exists():
        t0 = time.time()
        st1 = np.load(st1_path, allow_pickle=True)
        st2 = np.load(st2_path, allow_pickle=True)
        df_odd = pd.read_csv(bundle_dir / "odd_common_snps_2952.tsv", sep="\t")
        m_com = (df_odd["role"] == "common_af05").values
        # Score all 2,952 odd SNPs (2-phase 6-mer averaged, central 23 6-mers = 138 bp)
        a64_all = np.zeros((len(df_odd), F_dim), dtype=np.float32)
        win_bp = 2046
        n_tok = 342
        for phase in (0, 3):
            half_l = 1020 + phase
            tok_c = 1 + (half_l // 6)  # 171
            lo, hi = tok_c - 11, tok_c + 12  # 23 6-mers = 138 bp
            for i0 in range(0, len(df_odd), bs):
                i1 = min(i0 + bs, len(df_odd))
                B = i1 - i0
                r_s, a_s = [], []
                for idx in range(i0, i1):
                    ch = "chr" + str(df_odd["chrom"].iloc[idx]).replace("chr", "")
                    p0 = int(df_odd["pos1"].iloc[idx]) - 1
                    ref_b = str(df_odd["ref"].iloc[idx]).upper()
                    alt_b = str(df_odd["alt"].iloc[idx]).upper()
                    sr = sanitize_acgt(odd_fastas[ch][p0 - half_l : p0 - half_l + win_bp])
                    sr = sr[:half_l] + ref_b + sr[half_l + 1 :]
                    sa = sr[:half_l] + alt_b + sr[half_l + 1 :]
                    r_s.append(sr); a_s.append(sa)
                ids = tokenize_fixed_6mers(tokenizer, r_s + a_s, n_tok, device)
                h = forward_ntv2_layer(model, ids, target_layer)[:, lo:hi, :]  # [2B, 23, d]
                zr = sae.encode(h[:B].reshape(-1, sae.d_in)).reshape(B, 23, F_dim)
                za = sae.encode(h[B:].reshape(-1, sae.d_in)).reshape(B, 23, F_dim)
                a64_all[i0:i1] += 0.5 * (za - zr).abs().sum(dim=1).cpu().numpy()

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
        print(f"  [nt-st3] Saved {st3_path.name} (odd_med_u={odd_med_u:.2f}) in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def score_variants_nt(model, tokenizer, sae: s6e.InferJumpReLUSAE, wt: dict, df_snvs: pd.DataFrame,
                      id_col: str, pos_col: str, even_fastas: dict, out_tsv: Path, device: torch.device, bs: int = 32):
    if out_tsv.exists():
        print(f"[nt-score] Exists: {out_tsv.name}", flush=True)
        return
    t0 = time.time()
    target_layer = sae.target_block
    F_dim = sae.d_hidden
    w_keys = ["w_cds_ph03", "w_nc_dhs", "w_nc_enh", "w_nc_reg", "w_ph03", "w_idf_ph_pos", "w_ph_neg"]
    W_mat = torch.tensor(np.column_stack([wt[k] for k in w_keys]), device=device, dtype=torch.float32)
    med_u = float(wt["odd_med_u"])

    N = len(df_snvs)
    win_bp = 2046
    n_tok = 342
    dl2_acc = np.zeros(N, dtype=np.float32)
    l0_acc = np.zeros(N, dtype=np.float32)
    u64_acc = np.zeros(N, dtype=np.float32)
    proj_acc = np.zeros((N, len(w_keys)), dtype=np.float32)
    ref_ok = np.zeros(N, dtype=np.int8)

    for phase in (0, 3):
        half_l = 1020 + phase
        tok_c = 1 + (half_l // 6)
        lo, hi = tok_c - 11, tok_c + 12  # 23 6-mers = 138 bp
        for i0 in range(0, N, bs):
            i1 = min(i0 + bs, N)
            B = i1 - i0
            r_s, a_s = [], []
            for bi, idx in enumerate(range(i0, i1)):
                ch = "chr" + str(df_snvs["chrom"].iloc[idx]).replace("chr", "")
                p0 = int(df_snvs[pos_col].iloc[idx]) - 1
                ref_b = str(df_snvs["ref"].iloc[idx]).upper()
                alt_b = str(df_snvs["alt"].iloc[idx]).upper()
                raw_r = even_fastas[ch][p0 - half_l : p0 - half_l + win_bp].upper()
                if phase == 0 and raw_r[half_l] == ref_b:
                    ref_ok[idx] = 1
                sr = sanitize_acgt(raw_r)
                sr = sr[:half_l] + ref_b + sr[half_l + 1 :]
                sa = sr[:half_l] + alt_b + sr[half_l + 1 :]
                r_s.append(sr); a_s.append(sa)
            ids = tokenize_fixed_6mers(tokenizer, r_s + a_s, n_tok, device)
            h = forward_ntv2_layer(model, ids, target_layer)[:, lo:hi, :]
            hr, ha = h[:B], h[B:]
            dl2_acc[i0:i1] += 0.5 * (ha.float() - hr.float()).norm(dim=-1).mean(dim=-1).cpu().numpy()
            zr = sae.encode(hr.reshape(-1, sae.d_in)).reshape(B, 23, F_dim)
            za = sae.encode(ha.reshape(-1, sae.d_in)).reshape(B, 23, F_dim)
            a64 = (za - zr).abs().sum(dim=1)  # [B, F]
            l0_acc[i0:i1] += 0.5 * (zr > 0).float().sum(dim=-1).mean(dim=-1).cpu().numpy()
            u64_acc[i0:i1] += 0.5 * a64.sum(dim=-1).cpu().numpy()
            proj_acc[i0:i1] += 0.5 * (a64 @ W_mat).cpu().numpy()
            if (i0 // bs) % 100 == 0 or i1 == N:
                print(f"  [nt-score:{out_tsv.stem}] phase={phase} {i1}/{N} ({time.time()-t0:.1f}s)", flush=True)

    denom = u64_acc + med_u
    out_df = pd.DataFrame({
        id_col: df_snvs[id_col].astype(str).values,
        "ref_match_hg38": ref_ok,
        "sae_ref_l0": l0_acc,
        "dense_l2_w64": np.log1p(np.maximum(dl2_acc, 0.0)),
        "u64": u64_acc,
        "cds_ph03": proj_acc[:, 0] / denom,
        "nc_dhs_phpos_cdsLT15": np.log1p(np.maximum(proj_acc[:, 1] / denom, 0.0)),
        "nc_ph03_enhPromCTCF": proj_acc[:, 2] / denom,
        "nc_ph03_regDom": proj_acc[:, 3] / denom,
        "orig_ph03": proj_acc[:, 4] / denom,
        "orig_m4_ratio": np.log((proj_acc[:, 5] + 0.05 * med_u) / (proj_acc[:, 6] + 0.05 * med_u)),
    })
    out_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"[nt-score] Saved {out_tsv.name} ({N:,} SNVs) in {time.time()-t0:.1f}s", flush=True)


def run_one_ntv2(tag: str, work_dir: Path, bucket_prefix: str, device: torch.device):
    gcs_model = f"{bucket_prefix}/{tag}"
    if gcs_exists(f"{gcs_model}/MODEL_DONE"):
        print(f"[skip] {tag} already has MODEL_DONE in GCS!", flush=True)
        return
    out_dir = work_dir / "out" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = work_dir / "step6e_bundle"
    spec = NTV2_SPECS[tag]
    print(f"\n================================================================", flush=True)
    print(f"[START NT-v2 MODEL] {tag} | {spec['hf_repo']}", flush=True)
    print(f"================================================================", flush=True)

    odd_fastas = s6c.ensure_odd_hg38_fastas(work_dir / "hg38_odd")
    even_fastas = s6e.load_chrom_fastas(s6e.EVEN_CHROMS, work_dir / "hg38_even")

    tokenizer = AutoTokenizer.from_pretrained(spec["hf_repo"], trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(spec["hf_repo"], trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tg_df = pd.read_csv(bundle_dir / "sealed_tg_4200.tsv", sep="\t")
    llr_tsv = out_dir / "sealed_tg_raw_llr.tsv"
    score_sealed_tg_masked_llr(model, tokenizer, tg_df, even_fastas, llr_tsv, device, bs=spec["bs"])
    gcs_cp(str(llr_tsv), f"{gcs_model}/sealed_tg_raw_llr.tsv")

    pilot_json = out_dir / "odd_layer_pilot.json"
    pilot = run_odd_layer_pilot_nt(model, tokenizer, spec["cand_layers"], bundle_dir, pilot_json, device, bs=spec["bs"])
    gcs_cp(str(pilot_json), f"{gcs_model}/odd_layer_pilot.json")
    target_layer = int(pilot["best_layer"])

    sae_ckpt = train_matched_sae_nt(model, tokenizer, tag, target_layer, odd_fastas, out_dir, gcs_model, device, bs=spec["bs"])
    sae = s6e.InferJumpReLUSAE(sae_ckpt, device)

    build_odd_atlases_nt(model, tokenizer, sae, odd_fastas, bundle_dir, out_dir, device, bs=spec["bs"])
    for fn in ["stage1_odd_cons_motif_atlas.npz", "stage2_odd_dhs_12k_atlas.npz", "stage3_odd_weights.npz"]:
        gcs_cp(str(out_dir / fn), f"{gcs_model}/{fn}")

    wt = dict(np.load(out_dir / "stage3_odd_weights.npz", allow_pickle=True))
    tg_scores = out_dir / "sealed_tg_scores.tsv"
    score_variants_nt(model, tokenizer, sae, wt, tg_df, "var_uid", "pos", even_fastas, tg_scores, device, bs=spec["bs"])
    gcs_cp(str(tg_scores), f"{gcs_model}/sealed_tg_scores.tsv")

    p500_snvs = pd.read_csv(work_dir / "prospective500_snvs_annotated.tsv", sep="\t")
    u_snvs = p500_snvs[["variant_id", "chrom", "pos1", "ref", "alt"]].drop_duplicates("variant_id").reset_index(drop=True)
    p500_scores = out_dir / "p500_scores.tsv"
    score_variants_nt(model, tokenizer, sae, wt, u_snvs, "variant_id", "pos1", even_fastas, p500_scores, device, bs=spec["bs"])
    gcs_cp(str(p500_scores), f"{gcs_model}/p500_scores.tsv")

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE {tag} layer={target_layer} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_model}/MODEL_DONE")
    print(f"[DONE NT-v2 MODEL] {tag} -> uploaded MODEL_DONE", flush=True)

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
    ap.add_argument("--models", type=str, default="ntv2_50m,ntv2_100m,ntv2_250m,ntv2_500m")
    ap.add_argument("--no-chain-paper-suite", action="store_true")
    args = ap.parse_args()
    work_dir = Path(args.work_dir)
    device = torch.device("cuda")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not args.no_chain_paper_suite:
        for extra_nt in ["ntv1_2500m", "ntv1_2500m_1000g"]:
            if extra_nt not in models:
                models.append(extra_nt)

    for tag in models:
        try:
            run_one_ntv2(tag, work_dir, args.bucket_prefix, device)
        except Exception as e:
            print(f"[nt-ERROR] {tag} failed: {e}", flush=True)
            import traceback
            traceback.print_exc()

    if not args.no_chain_paper_suite:
        script_dir = Path(__file__).resolve().parent
        # Part C: Additional DNA-LM families (Carbon 500M/3B/8B + GENERator 1.2B/3B + HyenaDNA single-species control)
        s9h = script_dir / "step9h_gcp_more_families.py"
        if s9h.exists():
            print("\n================================================================", flush=True)
            print("[CHAIN PART C] Launching step9h_gcp_more_families.py (Carbon + GENERator + HyenaDNA)", flush=True)
            print("================================================================", flush=True)
            subprocess.run([
                sys.executable, "-u", str(s9h),
                "--work-dir", str(work_dir),
                "--bucket-prefix", args.bucket_prefix,
                "--models", "carbon_500m,carbon_3b,carbon_8b,generator_1.2b,generator_3b,hyenadna_large_1m",
            ], check=False)

        # Part D: Fair Odd-Chr Dense Linear Probe Control (NO SAE!) across Evo 2 scaling ladder
        s9g = script_dir / "step9g_gcp_dense_probe_control.py"
        if s9g.exists():
            print("\n================================================================", flush=True)
            print("[CHAIN PART D] Launching step9g_gcp_dense_probe_control.py (Fair Dense Probes, NO SAE)", flush=True)
            print("================================================================", flush=True)
            subprocess.run([
                sys.executable, "-u", str(s9g),
                "--work-dir", str(work_dir),
                "--bucket-prefix", args.bucket_prefix,
                "--models", "evo2_1b_base,evo2_20b,evo2_7b_base,evo2_7b",
            ], check=False)


if __name__ == "__main__":
    main()
