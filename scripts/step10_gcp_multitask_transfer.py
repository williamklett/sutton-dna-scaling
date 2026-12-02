"""Step 10 (GCP GPU): Zero-Shot Multi-Task Transfer of All 16 Frozen SUTTON SAEs.

Evaluates ALL 16 already-trained, frozen odd-chromosome SAEs (ZERO retraining, ZERO
weight changes, ZERO even-chromosome leakage) across 3 independent human genetics
benchmarks bundled into 6,401 unique strictly even-chromosome SNVs:
  1. TraitGym Mendelian Non-Coding (songlab/omim_traitgym, even chr: N = 740)
  2. GTEx v8 Fine-Mapped Causal eQTLs (marin-dna/evals_eqtl, 49 tissues, even chr: N = 3,854)
  3. Kircher / CAGI5 Saturation-Mutagenesis MPRA (gonzalobenegas/sat_mut_mpra, 7 elements, even chr: N = 1,810)

For every model, computes and uploads to GCS:
  - `multitask_raw_llr.tsv`: Raw zero-shot backbone LLR & absLLR (all 15 full models; skipped for truncated evo2_20b)
  - `multitask_scores.tsv`:  Frozen SAE SUTTON components (`cds_ph03`, `nc_dhs_phpos_cdsLT15`, etc.), `dense_l2_w64`, `sae_ref_l0`
  - `MODEL_DONE`:            Idempotent completion sentinel for crash/preemption-safe resumption.
"""

import argparse
import gc
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step6c_train_evo2_20b_human_sae as s6c
import step6e_colab_score_20b_sae as s6e
import step9a_gcp_evo2_scaling as s9a
import step9b_gcp_ntv2_scaling as s9b
import step9h_gcp_more_families as s9h

# Exact frozen SAE checkpoint filenames verified in GCS
SAE_CKPT_MAP = {
    "ntv2_50m":         "sae_ntv2_50m_l10_61Mbp_infer.pt",
    "ntv2_100m":        "sae_ntv2_100m_l11_61Mbp_infer.pt",
    "ntv2_250m":        "sae_ntv2_250m_l15_61Mbp_infer.pt",
    "ntv2_500m":        "sae_ntv2_500m_l23_61Mbp_infer.pt",
    "ntv1_2500m":       "sae_ntv1_2500m_l28_61Mbp_infer.pt",
    "ntv1_2500m_1000g": "sae_ntv1_2500m_1000g_l18_61Mbp_infer.pt",
    "generator_1.2b":   "sae_generator_1.2b_l24_61Mbp_infer.pt",
    "generator_3b":     "sae_generator_3b_l27_61Mbp_infer.pt",
    "carbon_500m":      "sae_carbon_500m_l26_61Mbp_infer.pt",
    "carbon_3b":        "sae_carbon_3b_l15_61Mbp_infer.pt",
    "carbon_8b":        "sae_carbon_8b_l30_61Mbp_infer.pt",
    "hyenadna_large_1m":"sae_hyenadna_large_1m_l8_61Mbp_infer.pt",
    "evo2_1b_base":     "sae_evo2_1b_base_b17_61M_infer.pt",
    "evo2_7b_base":     "sae_evo2_7b_base_b26_61M_infer.pt",
    "evo2_7b":          "sae_evo2_7b_b26_61M_infer.pt",
    "evo2_20b":         "sae_evo2_20b_b19_61M_infer.pt",
}

DEFAULT_ORDER = [
    # Fast masked / Hyena models (~15 min total)
    "ntv2_50m", "ntv2_100m", "ntv2_250m", "ntv2_500m", "hyenadna_large_1m",
    "ntv1_2500m", "ntv1_2500m_1000g",
    # Causal 6-mer families (~35 min total)
    "generator_1.2b", "generator_3b",
    "carbon_500m", "carbon_3b", "carbon_8b",
    # Evo 2 family (1B -> 7B_base -> 7B -> 20B)
    "evo2_1b_base", "evo2_7b_base", "evo2_7b", "evo2_20b",
]


def gcs_exists(uri: str) -> bool:
    return subprocess.run(["gcloud", "storage", "ls", uri], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def gcs_cp(src: str, dst: str) -> bool:
    return subprocess.run(["gcloud", "storage", "cp", src, dst, "--quiet"]).returncode == 0


def ensure_local(local_path: Path, gcs_uri: str) -> Path:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if not local_path.exists():
        ok = gcs_cp(gcs_uri, str(local_path))
        if not ok or not local_path.exists():
            raise RuntimeError(f"Failed to fetch {gcs_uri} -> {local_path}")
    return local_path


@torch.inference_mode()
def score_evo2_multitask_chunked(
    model, tokenizer, sae: s6e.InferJumpReLUSAE, wt: dict, df_snvs: pd.DataFrame,
    even_fastas: dict, out_dir: Path, gcs_mt_model: str, device: torch.device,
    batch_pairs: int = 8, chunk_size: int = 2000,
):
    """Exact bit-identical Evo 2 SAE + Dense L2 scorer (matches step9a score_p500_chunked_fast)."""
    final_tsv = out_dir / "multitask_scores.tsv"
    gcs_final = f"{gcs_mt_model}/multitask_scores.tsv"
    if final_tsv.exists():
        print(f"[mt-evo2] Exists locally: {final_tsv.name}", flush=True)
        return
    if gcs_exists(gcs_final):
        gcs_cp(gcs_final, str(final_tsv))
        return

    chunks_dir = out_dir / "mt_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    w_keys = ["w_cds_ph03", "w_nc_dhs", "w_nc_enh", "w_nc_reg", "w_ph03", "w_idf_ph_pos", "w_ph_neg"]
    W_mat = torch.tensor(np.column_stack([wt[k] for k in w_keys]), device=device, dtype=torch.float32)
    med_u = float(wt["odd_med_u"])

    win_len = 2049
    half = win_len // 2
    alt_lo, alt_hi = half, half + 65
    N = len(df_snvs)
    n_chunks = (N + chunk_size - 1) // chunk_size
    t_all = time.time()

    for ci in range(n_chunks):
        c_tsv = chunks_dir / f"chunk_{ci:04d}.tsv"
        gcs_c = f"{gcs_mt_model}/mt_chunks/chunk_{ci:04d}.tsv"
        if not c_tsv.exists() and gcs_exists(gcs_c):
            gcs_cp(gcs_c, str(c_tsv))
        if c_tsv.exists():
            continue

        c0 = ci * chunk_size
        c1 = min(c0 + chunk_size, N)
        sub_df = df_snvs.iloc[c0:c1].reset_index(drop=True)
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
                p0 = int(sub_df["pos"].iloc[idx]) - 1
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
                a64_acc += 0.5 * (za - zr).abs().sum(dim=1)
                l0_acc += 0.5 * (zr > 0).float().sum(dim=-1).mean(dim=-1).cpu().numpy()

            u64 = a64_acc.sum(dim=-1).cpu().numpy()
            proj = (a64_acc @ W_mat).cpu().numpy()
            for bi in range(B):
                u_i = float(u64[bi])
                denom = u_i + med_u
                rows.append({
                    "var_uid": str(sub_df["var_uid"].iloc[i0 + bi]),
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
        print(f"  [mt-evo2] chunk {ci+1}/{n_chunks} ({c1}/{N}) in {time.time()-t_c:.1f}s (total {(time.time()-t_all)/60:.1f}m)", flush=True)

    dfs = [pd.read_csv(chunks_dir / f"chunk_{ci:04d}.tsv", sep="\t") for ci in range(n_chunks)]
    df_all = pd.concat(dfs, ignore_index=True)
    assert len(df_all) == N
    df_all.to_csv(final_tsv, sep="\t", index=False)
    gcs_cp(str(final_tsv), gcs_final)
    print(f"[mt-evo2] Merged & uploaded {final_tsv.name} ({N:,} SNVs)", flush=True)


def run_one_model(tag: str, work_dir: Path, bucket_prefix: str, ckpt_root: str, df_snvs: pd.DataFrame, even_fastas: dict, device: torch.device):
    gcs_mt = f"{bucket_prefix}/multitask_transfer/{tag}"
    if gcs_exists(f"{gcs_mt}/MODEL_DONE"):
        print(f"[skip] {tag} already has multitask MODEL_DONE in GCS!", flush=True)
        return

    out_dir = work_dir / "multitask_transfer" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_model_dir = work_dir / "out" / tag
    cache_model_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================================================================", flush=True)
    print(f"[STEP 10 MULTI-TASK TRANSFER] {tag} | N={len(df_snvs):,} SNVs", flush=True)
    print(f"================================================================", flush=True)

    # 1. Masked 6-mer NT family
    if tag in s9b.NTV2_SPECS:
        spec = s9b.NTV2_SPECS[tag]
        gcs_src = f"{bucket_prefix}/{tag}"
        sae_ckpt = ensure_local(cache_model_dir / SAE_CKPT_MAP[tag], f"{gcs_src}/{SAE_CKPT_MAP[tag]}")
        wt_path = ensure_local(cache_model_dir / "stage3_odd_weights.npz", f"{gcs_src}/stage3_odd_weights.npz")
        wt = dict(np.load(wt_path, allow_pickle=True))

        tokenizer = AutoTokenizer.from_pretrained(spec["hf_repo"], trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained(spec["hf_repo"], trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        llr_tsv = out_dir / "multitask_raw_llr.tsv"
        if not llr_tsv.exists() and gcs_exists(f"{gcs_mt}/multitask_raw_llr.tsv"):
            gcs_cp(f"{gcs_mt}/multitask_raw_llr.tsv", str(llr_tsv))
        s9b.score_sealed_tg_masked_llr(model, tokenizer, df_snvs, even_fastas, llr_tsv, device, bs=spec["bs"])
        gcs_cp(str(llr_tsv), f"{gcs_mt}/multitask_raw_llr.tsv")

        sae = s6e.InferJumpReLUSAE(sae_ckpt, device)
        sc_tsv = out_dir / "multitask_scores.tsv"
        s9b.score_variants_nt(model, tokenizer, sae, wt, df_snvs, "var_uid", "pos", even_fastas, sc_tsv, device, bs=spec["bs"])
        gcs_cp(str(sc_tsv), f"{gcs_mt}/multitask_scores.tsv")
        hf_repo = spec["hf_repo"]

    # 2. Causal HF families (GENERator, Carbon, HyenaDNA)
    elif tag in s9h.FAMILY_SPECS:
        spec = s9h.FAMILY_SPECS[tag]
        gcs_src = f"{bucket_prefix}/{tag}"
        sae_ckpt = ensure_local(cache_model_dir / SAE_CKPT_MAP[tag], f"{gcs_src}/{SAE_CKPT_MAP[tag]}")
        wt_path = ensure_local(cache_model_dir / "stage3_odd_weights.npz", f"{gcs_src}/stage3_odd_weights.npz")
        wt = dict(np.load(wt_path, allow_pickle=True))

        tokenizer = AutoTokenizer.from_pretrained(spec["hf_repo"], trust_remote_code=True)
        td = torch.bfloat16 if spec["dtype"] == "bf16" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(spec["hf_repo"], trust_remote_code=True, torch_dtype=td).to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        llr_tsv = out_dir / "multitask_raw_llr.tsv"
        if not llr_tsv.exists() and gcs_exists(f"{gcs_mt}/multitask_raw_llr.tsv"):
            gcs_cp(f"{gcs_mt}/multitask_raw_llr.tsv", str(llr_tsv))
        s9h.score_sealed_tg_causal_llr(model, tokenizer, spec, df_snvs, even_fastas, llr_tsv, device)
        gcs_cp(str(llr_tsv), f"{gcs_mt}/multitask_raw_llr.tsv")

        sae = s6e.InferJumpReLUSAE(sae_ckpt, device)
        sc_tsv = out_dir / "multitask_scores.tsv"
        s9h.score_and_save(model, tokenizer, sae, spec, wt, df_snvs, "var_uid", "pos", even_fastas, sc_tsv, device)
        gcs_cp(str(sc_tsv), f"{gcs_mt}/multitask_scores.tsv")
        hf_repo = spec["hf_repo"]

    # 3. Evo 2 family (1B_base, 7B_base, 7B, 20B)
    elif tag in ("evo2_1b_base", "evo2_7b_base", "evo2_7b", "evo2_20b"):
        if tag == "evo2_20b":
            sae_ckpt = ensure_local(cache_model_dir / SAE_CKPT_MAP[tag], f"{ckpt_root}/run3_60m/{SAE_CKPT_MAP[tag]}")
            gcs_atlas = f"{ckpt_root}/step6e_61m_raw"
            bs = 4
            hf_repo = "arcinstitute/evo2_20b"
        else:
            gcs_atlas = f"{bucket_prefix}/{tag}"
            sae_ckpt = ensure_local(cache_model_dir / SAE_CKPT_MAP[tag], f"{gcs_atlas}/{SAE_CKPT_MAP[tag]}")
            bs = s9a.MODEL_SPECS[tag]["score_bs"]
            hf_repo = s9a.MODEL_SPECS[tag]["hf_repo"]

        for fn in [
            "stage1_20b_odd_cons_motif_atlas.npz",
            "stage2_20b_odd_dhs_12k_atlas.npz",
            "stage3_20b_odd_2952_sparse.npz",
            "stage3_20b_odd_2952_sparse.tsv",
        ]:
            ensure_local(cache_model_dir / fn, f"{gcs_atlas}/{fn}")
        wt = s9a.fit_frozen_odd_weights(cache_model_dir)
        sae = s6e.InferJumpReLUSAE(sae_ckpt, device)

        if tag == "evo2_20b":
            model, tokenizer = s6c.load_truncated_evo2_20b(sae.target_block, "", "0", device)
        else:
            model, tokenizer, _, _ = s9a.load_full_evo2(tag, device)
            llr_tsv = out_dir / "multitask_raw_llr.tsv"
            if not llr_tsv.exists() and gcs_exists(f"{gcs_mt}/multitask_raw_llr.tsv"):
                gcs_cp(f"{gcs_mt}/multitask_raw_llr.tsv", str(llr_tsv))
            s9a.score_sealed_tg_raw_llr(model, tokenizer, df_snvs, even_fastas, llr_tsv, device, batch_pairs=bs)
            gcs_cp(str(llr_tsv), f"{gcs_mt}/multitask_raw_llr.tsv")
            # Truncate cleanly at SAE target block for fast SAE scoring
            model.blocks = nn.ModuleList(list(model.blocks)[: sae.target_block + 1])
            if hasattr(model, "norm") and model.norm is not None:
                del model.norm
                model.norm = None
            gc.collect()
            torch.cuda.empty_cache()

        score_evo2_multitask_chunked(model, tokenizer, sae, wt, df_snvs, even_fastas, out_dir, gcs_mt, device, batch_pairs=bs)
    else:
        raise ValueError(f"Unknown model tag: {tag}")

    done_f = out_dir / "MODEL_DONE"
    done_f.write_text(f"DONE multitask {tag} N={len(df_snvs)} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    gcs_cp(str(done_f), f"{gcs_mt}/MODEL_DONE")
    print(f"[DONE MULTI-TASK] {tag} -> uploaded MODEL_DONE", flush=True)

    del model, sae
    gc.collect()
    torch.cuda.empty_cache()
    hf_cache_dir = work_dir / "hf_cache" / "hub" / ("models--" + hf_repo.replace("/", "--"))
    if hf_cache_dir.exists():
        shutil.rmtree(hf_cache_dir, ignore_errors=True)
        print(f"[clean] Freed HF cache for {tag}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, required=True)
    ap.add_argument("--bucket-prefix", type=str, default="gs://evo2-sae-wk-20261129-ckpts/scaling_law")
    ap.add_argument("--ckpt-root", type=str, default="gs://evo2-sae-wk-20261129-ckpts")
    ap.add_argument("--models", type=str, default=",".join(DEFAULT_ORDER))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    snv_tsv = work_dir / "multitask_transfer" / "sealed_multitask_unique_snvs.tsv"
    ensure_local(snv_tsv, f"{args.bucket_prefix}/multitask_transfer/sealed_multitask_unique_snvs.tsv")
    df_snvs = pd.read_csv(snv_tsv, sep="\t")
    print(f"[step10] Loaded {len(df_snvs):,} unique sealed even-chr SNVs from {snv_tsv}", flush=True)

    even_fastas = s6e.load_chrom_fastas(s6e.EVEN_CHROMS + ["chrX"], work_dir / "hg38_even")
    device = torch.device("cuda")

    for tag in [m.strip() for m in args.models.split(",") if m.strip()]:
        try:
            run_one_model(tag, work_dir, args.bucket_prefix, args.ckpt_root, df_snvs, even_fastas, device)
        except Exception as e:
            print(f"[step10-ERROR] {tag} failed: {e}", flush=True)
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
