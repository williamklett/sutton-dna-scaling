"""Evaluate the 2x2 + No-SAE Control Phenotype-Conditioned Mechanistic Plausibility study:
  - Arm 0 (NO-SAE Control): Phenotype + +-30 bp DNA [ref/alt] ONLY (zero SAE!)
  - Old Arm A (Pheno-Blind SAE Only): No phenotype, no DNA, top-7 SAE only
  - Old Arm B (Pheno-Blind Scalar + SAE): No phenotype, no DNA, scalar + top-7 SAE
  - New Arm 1 (Pheno + DNA + Decomposed 32k SAE, NO scalar)
  - New Arm 2 (Pheno + DNA + Scalar + Decomposed 32k SAE)
  - Blends with scalar M2_Sharp / M4_Ratio + exact within-block SuSiE-RSS on HD (n = 11)
  - Stratified 20-group TraitGym UKBB Complex (200 SNPs) + paired Wilcoxon tests vs Arm 0 & Scalars.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

sys.path.insert(0, "/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/scripts")
import step5c_evaluate_generic_deconv as s5

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
V1_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval")
V2_DIR = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval_v2_pheno")


def z_within(v):
    v = np.asarray(v, dtype=np.float64)
    sd = float(np.nanstd(v))
    z = (v - float(np.nanmean(v))) / (sd if sd > 1e-8 else 1.0)
    return np.where(np.isfinite(z), z, 0.0)


def rank_metrics(scores, target_idx):
    s = np.asarray(scores, dtype=np.float64)
    s = np.where(np.isfinite(s), s, -1e18)
    t_val = s[target_idx]
    gt = int(np.sum(s > t_val))
    eq = int(np.sum(s == t_val))
    rk = gt + 0.5 * (eq + 1.0)
    n = len(s)
    pct = 1.0 - (rk - 1.0) / max(n - 1, 1)
    return rk, pct, 1.0 / rk


def main():
    key1 = json.loads((V1_DIR / "SECRET_answer_key.json").read_text())
    sc1 = json.loads((V1_DIR / "subagent_scores.json").read_text())
    key2 = json.loads((V2_DIR / "SECRET_answer_key_v2.json").read_text())
    sc2 = json.loads((V2_DIR / "subagent_scores_v2.json").read_text())

    # Map v1 scores by (bench_rsid, variant_id) and (match_group, var_uid) so all arms align cleanly!
    v1_hd_A, v1_hd_B = {}, {}
    for s in key1["hd"]:
        for v in s["variants"]:
            k = (s["bench_rsid"], v["variant_id"])
            v1_hd_A[k] = float(sc1["hd_armA"][v["anon_id"]]["score"])
            v1_hd_B[k] = float(sc1["hd_armB"][v["anon_id"]]["score"])

    v1_tg_A, v1_tg_B = {}, {}
    for g in key1["tg"]:
        for v in g["variants"]:
            k = (g["match_group"], v["var_uid"])
            v1_tg_A[k] = float(sc1["tg_armA"][v["anon_id"]]["score"])
            v1_tg_B[k] = float(sc1["tg_armB"][v["anon_id"]]["score"])

    # Completeness audit
    exp_hd = {v["anon_id"] for s in key2["hd"] for v in s["variants"]}
    exp_tg = {v["anon_id"] for g in key2["tg"] for v in g["variants"]}
    for name, d, exp in [
        ("hd_arm0_nosae", sc2["hd_arm0"], exp_hd),
        ("hd_arm1_pheno_sae", sc2["hd_arm1"], exp_hd),
        ("hd_arm2_pheno_scalar_sae", sc2["hd_arm2"], exp_hd),
        ("tg_arm0_nosae", sc2["tg_arm0"], exp_tg),
        ("tg_arm1_pheno_sae", sc2["tg_arm1"], exp_tg),
        ("tg_arm2_pheno_scalar_sae", sc2["tg_arm2"], exp_tg),
    ]:
        miss = sorted(exp - set(d.keys()))
        print(f"Audit {name:26s}: {len(d)}/{len(exp)} (missing={len(miss)})")

    # =========================================================
    # 1. HD GWAS High-LD (r2 >= 0.8, n = 11)
    # =========================================================
    hd_df = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    vid_to_hd = {v: i for i, v in enumerate(hd_df["variant_id"].values)}
    signed_ld = {}
    for lid in sorted(hd_df["locus_id"].unique()):
        p = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            vids = [str(v) for v in d["variant_ids"]]
            signed_ld[lid] = (vids, {v: i for i, v in enumerate(vids)}, d["R"], d["z_alt"], float(d["n_gwas"]))

    hd_methods = [
        "External_CADD_v17",
        "Scalar_M2_Sharp",
        "Scalar_M4_Ratio",
        "Control_Arm0_Pheno_DNA_NoSAE",
        "BlindV1_ArmA_NoPheno_SAE",
        "BlindV1_ArmB_NoPheno_ScalarSAE",
        "PhenoV2_Arm1_Pheno_DNA_SAE",
        "PhenoV2_Blend_M2_plus_Arm1",
        "PhenoV2_Blend_M4_plus_Arm1",
        "PhenoV2_Arm2_Pheno_DNA_ScalarSAE",
    ]
    hd_ev = {m: {"rks": [], "pcts": [], "mrrs": [], "pips": [], "srks": [], "elbos": []} for m in hd_methods}
    unif_rks, unif_pips, unif_elbos = [], [], []
    pb_rows = []

    for sinfo in sorted(key2["hd"], key=lambda x: (x["bench_tier"], x["bench_gene"], x["bench_rsid"])):
        lid = sinfo["locus_id"]
        vlist = sinfo["variants"]
        t_idx = next(i for i, v in enumerate(vlist) if v["is_target"])
        vids = [v["variant_id"] for v in vlist]
        brs = sinfo["bench_rsid"]

        cadd = np.array([v["cadd"] if v["cadd"] is not None else np.nan for v in vlist], dtype=np.float64)
        m2 = np.array([v["m2"] for v in vlist], dtype=np.float64)
        m4 = np.array([v["m4"] for v in vlist], dtype=np.float64)
        a0 = np.array([float(sc2["hd_arm0"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        v1A = np.array([v1_hd_A[(brs, v["variant_id"])] for v in vlist], dtype=np.float64)
        v1B = np.array([v1_hd_B[(brs, v["variant_id"])] for v in vlist], dtype=np.float64)
        a1 = np.array([float(sc2["hd_arm1"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        a2 = np.array([float(sc2["hd_arm2"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)

        vecs = {
            "External_CADD_v17": cadd,
            "Scalar_M2_Sharp": m2,
            "Scalar_M4_Ratio": m4,
            "Control_Arm0_Pheno_DNA_NoSAE": a0,
            "BlindV1_ArmA_NoPheno_SAE": v1A,
            "BlindV1_ArmB_NoPheno_ScalarSAE": v1B,
            "PhenoV2_Arm1_Pheno_DNA_SAE": a1,
            "PhenoV2_Blend_M2_plus_Arm1": 0.5 * (z_within(m2) + z_within(a1)),
            "PhenoV2_Blend_M4_plus_Arm1": 0.5 * (z_within(m4) + z_within(a1)),
            "PhenoV2_Arm2_Pheno_DNA_ScalarSAE": a2,
        }

        _, v2i, R_all, z_all, n_gwas = signed_ld[lid]
        idx_ld = np.array([v2i[vid] for vid in vids], dtype=int)
        R_blk, z_blk = R_all[np.ix_(idx_ld, idx_ld)], z_all[idx_ld]
        res_u = s5.susie_rss(z_blk, R_blk, n=n_gwas, L=1, prior_weights=None, min_s_reg=0.05)
        u_rk, _, _ = rank_metrics(res_u["pip"], t_idx)
        unif_rks.append(u_rk); unif_pips.append(float(res_u["pip"][t_idx])); unif_elbos.append(float(res_u["elbo"]))

        row = {"bench_rsid": brs, "gene": sinfo["bench_gene"], "n": len(vlist)}
        for m in hd_methods:
            rk, pct, mrr = rank_metrics(vecs[m], t_idx)
            hd_ev[m]["rks"].append(rk); hd_ev[m]["pcts"].append(pct); hd_ev[m]["mrrs"].append(mrr)
            z_pr = np.clip(z_within(vecs[m]), -3.0, 5.0)
            pw = np.exp(z_pr - z_pr.max()); pw /= pw.sum()
            res_m = s5.susie_rss(z_blk, R_blk, n=n_gwas, L=1, prior_weights=pw, min_s_reg=0.05)
            srk, _, _ = rank_metrics(res_m["pip"], t_idx)
            hd_ev[m]["pips"].append(float(res_m["pip"][t_idx]))
            hd_ev[m]["srks"].append(srk)
            hd_ev[m]["elbos"].append(float(res_m["elbo"]))
            row[f"rk_{m}"] = rk
        pb_rows.append(row)

    sum_u_elbo = float(np.sum(unif_elbos))
    hd_rows = [{
        "method": "Uniform_SuSiE_RSS",
        "top1": int(sum(r <= 1.001 for r in unif_rks)),
        "top3": int(sum(r <= 3.001 for r in unif_rks)),
        "mrr": float(np.mean([1.0 / r for r in unif_rks])),
        "pct": np.nan,
        "susie_top1": int(sum(r <= 1.001 for r in unif_rks)),
        "susie_mrr": float(np.mean([1.0 / r for r in unif_rks])),
        "susie_pip": float(np.mean(unif_pips)),
        "susie_dELBO": 0.0,
    }]
    for m in hd_methods:
        d = hd_ev[m]
        hd_rows.append({
            "method": m,
            "top1": int(sum(r <= 1.001 for r in d["rks"])),
            "top3": int(sum(r <= 3.001 for r in d["rks"])),
            "mrr": float(np.mean(d["mrrs"])),
            "pct": float(np.mean(d["pcts"])),
            "susie_top1": int(sum(r <= 1.001 for r in d["srks"])),
            "susie_mrr": float(np.mean([1.0 / r for r in d["srks"]])),
            "susie_pip": float(np.mean(d["pips"])),
            "susie_dELBO": float(np.sum(d["elbos"]) - sum_u_elbo),
        })
    hd_sum = pd.DataFrame(hd_rows)
    hd_sum.to_csv(RES / "step5j_hd_pheno_2x2_summary.tsv", sep="\t", index=False)
    pd.DataFrame(pb_rows).to_csv(RES / "step5j_hd_pheno_2x2_per_bench.tsv", sep="\t", index=False)

    print("\n================ HD GWAS HIGH-LD (r2 >= 0.8, n = 11) — 2x2 + NO-SAE CONTROL ================")
    print(hd_sum.to_string(index=False))
    print("\n--- HD Per-Benchmark Ranks ---")
    print(pd.DataFrame(pb_rows)[["bench_rsid","gene","n","rk_External_CADD_v17","rk_Scalar_M2_Sharp","rk_Scalar_M4_Ratio",
                                 "rk_Control_Arm0_Pheno_DNA_NoSAE","rk_BlindV1_ArmB_NoPheno_ScalarSAE",
                                 "rk_PhenoV2_Arm1_Pheno_DNA_SAE","rk_PhenoV2_Arm2_Pheno_DNA_ScalarSAE"]].to_string(index=False))

    # Paired HD tests: Treatment vs No-SAE Control
    print("\n--- HD Paired Tests vs No-SAE Control (Arm 0) ---")
    for cand in ["PhenoV2_Arm1_Pheno_DNA_SAE", "PhenoV2_Arm2_Pheno_DNA_ScalarSAE", "PhenoV2_Blend_M2_plus_Arm1"]:
        diff = np.array(hd_ev[cand]["pcts"]) - np.array(hd_ev["Control_Arm0_Pheno_DNA_NoSAE"]["pcts"])
        w, l = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
        p_w = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        print(f"  {cand:34s} vs Arm0_NoSAE: Δpct={diff.mean():+.4f} (W/L={w}/{l}, Wilcoxon p={p_w:.4f})")

    # =========================================================
    # 2. TraitGym UKBB Complex (20 stratified groups = 200 SNPs)
    # =========================================================
    tg_methods = [
        "External_Evo2_40B_absLLR",
        "External_CADD_v17",
        "External_GPN_MSA_absLLR",
        "External_Borzoi_L2",
        "Scalar_M2_Sharp",
        "Scalar_M4_Ratio",
        "Control_Arm0_Pheno_DNA_NoSAE",
        "BlindV1_ArmA_NoPheno_SAE",
        "BlindV1_ArmB_NoPheno_ScalarSAE",
        "PhenoV2_Arm1_Pheno_DNA_SAE",
        "PhenoV2_Blend_M2_plus_Arm1",
        "PhenoV2_Blend_M4_plus_Arm1",
        "PhenoV2_Arm2_Pheno_DNA_ScalarSAE",
        "PhenoV2_Blend_M4_plus_Arm2",
    ]
    tg_ev = {m: {"rks": [], "pcts": [], "mrrs": [], "z_all": [], "y_all": []} for m in tg_methods}
    tg_pg = []

    for ginfo in key2["tg"]:
        mg = ginfo["match_group"]
        vlist = ginfo["variants"]
        t_idx = next(i for i, v in enumerate(vlist) if v["is_target"])
        y = [1 if v["is_target"] else 0 for v in vlist]

        m2 = np.array([v["m2"] for v in vlist], dtype=np.float64)
        m4 = np.array([v["m4"] for v in vlist], dtype=np.float64)
        a0 = np.array([float(sc2["tg_arm0"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        v1A = np.array([v1_tg_A[(mg, v["var_uid"])] for v in vlist], dtype=np.float64)
        v1B = np.array([v1_tg_B[(mg, v["var_uid"])] for v in vlist], dtype=np.float64)
        a1 = np.array([float(sc2["tg_arm1"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        a2 = np.array([float(sc2["tg_arm2"][v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)

        vecs = {
            "External_Evo2_40B_absLLR": np.array([v["evo40"] for v in vlist], dtype=np.float64),
            "External_CADD_v17": np.array([v["cadd"] for v in vlist], dtype=np.float64),
            "External_GPN_MSA_absLLR": np.array([v["gpn"] for v in vlist], dtype=np.float64),
            "External_Borzoi_L2": np.array([v["borzoi"] for v in vlist], dtype=np.float64),
            "Scalar_M2_Sharp": m2,
            "Scalar_M4_Ratio": m4,
            "Control_Arm0_Pheno_DNA_NoSAE": a0,
            "BlindV1_ArmA_NoPheno_SAE": v1A,
            "BlindV1_ArmB_NoPheno_ScalarSAE": v1B,
            "PhenoV2_Arm1_Pheno_DNA_SAE": a1,
            "PhenoV2_Blend_M2_plus_Arm1": 0.5 * (z_within(m2) + z_within(a1)),
            "PhenoV2_Blend_M4_plus_Arm1": 0.5 * (z_within(m4) + z_within(a1)),
            "PhenoV2_Arm2_Pheno_DNA_ScalarSAE": a2,
            "PhenoV2_Blend_M4_plus_Arm2": 0.5 * (z_within(m4) + z_within(a2)),
        }
        row = {"set_code": ginfo["set_code"], "trait": ginfo["trait"], "consequence": ginfo["consequence"]}
        for m in tg_methods:
            rk, pct, mrr = rank_metrics(vecs[m], t_idx)
            tg_ev[m]["rks"].append(rk); tg_ev[m]["pcts"].append(pct); tg_ev[m]["mrrs"].append(mrr)
            tg_ev[m]["z_all"].extend(z_within(vecs[m]).tolist())
            tg_ev[m]["y_all"].extend(y)
            row[f"rk_{m}"] = rk
        tg_pg.append(row)

    tg_rows = []
    for m in tg_methods:
        d = tg_ev[m]
        tg_rows.append({
            "method": m,
            "top1_of_20": int(sum(r <= 1.001 for r in d["rks"])),
            "top3_of_20": int(sum(r <= 3.001 for r in d["rks"])),
            "mrr": float(np.mean(d["mrrs"])),
            "mean_rank": float(np.mean(d["rks"])),
            "mean_pct": float(np.mean(d["pcts"])),
            "auprc_z": float(average_precision_score(d["y_all"], d["z_all"])),
        })
    tg_sum = pd.DataFrame(tg_rows)
    tg_sum.to_csv(RES / "step5j_tg_pheno_2x2_summary.tsv", sep="\t", index=False)
    pd.DataFrame(tg_pg).to_csv(RES / "step5j_tg_pheno_2x2_per_group.tsv", sep="\t", index=False)

    print("\n======== TRAITGYM UKBB COMPLEX (n = 20 GROUPS = 200 SNPs) — 2x2 + NO-SAE CONTROL ========")
    print(tg_sum.to_string(index=False))

    print("\n--- TraitGym Paired Tests (20 groups) ---")
    pairs = [
        ("PhenoV2_Arm1_Pheno_DNA_SAE", "Control_Arm0_Pheno_DNA_NoSAE"),
        ("PhenoV2_Arm2_Pheno_DNA_ScalarSAE", "Control_Arm0_Pheno_DNA_NoSAE"),
        ("PhenoV2_Arm1_Pheno_DNA_SAE", "BlindV1_ArmA_NoPheno_SAE"),
        ("PhenoV2_Arm2_Pheno_DNA_ScalarSAE", "BlindV1_ArmB_NoPheno_ScalarSAE"),
        ("PhenoV2_Arm2_Pheno_DNA_ScalarSAE", "Scalar_M4_Ratio"),
        ("PhenoV2_Arm2_Pheno_DNA_ScalarSAE", "Scalar_M2_Sharp"),
        ("PhenoV2_Blend_M4_plus_Arm2", "Scalar_M4_Ratio"),
    ]
    for c, r in pairs:
        diff = np.array(tg_ev[c]["pcts"]) - np.array(tg_ev[r]["pcts"])
        w, l, t = int((diff > 1e-9).sum()), int((diff < -1e-9).sum()), int((np.abs(diff) <= 1e-9).sum())
        p_w = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        print(f"  {c:34s} vs {r:32s}: Δpct={diff.mean():+.4f} (W/L/T={w}/{l}/{t}, p={p_w:.4f})")


if __name__ == "__main__":
    main()
