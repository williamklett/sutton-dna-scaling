"""Unblind and rigorously evaluate blinded subagent mechanistic plausibility scoring
against scalar SAE deconvolutions (M2_Sharp, M4_Ratio) and external fine-mapping baselines on:
  1. HD GWAS high-LD (r2 >= 0.8) benchmark sets (n = 11 sets, 195 SNPs) + within-block SuSiE-RSS
  2. TraitGym UKBB Complex stratified consequence-matched groups (n = 20 groups, 200 SNPs)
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
MECH = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/scratch/mech_eval")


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
    key = json.loads((MECH / "SECRET_answer_key.json").read_text())
    sub_scores = json.loads((MECH / "subagent_scores.json").read_text())

    hd_A = sub_scores["hd_armA"]
    hd_B = sub_scores["hd_armB"]
    tg_A = sub_scores["tg_armA"]
    tg_B = sub_scores["tg_armB"]

    # Verify completeness
    exp_hd = {v["anon_id"] for s in key["hd"] for v in s["variants"]}
    exp_tg = {v["anon_id"] for s in key["tg"] for v in s["variants"]}
    for label, d, exp in [("hd_armA", hd_A, exp_hd), ("hd_armB", hd_B, exp_hd),
                          ("tg_armA", tg_A, exp_tg), ("tg_armB", tg_B, exp_tg)]:
        miss = sorted(exp - set(d.keys()))
        print(f"Audit {label}: scored {len(d)}/{len(exp)} (missing={len(miss)})")
        if miss:
            print("  MISSING:", miss[:10])

    # =========================================================
    # 1. HD GWAS High-LD (r2 >= 0.8) Benchmark Sets (n = 11)
    # =========================================================
    hd_df = pd.read_csv(RES / "hd_snvs_with_external_baselines.tsv", sep="\t")
    vid_to_hd = {v: i for i, v in enumerate(hd_df["variant_id"].values)}

    # Load signed LD matrices for exact within-block L=1 SuSiE-RSS
    signed_ld = {}
    for lid in sorted(hd_df["locus_id"].unique()):
        p = BASE / f"data/ld_matrices/{lid}_eur_signed_r.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            vids = [str(v) for v in d["variant_ids"]]
            signed_ld[lid] = (vids, {v: i for i, v in enumerate(vids)}, d["R"], d["z_alt"], float(d["n_gwas"]))

    hd_methods = [
        "GWAS_abs_Z",
        "External_CADD_v17",
        "Scalar_v1_TrackAware_SAE",
        "Scalar_M2_Sharp",
        "Scalar_M4_Ratio",
        "Subagent_ArmA_MechOnly",
        "Blend_M2_plus_ArmA",
        "Blend_M4_plus_ArmA",
        "Subagent_ArmB_ScorePlusMech",
        "Blend_M4_plus_ArmB",
    ]
    hd_eval = {m: {"rks": [], "pcts": [], "mrrs": [], "pips": [], "susie_rks": [], "elbos": []} for m in hd_methods}
    # Add Uniform SuSiE baseline
    unif_pips, unif_rks, unif_elbos = [], [], []
    per_bench_rows = []

    for sinfo in sorted(key["hd"], key=lambda x: (x["bench_tier"], x["bench_gene"], x["bench_rsid"])):
        lid = sinfo["locus_id"]
        vlist = sinfo["variants"]
        t_idx = next(i for i, v in enumerate(vlist) if v["is_target"])
        n = len(vlist)

        # Build score vectors within this high-LD block
        vids = [v["variant_id"] for v in vlist]
        gwas_z = np.array([abs(float(hd_df.loc[vid_to_hd[vid], "gwas_abs_z"])) for vid in vids])
        cadd = np.array([v["cadd"] if v["cadd"] is not None else np.nan for v in vlist], dtype=np.float64)
        v1func = np.array([float(hd_df.loc[vid_to_hd[vid], "sae_func_l1_sum_w64"]) for vid in vids], dtype=np.float64)
        m2 = np.array([v["m2"] for v in vlist], dtype=np.float64)
        m4 = np.array([v["m4"] for v in vlist], dtype=np.float64)
        armA = np.array([float(hd_A[v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        armB = np.array([float(hd_B[v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)

        zm2, zm4, zA, zB = z_within(m2), z_within(m4), z_within(armA), z_within(armB)
        vecs = {
            "GWAS_abs_Z": gwas_z,
            "External_CADD_v17": cadd,
            "Scalar_v1_TrackAware_SAE": v1func,
            "Scalar_M2_Sharp": m2,
            "Scalar_M4_Ratio": m4,
            "Subagent_ArmA_MechOnly": armA,
            "Blend_M2_plus_ArmA": 0.5 * (zm2 + zA),
            "Blend_M4_plus_ArmA": 0.5 * (zm4 + zA),
            "Subagent_ArmB_ScorePlusMech": armB,
            "Blend_M4_plus_ArmB": 0.5 * (zm4 + zB),
        }

        # Within-block SuSiE-RSS (L=1 on exact R_08, z_08)
        _, v2i, R_all, z_all, n_gwas = signed_ld[lid]
        idx_ld = np.array([v2i[vid] for vid in vids], dtype=int)
        R_blk = R_all[np.ix_(idx_ld, idx_ld)]
        z_blk = z_all[idx_ld]

        res_u = s5.susie_rss(z_blk, R_blk, n=n_gwas, L=1, prior_weights=None, min_s_reg=0.05)
        u_rk, _, _ = rank_metrics(res_u["pip"], t_idx)
        unif_pips.append(float(res_u["pip"][t_idx]))
        unif_rks.append(u_rk)
        unif_elbos.append(float(res_u["elbo"]))

        row_b = {
            "bench_rsid": sinfo["bench_rsid"],
            "gene": sinfo["bench_gene"],
            "tier": sinfo["bench_tier"],
            "n_r2_08": n,
            "unif_pip": float(res_u["pip"][t_idx]),
            "unif_rk": u_rk,
        }
        for m in hd_methods:
            sc = vecs[m]
            rk, pct, mrr = rank_metrics(sc, t_idx)
            hd_eval[m]["rks"].append(rk)
            hd_eval[m]["pcts"].append(pct)
            hd_eval[m]["mrrs"].append(mrr)

            # Plug standardized within-block score as SuSiE-RSS prior (tau=1.0, clipped [-3, +5])
            if m == "GWAS_abs_Z":
                pip_t, s_rk, elbo_v = float(res_u["pip"][t_idx]), u_rk, float(res_u["elbo"])
            else:
                z_pr = np.clip(z_within(sc), -3.0, 5.0)
                lp = z_pr - z_pr.max()
                pw = np.exp(lp)
                pw /= pw.sum()
                res_m = s5.susie_rss(z_blk, R_blk, n=n_gwas, L=1, prior_weights=pw, min_s_reg=0.05)
                pip_t = float(res_m["pip"][t_idx])
                s_rk, _, _ = rank_metrics(res_m["pip"], t_idx)
                elbo_v = float(res_m["elbo"])
            hd_eval[m]["pips"].append(pip_t)
            hd_eval[m]["susie_rks"].append(s_rk)
            hd_eval[m]["elbos"].append(elbo_v)
            row_b[f"rk_{m}"] = rk
            row_b[f"pip_{m}"] = pip_t

        t_anon = vlist[t_idx]["anon_id"]
        topA_idx = int(np.argmax(armA))
        topB_idx = int(np.argmax(armB))
        row_b["target_armA_score"] = float(hd_A[t_anon]["score"])
        row_b["target_armA_rat"] = hd_A[t_anon]["rationale"]
        row_b["topA_rsid"] = vlist[topA_idx]["rsid"]
        row_b["topA_csq"] = vlist[topA_idx]["consequence"]
        row_b["topA_rat"] = hd_A[vlist[topA_idx]["anon_id"]]["rationale"]
        row_b["target_armB_score"] = float(hd_B[t_anon]["score"])
        row_b["target_armB_rat"] = hd_B[t_anon]["rationale"]
        row_b["topB_rsid"] = vlist[topB_idx]["rsid"]
        row_b["topB_csq"] = vlist[topB_idx]["consequence"]
        row_b["topB_rat"] = hd_B[vlist[topB_idx]["anon_id"]]["rationale"]
        per_bench_rows.append(row_b)

    hd_summary = []
    hd_summary.append({
        "method": "Uniform_SuSiE_RSS",
        "top1_standalone": int(sum(r <= 1.001 for r in hd_eval["GWAS_abs_Z"]["rks"])),
        "top3_standalone": int(sum(r <= 3.001 for r in hd_eval["GWAS_abs_Z"]["rks"])),
        "mrr_standalone": float(np.mean(hd_eval["GWAS_abs_Z"]["mrrs"])),
        "pct_standalone": float(np.mean(hd_eval["GWAS_abs_Z"]["pcts"])),
        "susie_top1": int(sum(r <= 1.001 for r in unif_rks)),
        "susie_mrr": float(np.mean([1.0 / r for r in unif_rks])),
        "susie_mean_pip": float(np.mean(unif_pips)),
        "susie_delta_elbo": 0.0,
    })
    sum_unif_elbo = float(np.sum(unif_elbos))
    for m in hd_methods:
        if m == "GWAS_abs_Z":
            continue
        d = hd_eval[m]
        hd_summary.append({
            "method": m,
            "top1_standalone": int(sum(r <= 1.001 for r in d["rks"])),
            "top3_standalone": int(sum(r <= 3.001 for r in d["rks"])),
            "mrr_standalone": float(np.mean(d["mrrs"])),
            "pct_standalone": float(np.mean(d["pcts"])),
            "susie_top1": int(sum(r <= 1.001 for r in d["susie_rks"])),
            "susie_mrr": float(np.mean([1.0 / r for r in d["susie_rks"]])),
            "susie_mean_pip": float(np.mean(d["pips"])),
            "susie_delta_elbo": float(np.sum(d["elbos"]) - sum_unif_elbo),
        })

    hd_sum_df = pd.DataFrame(hd_summary)
    hd_pb_df = pd.DataFrame(per_bench_rows)
    hd_sum_df.to_csv(RES / "step5f_hd_blinded_mechanism_summary.tsv", sep="\t", index=False)
    hd_pb_df.to_csv(RES / "step5f_hd_blinded_mechanism_per_benchmark.tsv", sep="\t", index=False)

    print("\n================ HD GWAS HIGH-LD (r2 >= 0.8, n = 11) ================")
    print(hd_sum_df.to_string(index=False))
    print("\n--- Per-Benchmark Ranks (Standalone) & Within-Block SuSiE PIP ---")
    cols_show = ["bench_rsid", "gene", "n_r2_08",
                 "rk_External_CADD_v17", "rk_Scalar_M2_Sharp", "rk_Scalar_M4_Ratio",
                 "rk_Subagent_ArmA_MechOnly", "rk_Blend_M4_plus_ArmA", "rk_Subagent_ArmB_ScorePlusMech",
                 "unif_pip", "pip_Scalar_M4_Ratio", "pip_Subagent_ArmA_MechOnly", "pip_Subagent_ArmB_ScorePlusMech"]
    print(hd_pb_df[cols_show].to_string(index=False))

    # =========================================================
    # 2. TraitGym UKBB Complex Consequence-Matched (n = 20 groups, 200 SNPs)
    # =========================================================
    tg_methods = [
        "External_Evo2_40B_absLLR",
        "External_CADD_v17",
        "External_GPN_MSA_absLLR",
        "External_Borzoi_L2",
        "Scalar_M2_Sharp",
        "Scalar_M4_Ratio",
        "Subagent_ArmA_MechOnly",
        "Blend_M2_plus_ArmA",
        "Blend_M4_plus_ArmA",
        "Subagent_ArmB_ScorePlusMech",
        "Blend_M4_plus_ArmB",
    ]
    tg_eval = {m: {"rks": [], "pcts": [], "mrrs": [], "z_all": [], "y_all": []} for m in tg_methods}
    tg_pg_rows = []

    for ginfo in key["tg"]:
        vlist = ginfo["variants"]
        t_idx = next(i for i, v in enumerate(vlist) if v["is_target"])
        y = [1 if v["is_target"] else 0 for v in vlist]

        m2 = np.array([v["m2"] for v in vlist], dtype=np.float64)
        m4 = np.array([v["m4"] for v in vlist], dtype=np.float64)
        armA = np.array([float(tg_A[v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        armB = np.array([float(tg_B[v["anon_id"]]["score"]) for v in vlist], dtype=np.float64)
        zm2, zm4, zA, zB = z_within(m2), z_within(m4), z_within(armA), z_within(armB)

        vecs = {
            "External_Evo2_40B_absLLR": np.array([v["evo40"] for v in vlist], dtype=np.float64),
            "External_CADD_v17": np.array([v["cadd"] for v in vlist], dtype=np.float64),
            "External_GPN_MSA_absLLR": np.array([v["gpn"] for v in vlist], dtype=np.float64),
            "External_Borzoi_L2": np.array([v["borzoi"] for v in vlist], dtype=np.float64),
            "Scalar_M2_Sharp": m2,
            "Scalar_M4_Ratio": m4,
            "Subagent_ArmA_MechOnly": armA,
            "Blend_M2_plus_ArmA": 0.5 * (zm2 + zA),
            "Blend_M4_plus_ArmA": 0.5 * (zm4 + zA),
            "Subagent_ArmB_ScorePlusMech": armB,
            "Blend_M4_plus_ArmB": 0.5 * (zm4 + zB),
        }
        row_g = {"set_code": ginfo["set_code"], "consequence": ginfo["consequence"]}
        for m in tg_methods:
            sc = vecs[m]
            rk, pct, mrr = rank_metrics(sc, t_idx)
            tg_eval[m]["rks"].append(rk)
            tg_eval[m]["pcts"].append(pct)
            tg_eval[m]["mrrs"].append(mrr)
            tg_eval[m]["z_all"].extend(z_within(sc).tolist())
            tg_eval[m]["y_all"].extend(y)
            row_g[f"rk_{m}"] = rk
        t_anon = vlist[t_idx]["anon_id"]
        row_g["target_armA_rat"] = tg_A[t_anon]["rationale"]
        row_g["target_armB_rat"] = tg_B[t_anon]["rationale"]
        tg_pg_rows.append(row_g)

    tg_summary = []
    for m in tg_methods:
        d = tg_eval[m]
        ap = float(average_precision_score(d["y_all"], d["z_all"]))
        tg_summary.append({
            "method": m,
            "top1_of_20": int(sum(r <= 1.001 for r in d["rks"])),
            "top3_of_20": int(sum(r <= 3.001 for r in d["rks"])),
            "mrr": float(np.mean(d["mrrs"])),
            "mean_rank": float(np.mean(d["rks"])),
            "mean_pct": float(np.mean(d["pcts"])),
            "auprc_z": ap,
        })
    tg_sum_df = pd.DataFrame(tg_summary)
    tg_pg_df = pd.DataFrame(tg_pg_rows)
    tg_sum_df.to_csv(RES / "step5f_tg_complex20_blinded_mechanism_summary.tsv", sep="\t", index=False)
    tg_pg_df.to_csv(RES / "step5f_tg_complex20_blinded_mechanism_per_group.tsv", sep="\t", index=False)

    print("\n======== TRAITGYM UKBB COMPLEX (20 STRATIFIED CONSEQUENCE-MATCHED GROUPS = 200 SNPs) ========")
    print(tg_sum_df.to_string(index=False))

    # Paired Wilcoxon tests on within-group rank percentiles (ArmA / ArmB / Blends vs M4 & M2)
    print("\n--- Paired Rank-Percentile Tests (TraitGym 20 groups) ---")
    for cand in ["Subagent_ArmA_MechOnly", "Blend_M4_plus_ArmA", "Subagent_ArmB_ScorePlusMech", "Blend_M4_plus_ArmB"]:
        for ref in ["Scalar_M4_Ratio", "Scalar_M2_Sharp"]:
            diff = np.array(tg_eval[cand]["pcts"]) - np.array(tg_eval[ref]["pcts"])
            wins = int(np.sum(diff > 1e-9))
            losses = int(np.sum(diff < -1e-9))
            ties = int(len(diff) - wins - losses)
            try:
                p_w = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            except Exception:
                p_w = np.nan
            print(f"  {cand:28s} vs {ref:16s}: mean_Δpct={diff.mean():+.4f} (W/L/T={wins}/{losses}/{ties}, Wilcoxon p={p_w:.4f})")

    print("\n--- HD Qualitative Wins/Misses (Arm A & Arm B Rationales) ---")
    for _, r in hd_pb_df.iterrows():
        print(
            f"  {r['bench_rsid']:11s} ({r['gene']:6s}, n={int(r['n_r2_08']):2d}): "
            f"M2={r['rk_Scalar_M2_Sharp']:.0f}, M4={r['rk_Scalar_M4_Ratio']:.0f}, "
            f"ArmA={r['rk_Subagent_ArmA_MechOnly']:.0f}, ArmB={r['rk_Subagent_ArmB_ScorePlusMech']:.0f}"
        )
        print(f"    Target ArmA ({r['target_armA_score']:.1f}): {r['target_armA_rat']}")
        if r["rk_Subagent_ArmA_MechOnly"] > 1:
            print(f"    ArmA #1 ({r['topA_rsid']} {r['topA_csq']}): {r['topA_rat']}")
        print(f"    Target ArmB ({r['target_armB_score']:.1f}): {r['target_armB_rat']}")
        if r["rk_Subagent_ArmB_ScorePlusMech"] > 1:
            print(f"    ArmB #1 ({r['topB_rsid']} {r['topB_csq']}): {r['topB_rat']}")


if __name__ == "__main__":
    main()
