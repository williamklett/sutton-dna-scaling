"""Step 9C (Local): Bit-Identical Sealed TraitGym (4,200 100% NC SNVs, Even-Chr 0-Shot)
Scaling Law Evaluator comparing Evo 2 1B_base -> 7B_base -> 7B -> 20B/40B
across SUTTON, Pre-Reg NC DHS*Ph+, Linear-AND, Dense L2 (no SAE), and Raw LM absLLR!
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b


def score_model_dir(raw_dir: Path, tg_npz_name: str, raw_llr_tsv: Path = None):
    st1 = np.load(raw_dir / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw_dir)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr_s = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (
        f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5
    )
    dom_strat = enr_s.argmax(axis=1)
    w_cds = w["w_ph03"] * (dom_strat == 0).astype(np.float64)
    w_nc = w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * (enr_s[:, 0] < 1.5).astype(np.float64)
    med_u = float(w["odd_med_u"])

    # Odd-chr reference standardization (0 even-chr leakage!)
    _, odd_mats = s6g.load_sparse_6e(raw_dir / "stage3_20b_odd_2952_sparse.npz")
    A_odd = odd_mats["loss_w64"] + odd_mats["gain_w64"]
    u_odd = np.asarray(A_odd.sum(axis=1)).ravel().astype(np.float64)
    odd_cd = np.asarray(A_odd @ w_cds).ravel() / (u_odd + med_u)
    odd_nc = np.log1p(np.maximum(np.asarray(A_odd @ w_nc).ravel() / (u_odd + med_u), 0.0))
    mc, sc = float(odd_cd.mean()), float(odd_cd.std()) + 1e-8
    mn, sn = float(odd_nc.mean()), float(odd_nc.std()) + 1e-8

    # Sealed TraitGym 4,200
    s_meta, s_mats = s6g.load_sparse_6e(raw_dir / tg_npz_name)
    s_meta["key"] = (
        s_meta["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + s_meta["pos"].astype(str) + ":" + s_meta["ref"].astype(str) + ":" + s_meta["alt"].astype(str)
    )
    A = s_mats["loss_w64"] + s_mats["gain_w64"]
    u = np.asarray(A.sum(axis=1)).ravel().astype(np.float64)
    cd = np.asarray(A @ w_cds).ravel() / (u + med_u)
    nc = np.log1p(np.maximum(np.asarray(A @ w_nc).ravel() / (u + med_u), 0.0))
    z_cd = np.clip((cd - mc) / sc, -3.0, 8.0)
    z_nc = np.clip((nc - mn) / sn, -3.0, 5.0)

    out = pd.DataFrame({
        "key": s_meta["key"].values,
        "var_uid": s_meta["var_uid"].values if "var_uid" in s_meta.columns else ("chr" + s_meta["key"].values),
        "sutton": np.logaddexp(np.log(0.05) + z_cd, np.log(0.95) + z_nc),
        "nc_dhs_phpos": nc,
        "linear_and": 0.5 * z_cd + 0.5 * z_nc,
        "dense_l2": np.log1p(np.maximum(s_meta["dense_l2_w64"].values.astype(np.float64), 0.0)),
        "mean_l0": s_meta["sae_ref_l0"].values.astype(np.float64),
    })
    if raw_llr_tsv is not None and raw_llr_tsv.exists():
        llr = pd.read_csv(raw_llr_tsv, sep="\t")
        out = out.merge(llr[["var_uid", "raw_abs_llr", "raw_llr"]], on="var_uid", how="left")
    return out


def eval_scores(df, scores_dict, y, grp_ids):
    rows = []
    uniq_g = np.unique(grp_ids)
    g_to_idx = [np.where(grp_ids == g)[0] for g in uniq_g]
    for name, s in scores_dict.items():
        s = np.asarray(s, dtype=np.float64)
        ok = np.isfinite(s)
        au = float(roc_auc_score(y[ok], s[ok]))
        ap = float(average_precision_score(y[ok], s[ok]))
        t1 = sum(int(y[idx[np.argmax(s[idx])]]) for idx in g_to_idx)
        rows.append({"Model": name, "AUROC": au, "AUPRC": ap, "Top1": t1, "Top1_pct": 100.0 * t1 / len(uniq_g)})
    return pd.DataFrame(rows)


def boot_diff(sA, sB, y, grp_ids, n_boot=2000, seed=42):
    uniq_g = np.unique(grp_ids)
    g_to_idx = [np.where(grp_ids == g)[0] for g in uniq_g]
    nG = len(uniq_g)
    rng = np.random.default_rng(seed)
    d_roc = float(roc_auc_score(y, sA) - roc_auc_score(y, sB))
    d_pr = float(average_precision_score(y, sA) - average_precision_score(y, sB))
    b_roc, b_pr = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, nG, size=nG)
        idx = np.concatenate([g_to_idx[i] for i in pick])
        b_roc[b] = roc_auc_score(y[idx], sA[idx]) - roc_auc_score(y[idx], sB[idx])
        b_pr[b] = average_precision_score(y[idx], sA[idx]) - average_precision_score(y[idx], sB[idx])
    p_roc = float(2 * min((b_roc <= 0).mean(), (b_roc >= 0).mean()))
    p_pr = float(2 * min((b_pr <= 0).mean(), (b_pr >= 0).mean()))
    return d_roc, p_roc, d_pr, p_pr


def main():
    tg_pq = pd.read_parquet(BASE / "data/traitgym/complex_traits_matched_9_test.parquet")
    tg_pq["key"] = (
        tg_pq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + tg_pq["pos"].astype(str) + ":" + tg_pq["ref"].astype(str) + ":" + tg_pq["alt"].astype(str)
    )
    pred_dir = BASE / "data/traitgym/preds/complex_traits_matched_9"
    for nm, fn in [("evo2_40b_absllr", "evo2_40b_absLLR.plus.score.parquet"),
                   ("evo2_7b_absllr", "evo2_7b_absLLR.plus.score.parquet"),
                   ("cadd", "CADD.plus.RawScore.parquet"),
                   ("enformer", "Enformer_L2_L2.plus.all.parquet"),
                   ("borzoi", "Borzoi_L2_L2.plus.all.parquet")]:
        bp = pd.read_parquet(pred_dir / fn)
        tg_pq[nm] = bp[bp.columns[-1]].values.astype(np.float64)

    # Load 20B/40B completed point
    m20 = score_model_dir(BASE / "results/step6e_20b_raw", "stage6_20b_sealed_tg_4200_sparse.npz")
    s_meta20 = pd.read_csv(BASE / "results/step6e_20b_raw/stage6_20b_sealed_tg_4200_sparse.tsv", sep="\t")
    s_meta20["key"] = (
        s_meta20["chrom"].astype(str).str.replace("chr", "", regex=False) + ":"
        + s_meta20["pos"].astype(str) + ":" + s_meta20["ref"].astype(str) + ":" + s_meta20["alt"].astype(str)
    )
    base_df = s_meta20[["key", "chrom", "match_group"]].merge(
        tg_pq[["key", "label", "evo2_40b_absllr", "evo2_7b_absllr", "cadd", "enformer", "borzoi"]].drop_duplicates("key"),
        on="key", how="left",
    )
    base_df["group_id"] = base_df["chrom"].astype(str) + "_" + base_df["match_group"].astype(str)
    base_df = base_df.merge(m20.add_prefix("m20b_"), left_on="key", right_on="m20b_key", how="left")

    # Load any available scaling models (evo2_1b_base, evo2_7b_base, evo2_7b)
    loaded = ["20b"]
    for tag in ["evo2_1b_base", "evo2_7b_base", "evo2_7b"]:
        d = BASE / "results/scaling_law" / tag
        if (d / "stage6_sealed_tg_4200_sparse.npz").exists():
            mt = score_model_dir(d, "stage6_sealed_tg_4200_sparse.npz", d / "sealed_tg_raw_llr.tsv")
            base_df = base_df.merge(mt.add_prefix(f"{tag}_"), left_on="key", right_on=f"{tag}_key", how="left")
            loaded.append(tag)
            print(f"[loaded] {tag}: mean_L0={mt['mean_l0'].mean():.2f}, matched={base_df[f'{tag}_sutton'].notna().sum()}/4200")

    y = base_df["label"].astype(int).values
    gids = base_df["group_id"].values

    scores = {}
    if "evo2_1b_base" in loaded:
        scores["Evo 2 1B_base — SUTTON (65K SAE)"]         = base_df["evo2_1b_base_sutton"].values
        scores["Evo 2 1B_base — NC DHS*Ph+ (prereg SAE)"]  = base_df["evo2_1b_base_nc_dhs_phpos"].values
        scores["Evo 2 1B_base — Linear-AND (SAE)"]         = base_df["evo2_1b_base_linear_and"].values
        scores["Evo 2 1B_base — Dense L2 (no SAE)"]        = base_df["evo2_1b_base_dense_l2"].values
        if "evo2_1b_base_raw_abs_llr" in base_df.columns:
            scores["Evo 2 1B_base — Raw LM absLLR"]        = base_df["evo2_1b_base_raw_abs_llr"].values
    for tag in ["evo2_7b_base", "evo2_7b"]:
        if tag in loaded:
            scores[f"{tag} — SUTTON (65K SAE)"]            = base_df[f"{tag}_sutton"].values
            scores[f"{tag} — NC DHS*Ph+ (prereg SAE)"]     = base_df[f"{tag}_nc_dhs_phpos"].values
            scores[f"{tag} — Dense L2 (no SAE)"]           = base_df[f"{tag}_dense_l2"].values
            if f"{tag}_raw_abs_llr" in base_df.columns:
                scores[f"{tag} — Raw LM absLLR"]           = base_df[f"{tag}_raw_abs_llr"].values

    scores["Evo 2 20B/40B — SUTTON (65K SAE)"]             = base_df["m20b_sutton"].values
    scores["Evo 2 20B/40B — NC DHS*Ph+ (prereg SAE)"]      = base_df["m20b_nc_dhs_phpos"].values
    scores["Evo 2 20B/40B — Linear-AND (SAE)"]             = base_df["m20b_linear_and"].values
    scores["Evo 2 20B/40B — Dense L2 (no SAE)"]            = base_df["m20b_dense_l2"].values
    scores["Evo 2 40B — Raw LM absLLR"]                    = base_df["evo2_40b_absllr"].values
    scores["Evo 2 7B — Raw LM absLLR"]                     = base_df["evo2_7b_absllr"].values
    scores["CADD v1.7 Raw"]                                = base_df["cadd"].values

    res = eval_scores(base_df, scores, y, gids)
    print("\n=== SEALED TRAITGYM (N=4,200, 100% NC, 0-SHOT EVEN CHR) — FIRST SCALING CHECK ===")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 1 else f"{x:.1f}"))

    if "evo2_1b_base" in loaded:
        print("\n=== 2,000-RESAMPLE GROUP-CLUSTER BOOTSTRAP: 20B/40B vs 1B_base ===")
        for label, c20, c1 in [
            ("SUTTON (65K SAE)",        "m20b_sutton",       "evo2_1b_base_sutton"),
            ("NC DHS*Ph+ (prereg SAE)", "m20b_nc_dhs_phpos", "evo2_1b_base_nc_dhs_phpos"),
            ("Dense L2 (no SAE)",       "m20b_dense_l2",     "evo2_1b_base_dense_l2"),
            ("Raw LM absLLR",           "evo2_40b_absllr",   "evo2_1b_base_raw_abs_llr"),
        ]:
            dr, pr, dp, pp = boot_diff(base_df[c20].values, base_df[c1].values, y, gids)
            print(f"  {label:26s} | 20B/40B - 1B_base: dROC={dr:+.4f} (p={pr:.4f}) | dPR={dp:+.4f} (p={pp:.4f})")

        # Also check 1B SUTTON vs 1B Dense L2 & 1B raw absLLR!
        dr1, pr1, dp1, pp1 = boot_diff(base_df["evo2_1b_base_sutton"].values, base_df["evo2_1b_base_dense_l2"].values, y, gids)
        print(f"  {'1B SUTTON vs 1B Dense L2':26s} | dROC={dr1:+.4f} (p={pr1:.4f}) | dPR={dp1:+.4f} (p={pp1:.4f})")


if __name__ == "__main__":
    main()
