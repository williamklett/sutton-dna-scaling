"""Step 6h (Local Prep): Prepare frozen odd-chromosome 7B SAE weights and stratified
1,095-SNV multi-benchmark manifest for the Evo 2 7B (262k) Context-Length Ablation
(513 bp vs 2,049 bp vs 8,193 bp vs 16,385 bp bidirectional).

Outputs (saved to `data/step6h_ctx_bundle/` + `data/step6h_ctx_bundle.tar.gz`):
  - `ctx_weights_7b.npz`: strictly odd-chr frozen 32,768-dim weight vectors + theta_ref
  - `ctx_manifest_1095.tsv`: 195 HD High-LD SNVs + 500 Dev Complex (50 groups) + 400 Dev Mendelian (40 groups)
"""

import tarfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
OUT = BASE / "data/step6h_ctx_bundle"
OUT.mkdir(parents=True, exist_ok=True)


def build_weights():
    a = np.load(BASE / "results/colab_raw/sae_feature_atlas.npz", allow_pickle=True)
    st1 = np.load(BASE / "results/step5_colab_raw/stage1_odd_conservation_sharpness.npz", allow_pickle=True)
    d2 = np.load(BASE / "results/step5_colab_raw/stage2_odd_selection_sparse.npz", allow_pickle=True)
    cal_meta = pd.read_csv(BASE / "results/step5_colab_raw/stage2_odd_selection_sparse.tsv", sep="\t")

    theta_ref = float(a["theta_ref"])
    tracks = [str(x) for x in a["track_names"]]
    track_to_i = {t: i for i, t in enumerate(tracks)}
    tot_tok = float(a["discovery_total_tokens"])
    t_tok = a["discovery_track_tokens"].astype(np.float64)
    f_act = a["discovery_feat_active"].astype(np.float64)
    ft_act = a["discovery_feat_track_active"].astype(np.float64)

    m_active = a["mask_active_human"].astype(bool)
    m_func = a["mask_func_all"].astype(bool)
    m_rep = a["mask_repeat"].astype(bool)
    m_nonrep_active = m_active & (~m_rep)

    def track_mask(name):
        i = track_to_i[name]
        base_rate = max(t_tok[i] / tot_tok, 1e-12)
        fold = np.where(f_act >= 20, (ft_act[:, i] / np.maximum(f_act, 1.0)) / base_rate, 0.0)
        return (f_act >= 20) & (fold >= 2.0)

    m_dels = track_mask("ccre_dELS")
    m_ccre_enh = m_nonrep_active & (track_mask("ccre_pELS") | m_dels)
    m_ccre_any = m_nonrep_active & (
        track_mask("ccre_PLS") | track_mask("ccre_pELS") | m_dels
        | track_mask("ccre_CTCF_bound") | track_mask("promoter") | track_mask("cpg_island")
    )

    # Odd-chr sharpness & PhyloP-447 EB (M4)
    cnt = st1["feat_cnt"].astype(np.float64)
    p_cont = np.where(cnt > 0, np.clip(st1["feat_run_cont"].astype(np.float64) / np.maximum(cnt, 1.0), 0.0, 0.999), 0.5)
    sharpness = 1.0 - p_cont
    ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
    ph_diff = np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0)
    w_phylop_pos = np.maximum((ph_cnt / (ph_cnt + 50.0)) * ph_diff, 0.0)
    w_m4 = (w_phylop_pos * sharpness).astype(np.float32)

    # Odd-chr neutral-SNP IDF (M2)
    L64 = sp.csr_matrix((d2["loss_w64_data"], d2["loss_w64_indices"], d2["loss_w64_indptr"]), shape=tuple(d2["loss_w64_shape"]), dtype=np.float32)
    G64 = sp.csr_matrix((d2["gain_w64_data"], d2["gain_w64_indices"], d2["gain_w64_indptr"]), shape=tuple(d2["gain_w64_shape"]), dtype=np.float32)
    m_common = (cal_meta["role"] == "common_af05").values
    A_c = L64[m_common] + G64[m_common]
    df_A = np.asarray((A_c > 0.1).sum(axis=0)).ravel().astype(np.float64)
    idf_A = np.log((float(m_common.sum()) + 5.0) / (df_A + 5.0))
    w_m2 = (idf_A * sharpness).astype(np.float32)

    np.savez_compressed(
        OUT / "ctx_weights_7b.npz",
        theta_ref=np.float32(theta_ref),
        w_unfilt=np.ones(len(m_active), dtype=np.float32),
        w_dels=m_dels.astype(np.float32),
        w_ccre_enh=m_ccre_enh.astype(np.float32),
        w_ccre_any=m_ccre_any.astype(np.float32),
        w_func=m_func.astype(np.float32),
        w_nonrep_act=m_nonrep_active.astype(np.float32),
        w_rep=m_rep.astype(np.float32),
        w_m4=w_m4,
        w_m2=w_m2,
    )
    print(
        f"[weights] Saved ctx_weights_7b.npz | theta={theta_ref:.6f} | "
        f"dELS={m_dels.sum()}, func={m_func.sum()}, rep={m_rep.sum()}"
    )


def build_manifest():
    rng = np.random.default_rng(42)
    rows = []

    # 1. ALL 195 HD High-LD (r2 >= 0.8) SNVs covering all 11 LD-matched HD causal benchmarks
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    benches = pd.read_csv(BASE / "results/step1_benchmarks_inventory.tsv", sep="\t")
    seen_hd = set()
    for _, b in benches.iterrows():
        lid = b["locus_id"]
        sub = hd[hd["locus_id"] == lid].reset_index(drop=True)
        hit = sub.index[sub["rsid"] == b["rsid"]].tolist()
        if not hit:
            continue
        t_i = hit[0]
        t_vid = str(sub.loc[t_i, "variant_id"])
        ld_p = BASE / f"data/ld_matrices/{lid}_eur_r2.npz"
        if not ld_p.exists():
            continue
        ld = np.load(ld_p, allow_pickle=True)
        vids = [str(v) for v in ld["variant_ids"]]
        vmap = {v: i for i, v in enumerate(vids)}
        if t_vid not in vmap:
            continue
        r2 = ld["r2"][vmap[t_vid]]
        idx08 = [i for i, v in enumerate(sub["variant_id"].astype(str)) if (v == t_vid or (v in vmap and r2[vmap[v]] >= 0.8))]
        if len(idx08) < 2:
            continue
        for i in idx08:
            r = sub.iloc[i]
            vid = str(r["variant_id"])
            key = (str(b["rsid"]), vid)
            if key in seen_hd:
                continue
            seen_hd.add(key)
            rows.append({
                "dataset": "hd_ld08",
                "group_id": f"HD_{b['rsid']}_{b['gene']}",
                "variant_id": vid,
                "chrom": str(r["chrom"]).replace("chr", ""),
                "pos": int(r["pos1"]),
                "ref": str(r["ref"]).upper(),
                "alt": str(r["alt"]).upper(),
                "label": int(vid == t_vid),
                "consequence": str(r.get("most_severe_consequence", "")),
            })

    # 2. Stratified 50 groups (500 SNVs) from Dev TraitGym Complex + 40 groups (400 SNVs) from Dev TraitGym Mendelian
    dev = pd.read_csv(BASE / "data/traitgym/traitgym_even_eval_manifest.tsv", sep="\t")
    for ds_name, n_groups in [("complex", 50), ("mendelian", 40)]:
        sub = dev[dev["dataset"] == ds_name].copy()
        # Each positive defines a unique 1:9 group via (chrom, match_group) or contiguous 10-row blocks
        sub["grp_key"] = sub["chrom"].astype(str) + "_" + sub["match_group"].astype(str)
        # Keep only valid 1-positive groups
        g_counts = sub.groupby("grp_key")["label"].agg(["sum", "count"])
        valid_g = sorted(g_counts[(g_counts["sum"] == 1) & (g_counts["count"] >= 2)].index.tolist())
        pick_idx = np.linspace(0, len(valid_g) - 1, min(n_groups, len(valid_g)), dtype=int)
        chosen_g = set(valid_g[i] for i in pick_idx)
        picked = sub[sub["grp_key"].isin(chosen_g)]
        for _, r in picked.iterrows():
            ch = str(r["chrom"]).replace("chr", "")
            rows.append({
                "dataset": f"tg_{ds_name}",
                "group_id": str(r["grp_key"]),
                "variant_id": f"chr{ch}:{int(r['pos'])}:{r['ref']}:{r['alt']}",
                "chrom": ch,
                "pos": int(r["pos"]),
                "ref": str(r["ref"]).upper(),
                "alt": str(r["alt"]).upper(),
                "label": int(r["label"]),
                "consequence": str(r.get("consequence", "")),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ctx_manifest_1095.tsv", sep="\t", index=False)
    print(f"[manifest] Saved {len(df)} total rows across datasets:")
    for ds, g in df.groupby("dataset"):
        print(f"  {ds:15s}: {len(g):4d} rows, {g['group_id'].nunique():3d} groups, {int(g['label'].sum()):3d} positives")


def pack():
    tar_p = BASE / "data/step6h_ctx_bundle.tar.gz"
    with tarfile.open(tar_p, "w:gz") as tf:
        tf.add(OUT / "ctx_weights_7b.npz", arcname="ctx_weights_7b.npz")
        tf.add(OUT / "ctx_manifest_1095.tsv", arcname="ctx_manifest_1095.tsv")
    print(f"[pack] Created {tar_p} ({tar_p.stat().st_size/1e3:.1f} KB)")


if __name__ == "__main__":
    build_weights()
    build_manifest()
    pack()
