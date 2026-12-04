"""Step 13B (Local): Extract Concrete SAE Feature Biology (Even-Chr Non-Coding GWAS Enhancer Rescues),
Evo 2 1B -> 7B -> 20B* Latent Specialization Trajectory, Ti/Tv-Stratified 14-Model MPRA/GTEx Scaling,
Unified 4-Task SUTTON vs. SAE-Mag Table, and Full 16-Model Extended Data Table (Objections 2 & 4).
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
P500 = BASE / "results/prospective_500"
OUT = P500 / "eval_prereg"
SC = BASE / "results/scaling_law"
sys.path.insert(0, str(BASE / "scripts"))
import step6g_stage3_eval_20b_sae as s6g
import step7b_eval_20diseases_lodo_eb_susie as s7b
import step9i_eval_multifamily_scaling as s9i


def part1_concrete_enhancer_rescues():
    print("=== PART 1: CONCRETE EVEN-CHR NON-CODING GWAS ENHANCER RESCUE LOCI (SUTTON vs Dense L2 / Linear) ===")
    raw6e = BASE / "results/step6e_20b_raw"
    snvs = pd.read_csv(P500 / "prospective500_snvs_annotated.tsv", sep="\t")
    pip = pd.read_csv(OUT / "unif_pip_p500.tsv", sep="\t")
    lin20 = pd.read_csv(SC / "dense_probe_control/evo2_20b/dense_probe_p500.tsv", sep="\t")
    u_meta, u_mats = s6g.load_sparse_6e(P500 / "stage8_20b_61m_prospective500_sparse.npz")

    st1 = np.load(raw6e / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
    w = s7b.fit_odd_chr_weights(raw6e)
    f_strat = st1["feat_strat_sum"].astype(np.float64)
    tok_strat = st1["strat_tok_cnt"].astype(np.float64)
    enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5)
    strat_names = [str(s) for s in st1["strat_names"]] if "strat_names" in st1 else ["CDS", "UTR", "lncRNA", "genic_nc", "promoter", "enhancer", "CTCF", "random"]
    cds_dom = (enr.argmax(axis=1) == 0).astype(np.float64)
    cds_lt15 = (enr[:, 0] < 1.5).astype(np.float64)
    w_nc = w["w_dhs_enr"] * np.maximum(w["ph_eb"], 0.0) * cds_lt15

    # Motif enrichments (28 human TF/RNA motifs)
    motif_names = [str(m) for m in st1["motif_names"]]
    cnt = st1["feat_cnt"].astype(np.float64)
    total_tok = float(st1["total_tokens"])
    motif_rate = (st1["motif_tok_cnt"].astype(np.float64) + 1.0) / (total_tok + 1.0)
    obs_p = (st1["feat_motif_bin"].astype(np.float64) + 10.0 * motif_rate[None, :]) / (cnt[:, None] + 10.0)
    motif_fc = obs_p / np.maximum(motif_rate[None, :], 1e-8)

    L64 = u_mats["loss_w64"].tocsr()
    G64 = u_mats["gain_w64"].tocsr()
    A64 = (L64 + G64).tocsr()
    u64 = np.asarray(A64.sum(axis=1)).ravel().astype(np.float64)
    nc_raw = np.asarray(A64 @ w_nc).ravel()
    nc_score = np.log1p(np.maximum(nc_raw / (u64 + w["odd_med_u"]), 0.0))

    df_u = pd.DataFrame({
        "variant_id": u_meta["variant_id"].astype(str).values,
        "row_idx": np.arange(len(u_meta)),
        "nc_score": nc_score,
        "dense_l2": u_meta["dense_l2_w64"].values.astype(np.float64),
        "u64": u64,
    })
    m = snvs.merge(pip, on=["locus_id", "variant_id"], how="inner").merge(df_u, on="variant_id", how="inner")
    m = m.merge(lin20[["variant_id", "dp1_nc", "dp2_nc_ph"]], on="variant_id", how="left")

    # Find causal non-coding variants (unif_pip >= 0.70, not cds_exon, locus >= 15 SNVs) where SUTTON is #1 or #2 and Dense L2 & Linear 1D fail!
    cands = []
    for lid, g in m.groupby("locus_id"):
        if len(g) < 15:
            continue
        pos = g[(g["unif_pip"] >= 0.70) & (g["consequence_gencode"] != "cds_exon")]
        if len(pos) != 1:
            continue
        p0 = pos.iloc[0]
        rk_sut = int((g["nc_score"] > p0["nc_score"]).sum()) + 1
        rk_d2 = int((g["dense_l2"] > p0["dense_l2"]).sum()) + 1
        rk_dp1 = int((g["dp1_nc"] > p0["dp1_nc"]).sum()) + 1
        if rk_sut <= 2 and rk_d2 >= int(0.45 * len(g)):
            ri = int(p0["row_idx"])
            l_row = L64.getrow(ri).toarray().ravel()
            g_row = G64.getrow(ri).toarray().ravel()
            a_row = l_row + g_row
            signed_dz = g_row - l_row
            n_changed = int((a_row > 1e-6).sum())
            reg_mask = (w_nc > 0) & (a_row > 1e-6)
            n_reg = int(reg_mask.sum())
            reg_mass_frac = float(a_row[reg_mask].sum() / max(a_row.sum(), 1e-8))
            signed_cancel = float(abs(np.dot(w_nc, signed_dz)) / max(np.dot(w_nc, a_row), 1e-8))
            # Top 5 weighted NC latents
            contrib = a_row * w_nc
            top_j = np.argsort(-contrib)[:5]
            top_feats = []
            for j in top_j:
                if contrib[j] <= 0:
                    continue
                mj = int(np.argmax(motif_fc[j]))
                sj = int(np.argmax(enr[j]))
                top_feats.append({
                    "latent": int(j),
                    "loss": float(l_row[j]), "gain": float(g_row[j]),
                    "w_nc": float(w_nc[j]), "contrib_pct": float(100.0 * contrib[j] / max(contrib.sum(), 1e-8)),
                    "ph_eb": float(w["ph_eb"][j]), "dhs_enr": float(w["w_dhs_enr"][j]),
                    "top_strat": strat_names[sj] if sj < len(strat_names) else str(sj),
                    "strat_enr": float(enr[j, sj]),
                    "top_motif": motif_names[mj], "motif_fc": float(motif_fc[j, mj]),
                })
            max_mfc = max([f["motif_fc"] for f in top_feats], default=0.0)
            cands.append({
                "locus_id": lid, "disease": p0["disease"], "variant_id": p0["variant_id"],
                "consequence": p0["consequence_gencode"], "unif_pip": float(p0["unif_pip"]),
                "n_snvs": len(g), "rk_sut": rk_sut, "rk_d2": rk_d2, "rk_dp1": rk_dp1,
                "n_changed": n_changed, "n_reg": n_reg, "bg_mass_pct": 100.0 * (1.0 - reg_mass_frac),
                "signed_cancel_ratio": signed_cancel, "max_motif_fc": max_mfc, "top_feats": top_feats,
            })

    cands.sort(key=lambda d: (d["rk_sut"], -d["max_motif_fc"]))
    print(f"Found {len(cands)} clean even-chr non-coding rescue loci (rk_sut<=2, rk_d2>=45th pct). Top 8:")
    for c in cands[:8]:
        print(f"\n  LOCUS: {c['locus_id']} ({c['disease']}) | SNV={c['variant_id']} ({c['consequence']}) | PIP={c['unif_pip']:.3f}")
        print(f"    Ranks (N={c['n_snvs']}): SUTTON=#{c['rk_sut']} | Dense L2=#{c['rk_d2']} | Linear 1D=#{c['rk_dp1']}")
        print(f"    Latents flipped: {c['n_changed']} total ({c['n_reg']} conserved NC; {c['bg_mass_pct']:.1f}% mass is non-reg background!) | Signed/Unsigned ratio={c['signed_cancel_ratio']:.2f}")
        for tf in c["top_feats"][:4]:
            print(f"      F{tf['latent']:5d}: contrib={tf['contrib_pct']:4.1f}% | loss={tf['loss']:.1f}, gain={tf['gain']:.1f} | "
                  f"strat={tf['top_strat']}({tf['strat_enr']:.1f}x) | ph={tf['ph_eb']:+.2f}, dhs={tf['dhs_enr']:.2f} | motif={tf['top_motif']}({tf['motif_fc']:.1f}x)")
    Path(OUT / "step13b_concrete_enhancer_rescues.json").write_text(json.dumps(cands[:12], indent=2))


def part2_latent_specialization_and_ext_table():
    print("\n=== PART 2: EVO 2 1B -> 7B -> 20B* LATENT SPECIALIZATION & 16-MODEL EXTENDED DATA TABLE ===")
    # Evo 2 specialization trajectory directly from saved stage1 + stage2 atlases
    evo_dirs = [
        ("Evo 2 1B_base", SC / "evo2_1b_base", 1920, 65536, 17, 25),
        ("Evo 2 7B_base", SC / "evo2_7b_base", 4096, 65536, 26, 32),
        ("Evo 2 7B (1M)", SC / "evo2_7b",      4096, 65536, 26, 32),
        ("Evo 2 40B/20B*",BASE / "results/step6e_20b_raw", 8192, 65536, 19, 50),
    ]
    spec_rows = []
    for lbl, ddir, d_mod, F, lay, n_lay in evo_dirs:
        st1 = np.load(ddir / "stage1_20b_odd_cons_motif_atlas.npz", allow_pickle=True)
        st2 = np.load(ddir / "stage2_20b_odd_dhs_12k_atlas.npz", allow_pickle=True)
        cnt = st1["feat_cnt"].astype(np.float64)
        active = cnt > 0
        f_strat = st1["feat_strat_sum"].astype(np.float64)
        tok_strat = st1["strat_tok_cnt"].astype(np.float64)
        enr = (f_strat / np.maximum(tok_strat[None, :], 1.0) + 1e-5) / (f_strat.sum(axis=1)[:, None] / max(tok_strat.sum(), 1.0) + 1e-5)
        ph_cnt = st1["feat_phylop_cnt"].astype(np.float64)
        ph_eb = (ph_cnt / (ph_cnt + 50.0)) * np.where(ph_cnt > 0, st1["feat_phylop_bin_sum"] / np.maximum(ph_cnt, 1.0) - float(st1["phylop_mean"]), 0.0)
        org_mean = st2["feat_org_sum"].astype(np.float64) / np.maximum(st2["n_org_valid"].astype(np.float64)[None, :], 1.0)
        bg_mean = st2["feat_bg_sum"].astype(np.float64) / max(float(st2["n_bg_valid"]), 1.0)
        w_dhs = np.maximum(np.log((org_mean.mean(axis=1) + 0.02) / (bg_mean + 0.02)), 0.0)

        n_act = int(active.sum())
        cds_dom_pct = 100.0 * float(((enr.argmax(axis=1) == 0) & active).sum() / max(n_act, 1))
        overlap_cnt = int(((enr[:, 0] >= 1.5) & (w_dhs >= 0.5) & (ph_eb >= 0.3)).sum())
        nc_reg_cnt = int(((enr[:, 0] < 1.5) & (w_dhs >= 0.5) & (ph_eb >= 0.3)).sum())
        enh_prom_cnt = int((np.isin(enr.argmax(axis=1), [4, 5, 6]) & (ph_eb >= 0.3)).sum())
        print(f"  {lbl:15s} (d={d_mod}, F={F}, F/d={F/d_mod:.0f}x) | active={n_act:,} | CDS-dom={cds_dom_pct:.1f}% | CDS∩DHS(Ph≥.3)={overlap_cnt} | NC-DHS(Ph≥.3)={nc_reg_cnt} | Enh/Prom/CTCF(Ph≥.3)={enh_prom_cnt}")
        spec_rows.append(dict(model=lbl, d=d_mod, F=F, ratio=F/d_mod, layer=lay, n_layers=n_lay,
                              n_active=n_act, cds_dom_pct=cds_dom_pct, overlap_cnt=overlap_cnt, nc_reg_cnt=nc_reg_cnt, enh_prom_cnt=enh_prom_cnt))
    pd.DataFrame(spec_rows).to_csv(SC / "step13b_evo2_latent_specialization.tsv", sep="\t", index=False)


def part3_titv_stratified_multitask_scaling():
    print("\n=== PART 3: 14-MODEL Ti/Tv-STRATIFIED SCALING (CAGI5 MPRA TRANSITIONS & GTEx TRANSVERSIONS) + UNIFIED 4-TASK TABLE ===")
    mt_data = BASE / "data/multitask_transfer"
    mt_res = SC / "multitask_transfer"
    uniq = pd.read_csv(mt_data / "sealed_multitask_unique_snvs.tsv", sep="\t")
    uniq["key"] = uniq["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + uniq["pos"].astype(str) + ":" + uniq["ref"] + ":" + uniq["alt"]
    mpra = pd.read_csv(mt_data / "sealed_cagi5_mpra_1949.tsv", sep="\t")
    mpra["key"] = mpra["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + mpra["pos"].astype(str) + ":" + mpra["ref"] + ":" + mpra["alt"]
    gtex = pd.read_csv(mt_data / "sealed_gtex_eqtl_3854.tsv", sep="\t")
    gtex["key"] = gtex["chrom"].astype(str).str.replace("chr", "", regex=False) + ":" + gtex["pos"].astype(str) + ":" + gtex["ref"] + ":" + gtex["alt"]

    ti = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    mpra["is_tv"] = [0 if (r, a) in ti else 1 for r, a in zip(mpra["ref"], mpra["alt"])]
    gtex["is_tv"] = [0 if (r, a) in ti else 1 for r, a in zip(gtex["ref"], gtex["alt"])]
    mpra_enh_els = ["IRF4", "ZFAND3", "TCF7L2", "MYCrs6983267"]

    ms_specs = [s for s in s9i.MODEL_REGISTRY if s["multi"]]
    rows = []
    for sp in ms_specs:
        tag = sp["tag"]
        mdir = mt_res / ("evo2_20b" if tag == "evo2_20b_40b" else tag)
        dm = pd.read_csv(mdir / "multitask_scores.tsv", sep="\t")
        um = uniq[["var_uid", "key"]].merge(dm, on="var_uid", how="inner")
        um["regDom_mag"] = um["nc_ph03_regDom"] * (um["u64"] + 1.0)

        mm = mpra.merge(um.drop(columns=["var_uid"]), on="key", how="inner")
        gg = gtex.merge(um.drop(columns=["var_uid"]), on="key", how="inner")

        # MPRA Enhancer Transitions-only mean Spearman rho across 4 enhancers
        rhos_sae_ti, rhos_d2_ti, rhos_sae_tv, rhos_d2_tv = [], [], [], []
        for el in mpra_enh_els:
            sub_ti = mm[(mm["element"] == el) & (mm["is_tv"] == 0)]
            sub_tv = mm[(mm["element"] == el) & (mm["is_tv"] == 1)]
            rhos_sae_ti.append(stats.spearmanr(np.abs(sub_ti["label"]), sub_ti["regDom_mag"]).statistic)
            rhos_d2_ti.append(stats.spearmanr(np.abs(sub_ti["label"]), sub_ti["dense_l2_w64"]).statistic)
            rhos_sae_tv.append(stats.spearmanr(np.abs(sub_tv["label"]), sub_tv["regDom_mag"]).statistic)
            rhos_d2_tv.append(stats.spearmanr(np.abs(sub_tv["label"]), sub_tv["dense_l2_w64"]).statistic)

        # GTEx Enhancer (dELS+pELS) Transversions-only & Transitions-only AUROC
        ge = gg[gg["consequence_cre"].isin(["dELS", "pELS"])]
        ge_tv = ge[ge["is_tv"] == 1]
        ge_ti = ge[ge["is_tv"] == 0]
        rows.append({
            "tag": tag, "label": sp["label"], "family": sp["family"], "log10_flops": np.log10(sp["flops"]),
            "mpra_ti_sae": float(np.mean(rhos_sae_ti)), "mpra_ti_d2": float(np.mean(rhos_d2_ti)),
            "mpra_tv_sae": float(np.mean(rhos_sae_tv)), "mpra_tv_d2": float(np.mean(rhos_d2_tv)),
            "gtex_tv_sae": float(roc_auc_score(ge_tv["label"], ge_tv["regDom_mag"])),
            "gtex_tv_nc":  float(roc_auc_score(ge_tv["label"], ge_tv["nc_dhs_phpos_cdsLT15"])),
            "gtex_tv_d2":  float(roc_auc_score(ge_tv["label"], ge_tv["dense_l2_w64"])),
            "gtex_ti_sae": float(roc_auc_score(ge_ti["label"], ge_ti["regDom_mag"])),
            "gtex_ti_d2":  float(roc_auc_score(ge_ti["label"], ge_ti["dense_l2_w64"])),
        })
    df_t = pd.DataFrame(rows)
    df_t.to_csv(SC / "step13b_titv_stratified_multitask_14models.tsv", sep="\t", index=False)
    x = df_t["log10_flops"].values
    for col, nm in [
        ("mpra_ti_sae", "MPRA Enh Transitions — SAE-Mag"),
        ("mpra_ti_d2",  "MPRA Enh Transitions — Dense L2"),
        ("gtex_tv_sae", "GTEx Enh Transversions — SAE-Mag"),
        ("gtex_tv_nc",  "GTEx Enh Transversions — NC SAE"),
        ("gtex_tv_d2",  "GTEx Enh Transversions — Dense L2"),
    ]:
        r = stats.linregress(x, df_t[col].values)
        v20 = float(df_t[df_t["tag"] == "evo2_20b_40b"][col].iloc[0])
        v1 = float(df_t[df_t["tag"] == "evo2_1b_base"][col].iloc[0])
        print(f"  {nm:35s} | All-14 R2={r.rvalue**2:.2f} (p={r.pvalue:.3g}, slope={r.slope:+.3f}/dec) | Evo2 1B={v1:.3f} -> 20B*={v20:.3f}")


if __name__ == "__main__":
    part1_concrete_enhancer_rescues()
    part2_latent_specialization_and_ext_table()
    part3_titv_stratified_multitask_scaling()
