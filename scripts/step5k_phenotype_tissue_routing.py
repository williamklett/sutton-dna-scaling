"""Step 5k: Phenotype-Conditioned Organ-Lineage Routing on TraitGym Complex (1,510 even-chr SNPs).

Tests BOTH:
  1. Pure Sequence-Only Phenotype-Routed SAE (0 test-time assays: organ-lineage enrichment of
     all 32,768 SAE features learned strictly on ODD chromosomes chr1,3,5,7,11,15,19 via
     stage2_odd_selection_sparse.npz; evaluated on EVEN chromosomes chr2..22).
  2. Real-World Sequence SAE + Public Organ-Matched ENCODE/Meuleman Chromatin (0 GWAS labels).
  3. Direct Organ-Chromatin Oracle & Fair Baselines (Borzoi/CADD + Organ Chromatin).
  4. Strict Causal Negative Controls: 50-seed Shuffled-Trait (Wrong-Organ) & Any-Organ controls,
     plus exact rescue rate on the 68/151 "wrong-tissue decoy" groups where a negative control
     beats the true causal SNP on BOTH Borzoi L2 and PhyloP-241m.
"""

import bisect
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
RES = BASE / "results"
ATLAS = BASE / "data/tissue_atlas"

# Pre-registered human physiology map (defined purely from textbook biology prior to evaluation)
# Maps each UKBB trait token -> list of primary causal organ axes (among our 10 axes)
ORGAN_AXES = [
    "liver",
    "erythroid",
    "myeloid",
    "lymphoid",
    "bone_stromal",
    "kidney",
    "pancreas_metab",
    "vascular_heart",
    "brain",
    "adipose",
]

TRAIT_TO_ORGANS = {
    # Hepatic / lipid / plasma proteins / acute phase
    "LDLC": ["liver"],
    "HDLC": ["liver", "adipose"],
    "TG": ["liver", "adipose"],
    "TC": ["liver"],
    "ApoA": ["liver"],
    "ApoB": ["liver"],
    "LipoA": ["liver"],
    "CRP": ["liver", "myeloid"],
    "GGT": ["liver"],
    "ALT": ["liver"],
    "AST": ["liver"],
    "ALP": ["liver", "bone_stromal"],
    "TBil": ["liver", "erythroid"],
    "Alb": ["liver"],
    "TP": ["liver", "lymphoid"],
    "IGF1": ["liver"],
    "SHBG": ["liver"],
    "VitD": ["liver", "kidney"],
    "Cholelithiasis": ["liver"],
    "DVT": ["liver", "vascular_heart"],
    # Erythroid / platelet / red cell
    "RBC": ["erythroid"],
    "Hb": ["erythroid"],
    "Ht": ["erythroid"],
    "MCH": ["erythroid"],
    "MCV": ["erythroid"],
    "MCHC": ["erythroid"],
    "Plt": ["erythroid"],
    "LOY": ["erythroid", "myeloid", "lymphoid"],
    # Myeloid / granulocyte / monocyte
    "Mono": ["myeloid"],
    "Neutro": ["myeloid"],
    "Baso": ["myeloid"],
    "Eosino": ["myeloid", "lymphoid"],
    "WBC": ["myeloid", "lymphoid"],
    # Lymphoid / immune / autoimmune
    "Lym": ["lymphoid"],
    "AID_Combined": ["lymphoid"],
    "Asthma": ["lymphoid"],
    "IBD": ["lymphoid"],
    "Hypothyroidism": ["lymphoid"],
    # Bone / skeletal / connective / anthropometric growth
    "eBMD": ["bone_stromal"],
    "Height": ["bone_stromal"],
    "BW": ["bone_stromal", "adipose"],
    "Fibroblastic_Disorders": ["bone_stromal"],
    "Balding_Type4": ["bone_stromal"],
    "AG": ["bone_stromal", "vascular_heart"],
    # Renal / electrolyte / urate
    "eGFR": ["kidney"],
    "eGFRcys": ["kidney"],
    "Urea": ["kidney", "liver"],
    "UA": ["kidney", "liver"],
    "Ca": ["kidney", "bone_stromal"],
    # Glycemic / pancreatic / metabolic
    "Glucose": ["pancreas_metab", "liver"],
    "T2D": ["pancreas_metab", "liver", "adipose"],
    "T2D_BMI": ["pancreas_metab", "adipose"],
    "HbA1c": ["erythroid", "pancreas_metab"],
    # Adipose / body composition
    "BMI": ["brain", "adipose"],
    "BFP": ["adipose", "brain"],
    "WHRadjBMI": ["adipose", "bone_stromal"],
    "Testosterone": ["liver", "adipose"],
    # Cardiovascular / hemodynamic
    "SBP": ["vascular_heart", "kidney"],
    "DBP": ["vascular_heart", "kidney"],
    "MAP": ["vascular_heart", "kidney"],
    "PP": ["vascular_heart"],
    "CAD": ["vascular_heart", "liver"],
    "AFib": ["vascular_heart"],
    "Migraine_Self": ["vascular_heart", "brain"],
    # CNS / behavioral / neuro / endocrine
    "Alzheimer_LTFH": ["brain", "myeloid"],
    "Insomnia": ["brain"],
    "Irritability": ["brain"],
    "Miserableness": ["brain"],
    "Mood_Swings": ["brain"],
    "Morning_Person": ["brain"],
    "Risk_Taking": ["brain"],
    "Sensitivity": ["brain"],
    "Smoking_Ever_Never": ["brain"],
    "Suffer_from_Nerves": ["brain"],
    "Worrier": ["brain"],
    "Glaucoma_Combined": ["brain", "bone_stromal"],
    "Age_at_Menarche": ["brain", "adipose"],
    "Age_at_Menopause": ["brain"],
    # Pulmonary / epithelial / cancer
    "FEV1FVC": ["bone_stromal", "lymphoid"],
    "BrC": ["bone_stromal"],
    "PrC": ["bone_stromal"],
    "CRC": ["pancreas_metab", "lymphoid"],
    "MCP": ["brain"],
}


def trait_to_organ_weights(trait_str: str) -> np.ndarray:
    """Return normalized non-negative organ weight vector over ORGAN_AXES for a trait string."""
    w = np.zeros(len(ORGAN_AXES), dtype=np.float64)
    ax_idx = {a: i for i, a in enumerate(ORGAN_AXES)}
    toks = [t.strip() for t in str(trait_str).split(",") if t.strip()]
    for tok in toks:
        orgs = TRAIT_TO_ORGANS.get(tok, [])
        if orgs:
            for o in orgs:
                w[ax_idx[o]] += 1.0 / len(orgs)
    if w.sum() == 0:
        w[:] = 1.0 / len(ORGAN_AXES)
    else:
        w /= w.sum()
    return w


def load_bed_intervals(bed_gz: Path, need_chroms: set):
    iv = defaultdict(lambda: ([], [], []))  # start, end, signal
    with gzip.open(bed_gz, "rt") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            p = line.rstrip("\n").split("\t")
            ch = p[0]
            if ch not in need_chroms:
                continue
            s, e = int(p[1]), int(p[2])
            sig = float(p[6]) if len(p) > 6 and p[6] != "." else 1.0
            iv[ch][0].append(s)
            iv[ch][1].append(e)
            iv[ch][2].append(sig)
    out = {}
    for ch, (st, en, si) in iv.items():
        order = np.argsort(st)
        out[ch] = (np.array(st, dtype=np.int64)[order],
                   np.array(en, dtype=np.int64)[order],
                   np.array(si, dtype=np.float32)[order])
    return out


def query_bed_signal(iv_map, chroms, positions, pad=250):
    """Returns binary hit and log1p(max signal) within ±pad bp."""
    n = len(positions)
    sig = np.zeros(n, dtype=np.float32)
    for i, (ch_raw, pos) in enumerate(zip(chroms, positions)):
        ch = "chr" + str(ch_raw).replace("chr", "")
        if ch not in iv_map:
            continue
        st, en, si = iv_map[ch]
        hi = bisect.bisect_right(st, pos + pad)
        lo = max(0, hi - 25)
        best = 0.0
        for j in range(lo, hi):
            if en[j] + pad >= pos and st[j] - pad <= pos:
                val = float(si[j])
                if val <= 0:
                    val = 1.0
                if val > best:
                    best = val
        sig[i] = best
    return (sig > 0).astype(np.float32), np.log1p(sig)


def load_meuleman_components(path: Path, need_chroms: set):
    dhs = defaultdict(lambda: ([], [], [], []))
    comp_map = {}
    with gzip.open(path, "rt") as f:
        f.readline()
        for line in f:
            p = line.rstrip("\n").split("\t")
            ch = p[0]
            if ch not in need_chroms:
                continue
            comp = p[9]
            if comp not in comp_map:
                comp_map[comp] = len(comp_map)
            dhs[ch][0].append(int(p[1]))
            dhs[ch][1].append(int(p[2]))
            dhs[ch][2].append(comp_map[comp])
            dhs[ch][3].append(float(p[4]))
    arr = {}
    for ch, (st, en, co, si) in dhs.items():
        order = np.argsort(st)
        arr[ch] = (np.array(st, dtype=np.int64)[order],
                   np.array(en, dtype=np.int64)[order],
                   np.array(co, dtype=np.int16)[order],
                   np.array(si, dtype=np.float32)[order])
    return arr, comp_map


def query_meuleman(dhs_arr, comp_map, chroms, positions, pad=250):
    n = len(positions)
    C = len(comp_map)
    mat_sig = np.zeros((n, C), dtype=np.float32)
    for i, (ch_raw, pos) in enumerate(zip(chroms, positions)):
        ch = "chr" + str(ch_raw).replace("chr", "")
        if ch not in dhs_arr:
            continue
        st, en, co, si = dhs_arr[ch]
        hi = bisect.bisect_right(st, pos + pad)
        lo = max(0, hi - 35)
        for j in range(lo, hi):
            if en[j] + pad >= pos and st[j] - pad <= pos:
                c = co[j]
                if si[j] > mat_sig[i, c]:
                    mat_sig[i, c] = si[j]
    return (mat_sig > 0).astype(np.float32), np.log1p(mat_sig)


def build_organ_chromatin_matrices(chroms, positions, encode_maps, dhs_arr, comp_map, pad_enc=250, pad_dhs=250):
    """Build (N, 10) binary and continuous organ chromatin matrices combining ENCODE peaks + Meuleman DHS."""
    enc_bin, enc_log = {}, {}
    for name, iv in encode_maps.items():
        b, l = query_bed_signal(iv, chroms, positions, pad=pad_enc)
        enc_bin[name] = b
        enc_log[name] = l

    m_bin, m_log = query_meuleman(dhs_arr, comp_map, chroms, positions, pad=pad_dhs)

    def mcol(name):
        if name not in comp_map:
            return np.zeros(len(positions), dtype=np.float32), np.zeros(len(positions), dtype=np.float32)
        c = comp_map[name]
        return m_bin[:, c], m_log[:, c]

    # Combine each organ axis: continuous z-standardized blend of primary ENCODE organ peak(s) + Meuleman lineage
    organ_bin = np.zeros((len(positions), len(ORGAN_AXES)), dtype=np.float32)
    organ_sig = np.zeros((len(positions), len(ORGAN_AXES)), dtype=np.float32)

    # Also store ENCODE-only continuous signals (cleaner primary organ specificity!)
    enc_only = np.zeros((len(positions), len(ORGAN_AXES)), dtype=np.float32)

    def add_axis(idx, enc_names, meul_names):
        eb = np.zeros(len(positions), dtype=np.float32)
        el = np.zeros(len(positions), dtype=np.float32)
        for en in enc_names:
            eb = np.maximum(eb, enc_bin[en])
            el = np.maximum(el, enc_log[en])
        mb = np.zeros(len(positions), dtype=np.float32)
        ml = np.zeros(len(positions), dtype=np.float32)
        for mn in meul_names:
            b, l = mcol(mn)
            mb = np.maximum(mb, b)
            ml = np.maximum(ml, l)
        enc_only[:, idx] = el
        organ_bin[:, idx] = np.maximum(eb, mb)
        # Normalize each component to [0, 1]-like scale
        organ_sig[:, idx] = el + 1.5 * ml

    add_axis(0, ["liver", "hepg2"], ["Digestive", "Organ devel. / renal"])
    add_axis(1, ["k562"], ["Myeloid / erythroid"])
    add_axis(2, ["monocyte"], ["Myeloid / erythroid"])
    add_axis(3, ["tcell", "bcell"], ["Lymphoid"])
    add_axis(4, ["osteoblast"], ["Musculoskeletal", "Stromal A", "Stromal B"])
    add_axis(5, ["kidney"], ["Renal / cancer", "Organ devel. / renal"])
    add_axis(6, ["pancreas"], ["Digestive"])
    add_axis(7, ["heart"], ["Cardiac", "Vascular / endothelial"])
    add_axis(8, ["brain"], ["Neural"])
    add_axis(9, ["adipose"], ["Stromal B"])

    return organ_bin, organ_sig, enc_only, m_bin, m_log


def load_sparse_l1(npz_path: Path, prefix="w64"):
    z = np.load(npz_path, allow_pickle=True)
    loss = sparse.csr_matrix(
        (z[f"loss_{prefix}_data"], z[f"loss_{prefix}_indices"], z[f"loss_{prefix}_indptr"]),
        shape=tuple(z[f"loss_{prefix}_shape"]),
    )
    gain = sparse.csr_matrix(
        (z[f"gain_{prefix}_data"], z[f"gain_{prefix}_indices"], z[f"gain_{prefix}_indptr"]),
        shape=tuple(z[f"gain_{prefix}_shape"]),
    )
    return (loss + gain).tocsr(), loss.tocsr(), gain.tocsr()


def zscore(x):
    s = np.std(x)
    return (x - np.mean(x)) / (s + 1e-12)


def eval_complex(df: pd.DataFrame, scores: np.ndarray, decoy_groups: set):
    y = df["label"].values
    # Official chrom-weighted AUPRC
    num, den = 0.0, 0.0
    for ch, g in df.groupby("chrom"):
        idx = g.index.values
        if g["label"].sum() > 0:
            num += len(g) * average_precision_score(y[idx], scores[idx])
            den += len(g)
    ap_cw = num / den
    ap_gl = average_precision_score(y, scores)
    auc = roc_auc_score(y, scores)

    rks, pcts, mrrs = [], [], []
    dec_rks, dec_pcts = [], []
    for mg, g in df.groupby("match_group"):
        if g["label"].sum() != 1:
            continue
        idx = g.index.values
        v = scores[idx]
        pos_i = np.where(g["label"].values == 1)[0][0]
        pv = v[pos_i]
        rk = float((v > pv).sum() + 1.0 + 0.5 * ((v == pv).sum() - 1))
        pct = (len(v) - rk) / (len(v) - 1.0)
        rks.append(rk)
        pcts.append(pct)
        mrrs.append(1.0 / rk)
        if mg in decoy_groups:
            dec_rks.append(rk)
            dec_pcts.append(pct)
    return {
        "ap_cw": ap_cw,
        "ap_gl": ap_gl,
        "auroc": auc,
        "pct": float(np.mean(pcts)),
        "mrr": float(np.mean(mrrs)),
        "top1": int(sum(r <= 1.001 for r in rks)),
        "top3": int(sum(r <= 3.001 for r in rks)),
        "decoy68_pct": float(np.mean(dec_pcts)),
        "decoy68_top3": int(sum(r <= 3.001 for r in dec_rks)),
        "pcts": np.array(pcts),
        "rks": np.array(rks),
    }


def main():
    print("Loading datasets...")
    s2_meta = pd.read_csv(RES / "step5_colab_raw/stage2_odd_selection_sparse.tsv", sep="\t")
    s3_meta = pd.read_csv(RES / "step5_colab_raw/stage3_traitgym_2250_sparse.tsv", sep="\t")
    cx = pd.read_csv(RES / "traitgym_complex_merged_scores.tsv", sep="\t")
    pq = pd.read_parquet(BASE / "data/traitgym/complex_traits_matched_9_test.parquet")

    # Join trait column onto cx (exact match on chrom, pos, ref, alt)
    pq["chrom_str"] = pq["chrom"].astype(str).str.replace("chr", "", regex=False)
    cx["chrom_str"] = cx["chrom"].astype(str).str.replace("chr", "", regex=False)
    cx = cx.merge(pq[["chrom_str", "pos", "ref", "alt", "trait"]], on=["chrom_str", "pos", "ref", "alt"], how="left")
    assert cx["trait"].notna().all(), "Missing traits!"

    # Map cx rows to stage3_traitgym_2250_sparse.npz rows
    s3_cx = s3_meta[s3_meta["dataset"] == "complex"].copy()
    s3_cx["s3_row"] = s3_cx.index.values
    s3_cx["chrom_str"] = s3_cx["chrom"].astype(str).str.replace("chr", "", regex=False)
    cx = cx.merge(s3_cx[["chrom_str", "pos", "ref", "alt", "s3_row"]], on=["chrom_str", "pos", "ref", "alt"], how="left")
    assert cx["s3_row"].notna().all(), "Missing s3_row alignment!"
    s3_rows = cx["s3_row"].astype(int).values

    # Identify the 68/151 "wrong-tissue decoy" groups (where a neg control beats pos on BOTH Borzoi L2 & PhyloP-241m)
    decoy_groups = set()
    for mg, g in cx.groupby("match_group"):
        if g["label"].sum() != 1:
            continue
        pos = g[g["label"] == 1].iloc[0]
        negs = g[g["label"] == 0]
        if ((negs["off_Borzoi_L2_L2.plus.all"] > pos["off_Borzoi_L2_L2.plus.all"]) &
            (negs["off_phyloP-241m.plus.score"] > pos["off_phyloP-241m.plus.score"])).any():
            decoy_groups.add(mg)
    print(f"Dev Complex: {len(cx)} SNPs, {cx['match_group'].nunique()} groups | Hard wrong-tissue decoy groups: {len(decoy_groups)}/151")

    # Verify strict chrom separation between stage2_odd and Dev Complex
    odd_chrs = set(s2_meta["chrom"].astype(str))
    even_chrs = set(cx["chrom_str"].astype(str))
    assert odd_chrs.isdisjoint(even_chrs), f"Chromosome overlap! {odd_chrs & even_chrs}"
    print(f"STRICT CHROM SEPARATION VERIFIED: odd={sorted(odd_chrs)} vs even={sorted(even_chrs)}")

    # Load all 12 ENCODE primary-organ narrowPeak BEDs + Meuleman 2020 DHS index
    need_chroms = set("chr" + c for c in (odd_chrs | even_chrs))
    enc_dir = ATLAS / "encode_organs"
    encode_maps = {}
    for p in sorted(enc_dir.glob("*.bed.gz")):
        name = p.name.split("_")[0]
        encode_maps[name] = load_bed_intervals(p, need_chroms)
    print(f"Loaded {len(encode_maps)} ENCODE primary-organ BEDs: {sorted(encode_maps.keys())}")

    dhs_arr, comp_map = load_meuleman_components(ATLAS / "DHS_Index_and_Vocabulary_hg38_WM20190703.txt.gz", need_chroms)
    print(f"Loaded Meuleman 2020 GRCh38 DHS index ({len(comp_map)} components).")

    # Query chromatin matrices on ODD (stage2) and EVEN (Dev Complex)
    odd_bin, odd_sig, odd_enc, odd_mbin, odd_mlog = build_organ_chromatin_matrices(
        s2_meta["chrom"].values, s2_meta["pos1"].values, encode_maps, dhs_arr, comp_map, pad_enc=250, pad_dhs=250
    )
    ev_bin, ev_sig, ev_enc, ev_mbin, ev_mlog = build_organ_chromatin_matrices(
        cx["chrom_str"].values, cx["pos"].values, encode_maps, dhs_arr, comp_map, pad_enc=250, pad_dhs=250
    )
    # Also exact ±0bp ENCODE overlap for sharp peak specificity
    _, _, ev_enc0, _, _ = build_organ_chromatin_matrices(
        cx["chrom_str"].values, cx["pos"].values, encode_maps, dhs_arr, comp_map, pad_enc=50, pad_dhs=50
    )
    print("\nOdd-chr (stage2, n=2952) hits per organ axis (±250bp):")
    for i, ax in enumerate(ORGAN_AXES):
        print(f"  {ax:16s}: odd_bin={int(odd_bin[:, i].sum()):4d} | odd_enc={(odd_enc[:, i]>0).sum():4d} | ev_bin={int(ev_bin[:, i].sum()):4d} (pos={int(ev_bin[cx['label']==1, i].sum()):2d})")

    # Build group-level organ weight matrix (N_even, 10) from pre-registered trait map
    # Note: in TraitGym, the group's trait belongs to the GWAS (positive's trait applies to all 10 SNPs in that matched group)
    grp_trait = cx[cx["label"] == 1].set_index("match_group")["trait"].to_dict()
    cx["grp_trait"] = cx["match_group"].map(grp_trait)
    W_ev = np.vstack([trait_to_organ_weights(t) for t in cx["grp_trait"].values])  # (1510, 10)

    # Standardize each organ's chromatin score across variants so no broad organ (like osteoblast 499k peaks) dominates!
    ev_sig_z = np.column_stack([zscore(ev_sig[:, k]) for k in range(len(ORGAN_AXES))])
    ev_enc_z = np.column_stack([zscore(ev_enc[:, k]) for k in range(len(ORGAN_AXES))])
    ev_enc0_z = np.column_stack([zscore(ev_enc0[:, k]) for k in range(len(ORGAN_AXES))])

    # Organ-SPECIFIC chromatin signal: organ k minus mean of OTHER organs (kills tissue-invariant & wrong-organ enhancers!)
    ev_sig_spec = ev_sig_z - ev_sig_z.mean(axis=1, keepdims=True)
    ev_enc_spec = ev_enc_z - ev_enc_z.mean(axis=1, keepdims=True)
    ev_enc0_spec = ev_enc0_z - ev_enc0_z.mean(axis=1, keepdims=True)

    # Matched-organ direct chromatin scores
    dir_matched_sig = (W_ev * ev_sig_z).sum(axis=1)
    dir_matched_spec = (W_ev * ev_sig_spec).sum(axis=1)
    dir_matched_enc = (W_ev * ev_enc_z).sum(axis=1)
    dir_matched_enc_spec = (W_ev * ev_enc_spec).sum(axis=1)
    dir_matched_enc0 = (W_ev * ev_enc0_z).sum(axis=1)
    dir_any_mean = ev_sig_z.mean(axis=1)
    dir_any_enc_mean = ev_enc_z.mean(axis=1)

    # =========================================================================
    # EXP 2: PURE SEQUENCE-ONLY PHENOTYPE-ROUTED SAE (learned ONLY on ODD chroms!)
    # =========================================================================
    print("\nComputing odd-chromosome 32,768-feature organ-lineage enrichment atlas...")
    X_odd_l1, X_odd_loss, X_odd_gain = load_sparse_l1(RES / "step5_colab_raw/stage2_odd_selection_sparse.npz", "w64")
    X_tg_l1, X_tg_loss, X_tg_gain = load_sparse_l1(RES / "step5_colab_raw/stage3_traitgym_2250_sparse.npz", "w64")
    X_ev_l1 = X_tg_l1[s3_rows]
    X_ev_loss = X_tg_loss[s3_rows]

    # Row-normalize SAE feature shifts by total unfiltered shift (+100) so features represent SHARE of shift (stops repeat scale blowup!)
    row_sum_odd = np.asarray(X_odd_l1.sum(axis=1)).ravel() + 100.0
    X_odd_share = sparse.diags(1.0 / row_sum_odd) @ X_odd_l1

    row_sum_ev = np.asarray(X_ev_l1.sum(axis=1)).ravel() + 100.0
    X_ev_share = sparse.diags(1.0 / row_sum_ev) @ X_ev_l1

    # Also test log1p(X)
    X_odd_log = X_odd_l1.copy()
    X_odd_log.data = np.log1p(X_odd_log.data)
    X_ev_log = X_ev_l1.copy()
    X_ev_log.data = np.log1p(X_ev_log.data)

    # Also test binary presence (feature fires > 0.5)
    X_odd_bin = (X_odd_l1 > 0.5).astype(np.float32)

    # For each organ k (0..9), compute Empirical-Bayes shrunk feature enrichment STRICTLY on odd chroms:
    # (a) Organ k vs genome background
    # (b) Organ k vs OTHER active organs (specificity!)
    K = len(ORGAN_AXES)
    F = X_odd_l1.shape[1]
    E_abs = np.zeros((F, K), dtype=np.float32)
    E_spec = np.zeros((F, K), dtype=np.float32)
    E_enc_spec = np.zeros((F, K), dtype=np.float32)

    any_org_odd = (odd_bin.max(axis=1) > 0)
    any_enc_odd = (odd_enc.max(axis=1) > 0)
    global_mean = np.asarray(X_odd_share.mean(axis=0)).ravel() + 1e-7
    prior_n = 15.0  # EB shrinkage pseudocount

    for k in range(K):
        # Binary mask for organ k on odd chroms
        in_k = (odd_bin[:, k] > 0)
        out_k = ~in_k
        other_active = any_org_odd & (~in_k)

        n_in = float(in_k.sum())
        n_out = float(out_k.sum())
        n_oth = float(other_active.sum())

        sum_in = np.asarray(X_odd_share[in_k].sum(axis=0)).ravel()
        sum_out = np.asarray(X_odd_share[out_k].sum(axis=0)).ravel()
        sum_oth = np.asarray(X_odd_share[other_active].sum(axis=0)).ravel()

        mu_in = (sum_in + prior_n * global_mean) / (n_in + prior_n)
        mu_out = (sum_out + prior_n * global_mean) / (n_out + prior_n)
        mu_oth = (sum_oth + prior_n * global_mean) / (n_oth + prior_n)

        E_abs[:, k] = np.log((mu_in + 1e-8) / (mu_out + 1e-8))
        E_spec[:, k] = np.log((mu_in + 1e-8) / (mu_oth + 1e-8))

        # ENCODE-only specificity (tighter primary organ peaks)
        in_e = (odd_enc[:, k] > 0)
        oth_e = any_enc_odd & (~in_e)
        if in_e.sum() >= 10 and oth_e.sum() >= 10:
            s_ie = np.asarray(X_odd_share[in_e].sum(axis=0)).ravel()
            s_oe = np.asarray(X_odd_share[oth_e].sum(axis=0)).ravel()
            m_ie = (s_ie + prior_n * global_mean) / (float(in_e.sum()) + prior_n)
            m_oe = (s_oe + prior_n * global_mean) / (float(oth_e.sum()) + prior_n)
            E_enc_spec[:, k] = np.log((m_ie + 1e-8) / (m_oe + 1e-8))

    # Filter out negative-only noise if helpful: test both signed and positive-clipped enrichment
    E_abs_pos = np.clip(E_abs, 0.0, None)
    E_spec_pos = np.clip(E_spec, 0.0, None)
    E_enc_spec_pos = np.clip(E_enc_spec, 0.0, None)

    # Project EVEN-chr SAE activations onto the odd-chr organ atlas -> (1510, 10), ZERO test-time assays!
    S_ev_abs = np.asarray(X_ev_share @ E_abs)          # (1510, 10)
    S_ev_spec = np.asarray(X_ev_share @ E_spec)        # (1510, 10)
    S_ev_spec_pos = np.asarray(X_ev_share @ E_spec_pos)
    S_ev_enc_spec = np.asarray(X_ev_share @ E_enc_spec)
    S_ev_abs_log = np.asarray(X_ev_log @ E_spec)

    # Sanity check: Can our SEQUENCE-ONLY odd-chr SAE organ projection even predict EVEN-chr organ chromatin?!
    print("\n=== SANITY CHECK: Pure Sequence-Only Odd-Chr SAE Organ Projection predicting EVEN-chr Organ Chromatin (AUROC) ===")
    for k, ax in enumerate(ORGAN_AXES):
        y_org = (ev_bin[:, k] > 0).astype(int)
        y_enc = (ev_enc[:, k] > 0).astype(int)
        auc_abs = roc_auc_score(y_org, S_ev_abs[:, k])
        auc_spec = roc_auc_score(y_org, S_ev_spec[:, k])
        auc_enc = roc_auc_score(y_enc, S_ev_enc_spec[:, k]) if y_enc.sum() > 0 else np.nan
        # Conditional AUROC among ONLY chromatin-active variants (organ k vs OTHER organs!)
        act = (ev_bin.max(axis=1) > 0)
        auc_cond = roc_auc_score(y_org[act], S_ev_spec[act, k])
        print(f"  {ax:16s}: Abs->Organ AUC={auc_abs:.3f} | Spec->Organ AUC={auc_spec:.3f} | Spec(Organ vs OtherOrg) AUC={auc_cond:.3f} | EncSpec->Enc AUC={auc_enc:.3f}")

    # Standardize sequence-only organ projections per column
    S_ev_abs_z = np.column_stack([zscore(S_ev_abs[:, k]) for k in range(K)])
    S_ev_spec_z = np.column_stack([zscore(S_ev_spec[:, k]) for k in range(K)])
    S_ev_enc_spec_z = np.column_stack([zscore(S_ev_enc_spec[:, k]) for k in range(K)])

    # Pure sequence-only matched-organ SAE scores
    seq_sae_abs_matched = (W_ev * S_ev_abs_z).sum(axis=1)
    seq_sae_spec_matched = (W_ev * S_ev_spec_z).sum(axis=1)
    seq_sae_enc_spec_matched = (W_ev * S_ev_enc_spec_z).sum(axis=1)
    seq_sae_any_mean = S_ev_abs_z.mean(axis=1)

    # Base phenotype-blind scores
    sae_base = cx["sae_dels_l1_w64"].values / (cx["sae_unfilt_l1_w64"].values + 100.0)
    sae_dels_rep = cx["sae_dels_over_rep_w64"].values
    borz = cx["off_Borzoi_L2_L2.plus.all"].values
    enfo = cx["off_Enformer_L2_L2.plus.all"].values
    gpn = cx["off_GPN-MSA_absLLR.plus.score"].values
    cadd = cx["off_CADD.plus.RawScore"].values
    phylop = cx["off_phyloP-241m.plus.score"].values
    evo40 = cx["off_evo2_40b_absLLR.plus.score"].values

    # Build 50-seed shuffled-organ control weights (permute group trait -> organ weights across groups!)
    rng = np.random.default_rng(20261129)
    unique_grps = cx["match_group"].unique()
    grp_W = {mg: trait_to_organ_weights(grp_trait[mg]) for mg in unique_grps}
    shuf_Ws = []
    for _ in range(50):
        perm = rng.permutation(unique_grps)
        pmap = {mg: grp_W[p] for mg, p in zip(unique_grps, perm)}
        shuf_Ws.append(np.vstack([pmap[mg] for mg in cx["match_group"].values]))

    def shuf_eval(organ_mat, base_score=None, beta=0.0):
        aps, aucs, pcts, d68 = [], [], [], []
        for W_s in shuf_Ws:
            comp = (W_s * organ_mat).sum(axis=1)
            sc = zscore(base_score) + beta * zscore(comp) if base_score is not None else comp
            ev = eval_complex(cx, sc, decoy_groups)
            aps.append(ev["ap_cw"]); aucs.append(ev["auroc"]); pcts.append(ev["pct"]); d68.append(ev["decoy68_pct"])
        return float(np.mean(aps)), float(np.mean(aucs)), float(np.mean(pcts)), float(np.mean(d68))

    # Evaluate all models cleanly!
    models = [
        # Baselines (Phenotype-Blind)
        ("BASELINE: Evo2-40B |LLR|", evo40),
        ("BASELINE: Borzoi L2", borz),
        ("BASELINE: Enformer L2", enfo),
        ("BASELINE: GPN-MSA |LLR|", gpn),
        ("BASELINE: PhyloP-241m", phylop),
        ("BASELINE: CADD Raw", cadd),
        ("BASELINE: 7B SAE dELS/(Unfilt+100)", sae_base),
        # EXP 1: Direct Organ Chromatin Oracle
        ("EXP1 ORACLE: Direct Any-Organ Chromatin (blind)", dir_any_mean),
        ("EXP1 ORACLE: Direct Matched-Organ Chromatin (abs)", dir_matched_sig),
        ("EXP1 ORACLE: Direct Matched-Organ Chromatin (SPEC)", dir_matched_spec),
        ("EXP1 ORACLE: Direct Matched ENCODE-only (SPEC)", dir_matched_enc_spec),
        ("EXP1 ORACLE: Direct Matched ENCODE ±50bp", dir_matched_enc0),
        # EXP 2: PURE SEQUENCE-ONLY PHENOTYPE-ROUTED SAE (0 test assays!)
        ("EXP2 SEQ-ONLY: Odd-SAE Any-Organ (blind)", seq_sae_any_mean),
        ("EXP2 SEQ-ONLY: Odd-SAE Matched-Organ (abs)", seq_sae_abs_matched),
        ("EXP2 SEQ-ONLY: Odd-SAE Matched-Organ (SPEC)", seq_sae_spec_matched),
        ("EXP2 SEQ-ONLY: Base SAE + 0.25*OddSAE_Spec", zscore(sae_base) + 0.25 * zscore(seq_sae_spec_matched)),
        ("EXP2 SEQ-ONLY: Base SAE + 0.50*OddSAE_Spec", zscore(sae_base) + 0.50 * zscore(seq_sae_spec_matched)),
        ("EXP2 SEQ-ONLY: Base SAE + 0.25*OddSAE_EncSpec", zscore(sae_base) + 0.25 * zscore(seq_sae_enc_spec_matched)),
        # EXP 3: REAL-WORLD SAE + PUBLIC ORGAN CHROMATIN (0 GWAS labels!)
        ("EXP3 SAE+CHROM: 7B SAE + Any-Organ Chrom (blind)", zscore(sae_base) + 0.50 * zscore(dir_any_mean)),
        ("EXP3 SAE+CHROM: 7B SAE + 0.35*Matched Organ", zscore(sae_base) + 0.35 * zscore(dir_matched_sig)),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", zscore(sae_base) + 0.50 * zscore(dir_matched_sig)),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ SPEC", zscore(sae_base) + 0.50 * zscore(dir_matched_spec)),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched ENCODE", zscore(sae_base) + 0.50 * zscore(dir_matched_enc)),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched ENCODE SPEC", zscore(sae_base) + 0.50 * zscore(dir_matched_enc_spec)),
        # EXP 3 FAIR BASELINE CHECK: Borzoi & CADD + Same Matched Organ Chromatin
        ("FAIR CHECK: Borzoi L2 + 0.50*Matched Organ", zscore(borz) + 0.50 * zscore(dir_matched_sig)),
        ("FAIR CHECK: Borzoi L2 + 0.50*Matched Organ SPEC", zscore(borz) + 0.50 * zscore(dir_matched_spec)),
        ("FAIR CHECK: GPN-MSA + 0.50*Matched Organ", zscore(gpn) + 0.50 * zscore(dir_matched_sig)),
        ("FAIR CHECK: CADD Raw + 0.50*Matched Organ", zscore(cadd) + 0.50 * zscore(dir_matched_sig)),
    ]

    print("\n================ TRAITGYM DEV COMPLEX (151 GROUPS = 1,510 EVEN-CHR SNPs) ================")
    print(f"{'Model':50s} | {'AP_cw':6s} {'AP_gl':6s} {'AUROC':6s} {'Pct':6s} {'MRR':6s} {'T1':3s} {'T3':3s} | {'Dec68_Pct':9s} {'Dec68_T3':8s}")
    print("-" * 120)
    res_rows = []
    ev_cache = {}
    for name, sc in models:
        ev = eval_complex(cx, sc, decoy_groups)
        ev_cache[name] = ev
        print(f"{name:50s} | {ev['ap_cw']:6.3f} {ev['ap_gl']:6.3f} {ev['auroc']:6.3f} {ev['pct']:6.3f} {ev['mrr']:6.3f} {ev['top1']:3d} {ev['top3']:3d} | {ev['decoy68_pct']:9.3f} {ev['decoy68_top3']:8d}")
        res_rows.append({"model": name, **{k: v for k, v in ev.items() if k not in ("pcts", "rks")}})

    # Causal Shuffled-Trait Negative Controls (50 seeds)
    print("\n=== CAUSAL SHUFFLED-TRAIT NEGATIVE CONTROLS (50-seed mean: Matched Organ vs Shuffled Wrong Organ) ===")
    ctrl_specs = [
        ("EXP1 Direct Organ (abs)", ev_sig_z, None, 0.0, "EXP1 ORACLE: Direct Matched-Organ Chromatin (abs)"),
        ("EXP1 Direct Organ (SPEC)", ev_sig_spec, None, 0.0, "EXP1 ORACLE: Direct Matched-Organ Chromatin (SPEC)"),
        ("EXP1 Direct ENCODE (SPEC)", ev_enc_spec, None, 0.0, "EXP1 ORACLE: Direct Matched ENCODE-only (SPEC)"),
        ("EXP2 Seq-Only OddSAE (SPEC)", S_ev_spec_z, None, 0.0, "EXP2 SEQ-ONLY: Odd-SAE Matched-Organ (SPEC)"),
        ("EXP2 Seq-Only Base+0.25*Spec", S_ev_spec_z, sae_base, 0.25, "EXP2 SEQ-ONLY: Base SAE + 0.25*OddSAE_Spec"),
        ("EXP3 SAE+0.50*Matched Organ", ev_sig_z, sae_base, 0.50, "EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ"),
        ("EXP3 SAE+0.50*Matched SPEC", ev_sig_spec, sae_base, 0.50, "EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ SPEC"),
        ("EXP3 SAE+0.50*ENCODE SPEC", ev_enc_spec, sae_base, 0.50, "EXP3 SAE+CHROM: 7B SAE + 0.50*Matched ENCODE SPEC"),
    ]
    for label, mat, base_sc, beta, mkey in ctrl_specs:
        m_ev = ev_cache[mkey]
        s_ap, s_auc, s_pct, s_d68 = shuf_eval(mat, base_sc, beta)
        print(f"  {label:30s} | Matched: AP={m_ev['ap_cw']:.3f} AUC={m_ev['auroc']:.3f} Pct={m_ev['pct']:.3f} Dec68={m_ev['decoy68_pct']:.3f} "
              f"|| Shuf50: AP={s_ap:.3f} AUC={s_auc:.3f} Pct={s_pct:.3f} Dec68={s_d68:.3f} "
              f"|| ΔAP={m_ev['ap_cw']-s_ap:+.3f} ΔAUC={m_ev['auroc']-s_auc:+.3f}")

    # Paired Wilcoxon tests on group percentile rank (151 groups)
    print("\n=== PAIRED WILCOXON TESTS (151 groups, group percentile rank) ===")
    pairs = [
        ("EXP2 SEQ-ONLY: Base SAE + 0.25*OddSAE_Spec", "BASELINE: 7B SAE dELS/(Unfilt+100)"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", "BASELINE: 7B SAE dELS/(Unfilt+100)"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", "EXP3 SAE+CHROM: 7B SAE + Any-Organ Chrom (blind)"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ SPEC", "BASELINE: 7B SAE dELS/(Unfilt+100)"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched ENCODE SPEC", "BASELINE: 7B SAE dELS/(Unfilt+100)"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", "BASELINE: Borzoi L2"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", "BASELINE: GPN-MSA |LLR|"),
        ("EXP3 SAE+CHROM: 7B SAE + 0.50*Matched Organ", "BASELINE: CADD Raw"),
    ]
    for a, b in pairs:
        d = ev_cache[a]["pcts"] - ev_cache[b]["pcts"]
        w, l, t = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
        p = float(stats.wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-9) else 1.0
        print(f"  {a[:42]:42s} vs {b[:34]:34s}: Δpct={d.mean():+.4f} (W/L/T={w}/{l}/{t}, p={p:.2e})")

    pd.DataFrame(res_rows).to_csv(RES / "step5k_phenotype_tissue_routing_summary.tsv", sep="\t", index=False)
    print(f"\nSaved: {RES / 'step5k_phenotype_tissue_routing_summary.tsv'}")


if __name__ == "__main__":
    main()
