"""Step 1C: Build verified GPU input bundle for Evo 2 + Layer-26 SAE fine-mapping and token-level SAE atlas."""
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUNDLE = DATA / "gpu_bundle"
BUNDLE.mkdir(parents=True, exist_ok=True)

V1_PAIRED = ROOT.parent / "hd_onset_probe" / "data" / "paired_windows.jsonl"
V1_REF_WIN = ROOT.parent / "hd_onset_probe" / "context_profile" / "data" / "windows.jsonl"
V1_REF_INT = ROOT.parent / "hd_onset_probe" / "context_profile" / "data" / "annotation_intervals.jsonl.gz"

TRACK_NAMES = [
    # Functional / biological architecture (indices 0..13)
    "CDS",
    "cds_start_3bp",
    "cds_end_3bp",
    "splice_donor",
    "splice_acceptor",
    "UTR",
    "lncRNA_exon",
    "promoter",
    "ccre_PLS",
    "ccre_pELS",
    "ccre_dELS",
    "ccre_CTCF_bound",
    "cpg_island",
    "genic_nonexonic",
    # Repeat / background / composition (indices 14..20)
    "repeat_SINE",
    "repeat_LINE",
    "repeat_LTR",
    "repeat_DNA",
    "repeat_Simple_low",
    "intergenic",
    "is_GC",
]


def load_interval_index(valid_ctx_ids: set):
    by_ctx = {cid: [] for cid in valid_ctx_ids}
    with gzip.open(V1_REF_INT, "rt") as f:
        for line in f:
            rec = json.loads(line)
            cid = rec["context_id"]
            if cid in by_ctx:
                by_ctx[cid].append(
                    (rec["feature"], int(rec["overlap_start0"]), int(rec["overlap_end0"]),
                     int(rec["site_start0"]), int(rec["site_end0"]))
                )
    return by_ctx


def build_token_tracks(win: dict, intervals: list) -> np.ndarray:
    seq = win["sequence"].upper()
    L = len(seq)
    start0 = int(win["start0"])
    mat = np.zeros((L, len(TRACK_NAMES)), dtype=np.uint8)
    tidx = {name: i for i, name in enumerate(TRACK_NAMES)}

    for feat, ov_s, ov_e, site_s, site_e in intervals:
        lo = max(0, ov_s - start0)
        hi = min(L, ov_e - start0)
        if hi <= lo:
            continue
        if feat in tidx:
            mat[lo:hi, tidx[feat]] = 1
        if feat in ("repeat_Simple_repeat", "repeat_Low_complexity"):
            mat[lo:hi, tidx["repeat_Simple_low"]] = 1
        if feat == "CDS":
            # Mark 3bp at both genomic boundaries of the CDS interval (covers + and - strand exon start/end)
            s_rel = site_s - start0
            e_rel = site_e - start0
            if 0 <= s_rel < L:
                mat[max(0, s_rel) : min(L, s_rel + 3), tidx["cds_start_3bp"]] = 1
            if 0 < e_rel <= L:
                mat[max(0, e_rel - 3) : min(L, e_rel), tidx["cds_end_3bp"]] = 1

    # GC indicator per nucleotide
    gc_arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    mat[:, tidx["is_GC"]] = ((gc_arr == ord("G")) | (gc_arr == ord("C"))).astype(np.uint8)
    return mat


def genomic_class_from_vep(cons: str) -> str:
    cons = str(cons)
    if cons in ("missense_variant", "synonymous_variant", "stop_gained", "stop_lost", "coding_sequence_variant"):
        return "CDS"
    if "splice" in cons:
        return "splice"
    if "UTR" in cons:
        return "UTR"
    if "intergenic" in cons:
        return "intergenic"
    return "genic_nonexonic"


def genomic_class_from_tracks(row_tracks: np.ndarray) -> str:
    tidx = {name: i for i, name in enumerate(TRACK_NAMES)}
    if row_tracks[tidx["CDS"]]:
        return "CDS"
    if row_tracks[tidx["splice_donor"]] or row_tracks[tidx["splice_acceptor"]]:
        return "splice"
    if row_tracks[tidx["UTR"]]:
        return "UTR"
    if row_tracks[tidx["intergenic"]]:
        return "intergenic"
    return "genic_nonexonic"


def is_cpg_change(seq: str, pos: int, alt: str) -> bool:
    left = seq[pos - 1]
    ref = seq[pos]
    right = seq[pos + 1]
    was_cpg = (left == "C" and ref == "G") or (ref == "C" and right == "G")
    now_cpg = (left == "C" and alt == "G") or (alt == "C" and right == "G")
    return was_cpg != now_cpg


def main():
    rng = np.random.default_rng(20261128)
    ann_ld = pd.read_csv(DATA / "variants_annotated_ld.tsv", sep="\t")
    ann_by_id = {r["variant_id"]: r for r in ann_ld.to_dict("records")}

    # 1. Build verified HD SNV windows bundle (all 940 validated SNVs)
    hd_records = []
    with open(V1_PAIRED) as f:
        for line in f:
            rec = json.loads(line)
            vid = rec["variant_id"]
            meta = ann_by_id[vid]
            eff_seq = rec["effect_sequence"].upper()
            oth_seq = rec["other_sequence"].upper()
            off = int(rec["variant_offset0"])
            assert len(eff_seq) == 2049 and len(oth_seq) == 2049 and off == 1024
            beta = float(rec["beta"])
            if beta < 0:
                early_seq, late_seq = eff_seq, oth_seq
                early_a, late_a = rec["effect_allele"], rec["other_allele"]
            else:
                early_seq, late_seq = oth_seq, eff_seq
                early_a, late_a = rec["other_allele"], rec["effect_allele"]
            assert early_seq[off] == early_a and late_seq[off] == late_a
            assert early_seq[:off] == late_seq[:off] and early_seq[off + 1 :] == late_seq[off + 1 :]
            assert early_a == meta["early_allele"] and late_a == meta["late_allele"]

            # Reference vs alt sequences
            ref_a, alt_a = rec["reference_allele"], rec["alternate_allele"]
            ref_seq = early_seq if early_a == ref_a else late_seq
            alt_seq = late_seq if late_a == alt_a else early_seq
            assert ref_seq[off] == ref_a and alt_seq[off] == alt_a

            hd_records.append(
                dict(
                    variant_id=vid,
                    rsid=meta["rsid"] if pd.notna(meta["rsid"]) else "",
                    locus_id=meta["locus_id"],
                    ld_cluster_r2_02=meta["ld_cluster_r2_02"],
                    chrom=int(meta["chrom"]),
                    pos1=int(meta["pos1"]),
                    ref=ref_a,
                    alt=alt_a,
                    early_allele=early_a,
                    late_allele=late_a,
                    beta=beta,
                    p_value=float(rec["p_value"]),
                    most_severe_consequence=meta["most_severe_consequence"],
                    genomic_class=genomic_class_from_vep(meta["most_severe_consequence"]),
                    best_gene=meta["best_gene"] if pd.notna(meta["best_gene"]) else "",
                    is_cpg_change=is_cpg_change(ref_seq, off, alt_a),
                    early_seq=early_seq,
                    late_seq=late_seq,
                )
            )

    assert len(hd_records) == 940, f"Expected 940 SNVs, got {len(hd_records)}"
    with open(BUNDLE / "hd_snv_windows.jsonl", "w") as f:
        for r in hd_records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(hd_records)} verified HD SNVs to {BUNDLE / 'hd_snv_windows.jsonl'}")

    # 2. Load all 2,048 reference windows & select 1,024 balanced (512 discovery + 512 validation)
    all_ref = [json.loads(line) for line in open(V1_REF_WIN)]
    by_stratum_split = {}
    for w in all_ref:
        by_stratum_split.setdefault((w["split"], w["sampling_stratum"]), []).append(w)

    selected_ref = []
    for (split, stratum), group in sorted(by_stratum_split.items()):
        # Stratified half -> 64 per stratum per split = 512 discovery + 512 validation = 1024 total
        idx = rng.choice(len(group), size=min(64, len(group)), replace=False)
        for i in sorted(idx):
            selected_ref.append(group[int(i)])
    selected_ref.sort(key=lambda w: (w["split"], w["chromosome"], int(w["start0"])))
    print(
        f"Selected {len(selected_ref)} reference windows "
        f"({sum(w['split']=='discovery' for w in selected_ref)} discovery, "
        f"{sum(w['split']=='validation' for w in selected_ref)} validation)."
    )

    # Load base-level intervals for ALL 2048 windows (needed for both ref atlas and matched controls)
    all_ids = {w["context_id"] for w in all_ref}
    intervals_by_ctx = load_interval_index(all_ids)

    # Pack [1024, 2049, 21] token tracks as bit-packed/uint8 compressed npz
    ref_tracks = np.stack(
        [build_token_tracks(w, intervals_by_ctx[w["context_id"]]) for w in selected_ref],
        axis=0,
    )
    assert ref_tracks.shape == (len(selected_ref), 2049, len(TRACK_NAMES))
    np.savez_compressed(
        BUNDLE / "ref_panel_token_tracks.npz",
        tracks=np.packbits(ref_tracks, axis=-1),
        n_tracks=len(TRACK_NAMES),
        track_names=np.array(TRACK_NAMES),
        splits=np.array([w["split"] for w in selected_ref]),
        context_ids=np.array([w["context_id"] for w in selected_ref]),
    )
    with open(BUNDLE / "ref_panel_seqs.jsonl", "w") as f:
        for w in selected_ref:
            f.write(
                json.dumps(
                    dict(
                        context_id=w["context_id"],
                        chromosome=w["chromosome"],
                        start0=int(w["start0"]),
                        end0=int(w["end0"]),
                        split=w["split"],
                        sampling_stratum=w["sampling_stratum"],
                        sequence=w["sequence"].upper(),
                    )
                )
                + "\n"
            )
    print(f"Wrote packed token tracks {ref_tracks.shape} ({(BUNDLE / 'ref_panel_token_tracks.npz').stat().st_size / 1e6:.2f} MB)")

    # Print positive token counts per track to verify coverage
    print("Reference panel base-token counts per track:")
    for ti, tname in enumerate(TRACK_NAMES):
        cnt = int(ref_tracks[:, :, ti].sum())
        print(f"  {tname:20s}: {cnt:10,d} ({100.0 * cnt / (len(selected_ref) * 2049):.2f}%)")

    # 3. Build 400 matched control substitutions at exact offset 1024 across all 2,048 reference windows
    # Match (genomic_class, ref_base, alt_base, is_cpg_change) distribution of HD SNVs (plus oversample CDS/UTR/splice for sharp class calibration!)
    target_combos = []
    # 300 proportional to HD SNV distribution + 100 enriched for CDS/UTR/splice so coding/UTR controls have plenty of samples
    hd_idx_prop = rng.choice(len(hd_records), size=300, replace=False)
    for i in hd_idx_prop:
        r = hd_records[int(i)]
        target_combos.append((r["genomic_class"], r["ref"], r["alt"], r["is_cpg_change"], "proportional"))
    func_hd = [r for r in hd_records if r["genomic_class"] in ("CDS", "UTR", "splice")]
    for i in rng.choice(len(func_hd), size=100, replace=True):
        r = func_hd[int(i)]
        target_combos.append((r["genomic_class"], r["ref"], r["alt"], r["is_cpg_change"], "functional_enriched"))

    # Precompute candidate reference windows by center base & genomic class
    cand_pool = []
    for w in all_ref:
        seq = w["sequence"].upper()
        if set(seq) - set("ACGT"):
            continue
        tr = build_token_tracks(w, intervals_by_ctx[w["context_id"]])
        gcls = genomic_class_from_tracks(tr[1024])
        cand_pool.append((w, seq, gcls, seq[1024]))

    used_keys = set()
    controls = []
    for ci, (gcls, ref_b, alt_b, want_cpg, pool_tag) in enumerate(target_combos):
        # Exact match first: same class, same ref base, same cpg_change, unused window+alt
        matches = [
            (w, seq, c_cls)
            for (w, seq, c_cls, base) in cand_pool
            if c_cls == gcls
            and base == ref_b
            and is_cpg_change(seq, 1024, alt_b) == want_cpg
            and (w["context_id"], alt_b) not in used_keys
        ]
        match_level = "exact_class_base_cpg"
        if not matches:
            # Relax cpg only
            matches = [
                (w, seq, c_cls)
                for (w, seq, c_cls, base) in cand_pool
                if c_cls == gcls and base == ref_b and (w["context_id"], alt_b) not in used_keys
            ]
            match_level = "class_base"
        if not matches:
            # Relax class to any window with same base & cpg
            matches = [
                (w, seq, c_cls)
                for (w, seq, c_cls, base) in cand_pool
                if base == ref_b
                and is_cpg_change(seq, 1024, alt_b) == want_cpg
                and (w["context_id"], alt_b) not in used_keys
            ]
            match_level = "base_cpg_fallback"
        if not matches:
            continue
        w, seq, actual_cls = matches[int(rng.integers(len(matches)))]
        used_keys.add((w["context_id"], alt_b))
        alt_seq = seq[:1024] + alt_b + seq[1025:]
        assert seq[1024] == ref_b and alt_seq[1024] == alt_b
        controls.append(
            dict(
                control_id=f"ctrl_{ci:04d}",
                context_id=w["context_id"],
                chromosome=w["chromosome"],
                pos1=int(w["start0"]) + 1025,
                split=w["split"],
                pool_tag=pool_tag,
                match_level=match_level,
                target_class=gcls,
                genomic_class=actual_cls,
                ref=ref_b,
                alt=alt_b,
                is_cpg_change=is_cpg_change(seq, 1024, alt_b),
                early_seq=seq,
                late_seq=alt_seq,
            )
        )

    with open(BUNDLE / "matched_controls.jsonl", "w") as f:
        for c in controls:
            f.write(json.dumps(c) + "\n")
    print(f"Wrote {len(controls)} matched controls to {BUNDLE / 'matched_controls.jsonl'}")
    print("Control class counts:", Counter(c["genomic_class"] for c in controls))
    print("Control match levels:", Counter(c["match_level"] for c in controls))


if __name__ == "__main__":
    main()
