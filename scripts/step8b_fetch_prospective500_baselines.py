"""Step 8B (Local): Fetch ALL 5 External SOTA Baselines for all 21,715 Unique Prospective SNVs (494 Loci).

1. Google DeepMind AlphaGenome AVI (atlas-2026-09-08) via HTTP/1.1 BGZF-tabix -> alphagenome_avi_p500.tsv
2. Official CADD v1.7 GRCh38 via HTTP/1.1 BGZF-tabix -> cadd_v17_p500.tsv
3. Official PolyFun Baseline-LF (187 ann) & Borzoi-SNIFF (BLF+Borzoi-102) across 5 non-overlapping UKBB traits
   -> polyfun_sniff_ukb5_p500.tsv
4. UCSC hg38 PhyloP-447way -> phylop447_p500.tsv
5. Ensembl VEP + AlphaMissense for all cds_exon SNVs -> cds_vep_alphamissense_p500.tsv
"""

import concurrent.futures
import gzip
import io
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DEST = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/prospective_500")
U_PATH = DEST / "prospective500_unique_snvs.tsv"


def parse_tbi_linear_index(tbi_path: Path) -> dict:
    raw = gzip.open(tbi_path, "rb").read()
    pos = 0
    assert raw[pos : pos + 4] == b"TBI\x01"
    pos += 4
    n_ref, fmt, col_seq, col_beg, col_end, meta, skip, l_nm = struct.unpack_from("<8i", raw, pos)
    pos += 32
    names = [n.decode("ascii") for n in raw[pos : pos + l_nm].split(b"\x00") if n]
    pos += l_nm
    lin_idx = {}
    for ch in names:
        (n_bin,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        for _ in range(n_bin):
            _bin, n_chunk = struct.unpack_from("<Ii", raw, pos)
            pos += 8 + 16 * n_chunk
        (n_intv,) = struct.unpack_from("<i", raw, pos)
        pos += 4
        ioff = struct.unpack_from(f"<{n_intv}Q", raw, pos)
        pos += 8 * n_intv
        lin_idx[ch] = ioff
    return lin_idx


def bgzf_decompress_members(data: bytes) -> str:
    off, n_data = 0, len(data)
    text_chunks = []
    while off + 18 <= n_data:
        if data[off : off + 2] != b"\x1f\x8b":
            break
        xlen = struct.unpack_from("<H", data, off + 10)[0]
        bsize = None
        ep, eend = off + 12, off + 12 + xlen
        while ep + 4 <= eend:
            si1, si2, slen = struct.unpack_from("<BBH", data, ep)
            if si1 == 66 and si2 == 67 and slen == 2:
                bsize = struct.unpack_from("<H", data, ep + 4)[0] + 1
                break
            ep += 4 + slen
        if bsize is None or off + bsize > n_data:
            break
        text_chunks.append(gzip.decompress(data[off : off + bsize]))
        off += bsize
    return b"".join(text_chunks).decode("ascii", errors="ignore")


def bgzf_tabix_fetch(df_u: pd.DataFrame, raw_url: str, tbi_url: str, tbi_cache: Path, mode: str, n_workers: int = 12):
    """Generic ultra-fast HTTP/1.1 BGZF-Tabix fetcher for AVI VCF and CADD TSV."""
    t0 = time.time()
    if not tbi_cache.exists() or tbi_cache.stat().st_size < 10_000:
        r = requests.get(tbi_url, timeout=60)
        r.raise_for_status()
        tbi_cache.write_bytes(r.content)
    lin_idx = parse_tbi_linear_index(tbi_cache)

    h = requests.head(raw_url, allow_redirects=True, timeout=30)
    cdn_url = h.url
    file_size = int(h.headers["Content-Length"])

    need_pos, need_var = {}, set()
    for r in df_u.itertuples():
        ch = str(r.chrom).replace("chr", "")
        p1 = int(r.pos1)
        need_pos.setdefault(ch, set()).add(p1)
        need_var.add((ch, p1, str(r.ref).upper(), str(r.alt).upper()))

    clusters = []
    for ch, pset in sorted(need_pos.items()):
        pts = sorted(pset)
        s = e = pts[0]
        for p in pts[1:]:
            if p - s <= 32_000:
                e = p
            else:
                clusters.append((ch, s, e))
                s = e = p
        clusters.append((ch, s, e))

    ranges = []
    for ch, s, e in clusters:
        ioff = lin_idx[ch]
        b0 = max(0, (s - 1) >> 14)
        b1 = min(len(ioff) - 1, (e >> 14) + 1)
        while b0 > 0 and ioff[b0] == 0:
            b0 -= 1
        c_beg = ioff[b0] >> 16
        b_next = b1
        while b_next < len(ioff) and (ioff[b_next] >> 16) <= c_beg:
            b_next += 1
        c_end = min(file_size - 1, (ioff[b_next] >> 16) + 131_072) if b_next < len(ioff) else min(file_size - 1, c_beg + 1_000_000)
        ranges.append((ch, s, e, c_beg, c_end))

    tot_mb = sum(r[4] - r[3] + 1 for r in ranges) / 1e6
    print(f"[{mode}] {len(need_var)} unique SNVs -> {len(ranges)} clusters (~{tot_mb:.1f} MB compressed)", flush=True)
    chunks = [ranges[i::n_workers] for i in range(n_workers)]

    def _worker(sub_ranges):
        sess = requests.Session()
        out = {}
        for ch, s, e, c_beg, c_end in sub_ranges:
            pset = need_pos[ch]
            for att in range(4):
                try:
                    resp = sess.get(cdn_url, headers={"Range": f"bytes={c_beg}-{c_end}"}, timeout=45)
                    if resp.status_code not in (200, 206):
                        time.sleep(0.5 * (att + 1))
                        continue
                    buf = bgzf_decompress_members(resp.content)
                    for line in buf.splitlines():
                        if not line or line[0] == "#":
                            continue
                        parts = line.split("\t")
                        if parts[0] != ch:
                            continue
                        try:
                            p1 = int(parts[1])
                        except ValueError:
                            continue
                        if p1 > e + 10:
                            break
                        if p1 not in pset:
                            continue
                        if mode == "avi":
                            if len(parts) < 8:
                                continue
                            v_ref = parts[3].upper()
                            v_alts = parts[4].upper().split(",")
                            raws = phreds = None
                            for kv in parts[7].split(";"):
                                if kv.startswith("raw="):
                                    raws = kv[4:].split(",")
                                elif kv.startswith("phred="):
                                    phreds = kv[6:].split(",")
                            if raws and phreds:
                                for ai, a in enumerate(v_alts):
                                    key = (ch, p1, v_ref, a)
                                    if key in need_var and ai < len(raws) and ai < len(phreds):
                                        out[key] = (float(raws[ai]), float(phreds[ai]))
                        else:  # cadd: Chrom Pos Ref Alt RawScore PHRED
                            if len(parts) < 6:
                                continue
                            key = (ch, p1, parts[2].upper(), parts[3].upper())
                            if key in need_var:
                                out[key] = (float(parts[4]), float(parts[5]))
                    break
                except Exception:
                    time.sleep(0.5 * (att + 1))
        return out

    found = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for part in ex.map(_worker, chunks):
            found.update(part)

    c1, c2 = [], []
    for r in df_u.itertuples():
        k = (str(r.chrom).replace("chr", ""), int(r.pos1), str(r.ref).upper(), str(r.alt).upper())
        v = found.get(k)
        c1.append(v[0] if v else np.nan)
        c2.append(v[1] if v else np.nan)
    print(f"[{mode}] DONE in {time.time()-t0:.1f}s | matched={sum(np.isfinite(c2))}/{len(df_u)}", flush=True)
    return np.array(c1), np.array(c2)


def fetch_polyfun_sniff(df_u: pd.DataFrame):
    out_path = DEST / "polyfun_sniff_ukb5_p500.tsv"
    if out_path.exists():
        print(f"[polyfun/sniff] Exists, skipping: {out_path.name}", flush=True)
        return
    t0 = time.time()
    u = df_u.copy()
    u["chr_num"] = u["chrom"].astype(str).str.replace("chr", "", regex=False)
    rs_by_chr = {ch: set(g["rsid"].dropna().astype(str)) for ch, g in u.groupby("chr_num")}
    chrs = sorted(rs_by_chr.keys(), key=int)
    traits = ["biochemistry_Cholesterol", "body_HEIGHTz", "bmd_HEEL_TSCOREz", "blood_MONOCYTE_COUNT", "other_MORNINGPERSON"]

    def _one(args):
        kind, tr, ch = args
        rs_set = rs_by_chr[ch]
        url = f"https://storage.googleapis.com/seqnn-share/sniff/sniff_results_ukb_15/{kind}/{tr}.{ch}.txt.gz"
        for att in range(3):
            try:
                resp = requests.get(url, timeout=90)
                resp.raise_for_status()
                out = {}
                with gzip.GzipFile(fileobj=io.BytesIO(resp.content)) as gz:
                    hdr = gz.readline().decode().strip().split("\t")
                    i_snp, i_a1, i_a2, i_sv = hdr.index("SNP"), hdr.index("A1"), hdr.index("A2"), hdr.index("SNPVAR")
                    for line in gz:
                        parts = line.decode().split("\t")
                        snp = parts[i_snp]
                        if snp in rs_set:
                            out[(snp, frozenset([parts[i_a1], parts[i_a2]]))] = float(parts[i_sv])
                return kind, tr, out
            except Exception:
                time.sleep(2 * (att + 1))
        return kind, tr, {}

    jobs = [(k, tr, ch) for k in ("baseline", "sniff") for tr in traits for ch in chrs]
    print(f"[polyfun/sniff] Fetching {len(jobs)} official UKB files across 12 threads...", flush=True)
    store = {(k, tr): {} for k in ("baseline", "sniff") for tr in traits}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for kind, tr, d in ex.map(_one, jobs):
            store[(kind, tr)].update(d)

    rows = []
    for r in u.itertuples():
        key = (str(r.rsid), frozenset([str(r.ref), str(r.alt)]))
        b_logs, s_logs = [], []
        for tr in traits:
            vb = store[("baseline", tr)].get(key, np.nan)
            vs = store[("sniff", tr)].get(key, np.nan)
            if np.isfinite(vb) and vb > 0:
                b_logs.append(np.log(vb))
            if np.isfinite(vs) and vs > 0:
                s_logs.append(np.log(vs))
        rows.append({
            "variant_id": r.variant_id,
            "polyfun_log_snpvar_mean5": float(np.mean(b_logs)) if b_logs else np.nan,
            "sniff_log_snpvar_mean5": float(np.mean(s_logs)) if s_logs else np.nan,
        })
    odf = pd.DataFrame(rows)
    odf.to_csv(out_path, sep="\t", index=False)
    print(f"[polyfun/sniff] DONE in {time.time()-t0:.1f}s | pf={odf['polyfun_log_snpvar_mean5'].notna().sum()}/{len(odf)}, sniff={odf['sniff_log_snpvar_mean5'].notna().sum()}/{len(odf)}", flush=True)


def fetch_phylop447(df_u: pd.DataFrame):
    out_path = DEST / "phylop447_p500.tsv"
    if out_path.exists():
        print(f"[phylop447] Exists, skipping: {out_path.name}", flush=True)
        return
    t0 = time.time()
    by_chrom = {}
    for r in df_u.itertuples():
        ch = "chr" + str(r.chrom).replace("chr", "")
        by_chrom.setdefault(ch, set()).add(int(r.pos1))
    queries = []
    for ch, pset in sorted(by_chrom.items()):
        pts = sorted(pset)
        s = e = pts[0]
        for p in pts[1:]:
            if p - s <= 25_000:
                e = p
            else:
                queries.append((ch, s - 1, e))
                s = e = p
        queries.append((ch, s - 1, e))
    print(f"[phylop447] Fetching {len(queries)} UCSC range queries across 10 threads...", flush=True)

    chunks = [queries[i::10] for i in range(10)]

    def _w(sub_q):
        sess = requests.Session()
        local = {}
        for ch, s0, e0 in sub_q:
            need = by_chrom[ch]
            url = f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track=phyloP447way;chrom={ch};start={s0};end={e0}"
            for att in range(4):
                try:
                    r = sess.get(url, timeout=30)
                    if r.status_code == 200:
                        for it in r.json().get("phyloP447way", []):
                            st, en, val = int(it["start"]), int(it["end"]), float(it["value"])
                            for p1 in range(st + 1, en + 1):
                                if p1 in need:
                                    local[(ch, p1)] = val
                        break
                except Exception:
                    pass
                time.sleep(0.5 * (att + 1))
        return local

    vmap = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for m in ex.map(_w, chunks):
            vmap.update(m)

    arr = [vmap.get(("chr" + str(r.chrom).replace("chr", ""), int(r.pos1)), np.nan) for r in df_u.itertuples()]
    odf = pd.DataFrame({"variant_id": df_u["variant_id"].values, "phyloP447way": arr})
    odf.to_csv(out_path, sep="\t", index=False)
    print(f"[phylop447] DONE in {time.time()-t0:.1f}s | matched={odf['phyloP447way'].notna().sum()}/{len(odf)}", flush=True)


def fetch_vep_alphamissense(df_u: pd.DataFrame):
    out_path = DEST / "cds_vep_alphamissense_p500.tsv"
    if out_path.exists():
        print(f"[vep/AM] Exists, skipping: {out_path.name}", flush=True)
        return
    t0 = time.time()
    cd = df_u[df_u["consequence_gencode"] == "cds_exon"].copy()
    variants = []
    for vid in cd["variant_id"].astype(str):
        ch, pos, ref, alt = vid.split(":")
        variants.append(f"{ch.replace('chr', '')} {pos} {vid} {ref} {alt} . . .")
    print(f"[vep/AM] Querying Ensembl VEP + AlphaMissense for {len(variants)} unique cds_exon SNVs...", flush=True)
    rows = []
    url = "https://rest.ensembl.org/vep/human/region?AlphaMissense=1&canonical=1&mane=1"
    for i0 in range(0, len(variants), 150):
        batch = variants[i0 : i0 + 150]
        for att in range(4):
            resp = requests.post(url, headers={"Content-Type": "application/json", "Accept": "application/json"}, json={"variants": batch}, timeout=90)
            if resp.status_code == 200:
                for item in resp.json():
                    am_s = [float(tc["alphamissense"]["am_pathogenicity"]) for tc in item.get("transcript_consequences", []) if isinstance(tc.get("alphamissense"), dict) and "am_pathogenicity" in tc["alphamissense"]]
                    rows.append({
                        "variant_id": item.get("id", ""),
                        "vep_consequence": item.get("most_severe_consequence", ""),
                        "am_max": max(am_s) if am_s else np.nan,
                    })
                break
            time.sleep(2 * (att + 1))
    odf = pd.DataFrame(rows).drop_duplicates("variant_id")
    odf.to_csv(out_path, sep="\t", index=False)
    print(f"[vep/AM] DONE in {time.time()-t0:.1f}s | rows={len(odf)}, missense={(odf['vep_consequence']=='missense_variant').sum()}, AM_nonnull={odf['am_max'].notna().sum()}", flush=True)


def main():
    t_all = time.time()
    df_u = pd.read_csv(U_PATH, sep="\t")
    print(f"=== STEP 8B: FETCHING ALL 5 SOTA BASELINES FOR {len(df_u):,} PROSPECTIVE SNVs ===", flush=True)

    # 1. AlphaGenome AVI
    avi_path = DEST / "alphagenome_avi_p500.tsv"
    if not avi_path.exists():
        raw, ph = bgzf_tabix_fetch(
            df_u,
            "https://huggingface.co/datasets/luoyiming1991/alphagenome-avi-grch38/resolve/main/avi.grch38.vcf.gz",
            "https://huggingface.co/datasets/luoyiming1991/alphagenome-avi-grch38/resolve/main/avi.grch38.vcf.gz.tbi",
            Path("/tmp/avi.grch38.vcf.gz.tbi"),
            "avi",
            n_workers=12,
        )
        pd.DataFrame({"variant_id": df_u["variant_id"].values, "avi_raw": raw, "avi_phred": ph}).to_csv(avi_path, sep="\t", index=False)

    # 2. CADD v1.7 GRCh38
    cadd_path = DEST / "cadd_v17_p500.tsv"
    if not cadd_path.exists():
        raw, ph = bgzf_tabix_fetch(
            df_u,
            "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz",
            "https://krishna.gs.washington.edu/download/CADD/v1.7/GRCh38/whole_genome_SNVs.tsv.gz.tbi",
            Path("/tmp/cadd_v17_grch38.tsv.gz.tbi"),
            "cadd",
            n_workers=12,
        )
        pd.DataFrame({"variant_id": df_u["variant_id"].values, "cadd_v17_raw": raw, "cadd_v17_phred": ph}).to_csv(cadd_path, sep="\t", index=False)

    # 3-5. PolyFun/Borzoi-SNIFF, PhyloP-447, Ensembl VEP + AlphaMissense
    fetch_polyfun_sniff(df_u)
    fetch_phylop447(df_u)
    fetch_vep_alphamissense(df_u)
    print(f"\n=== ALL 5 PROSPECTIVE BASELINES COMPLETE in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
