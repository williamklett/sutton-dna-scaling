"""Step 4c (Local): Fetch external variant-effect baselines for ALL 940 HD GWAS SNVs
and ALL 400 matched random control substitutions (hg38):
  1. CADD v1.7 GRCh38 (RawScore, PHRED) via cadd.gs.washington.edu API
  2. UCSC hg38 conservation (phyloP100way, phastCons100way, phyloP447way)
  3. MyVariant.info hg38 dbNSFP (AlphaMissense, ESM1b, REVEL, PrimateAI, PolyPhen2, SIFT, GERP++, dbscSNV)

Outputs:
  - results/external_baselines_hd_snvs.tsv
  - results/external_baselines_matched_controls.tsv
"""
import concurrent.futures
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")


def _max_float(obj):
    if obj is None:
        return np.nan
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, list):
        vals = [_max_float(x) for x in obj]
        vals = [v for v in vals if not np.isnan(v)]
        return max(vals) if vals else np.nan
    if isinstance(obj, dict):
        if "score" in obj:
            return _max_float(obj["score"])
        if "rs" in obj:
            return _max_float(obj["rs"])
        if "hdiv" in obj:
            return _max_float(obj["hdiv"])
    return np.nan


def _min_float(obj):
    if obj is None:
        return np.nan
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, list):
        vals = [_min_float(x) for x in obj]
        vals = [v for v in vals if not np.isnan(v)]
        return min(vals) if vals else np.nan
    if isinstance(obj, dict):
        if "score" in obj:
            return _min_float(obj["score"])
    return np.nan


def fetch_myvariant_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Query MyVariant.info hg38 in batches of 300 HGVS strings."""
    hgvs_list = [f"chr{str(r.chrom).replace('chr','')}:g.{int(r.pos1)}{r.ref}>{r.alt}" for _, r in df.iterrows()]
    records = {}
    sess = requests.Session()
    for start in range(0, len(hgvs_list), 300):
        chunk = hgvs_list[start : start + 300]
        for attempt in range(3):
            try:
                resp = sess.post(
                    "https://myvariant.info/v1/variant?assembly=hg38",
                    json={"ids": chunk, "fields": "dbnsfp,dbscsnv,cadd"},
                    timeout=30,
                )
                resp.raise_for_status()
                items = resp.json()
                break
            except Exception as e:
                print(f"  MyVariant retry {attempt+1} at {start}: {e}", flush=True)
                time.sleep(2)
        for item in items:
            q = item.get("query")
            if not q or item.get("notfound"):
                continue
            d = item.get("dbnsfp", {}) or {}
            sc = item.get("dbscsnv", {}) or {}
            ca = item.get("cadd", {}) or {}
            # In dbnsfp, ESM1b more negative = more pathogenic (store -esm1b as pathogenic direction too)
            esm_raw = _min_float(d.get("esm1b"))
            sift_raw = _min_float(d.get("sift"))
            rec = {
                "alphamissense_score": _max_float(d.get("alphamissense")),
                "revel_score": _max_float(d.get("revel")),
                "esm1b_raw": esm_raw,
                "esm1b_pathogenic": -esm_raw if not np.isnan(esm_raw) else np.nan,
                "primateai_score": _max_float(d.get("primateai")),
                "polyphen2_hdiv": _max_float((d.get("polyphen2") or {}).get("hdiv")),
                "sift_score": sift_raw,
                "gerp_rs": _max_float(d.get("gerp++")),
                "dbnsfp_cadd_phred": _max_float((d.get("cadd") or {}).get("phred")),
                "dbscsnv_ada": _max_float(sc.get("ada_score")),
                "dbscsnv_rf": _max_float(sc.get("rf_score")),
                "myvar_cadd_phred": _max_float(ca.get("phred")),
            }
            # Keep record with most non-nulls if duplicate query hits returned
            prev = records.get(q)
            if prev is None or sum(not np.isnan(v) for v in rec.values()) > sum(not np.isnan(v) for v in prev.values()):
                records[q] = rec
    out = pd.DataFrame([records.get(h, {}) for h in hgvs_list])
    print(f"MyVariant fetched for {len(df)} rows: AlphaMissense non-null={out['alphamissense_score'].notna().sum()}, REVEL={out['revel_score'].notna().sum()}, ESM1b={out['esm1b_raw'].notna().sum()}", flush=True)
    return out


def fetch_cadd_one(key):
    chrom, pos1 = key
    url = f"https://cadd.gs.washington.edu/api/v1.0/GRCh38-v1.7/{chrom}:{pos1}"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                rows = r.json()
                # List of dicts: [{"Alt":...,"Chrom":...,"PHRED":...,"Pos":...,"RawScore":...,"Ref":...}, ...]
                res = {}
                for row in rows:
                    if isinstance(row, dict):
                        res[(str(row["Ref"]).upper(), str(row["Alt"]).upper())] = (
                            float(row["RawScore"]),
                            float(row["PHRED"]),
                        )
                return key, res
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    return key, {}


def fetch_cadd_all(df: pd.DataFrame) -> pd.DataFrame:
    keys = sorted({(str(r.chrom).replace("chr", ""), int(r.pos1)) for _, r in df.iterrows()})
    print(f"Fetching CADD v1.7 GRCh38 for {len(keys)} unique positions ...", flush=True)
    cache = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for i, (k, res) in enumerate(ex.map(fetch_cadd_one, keys), 1):
            cache[k] = res
            if i % 250 == 0 or i == len(keys):
                print(f"  CADD [{i}/{len(keys)}] ({time.time()-t0:.1f}s)", flush=True)
    raws, phreds = [], []
    for _, r in df.iterrows():
        k = (str(r.chrom).replace("chr", ""), int(r.pos1))
        val = cache.get(k, {}).get((str(r.ref).upper(), str(r.alt).upper()))
        if val is not None:
            raws.append(val[0])
            phreds.append(val[1])
        else:
            raws.append(np.nan)
            phreds.append(np.nan)
    out = pd.DataFrame({"cadd_v17_raw": raws, "cadd_v17_phred": phreds})
    print(f"CADD v1.7 coverage: {out['cadd_v17_phred'].notna().sum()}/{len(df)}", flush=True)
    return out


def fetch_ucsc_track_positions(df: pd.DataFrame, track: str) -> np.ndarray:
    """Fetch exact 1-bp values from UCSC hg38 wig track by grouping nearby positions (<=25kb) into ranges."""
    # Group positions per chrom into intervals spanning at most 20kb to minimize HTTP calls while keeping responses tiny
    by_chrom = {}
    for _, r in df.iterrows():
        ch = "chr" + str(r.chrom).replace("chr", "")
        by_chrom.setdefault(ch, set()).add(int(r.pos1))

    queries = []
    for ch, pset in sorted(by_chrom.items()):
        pts = sorted(pset)
        cur_start = pts[0]
        cur_end = pts[0]
        for p in pts[1:]:
            if p - cur_start <= 20000:
                cur_end = p
            else:
                queries.append((ch, cur_start - 1, cur_end))
                cur_start = p
                cur_end = p
        queries.append((ch, cur_start - 1, cur_end))

    print(f"Fetching UCSC {track}: {len(queries)} range queries ...", flush=True)

    def _one(q):
        ch, s0, e0 = q
        url = f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track={track};chrom={ch};start={s0};end={e0}"
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=25)
                if r.status_code == 200:
                    js = r.json()
                    items = js.get(track, [])
                    # Return dict of pos1 -> value ONLY for positions we care about
                    need = by_chrom[ch]
                    out_map = {}
                    for it in items:
                        st = int(it["start"])
                        en = int(it["end"])
                        val = float(it["value"])
                        if en - st == 1:
                            p1 = st + 1
                            if p1 in need:
                                out_map[(ch, p1)] = val
                        else:
                            for p1 in range(st + 1, en + 1):
                                if p1 in need:
                                    out_map[(ch, p1)] = val
                    return out_map
            except Exception:
                pass
            time.sleep(0.5 * (attempt + 1))
        return {}

    val_map = {}
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, m in enumerate(ex.map(_one, queries), 1):
            val_map.update(m)
            if i % 100 == 0 or i == len(queries):
                print(f"  UCSC {track} [{i}/{len(queries)}] ({time.time()-t0:.1f}s)", flush=True)

    arr = np.array(
        [val_map.get(("chr" + str(r.chrom).replace("chr", ""), int(r.pos1)), np.nan) for _, r in df.iterrows()],
        dtype=np.float64,
    )
    print(f"UCSC {track} coverage: {np.isfinite(arr).sum()}/{len(df)}", flush=True)
    return arr


def process_table(df_id: pd.DataFrame, out_path: Path):
    mv = fetch_myvariant_batch(df_id)
    cadd = fetch_cadd_all(df_id)
    p100 = fetch_ucsc_track_positions(df_id, "phyloP100way")
    pc100 = fetch_ucsc_track_positions(df_id, "phastCons100way")
    p447 = fetch_ucsc_track_positions(df_id, "phyloP447way")
    res = pd.concat([df_id.reset_index(drop=True), cadd, mv], axis=1)
    res["phyloP100way"] = p100
    res["phastCons100way"] = pc100
    res["phyloP447way"] = p447
    res.to_csv(out_path, sep="\t", index=False)
    print(f"Saved {out_path} ({len(res)} rows)\n", flush=True)


def main():
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    hd_id = hd[["variant_id", "rsid", "chrom", "pos1", "ref", "alt"]].copy()
    process_table(hd_id, BASE / "results/external_baselines_hd_snvs.tsv")

    ctrl_rows = []
    with open(BASE / "data/gpu_bundle/matched_controls.jsonl") as f:
        for line in f:
            r = json.loads(line)
            ctrl_rows.append({
                "control_id": r["control_id"],
                "chrom": str(r["chromosome"]).replace("chr", ""),
                "pos1": int(r["pos1"]),
                "ref": str(r["ref"]).upper(),
                "alt": str(r["alt"]).upper(),
                "target_class": r["target_class"],
            })
    ctrl_id = pd.DataFrame(ctrl_rows)
    process_table(ctrl_id, BASE / "results/external_baselines_matched_controls.tsv")


if __name__ == "__main__":
    main()
