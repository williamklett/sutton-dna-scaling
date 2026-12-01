"""Backfill any missing CADD v1.7 (polite concurrency + UCSC cadd1_7_{ALT} fallback)
and check 100% AlphaMissense coverage on all HD missense SNVs.
"""
import concurrent.futures
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")


def fetch_cadd_one(key):
    chrom, pos1 = key
    url = f"https://cadd.gs.washington.edu/api/v1.0/GRCh38-v1.7/{chrom}:{pos1}"
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=15)
            if r.status_code == 200:
                rows = r.json()
                res = {}
                for row in rows:
                    if isinstance(row, dict):
                        res[(str(row["Ref"]).upper(), str(row["Alt"]).upper())] = (
                            float(row["RawScore"]),
                            float(row["PHRED"]),
                        )
                if res:
                    return key, res
        except Exception:
            pass
        time.sleep(0.4 * (attempt + 1))
    return key, {}


def backfill_cadd(path: Path):
    df = pd.read_csv(path, sep="\t")
    miss_mask = df["cadd_v17_phred"].isna()
    n_miss = int(miss_mask.sum())
    print(f"{path.name}: {n_miss}/{len(df)} missing CADD v1.7 before backfill", flush=True)
    if n_miss > 0:
        keys = sorted({(str(r.chrom).replace("chr", ""), int(r.pos1)) for _, r in df[miss_mask].iterrows()})
        cache = {}
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            for i, (k, res) in enumerate(ex.map(fetch_cadd_one, keys), 1):
                cache[k] = res
                if i % 100 == 0 or i == len(keys):
                    print(f"  backfill [{i}/{len(keys)}] ({time.time()-t0:.1f}s)", flush=True)
        for idx in df.index[miss_mask]:
            k = (str(df.at[idx, "chrom"]).replace("chr", ""), int(df.at[idx, "pos1"]))
            val = cache.get(k, {}).get((str(df.at[idx, "ref"]).upper(), str(df.at[idx, "alt"]).upper()))
            if val is not None:
                df.at[idx, "cadd_v17_raw"] = val[0]
                df.at[idx, "cadd_v17_phred"] = val[1]

    # UCSC fallback for any still-missing PHRED
    still = df["cadd_v17_phred"].isna()
    if int(still.sum()) > 0:
        print(f"  Using UCSC cadd1_7_{{ALT}} fallback for {int(still.sum())} remaining rows...", flush=True)
        for idx in df.index[still]:
            ch = "chr" + str(df.at[idx, "chrom"]).replace("chr", "")
            p1 = int(df.at[idx, "pos1"])
            alt = str(df.at[idx, "alt"]).upper()
            tr = f"cadd1_7_{alt}"
            try:
                r = requests.get(
                    f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track={tr};chrom={ch};start={p1-1};end={p1}",
                    timeout=15,
                )
                if r.status_code == 200:
                    items = r.json().get(tr, [])
                    if items:
                        df.at[idx, "cadd_v17_phred"] = float(items[0]["value"])
            except Exception:
                pass

    # Check if any still-missing RawScore can be filled from dbnsfp or PHRED monotone mapping (keep raw separate!)
    print(f"  After backfill: PHRED={df['cadd_v17_phred'].notna().sum()}/{len(df)}, Raw={df['cadd_v17_raw'].notna().sum()}/{len(df)}", flush=True)
    df.to_csv(path, sep="\t", index=False)
    return df


def backfill_alphamissense_hd(ext_df: pd.DataFrame, path: Path):
    hd = pd.read_csv(BASE / "results/hd_snvs_full_scored.tsv", sep="\t")
    m = hd.merge(ext_df[["variant_id", "alphamissense_score"]], on="variant_id", how="left")
    miss_coding = m[(m["most_severe_consequence"].str.contains("missense", na=False)) & (m["alphamissense_score"].isna())]
    print(f"HD missense SNVs total={(m['most_severe_consequence'].str.contains('missense', na=False)).sum()}, missing AlphaMissense={len(miss_coding)}", flush=True)
    if len(miss_coding) > 0:
        # Check UCSC alphaMissense child track names
        ru = requests.get("https://api.genome.ucsc.edu/list/tracks?genome=hg38", timeout=20).json()["hg38"]
        am_info = ru.get("alphaMissense", {})
        print("UCSC alphaMissense subtracks:", [k for k in am_info.keys() if isinstance(am_info.get(k), dict)])
        for _, r in miss_coding.iterrows():
            ch = "chr" + str(r["chrom"]).replace("chr", "")
            p1 = int(r["pos1"])
            alt = str(r["alt"]).upper()
            # Try common UCSC subtrack names
            for sub in [f"alphaMissense_{alt}", f"alphaMissense{alt}", alt.lower()]:
                if sub in am_info:
                    resp = requests.get(
                        f"https://api.genome.ucsc.edu/getData/track?genome=hg38;track={sub};chrom={ch};start={p1-1};end={p1}",
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        items = resp.json().get(sub, [])
                        if items:
                            val = float(items[0]["value"])
                            ext_df.loc[ext_df["variant_id"] == r["variant_id"], "alphamissense_score"] = val
                            print(f"  Filled AlphaMissense for {r['rsid']} ({r['best_gene']}): {val:.4f}", flush=True)
                            break
        ext_df.to_csv(path, sep="\t", index=False)


def main():
    hd_path = BASE / "results/external_baselines_hd_snvs.tsv"
    ctrl_path = BASE / "results/external_baselines_matched_controls.tsv"
    hd_ext = backfill_cadd(hd_path)
    backfill_alphamissense_hd(hd_ext, hd_path)
    backfill_cadd(ctrl_path)


if __name__ == "__main__":
    main()
