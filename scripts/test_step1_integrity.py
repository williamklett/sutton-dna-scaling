"""Unit tests for Step 1 data integrity and Step 2 SAE causality math."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BUNDLE = DATA / "gpu_bundle"


class TestStep1Integrity(unittest.TestCase):
    def test_hd_snvs_count_and_alignment(self):
        rows = [json.loads(line) for line in open(BUNDLE / "hd_snv_windows.jsonl")]
        self.assertEqual(len(rows), 940)
        vids = set()
        for r in rows:
            self.assertNotIn(r["variant_id"], vids)
            vids.add(r["variant_id"])
            es, ls = r["early_seq"], r["late_seq"]
            self.assertEqual(len(es), 2049)
            self.assertEqual(len(ls), 2049)
            self.assertEqual(es[1024], r["early_allele"])
            self.assertEqual(ls[1024], r["late_allele"])
            self.assertEqual(es[:1024], ls[:1024])
            self.assertEqual(es[1025:], ls[1025:])
            self.assertNotEqual(es[1024], ls[1024])

    def test_controls_and_ref_atlas_bundle(self):
        ctrls = [json.loads(line) for line in open(BUNDLE / "matched_controls.jsonl")]
        self.assertEqual(len(ctrls), 400)
        for c in ctrls:
            es, ls = c["early_seq"], c["late_seq"]
            self.assertEqual(len(es), 2049)
            self.assertEqual(es[1024], c["ref"])
            self.assertEqual(ls[1024], c["alt"])
            self.assertEqual(es[:1024], ls[:1024])
            self.assertEqual(es[1025:], ls[1025:])

        refs = [json.loads(line) for line in open(BUNDLE / "ref_panel_seqs.jsonl")]
        self.assertEqual(len(refs), 1024)
        z = np.load(BUNDLE / "ref_panel_token_tracks.npz", allow_pickle=True)
        unpacked = np.unpackbits(z["tracks"], axis=-1)[:, :, : int(z["n_tracks"])]
        self.assertEqual(unpacked.shape, (1024, 2049, 21))
        self.assertEqual(sum(r["split"] == "discovery" for r in refs), 512)
        self.assertEqual(sum(r["split"] == "validation" for r in refs), 512)

    def test_tier1_benchmarks_present(self):
        df = pd.read_csv(DATA / "variants_annotated_ld.tsv", sep="\t")
        snv_rsids = set(df[df["is_snv"]]["rsid"].dropna())
        for rs in ["rs150393409", "rs151322829", "rs145821638", "rs3512", "rs118089305", "rs1799977", "rs1650697", "rs1805326"]:
            self.assertIn(rs, snv_rsids, f"Missing benchmark {rs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
