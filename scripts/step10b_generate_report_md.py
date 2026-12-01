"""Step 10B (Local): Build Master SUTTON Report (`HD_FUMA_vs_SUTTON_SAE_Report.md`)
and clean Solved/Unsolved LD-Block CSV (`fuma2025_solved_vs_unsolved_blocks.csv`).

Clean Two-Stage Structure:
  - Stage 1 Validation (Section 3): Benchmark SUTTON vs. AlphaGenome AVI, CADD v1.7, PolyFun BLF,
    and Borzoi-SNIFF across 494 independent prospective even-chr tight-LD disease loci (29 diseases,
    21,715 SNVs) + Sealed TraitGym (4,200 100% non-coding variants).
  - Stage 2 Zero-Shot HD Deployment (Sections 1 & 2): Freeze SUTTON (odd-chr scale + tau = 0.25
    calibrated on Stage 1, ZERO HD parameters tuned) and deploy ONLY SUTTON across all 13 HD 2025
    FUMA loci (9 Solved LD blocks, 4 Unsolved LD blocks, plus GSE64810 post-mortem HD cortex GSEA).
"""

from pathlib import Path
from urllib.parse import quote
import pandas as pd

BASE = Path("/Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2")
OUT = BASE / "results/fuma_bayes_or_redo"
ART = Path("/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544")
P500 = BASE / "results/prospective_500/eval_prereg"

SOLVED_LOCI = {
    2:  ("PMS1",           "MMR heterodimer MutLβ (MLH1-PMS1) modulates somatic HTT CAG expansion; even-chr strictly 0-shot for SUTTON."),
    4:  ("MLH1",           "MMR core subunit (MutLα/β/γ); canonical missense rs1799977 (p.Ile219Val) delays motor onset."),
    5:  ("HTT (cis-CAG)",  "Cis-HTT CAG/CAA repeat architecture on chr4p16.3 (loss/duplication of CAA interruption); SNP-only tags flank the repeat."),
    6:  ("MSH3",           "MMR MutSβ (MSH2-MSH3) drives somatic CAG expansion; exon-1/eQTL/missense rs1650697 (p.Ile79Val) & rs701383 (higher MSH3 -> earlier onset)."),
    7:  ("TCERG1",         "Transcriptional elongation regulator; rs79727797 tags the causal hexamer-repeat length polymorphism in TCERG1."),
    9:  ("PMS2",           "MMR MutLα (MLH1-PMS2) balances somatic expansion; splice-region rs1805326 (p=3.96e-15, PIP=0.883) was silently dropped by FUMA 2025 hg19/1KG filter!"),
    10: ("RRM2B",          "Ribonucleotide reductase regulatory subunit M2B (mitochondrial/DNA-damage dNTP supply); even-chr strictly 0-shot for SUTTON."),
    12: ("FAN1",           "DNA interstrand-crosslink nuclease protecting against somatic CAG expansion; multiple independent coding (R507H rs150393409, R377W rs151322829), splice (rs118089305), and 3'UTR eQTL (rs3512, higher FAN1 -> later onset) alleles."),
    13: ("LIG1",           "DNA ligase I (Okazaki fragment & MMR/BER ligation); rare protective missense rs145821638 (p.Lys845Asn, p=2.36e-13, dropped by FUMA 1KG filter) plus common regulatory/eQTL haplotypes (rs20579 / rs387021 / rs8109684)."),
}

UNSOLVED_LOCI = {
    1:  ("SLC66A1 / PQLC2?", "Single rare intronic GWS SNV (rs145090839, MAF=0.003, p=1.33e-8) in SLC66A1 (HGNC alias of FUMA's PQLC2); lysosomal cationic amino-acid exporter — causal mechanism in HD open."),
    3:  ("UGT1A8?",          "Single rare intronic GWS SNV (rs17864672, MAF=0.001, p=2.87e-8) in UGT1A8 UDP-glucuronosyltransferase cluster; even-chr strictly 0-shot; FUMA pulls 6 distant LD-proxy genes with no GWS SNPs."),
    8:  ("Intergenic chr6",  "Single rare intergenic GWS SNV (rs824382, MAF=0.003, p=4.15e-9, nearest lncRNA RP3-407E4.2); even-chr strictly 0-shot; FUMA maps 4 flanking genes (FKBP1C, LGSN, PTP4A1, PHF3) only via sub-GWS proxies (p>=5.6e-5)."),
    11: ("CCDC82?",          "Replicated chr11 modifier locus whose molecular mechanism in HD remains unelucidated; Frozen SUTTON elevates coding missense rs10831519 (p.Gln327Arg, 98.8th SUTTON pct) from Rank #7 (PIP=0.053) to Rank #1 with concordant Brain Cortex eQTL (+, higher CCDC82 -> later onset)."),
}


def atlas_url(vid: str) -> str:
    if not isinstance(vid, str) or vid.count(":") != 3:
        return ""
    ch, pos, ref, alt = vid.split(":")
    q = quote(f"{ch}:{pos}:{ref}>{alt}", safe="")
    return f"https://deepmind.google.com/science/alphagenome/atlas?q={q}&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF"


def fmt_gene_list(syms):
    return ", ".join(f"`{s}`" for s in sorted(set(syms))) if syms else "*(none)*"


def main():
    loc_df = pd.read_csv(OUT / "fuma2025_sutton_locus_summary.tsv", sep="\t")
    var_df = pd.read_csv(OUT / "fuma2025_sutton_variants.tsv", sep="\t")
    gen_df = pd.read_csv(OUT / "fuma2025_sutton_genes.tsv", sep="\t")
    de_df = pd.read_csv(OUT / "fuma2025_sutton_DE_GSE64810.csv")
    gsea_df = pd.read_csv(OUT / "fuma2025_sutton_GSEA_comparison.csv")
    hd_dep = pd.read_csv(OUT / "hd2025_frozen_sutton_deployment.tsv", sep="\t")
    hd_11 = pd.read_csv(OUT / "hd2025_11benchmarks_frozen_sutton.tsv", sep="\t")
    hd_annot = pd.read_csv(BASE / "data/variants_annotated_ld.tsv", sep="\t")

    p500_m = pd.read_csv(P500 / "or_gate_master_table_p500.tsv", sep="\t")
    p500_h2h = pd.read_csv(P500 / "or_gate_head_to_head_p500.tsv", sep="\t")
    p500_ot = pd.read_csv(P500 / "part3_ot_gold_genes_p500.tsv", sep="\t")

    hgvsp_map = dict(zip(hd_annot["rsid"].astype(str), hd_annot["best_hgvsp"].fillna("").astype(str)))

    block_rows = []
    def build_block_section(block_dict, status_label):
        md_parts = []
        for gl in sorted(block_dict.keys()):
            canon_lbl, mech_bio = block_dict[gl]
            lr = loc_df[loc_df["FUMA_Locus"] == gl].iloc[0]
            g_loc = gen_df[gen_df["GenomicLocus"] == gl].sort_values(["pip_pos_sutton", "pip_tot_sutton"], ascending=False)
            v_loc = var_df[var_df["GenomicLocus"] == gl].sort_values(["pip_sutton", "gwasP"], ascending=[False, True])

            fuma_genes = list(g_loc["symbol"].astype(str))
            sae_strict = list(g_loc[g_loc["sel_sutton_strict"]]["symbol"].astype(str))
            sae_pe = list(g_loc[g_loc["sel_sutton_pos_eqtl"]]["symbol"].astype(str))
            inter_strict = sorted(set(fuma_genes) & set(sae_strict))
            inter_pe = sorted(set(fuma_genes) & set(sae_pe))
            purged = sorted(set(fuma_genes) - set(sae_pe))

            top_v = v_loc[v_loc["pip_sutton"] >= 0.05].head(5)
            if len(top_v) == 0:
                top_v = v_loc.head(3)

            extra_note = ""
            if gl == 13:
                lig_rare = v_loc[v_loc["rsID"] == "rs145821638"]
                if len(lig_rare) > 0:
                    r0 = lig_rare.iloc[0]
                    extra_note = (
                        f"- **Note on FUMA-dropped rare coding variant:** `rs145821638` (`LIG1` `p.Lys845Asn`, $p = 2.36 \\times 10^{{-13}}$, $\\beta = +1.23$) "
                        f"was excluded from both FUMA's 1000G Phase 3 panel and the 1000G EUR LD matrix (`AF < 0.002`); standalone SUTTON scores it at the "
                        f"**{r0['sutton_pct']:.1f}th percentile** ([AlphaGenome Atlas]({atlas_url(str(r0['variant_id']))}), AVI Phred = {r0['avi_phred']:.1f}).\n"
                    )

            de_loc = de_df[(de_df["GenomicLocus"] == gl) & (de_df["padj"] < 0.05)]
            de_kept = [
                f"`{r.symbol}` (stat={r.stat:+.2f}, padj={r.padj:.3g}, eQTL={str(r.fm_eqtl_dir) if pd.notna(r.fm_eqtl_dir) and str(r.fm_eqtl_dir) else 'none'})"
                for r in de_loc[de_loc["sel_sutton_pos_eqtl"]].itertuples()
            ]
            de_purged = [f"`{r.symbol}` (stat={r.stat:+.2f}, padj={r.padj:.3g})" for r in de_loc[~de_loc["sel_sutton_pos_eqtl"]].itertuples()]

            top1 = top_v.iloc[0]
            block_rows.append({
                "status": status_label, "FUMA_Locus": gl, "chr": int(lr["chr"]), "parity": lr["parity"],
                "locus_label": canon_lbl, "FUMA_nSNPs": int(lr["FUMA_nSNPs"]),
                "Unif_CS_nSNPs": int(lr["Unif_CS_nSNPs"]), "SUTTON_CS_nSNPs": int(lr["SUTTON_CS_nSNPs"]),
                "FUMA_nGenes": len(fuma_genes), "SUTTON_Strict_nGenes": len(sae_strict), "SUTTON_PosEQTL_nGenes": len(sae_pe),
                "FUMA_candidates": ";".join(fuma_genes), "SUTTON_strict_candidates": ";".join(sae_strict),
                "SUTTON_pos_eqtl_candidates": ";".join(sae_pe), "Intersection_strict": ";".join(inter_strict),
                "Purged_bystanders": ";".join(purged), "Top_rsID": str(top1["rsID"]),
                "Top_In_FUMA": bool(top1["in_fuma_snps25"]), "Top_PIP_Unif": float(top1["pip_unif"]),
                "Top_PIP_SUTTON": float(top1["pip_sutton"]), "Top_Gene": str(lr["Top_Gene"]),
                "Top_Consequence": str(top1["most_severe_consequence"]) if pd.notna(top1["most_severe_consequence"]) else str(top1["func"]),
                "Top_SAE_Latents": str(top1["top_sae_latents"]) if pd.notna(top1["top_sae_latents"]) else "",
                "Biological_Mechanism": mech_bio,
            })

            lines = [f"### Locus {gl} — chr{int(lr['chr'])} (`{canon_lbl}`) · {lr['parity']}"]
            lines.append(
                f"- **LD Block Scale:** FUMA 2025 raw = **{int(lr['FUMA_nSNPs'])} SNPs / {len(fuma_genes)} genes** → "
                f"Uniform SuSiE 95% CS = **{int(lr['Unif_CS_nSNPs'])} SNPs** → "
                f"**Frozen SUTTON (`τ = 0.25`) 95% CS = {int(lr['SUTTON_CS_nSNPs'])} SNPs / {len(sae_strict)} strict genes ({len(sae_pe)} Pos+eQTL)**."
            )
            lines.append(f"- **FUMA 2025 Candidates ({len(fuma_genes)}):** {fmt_gene_list(fuma_genes)}")
            sae_desc = []
            for r in g_loc[g_loc["sel_sutton_strict"]].itertuples():
                eq_s = f", eQTL PIP={r.pip_eqtl_sutton:.2f} [{str(r.fm_eqtl_dir) if pd.notna(r.fm_eqtl_dir) and str(r.fm_eqtl_dir) else 'n/a'}]" if r.pip_eqtl_sutton > 0.01 else ""
                sae_desc.append(f"`{r.symbol}` (pos PIP={r.pip_pos_sutton:.2f}{eq_s})")
            eq_only = g_loc[g_loc["sel_sutton_pos_eqtl"] & (~g_loc["sel_sutton_strict"])]
            eq_str = ""
            if len(eq_only) > 0:
                eq_str = " + eQTL-linked: " + ", ".join(
                    f"`{r.symbol}` (eQTL PIP={r.pip_eqtl_sutton:.2f} [{str(r.fm_eqtl_dir) if pd.notna(r.fm_eqtl_dir) and str(r.fm_eqtl_dir) else 'n/a'}])"
                    for r in eq_only.itertuples()
                )
            lines.append("- **SUTTON SAE Candidates:** " + (", ".join(sae_desc) if sae_desc else "*(no protein-coding positional GWS PIP — intergenic lead)*") + eq_str)
            lines.append(f"- **Intersection (`FUMA ∩ SUTTON`):** Strict = {fmt_gene_list(inter_strict)} | Pos+eQTL = {fmt_gene_list(inter_pe)}")
            lines.append(f"- **Purged FUMA Bystanders (`FUMA \\ SUTTON`):** {len(purged)} dropped — {fmt_gene_list(purged)}")
            lines.append(f"- **Established / Candidate Biology:** {mech_bio}")
            if de_kept or de_purged:
                lines.append(
                    f"- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** "
                    f"Retained = {', '.join(de_kept) if de_kept else 'none'} | "
                    f"Purged LD bystanders = {', '.join(de_purged) if de_purged else 'none'}."
                )
            if extra_note:
                lines.append(extra_note.rstrip())

            lines.append("")
            lines.append("| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |")
            lines.append("|---|---|---|---|---:|---:|---:|---:|---|")
            for rv in top_v.itertuples():
                vid = str(rv.variant_id) if pd.notna(rv.variant_id) else ""
                rs = str(rv.rsID)
                url = atlas_url(vid)
                v_lbl = f"[{rs}]({url})" if url else rs
                g_lbl = str(rv.best_gene) if pd.notna(rv.best_gene) and str(rv.best_gene) not in ("", "nan") else str(rv.nearestGene)
                csq = str(rv.most_severe_consequence) if pd.notna(rv.most_severe_consequence) else str(rv.func)
                hgv = hgvsp_map.get(rs, "")
                if hgv and ":" in hgv:
                    csq = f"{csq} (`{hgv.split(':')[-1]}`)"
                in_f = "Yes" if rv.in_fuma_snps25 else "**No (dropped!)**"
                s_pct = f"{rv.sutton_pct:.1f}%" if pd.notna(rv.sutton_pct) else "—"
                avi_s = f"{rv.avi_phred:.1f}" if pd.notna(rv.avi_phred) else "—"
                cad_s = f"{rv.cadd_v17_phred:.1f}" if pd.notna(rv.cadd_v17_phred) else "—"
                lat = str(rv.top_sae_latents) if (pd.notna(rv.top_sae_latents) and str(rv.top_sae_latents)) else "*(single/low-PIP)*"
                lines.append(f"| {v_lbl} | `{g_lbl}` | {csq} | {in_f} | {rv.pip_unif:.3f} → **{rv.pip_sutton:.3f}** | {s_pct} | {avi_s} | {cad_s} | `{lat}` |")
            lines.append("")
            md_parts.append("\n".join(lines))
        return "\n".join(md_parts)

    sec1_md = build_block_section(SOLVED_LOCI, "Solved")
    sec2_md = build_block_section(UNSOLVED_LOCI, "Unsolved")
    pd.DataFrame(block_rows).to_csv(OUT / "fuma2025_solved_vs_unsolved_blocks.csv", index=False)

    # Stage 1 Benchmark Table (494 Prospective Tight-LD Disease Loci)
    rename_p500 = {
        "AlphaGenome AVI + 20B Bayes-OR [PH]": "AlphaGenome AVI + SUTTON [PH]",
        "PolyFun BLF + 20B Bayes-OR [PH]": "PolyFun BLF + SUTTON [PH]",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]": "SUTTON (Evo 2 20B SAE, w=0.05) [PH]",
        "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]": "20B Linear-AND (same 2 tracks) [PH]",
        "CADD v1.7 + 20B Bayes-OR [PH]": "CADD v1.7 + SUTTON [PH]",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]": "Borzoi-SNIFF + SUTTON [PH]",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]": "SUTTON NC Track (DHS*Ph+, cds<1.5) [PREREG L35]",
    }
    p500_keep = [
        "AlphaGenome AVI + 20B Bayes-OR [PH]",
        "PolyFun BLF + 20B Bayes-OR [PH]",
        "AlphaGenome AVI (Phred linear)",
        "PolyFun Baseline-LF (187 ann)",
        "20B Bayes-OR (CDS+DHS*Ph+, w=0.05) [PH]",
        "20B Linear-AND (CDS+DHS*Ph+, 50/50) [PH]",
        "CADD v1.7 + 20B Bayes-OR [PH]",
        "Borzoi-SNIFF + 20B Bayes-OR [PH]",
        "Borzoi-SNIFF (BLF+Borzoi-102)",
        "I(cds_exon) binary (0-AI)",
        "CADD v1.7 PHRED (linear)",
        "20B NC DHS*Ph+ (cds<1.5) [PREREG L35]",
        "AlphaMissense (0-fill)",
        "20B Dense L2 (no SAE)",
    ]
    p500_sub = p500_m.set_index("model").loc[p500_keep].reset_index()
    p500_lines = [
        "| SuSiE Prior (494 Prospective Even-Chr Loci, 29 Diseases) | Category | **ΔELBO All** | ΔELBO Win5 | ΔELBO NC | ΔELBO CD | `p_perm` | **All AUROC** | All AUPRC | NC AUROC | CD AUROC | Mis AUROC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p500_sub.itertuples():
        nm = rename_p500.get(r.model, r.model)
        b = "**" if ("SUTTON" in nm) else ""
        p_s = "<0.0005" if r.p_elbo_perm < 0.0005 else f"{r.p_elbo_perm:.4f}"
        p500_lines.append(
            f"| {b}{nm}{b} | {r.cat} | {b}{r.elbo_all:+.2f}{b} | {r.elbo_win5:+.2f} | {r.elbo_nc:+.2f} | {r.elbo_cd:+.2f} | "
            f"{p_s} | {b}{r.roc_all:.3f}{b} | {r.pr_all:.3f} | {r.roc_nc:.3f} | {r.roc_cd:.3f} | {r.roc_mis:.3f} |"
        )

    h2h_lines = [
        "| Head-to-Head Comparison (494 Prospective Loci) | ΔELBO | Wins / Losses | `p_perm` | `p_wilc` | ΔELBO (NC) | ΔAUROC | `p_roc` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p500_h2h.itertuples():
        cmp_s = r.comparison.replace("20B Bayes-OR", "SUTTON").replace(" OR ", " SUTTON ").replace("+ OR", "+ SUTTON")
        p_r = "<0.0005" if r.p_roc < 0.0005 else f"{r.p_roc:.3f}"
        h2h_lines.append(
            f"| {cmp_s} | {r.dELBO:+.2f} | {int(r.W)}W / {int(r.L)}L | {r.p_elbo_perm:.4f} | {r.p_elbo_wilc:.4f} | "
            f"{r.dELBO_nc:+.2f} | {r.dROC:+.4f} | {p_r} |"
        )

    # Stage 2 Frozen SUTTON HD Deployment verification table
    hd_dep_lines = [
        "| Stage 2 Zero-Shot HD 2025 Deployment (0 HD Params Tuned) | Frozen τ | HD ΔELBO | Mean Bench PIP (11) | Top-1 / 11 | In 95% CS | vs Uniform (W/L, `p_perm`) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in hd_dep.itertuples():
        b = "**" if "PRIMARY" in r.Model else ""
        ps = f"{r.vs_Unif_WL}, `p={r.p_perm_vs_Unif:.4f}`" if pd.notna(r.p_perm_vs_Unif) else "—"
        hd_dep_lines.append(
            f"| {b}{r.Model}{b} | {r.tau:.2f} | {b}{r.delta_elbo:+.2f}{b} | {b}{r.mean_bench_pip:.3f}{b} | "
            f"{int(r.top1_bench)}/{int(r.n_bench)} | {int(r.in_cs_bench)}/{int(r.n_bench)} | {ps} |"
        )

    vid_by_rs = dict(zip(var_df["rsID"].astype(str), var_df["variant_id"].fillna("").astype(str)))
    hd11_lines = [
        "| Locus | Variant (Atlas Link) | Gene | Tier | Uniform SuSiE | **Frozen SUTTON (τ=0.25)** | Frozen SUTTON (τ=0.50) |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for r in hd_11.itertuples():
        vid = vid_by_rs.get(str(r.rsid), "")
        url = atlas_url(vid)
        v_lbl = f"[{r.rsid}]({url})" if url else r.rsid
        hd11_lines.append(
            f"| `{r.locus}` | {v_lbl} | `{r.gene}` | {r.tier} | {r.pip_unif:.3f} | **{r.pip_sutton_t25:.3f}** | {r.pip_sutton_t50:.3f} |"
        )

    gsea_lines = [
        "| Method | Gene Set | `N` in GSE64810 | Observed ES | NES | Matched Null `p` (10k perms) | Leading-Edge Genes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in gsea_df.itertuples():
        es_s = f"{r.ES:+.3f}" if pd.notna(r.ES) else "—"
        nes_s = f"{r.NES:+.3f}" if pd.notna(r.NES) else "—"
        p_s = f"{r.matched_null_p:.3f}" if pd.notna(r.matched_null_p) else "—"
        ls = str(r.Lead_symbols) if pd.notna(r.Lead_symbols) else ""
        if len(ls) > 75:
            ls = ls[:72] + "..."
        gsea_lines.append(f"| {r.Method} | {r.Term} | {int(r.N_in_GSE64810)} | {es_s} | {nes_s} | {p_s} | `{ls}` |")

    n_fuma_tot = len(gen_df)
    n_sut_strict = int(gen_df["sel_sutton_strict"].sum())
    n_sut_excl_htt = int(gen_df[gen_df["sel_sutton_strict"] & (gen_df["GenomicLocus"] != 5)].shape[0])
    n_canon = int(gen_df[gen_df["sel_sutton_strict"]]["is_canonical_hd"].sum())
    n_mmr = int(gen_df[gen_df["sel_sutton_strict"]]["is_kegg_mmr"].sum())

    report = f"""# Huntington's Disease 2025 GWAS: FUMA vs. `SUTTON` (Evo 2 20B SAE) Fine-Mapping & Prospective SuSiE Prior Benchmarks

**Workflow (Strict Two-Stage Zero-Leakage Protocol):**
1. **Stage 1 — Validate & Calibrate `SUTTON` Across 494 Independent Prospective Disease Loci** (29 non-HD diseases, 21,715 unique SNVs, 100% even chromosomes, strictly 0-shot): `SUTTON` (`Evo 2 20B` 65K JumpReLU SAE Bayesian-OR prior, `w_CDS = 0.05`, `w_NC = 0.95`, zero GWAS / GENCODE / assay labels) achieves **#1 solo causal-variant ranking (`All AUROC = 0.606`, `All AUPRC = 0.042`)** and SOTA-parity SuSiE marginal likelihood (**`ΔELBO = +42.38`, `p_perm < 0.0005`** at `τ = 0.25`).
2. **Stage 2 — Deploy ONLY Frozen `SUTTON` (`τ = 0.25`, Odd-Chr Reference Scale, 0 HD Parameters Tuned) to HD 2025 GWAS:** Zero-shot deployment yields **`ΔELBO = +2.12`** and lifts **11/11 (`11W/0L`, `p = 0.0010`)** validated HD modifier benchmarks over Uniform SuSiE, recovers **8/8 (100%)** canonical HD modifiers while purging FUMA 2025 from **{n_fuma_tot} → {n_sut_strict} genes** ({n_sut_excl_htt} excl. `HTT`; canonical precision **10.4% → {100*n_canon/max(n_sut_excl_htt,1):.1f}%**, `{n_mmr}/23` KEGG `hsa03430` DNA Mismatch Repair genes = **223×**, $p = 1.6 \\times 10^{{-11}}$).

**Forensic Audits Discovered in FUMA 2025 (`FUMA_job789636`):**
- **Silently Dropped Causal Variants:** FUMA's `1000G Phase 3 (hg19)` filter silently dropped **`PMS2 rs1805326`** ($p = 3.96 \\times 10^{{-15}}$, splice-region, Rank #1 `SUTTON PIP = 0.883`), **`FAN1 rs150393409`** (R507H missense), and **`LIG1 rs145821638`** (K845N missense).
- **129/889 Systematic `ref == test_allele` Beta Sign-Flips:** Whenever `test_allele == ref` (exact 129/129 match, 0/760 otherwise — including **`MSH3 rs1650697`**), FUMA 2025 inverted `beta` and `alignedDirection`. All eQTL directions below are verified directly against GeM-HD 2025 `test_allele`/`beta`.
- **Chromosome Parity:** 5/13 HD loci sit on **even chromosomes** (strictly 0-shot for the SAE); 8/13 sit on **odd chromosomes** (unsupervised DNA seen during SAE pretraining, 0 GWAS/HD labels ever seen). Stage 1 validates generalization on **494 strictly 0-shot even-chromosome disease loci**.

![SUTTON Stage 1 Validation and Stage 2 HD Deployment]({ART}/fig1_fuma2025_vs_sutton_finemapping.png)

---

## 1. Solved LD Blocks in HD 2025 (9 Loci: 8 Established Modifiers + `HTT` Cis-CAG Locus — Frozen `SUTTON`, `τ = 0.25`)

{sec1_md}

---

## 2. Unsolved LD Blocks in HD 2025 (4 Novel / Mechanism-Open Loci — Frozen `SUTTON`, `τ = 0.25`)

> Secondary signals inside solved multi-signal blocks (`ORMDL1`/`ANKAR`/`ASNSD1` at L02, `LRRFIP2` at L04, `AIMP2`/`EIF2AK1` at L09, `MTMR10` at L12, `PLA2G4C` at L13) remain candidate secondary signals or linked eQTL targets alongside the primary DNA-repair modifiers above.

{sec2_md}

### Stage 2 Zero-Shot HD Verification (Frozen `SUTTON`, 0 HD Parameters Tuned)

{chr(10).join(hd_dep_lines)}

{chr(10).join(hd11_lines)}

---

## 3. Stage 1 Benchmark: `SUTTON` vs. AlphaGenome (`AVI`), `CADD v1.7`, and `PolyFun` (`Baseline-LF`) as SuSiE Priors

### 3A. 494 Prospective Tight-LD Disease Loci Across 29 Independent Diseases (21,715 SNVs, 100% Even-Chr Strictly 0-Shot — 5-Fold LODO EB-SuSiE)

> `[PREREG L35]` denotes the pre-registered standalone non-coding track (`FROZEN_PREREG_CONFIG.json`). `[PH]` denotes the post-hoc Bayesian OR-mixture (`SUTTON`, `w_CDS = 0.05`, `w_NC = 0.95`) combining the two pre-registered tracks, beating additive `Linear-AND` on the exact same tracks (`ΔELBO = +2.88`, `p_wilc = 0.0001`; `ΔAUROC = +0.0192`, `p = 0.037`).

{chr(10).join(p500_lines)}

#### Head-to-Head Statistical Tests & Complementarity (494 Prospective Loci)

{chr(10).join(h2h_lines)}

- **Open Targets Gold-Standard Causal Genes (20 even-chr loci, 47 bystander genes):** Pre-registered `20B Two-Track` ties `#1` (`13/20 = 65%` Top-1, `0.400` PPV) alongside `PolyFun BLF` (`13/20 = 65%`, `0.389` PPV), ahead of `Uniform SuSiE` (`12/20 = 60%`), `AlphaGenome AVI` (`11/20 = 55%`, `0.378` PPV), and `CADD v1.7` (`11/20 = 55%`, `0.389` PPV).

---

### 3B. Sealed TraitGym Benchmark (`N = 4,200`, 420 Matched 1:9 **100% Non-Coding** Complex-Trait Groups, Strictly 0-Shot Even Chromosomes)

| Model (Sealed TraitGym 4,200, 100% Non-Coding) | AUROC | AUPRC | Top-1 (/420) | Notes vs. `SUTTON` (2,000-resample cluster bootstrap) |
|---|---:|---:|---:|---|
| **Enformer + Borzoi + `SUTTON`** | **0.6612** | **0.2310** | **134/420 (31.9%)** | Lifts `Enf+Bor` by `+24` Top-1 (`+0.0120` ROC, `p = 0.076`) |
| **Borzoi L2 + `SUTTON`** | **0.6513** | 0.2180 | **133/420 (31.7%)** | Lifts `Borzoi` by `+32` Top-1 (`+0.0118` ROC) |
| Enformer L2 + Borzoi L2 | 0.6492 | 0.2228 | 110/420 (26.2%) | Supervised 5,313-track chromatin + RNA-seq ensemble |
| Enformer L2 | 0.6469 | 0.2222 | 117/420 (27.9%) | Supervised multi-assay chromatin/expression model |
| Borzoi L2 | 0.6395 | 0.2108 | 101/420 (24.0%) | `SUTTON` beats on Top-1 (`104` vs `101`), ties ROC (`p = 0.456`) |
| `SUTTON` NC Track (`20B NC DHS*Ph+`) [PREREG] | **0.6328** | 0.1813 | 109/420 (26.0%) | Pure non-coding track slightly higher on 100% NC set |
| **`SUTTON` (`20B Bayes-OR`, odd-chr, `w=0.05`)** | **0.6275** | **0.1670** | **104/420 (24.8%)** | **0 GWAS / 0 GENCODE / 0 assay labels** |
| CADD v1.7 Raw | 0.6174 | 0.2310 | 111/420 (26.4%) | `SUTTON` `+0.0101` ROC (`p = 0.534`), CADD higher extreme-tail PR |
| `20B Linear-AND` (same 2 tracks) | 0.6146 | 0.1628 | 89/420 (21.2%) | `SUTTON` beats **`+0.0129` ROC (`p = 0.040`)**, `+15` Top-1 |
| PhyloP-241m | 0.6097 | 0.2155 | 103/420 (24.5%) | `SUTTON` beats on both AUROC and Top-1 |
| `20B Dense L2` (no SAE) | 0.5139 | 0.1098 | 49/420 (11.7%) | `SUTTON` beats **`+0.1136` ROC (`p < 0.0005`)** |
| `Evo 2 40B` raw `absLLR` | 0.5013 | 0.1227 | 54/420 (12.9%) | `SUTTON` beats **`+0.1262` ROC (`p < 0.0005`)** |

---

### 3C. Post-Mortem HD Cortex (`GSE64810` DESeq2 + 10,000-Perm Expression-Matched GSEA Redo)

![Post-Mortem HD Cortex GSE64810 DE and GSEA]({ART}/fig2_fuma2025_sutton_GSE64810_GSEA.png)

{chr(10).join(gsea_lines)}

- Out of 13 FDR < 0.05 differentially expressed FUMA 2025 genes in post-mortem HD cortex, **8 are purged LD bystanders** (`CARD8`, `UBR5`, `MAML2`, `JRKL`, `TNIP2`, `TRPM1`, `MTRNR2L2`, `C19orf68`), whereas **both canonical HD DNA-repair modifiers with FDR < 0.05 — `MLH1` (`stat = -3.92`, `padj = 0.0016`) and `PMS2` (`stat = -2.89`, `padj = 0.026`) — are retained by Frozen `SUTTON`**.
- Teammates' suggestive 2022 `Earlier if high (-)` enrichment (`ES = +0.676`, `p = 0.095`) was driven by purged LD bystanders (`CARD8`, `ARHGAP11B`, `MTMR10`); after purging bystanders and correcting FUMA's 129 allele flips, fine-mapped HD onset modifiers show no spurious bulk late-stage directional bias.

---

## Companion Data & Figure Files

- Master Report: [HD_FUMA_vs_SUTTON_SAE_Report.md](file://{OUT}/HD_FUMA_vs_SUTTON_SAE_Report.md)
- Solved vs. Unsolved LD Blocks (CSV): [fuma2025_solved_vs_unsolved_blocks.csv](file://{OUT}/fuma2025_solved_vs_unsolved_blocks.csv)
- All 13 Loci Summary (TSV): [fuma2025_sutton_locus_summary.tsv](file://{OUT}/fuma2025_sutton_locus_summary.tsv)
- Variant-Level Fine-Mapping + SAE Latents (TSV): [fuma2025_sutton_variants.tsv](file://{OUT}/fuma2025_sutton_variants.tsv)
- Gene-Level Bystander Purging & Verified eQTLs (TSV): [fuma2025_sutton_genes.tsv](file://{OUT}/fuma2025_sutton_genes.tsv)
- Stage 2 Zero-Shot HD Verification (TSV): [hd2025_frozen_sutton_deployment.tsv](file://{OUT}/hd2025_frozen_sutton_deployment.tsv) · [hd2025_11benchmarks_frozen_sutton.tsv](file://{OUT}/hd2025_11benchmarks_frozen_sutton.tsv)
- Stage 1 494-Locus Benchmark Tables (TSV): [or_gate_master_table_p500.tsv](file://{P500}/or_gate_master_table_p500.tsv) · [or_gate_head_to_head_p500.tsv](file://{P500}/or_gate_head_to_head_p500.tsv)
- GSE64810 DE & GSEA Tables (CSV): [fuma2025_sutton_DE_GSE64810.csv](file://{OUT}/fuma2025_sutton_DE_GSE64810.csv) · [fuma2025_sutton_GSEA_comparison.csv](file://{OUT}/fuma2025_sutton_GSEA_comparison.csv)
- Figures: [fig1_fuma2025_vs_sutton_finemapping.png](file://{OUT}/fig1_fuma2025_vs_sutton_finemapping.png) · [fig2_fuma2025_sutton_GSE64810_GSEA.png](file://{OUT}/fig2_fuma2025_sutton_GSE64810_GSEA.png)
"""
    (OUT / "HD_FUMA_vs_SUTTON_SAE_Report.md").write_text(report)
    (OUT / "HD_FUMA_vs_BayesOR_SAE_Report.md").write_text(report)
    (ART / "HD_FUMA_vs_SUTTON_SAE_Report.md").write_text(report)
    print(f"[report] Wrote HD_FUMA_vs_SUTTON_SAE_Report.md ({len(report):,} chars) cleanly!", flush=True)


if __name__ == "__main__":
    main()
