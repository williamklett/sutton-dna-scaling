# Huntington's Disease GWAS Fine-Mapping with Evo 2 + Goodfire Layer-26 SAE (Steps 1–3 Report)

**Date:** 2026-11-28  
**Workspace:** `experiments/hd_onset_v2/`  
**Base Model & SAE:** `arcinstitute/evo2_7b_262k` (`blocks.26`, `scale=1.0`, `batch_size=1`) + `Goodfire/Evo-2-Layer-26-Mixed` (`sae-layer26-mixed-expansion_8-k_64.pt`, 32,768 features)  
**Compute:** Google Colab `NVIDIA A100-SXM4-40GB` (`4.88` compute units; session cleanly stopped after download; `G4` Blackwell and `H100` returned repeated HTTP 503 during allocation).

---

## Executive Verdict (The Sanity-Check Gate)

**Yes—filtering Goodfire's Layer-26 SAE to validated biological features works dramatically for GWAS causal fine-mapping, and survives strict confounder testing, with clearly defined limits on non-coding UTRs.**

1. **Why unfiltered activations fail (mechanistic diagnosis):** Out of `20,006` human-active Layer-26 SAE features, **`10,481` (>52%) are repeat-artifact features** (`LINE/SINE/LTR/DNA/Simple`). Random intronic control substitutions consequently trigger **nearly 2× larger unfiltered SAE L1 shifts than CDS substitutions** (`1,545` vs. `803`), making unfiltered SAE (`32%–45%`) and local dense Layer-26 L2 (`19%–24%`) **anti-correlated with causality**.
2. **Deconvolving away repeat/unmapped features flips performance from worse-than-chance to 95.4%–96.4%:** Restricting to the **`6,119` odd-chromosome-validated functional SAE features** (`4,846` coding/splice + `1,273` regulatory/UTR; zero HD variants seen during feature mapping) lifts strict high-LD (\(r^2 \ge 0.8\)) benchmark ranking across all 11 benchmarks with LD partners from:
   - **Evo 2 zero-shot \(|\Delta \log P|\) (baseline):** `48.9%` mean rank percentile (`2/11` Top-1, `MRR = 0.332`)
   - **Unfiltered SAE L1 (64 bp):** `40.6%` (`2/11` Top-1)
   - **Repeat-only SAE (negative control):** `21.6%` (`1/11` Top-1)
   - **Functional Layer-26 SAE (`sae_z_func_sum_w64` / `sae_func_l1_sum_w64`):** **`96.4%` / `95.4%`** (`7/11` Top-1, `8–9/11` Top-3, `MRR = 0.725–0.740`).
3. **Survives strict confounder testing (NOT just an exon detector):**
   - **Within-coding competition (all 23 coding HD SNVs across all 14 loci, zero exon-location bias):** Functional SAE places all three **Tier-1 experimentally proven causal missense variants** at **`#1` (*FAN1* R377W `rs151322829`), `#2` (*LIG1* K845N `rs145821638`), and `#3` (*FAN1* R507H `rs150393409`)**, achieving **`AUROC = 1.000` (`p = 0.001`)** against all 13 synonymous + passenger missense SNVs in the same loci (beating both `Evo 2 |Δ log P|` `0.905`—which missed *FAN1* R507H at 32.4th CDS control percentile—and Dense L26 `0.714`).
   - **Class-residualized test (mathematically removing all CDS/splice/UTR/intron baseline differences):** In strict high-LD (`r² ≥ 0.8`), class-residualized Functional SAE still achieves **`85.0%`** mean rank percentile (`MRR = 0.465`), whereas class-residualized `Evo 2 |Δ log P|` collapses to **`27.5%`** (`MRR = 0.220`).
   - **All-noncoding gene disambiguation (`L03_chr2`, 54 non-coding SNVs):** GWAS lead (`rs3791767`) points to *ORMDL1* and `|Δ log P|` top (`rs1966729`) points to *ANKAR*; Functional SAE `#1` (`rs5743052`) and `#2` (`rs3762545`) both point directly to **`PMS1`**, the true mismatch-repair HD modifier gene.
4. **Honest limitations (where sequence-only SAE still struggles):**
   - **Part of the raw cross-class jump (`48.9% -> 95.4%`) IS sequence-only functional-region localization:** Because 9/12 benchmarks are coding/splice variants in intronic LD blocks, a trivial non-AI VEP annotation rule (`missense/splice > syn/UTR > intron`) achieves `98.0%` on `LD_r2_08` (though VEP uses external human genome annotations and is completely tied at `50%` within any single class, whereas Evo 2 SAE uses raw DNA sequence alone and scores `AUROC = 1.000` within coding).
   - **Human-specific 3' UTR regulation (`rs3512`, *FAN1* miR-124-3p site):** Functional SAE improves dramatically over `|Δ log P|` (`77.0th–89.7th` percentile of 87 matched UTR controls vs. `13.8th` for `|Δ log P|`, and `#6/39` in its strict `r² ≥ 0.8` LD block vs. `#32/39` for `|Δ log P|`), but still ranks behind 3 linked *MTMR10* UTR variants (`rs34909055`, `rs11637469`, `rs35256769`) and `#73/355` across all of chr15.

---

## Step 1 — Multi-Locus Annotation, GRCh38 LD Clustering & Benchmark Inventory

- **Input:** All **1,023 genome-wide significant variants** (`P < 5e-8`; **940 SNVs + 83 indels**) from Lee (2025) `clinical.onset.txt`.
- **Ensembl VEP GRCh38:** 1,023/1,023 annotated (`0` missing) across **14 genomic loci on 10 chromosomes** (`9` multi-variant loci + `5` singletons).
- **1000G GRCh38 High-Coverage EUR LD (`525` unrelated founders):** Pairwise \(r^2\) matrices verified (`0` NaNs across all major non-*HTT* loci; `diag = 1.0`). Notable finding: `L06_chr4` (*HTT* locus) comprises ultra-rare haplotype tags (`β ≈ -1.17`, mostly absent from 1000G EUR) tagging the un-imputed *HTT* exon-1 loss-of-CAA-interruption allele.
- **VEP discovery:** `rs118089305` (independent *FAN1* signal `L13_chr15_C09`, called generic "intronic" in v1) is annotated by Ensembl VEP GRCh38 as a **`splice_polypyrimidine_tract_variant`** in *FAN1*.
- **Matched controls & token-level atlas bundle:** Built **400 matched random substitutions** at offset `1024` (`353` exact class+base+CpG match, `43` class+base, `4` fallback; `270` intronic, `87` UTR, `37` CDS, `6` splice) and a **1,024-window base-level annotated hg38 reference panel** (`512` odd-chr discovery + `512` even-chr validation; `21` exact nucleotide-level tracks). Passed all unit tests (`test_step1_integrity.py`).

### Benchmark Inventory (`results/step1_benchmarks_inventory.tsv`)

| Tier | Gene | rsID | Locus | Consequence | SNV Partners (\(r^2 \ge 0.8\)) | Cluster SNVs | Locus SNVs | GWAS `P` |
|---|---|---|---|---|---:|---:|---:|---:|
| Tier1 Coding | *FAN1* | `rs150393409` | `L13_chr15` | R507H missense | 6 | 37 | 355 | `5.03e-36` |
| Tier1 Coding | *FAN1* | `rs151322829` | `L13_chr15` | R377W missense | 2 | 7 | 355 | `1.04e-16` |
| Tier1 Coding | *LIG1* | `rs145821638` | `L14_chr19` | K845N missense | 0 (rare) | 1 | 69 | `2.36e-13` |
| Tier1 Noncoding UTR | *FAN1* | `rs3512` | `L13_chr15` | 3' UTR (miR-124-3p) | 38 | 178 | 355 | `2.19e-35` |
| Tier2 Splice | *FAN1* | `rs118089305` | `L13_chr15` | Splice polypyrimidine tract | 1 | 3 | 355 | `2.08e-11` |
| Tier2 Coding | *MLH1* | `rs1799977` | `L05_chr3` | I219V missense | 8 | 143 | 143 | `1.71e-14` |
| Tier2 Coding/Splice | *MSH3* | `rs1650697` | `L07_chr5` | I79V missense / splice region | 6 | 62 | 73 | `2.60e-17` |
| Tier2 Splice | *PMS2* | `rs1805326` | `L10_chr7` | Splice region / polypyrimidine | 8 | 59 | 114 | `3.96e-15` |
| Tier2 Coding | *PMS2* | `rs1805321` | `L10_chr7` | P470S missense | 29 | 59 | 114 | `2.50e-12` |
| Tier2 Coding | *PMS2* | `rs62456182` | `L10_chr7` | Y241C missense | 45 | 59 | 114 | `2.29e-11` |
| Tier2 Coding | *RRM2B* | `rs1037699` | `L11_chr8` | A26T missense | 19 | 77 | 77 | `2.78e-10` |
| Tier2 Coding | *CCDC82* | `rs10831519` | `L12_chr11` | Q327R missense | 22 | 23 | 23 | `6.01e-09` |

*(83 significant indels are retained in `variants_annotated_ld.tsv` for completeness, including `rs34999272` *FAN1* splice-donor deletion and `rs5893603` *RRM2B* frameshift insertion; SNV scoring covers all 940 validated SNVs.)*

---

## Step 2 — Evo 2 + Layer-26 SAE Verification & Atlas Calibration

- **Gate 2A Verification (`colab_raw/gate2a_verification.json`):**
  - Identical-input replay: `max|Δh| = 0.00e+00`, `max|Δlogits| = 0.00e+00` (`batch_size = 1` strictly enforced per Vortex `max_batch_size = 1`).
  - Excluded the `pos < 128` Hyena-medium convolution warmup (position 0 has a `1,040` outlier norm vs. `20.6` steady-state median).
  - Steady-state (`pos >= 128`) fixed-threshold JumpReLU (`theta_ref = 0.71094` calibrated on discovery odd chromosomes) achieved **`FVE = 0.7115`**, **`cos = 0.8635`**, **`mean_k = 64.5`** (matching/exceeding `BatchTopK` while guaranteeing exact token-level causality with zero upstream cross-talk).
- **Positive Control on Goodfire's 4 Published Showcase Features (Held-Out Even Chromosomes, `983,552` tokens):**
  - `f/15680` (expected CDS): **`CDS = 14.5×`** (`precision = 0.74`, `F1 = 0.33`)
  - `f/1050` (expected exon start): **`cds_start_3bp = 53.5×`**, `splice_acceptor = 17.1×`, `CDS = 12.0×` (`precision = 0.61`)
  - `f/25666` (expected exon end): **`cds_end_3bp = 248.9×`**, `splice_donor = 63.8×`, `splice_acceptor = 61.6×`
  - `f/28339` (expected intron): `62%` intronic / `0%` CDS
- **Odd → Even Chromosome Replication of Discovery Feature Masks:**
  - `coding_splice` (`n = 4,846`): **81.2%** validation replication (median `7.61×` fold)
  - `regulatory_utr` (`n = 1,273`): **96.0%** validation replication (median `3.94×` fold)
  - `repeat_artifact` (`n = 10,481`): **89.4%** validation replication (median `5.86×` fold)
- **Full Scoring:** Scored all **940 HD SNVs** + **400 matched controls** across both alleles and both strands (`5,360` forward passes), plus collected **3,448** held-out validation 25-bp motif exemplars for all **431** top-5 HD-shifted SAE features.

---

## Step 3 — Sanity Check, Confounder Audit & Locus Fine-Mapping Calls

### A. Head-to-Head Scorer Performance on All Benchmarks (`results/scorer_head_to_head_summary.tsv`)

| Scorer | Family | High-LD \(r^2 \ge 0.8\) Mean Pct (`n=11`) | High-LD MRR | High-LD Top-1 / Top-3 | Full Locus Mean Pct (`n=12`) | Full Locus Top-1 |
|---|---|---:|---:|---:|---:|---:|
| **SAE Z-Functional sum (64bp)** | Functional SAE | **96.4%** | **0.740** | **7/11 / 9/11** | 91.0% | 3/12 |
| **SAE Coding/Splice L1 sum (64bp)** | Functional SAE | **96.0%** | **0.730** | **7/11 / 8/11** | **92.1%** | 3/12 |
| **SAE Functional flips (64bp)** | Functional SAE | **95.7%** | **0.728** | **7/11 / 8/11** | 90.5% | 3/12 |
| **SAE Functional L1 sum (64bp)** | Functional SAE | **95.4%** | **0.725** | **7/11 / 8/11** | 91.6% | 3/12 |
| *Class-Residualized SAE Func L1* | *Confounder-stripped* | **85.0%** | *0.465* | *3/11 / 6/11* | *82.2%* | *0/12* |
| Dense L26 mean L2 full (v1-like) | Dense Diluted | 68.6% | 0.464 | 4/11 / 5/11 | 67.0% | 2/12 |
| Evo 2 `|Δ log P|` local 64bp | Likelihood Baseline | 53.2% | 0.333 | 2/11 / 4/11 | 56.2% | 2/12 |
| Evo 2 `|Δ log P|` full | Likelihood Baseline | 48.9% | 0.332 | 2/11 / 4/11 | 54.5% | 3/12 |
| SAE L1 sum unfiltered (64bp) | Unfiltered SAE | 40.6% | — | 2/11 | 42.4% | 0/12 |
| Dense L26 max L2 (64bp) | Dense Local | 24.4% | — | 1/11 | 19.0% | 0/12 |
| SAE Repeat-only L1 (64bp) | **Negative Control** | **21.6%** | — | **1/11** | **19.3%** | **0/12** |
| *Trivial VEP-class rule (no AI)* | *Annotation Ceiling* | *98.0%* | *0.799* | *7/11 / 10/11* | *98.7%* | *5/12* |

### B. Multi-Variant Locus Fine-Mapping Gene Calls (Ready for Step 4 Blind Partner Comparison)

| Locus | SNVs | Marginal GWAS Lead (Gene) | Evo 2 `|Δ log P|` Top (Gene) | **Sequence-Only Functional SAE Top (Gene)** | **Secondary Joint GWAS × SAE Top (Gene)** |
|---|---:|---|---|---|---|
| `L03_chr2` | 54 | `rs3791767` (*ORMDL1*) | `rs1966729` (*ANKAR*) | **`rs5743052` (*PMS1*)** | **`rs5743052` (*PMS1*)** |
| `L05_chr3` | 143 | `rs144287831` (*MLH1* intron) | `rs4678556` (*EPM2AIP1*) | `rs9832423` (*LRRFIP2*) | **`rs1799977` (*MLH1* I219V)** |
| `L06_chr4` | 27 | `rs752206068` (*SH3BP2*)† | `rs532024748` (*HTT*)† | `rs138025536` (*ZFYVE28*)† | `rs752206068` (*SH3BP2*)† |
| `L07_chr5` | 73 | `rs701383` (*LINC01337*) | `rs245013` (*MSH3*) | **`rs863221` (*MSH3*)** | **`rs1650697` (*MSH3* I79V)** |
| `L10_chr7` | 114 | `rs1805326` (*PMS2* splice) | `rs2302334` (*ANKRD61*) | `rs10249759` (*EIF2AK1* UTR) | **`rs1805326` (*PMS2* splice)** |
| `L11_chr8` | 77 | `rs79136984` (*RRM2B* upstr) | `rs11776865` (*RRM2B*) | **`rs3735721` (*RRM2B* 3' UTR)** | **`rs10505019` (*RRM2B*)** |
| `L12_chr11` | 23 | `rs12273522` (*CCDC82* UTR) | `rs10831519` (*CCDC82* Q327R) | **`rs10831519` (*CCDC82* Q327R)** | **`rs10831519` (*CCDC82* Q327R)** |
| `L13_chr15` | 355 | `rs35811129` (*MTMR10*) | `rs151322829` (*FAN1* R377W) | **`rs151322829` (*FAN1* R377W)** | **`rs150393409` (*FAN1* R507H)** |
| `L14_chr19` | 69 | `rs145821638` (*LIG1* K845N) | `rs145821638` (*LIG1* K845N) | **`rs145821638` (*LIG1* K845N)** | **`rs145821638` (*LIG1* K845N)** |

† *L06_chr4* consists of rare long-range tags for the un-imputed *HTT* exon-1 loss-of-CAA-interruption allele, so the causal variant is not among the 27 imputed SNVs.

---

## Key Output Files & Figures

- **Scripts:** `scripts/step1a_annotate_vep.py`, `scripts/step1b_ld_clusters.py`, `scripts/step1c_prepare_gpu_bundle.py`, `scripts/test_step1_integrity.py`, `scripts/step2_colab_evo2_sae.py`, `scripts/step3_analyze_finemapping.py`, `scripts/step3b_confounder_audit.py`, `scripts/step3c_polish_figures_and_report.py`.
- **Tables:** `results/hd_snvs_full_scored.tsv`, `results/scorer_head_to_head_summary.tsv`, `results/benchmark_sanity_check_all.tsv`, `results/benchmark_top_sae_features.tsv`, `results/confounder_testA_same_class_controls.tsv`, `results/confounder_testB_within_coding.tsv`, `results/locus_finemapping_calls.tsv`, `results/ld_cluster_finemapping_calls.tsv`, `results/locus_joint_gwas_sae_calls.tsv`.
- **Figures:**
  - `figures/fig1_scorer_head_to_head.png`
  - `figures/fig2_benchmark_rank_heatmap.png`
  - `figures/fig3_locus_finemapping_scatter.png`
  - `figures/fig4_confounder_same_class_audit.png`
  - `figures/fig5_within_coding_and_repeat_mechanism.png`
