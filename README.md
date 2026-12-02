# SUTTON: Scaling Laws in Human Genetics via Sparse Autoencoder Decomposition

Code, results, figures, and manuscript materials for **"Update Your Priors: SAEs Uncover Hidden Scaling Laws in Human Genetics and Reach the Fine-Mapping Frontier"** (and the Princeton QCB 455 Huntington's Disease fine-mapping study).

> **Core finding:** Entangled readouts from pretrained DNA language models (`absLLR`, isotropic `Dense L2`, and dense GWAS linear probes) obscure scaling on complex human traits. Decomposing a single frozen mid-layer with an unsupervised **BatchTopK Sparse Autoencoder (SAE)** and weighting latents solely on **odd chromosomes** via conservation (`PhyloP-447`) and open chromatin (`ENCODE DHS`) — with **zero GWAS labels** — unlocks log-linear compute scaling across **14 multi-species DNA LMs (4 architectures, 50M–40B)**, reaches SOTA-parity fine-mapping across **494 prospective tight-LD disease loci (29 diseases)**, and isolates **8 undiscovered Huntington's disease modifier candidates at `<1%` FPR** with explicit SAE regulatory mechanisms.

---

## Key Results

### 1. Compute Scaling Emerges Across 4 DNA LM Families (`0 GWAS Labels`)

![Scaling laws emerge in human genetics once DNA LM representations are disentangled](figures/poster/poster_chart1_hero_scaling.png)

- **16/16 models** (`14` multi-species across `Evo 2`, `Carbon`, `GENERator`, `NT-v1/v2`, plus `2` human-only controls) improve substantially with `SUTTON` over same-layer `Dense L2` (`+0.059` to `+0.114` AUROC; `+0.022` to `+0.060` AUPRC) and `Raw absLLR` (`+0.088` to `+0.147` AUROC) on sealed even-chromosome **TraitGym Complex** (`N = 4,200`, 100% non-coding).
- Across all `14` multi-species models: `R² = 0.55` (`r = +0.74, p = 2.4e-3`) in AUROC and `R² = 0.47` (`p = 6.5e-3`) in AUPRC; within **Evo 2 (`1B → 7B → 20B/40B`)**: `R² = 0.97` AUROC (`0.604 → 0.628`) and `R² = 0.999` AUPRC (`0.146 → 0.167`).
- Outperforms TraitGym's published GWAS-trained `Evo 2 40B Sup. LogReg` by **`+0.069` AUROC (`p < 0.0005`)** and **`+0.030` AUPRC** with **0 GWAS labels**, and beats alignment-based `GPN-Star-P243` (`0.6237`) and `GPN-Star-V100` (`0.6186`) while closing **94%** of the AUROC gap to `GPN-Star-M447` (`0.6406`) with **zero alignments** (beating `GPN-Star-M447` across the `91.1%` non-ultra-conserved variants with `PhyloP-M447 ≤ 1.0`, `0.5898` vs `0.5776`).

![With identical odd-chr supervision, dense probes match SAEs on coding exons—but collapse on non-coding GWAS](figures/poster/fig_dense_probe_interference_20b.png)

- **Fair Dense Probe Control (`1B → 20B`, 494 tight-LD disease loci):** Giving linear probes on the dense residual stream the *exact same* odd-chromosome supervision (`PhyloP` + `ENCODE DHS` + `GENCODE`) exposes a sharp mechanistic split:
  - **Positive control (`45` coding loci, `9.1%` of GWAS):** Dense probes scale cleanly (`+17–22 → +23–24` nats) and are statistically indistinguishable from `SUTTON` (`+22.9`, `p = 0.29–0.75`).
  - **Non-coding collapse (`449` non-coding loci, `90.9%` of GWAS):** Every dense perturbation probe stalls or goes negative with scale (`DP_static` flat `+9.0 → +9.4, p = 0.0026`; `DP2_sub12 +5.3 → +3.4, p = 2e-4`; `DP1_lin +1.9 → −3.6, p < 1e-4`; `DP3_raw 0.0 → −9.8, p < 1e-4`), while **`SUTTON` more than doubles (`+9.2 → +19.5` nats)**, matching `PolyFun BLF NC` (`+19.3`) and passing `AlphaGenome AVI NC` (`+16.5`).

---

### 2. Scope & Boundary Conditions (Zero-Shot Transfer to `7,035` Non-GWAS SNVs)

Evaluating the exact same `16` frozen odd-chromosome SAEs zero-shot across three non-GWAS regimes maps precisely **where sparse decomposition is essential—and where it is not**:
- **Genome-wide complex non-coding GWAS (`TraitGym Complex` & `494` loci):** Core regime—both `absLLR` and `Dense L2` fail, dense probes collapse on non-coding loci at `20B`, and `SUTTON` is essential (`16/16` models lifted).
- **Rare Mendelian purifying selection (`TraitGym Mendelian NC`, `N = 1,240`, 124 OMIM):** Plain signed `−LLR` already scales well in 1-bp causal models (`Evo 2 40B = 0.824`); frozen SAEs (`regDom_mag` `R² = 0.71` ROC / `0.79` PR) primarily rescue masked 6-mer models (`NT-v1 2.5B`: `0.519 → 0.731`) where `−LLR` breaks.
- **Pre-selected active promoters/enhancers (`CAGI5 MPRA`, `N = 1,949`, 8 elements):** Assay filtering already strips out genome-wide repeat/intergenic background; `absLLR` remains dead (`R² = 0.000`), while isotropic `Dense L2` (`R² = 0.53`, `20B = 0.298`) already tracks local motif disruption alongside unnormalized `regDom_mag` (`R² = 0.77`, `Evo 2 R² = 0.97`, `20B = 0.299`).
- **TSS-distance-matched common eQTLs (`GTEx v8`, `N = 3,854`, 49 tissues):** Frozen SAEs beat `absLLR` (`15/15`) and proximal `Dense L2` (`16/16`, `R² = 0.38–0.41, p ≤ 0.020`), **but plateau at `0.54–0.55` AUROC**, directly confirming the expression-supervision ceiling for unsupervised DNA LMs.

---

### 3. SOTA-Parity Fine-Mapping Across 494 Prospective Tight-LD Disease Loci

![SUTTON matches supervised fine-mapping priors and improves every baseline when combined](figures/poster/poster_chart2_sutton_finemapping.png)

- On **494 held-out even-chromosome tight-LD disease loci** (`21,715` SNVs across **29 EBI GWAS diseases**, 5-fold LODO `EB-SuSiE`, `1000G EUR` LD):
  - **Frozen `SUTTON` (0 GWAS labels):** **`+42.38` ΔELBO** (`p < 0.0005`, `#1` solo AUROC `0.606`), matching `PolyFun Baseline-LF` (`+42.59`, 187 GWAS-trained annotations) and `AlphaGenome AVI` (`+44.00`, 5,000+ supervised tracks) and beating `CADD v1.7` (`+21.65`) by `+20.73` nats (`p = 0.013`).
  - **Additive synergy:** `AlphaGenome AVI + SUTTON` reaches **`+53.10`** ΔELBO (`+9.10` over AVI alone) and `PolyFun + SUTTON` reaches **`+48.96`** (`+6.37` over PolyFun alone).

---

### 4. Huntington's Disease Fine-Mapping & `FUMA` Integration (`<1%` FPR + SAE Mechanisms)

![Pure SUTTON recovers known HD modifiers inside LD blocks and beats SuSiE at matched FPR](figures/poster/poster_chart3_hd_variant_recovery.png)

![Combining FUMA with Pure SUTTON slashes false positives without losing FUMA's known variants](figures/poster/integration_fuma_sutton_fpr_fnr.png)

![At <1% FPR, FUMA 2022, FUMA 2025, and Pure SUTTON isolate 8 undiscovered variants with explicit SAE mechanisms](figures/poster/integration_undiscovered_consensus_variants.png)

- **Zero-shot HD variant recovery (`N = 939` GeM-HD 2025 GWS SNVs):** `Pure SUTTON` (`0` GWAS, `0` HD tuning) achieves **`0.932` AUROC / `0.336` AUPRC** (`94.5%` mean / `98.3%` median within-LD-block rank across 11 multi-SNV blocks), outperforming `Pure SuSiE` (`0.826` AUROC / `0.168` AUPRC) across the matched-FPR curve.
- **`<1%` FPR consensus (`FUMA 2022 ∩ FUMA 2025 ∩ Pure SUTTON Top 2.7%`):** Cuts false-positive rate to **`0.33%`** full-universe (`8/2,400`) / **`0.86%`** GWS-only (`8/927`) while retaining `4/6` FUMA-present causal HD modifiers (**`33.3%` PPV**), isolating **8 undiscovered variants** with explicit Evo 2 20B 65K SAE mechanisms (`MTMR10 rs34909055` — `F11574` Loss `NF-Y` promoter `7.9×` + `FAN1` brain eQTL; `LRRFIP2 rs9829683` — `F43980` Loss `NF-κB` promoter `7.3×`; `RRM2B rs1037700` on 0-shot even `chr8` — `F19778` Loss `SP1/GC` UTR `14.2×`; plus transparent `CDS`-track pseudogene audits).

---

## Zero-Leakage Odd / Even Chromosome Protocol

1. **Odd chromosomes only (`chr1, 3, 5, …, 21`):** Unsupervised `BatchTopK` SAE training (`61M bp` repeat-balanced `hg38`), odd-chr feature profiling (`PhyloP-447way`, `GENCODE v44` strata, `ENCODE/Meuleman` 10-organ DHS), and neutral reference standardization (`2,952` odd-chr common SNPs). **Zero GWAS labels and zero even-chromosome DNA.**
2. **Held-out even chromosomes (`chr2, 4, …, 22`):** Strict 0-shot evaluation on Sealed TraitGym (`N = 4,200`) and 494 prospective tight-LD GWAS loci (`29` diseases), freezing `τ = 0.25` prior to zero-shot deployment on GeM-HD 2025.

---

## Datasets Used

- **GRCh38 (`hg38`) Human Reference Genome** (UCSC)
- **Zoonomia `PhyloP-447way` & `PhyloP-241m`**
- **UCSC `PhastCons-100way`**
- **GENCODE v44 Basic (`GRCh38`)**
- **ENCODE Registry of cCREs** (`PLS`, `pELS`, `dELS`, `CTCF`)
- **Meuleman Pan-Tissue DNase I Hypersensitive Site (DHS) Index & ENCODE Organ DNase-seq**
- **TraitGym** (`complex_traits_matched_9` & `omim_traitgym` Mendelian non-coding)
- **GTEx v8 Fine-Mapped Causal eQTLs** (`eQTL Catalogue r7`, 49 tissues via `marin-dna/evals_eqtl`)
- **CAGI5 / Kircher et al. (2019) Saturation-Mutagenesis MPRA** (8 held-out promoters/enhancers via `gonzalobenegas/sat_mut_mpra`)
- **NHGRI-EBI GWAS Catalog** (29 Harmonised European Clinical Disease GWAS)
- **1000 Genomes Project High-Coverage Phased Panel** (`3,202` samples, EUR LD)
- **Open Targets Genetics Gold-Standard Causal Genes**
- **GeM-HD Age-at-Onset Modifier GWAS** (2019 & 2025)
- **FUMA GWAS** (2022 & 2025 runs), **GTEx v8** brain eQTLs, & **PsychENCODE** brain eQTLs
- **Post-Mortem HD Prefrontal Cortex RNA-seq (`GSE64810`)**
- **Ensembl Variant Effect Predictor (`VEP`)**
- **External Baseline Score Datasets:** `GPN-Star` (`M447`, `P243`, `V100`), `CADD v1.7`, `PolyFun Baseline-LF`, `AlphaGenome AVI`, `AlphaMissense`, `Borzoi`, `Enformer`, & `GPN-MSA`

---

## Repository Structure

```text
├── docs/
│   ├── PAPER_DRAFT_v1.md                  # Full manuscript draft (v6) with verified tables & 7 main figures
│   ├── SUTTON_Manuscript_Proof_v2.pdf     # Typeset 20-page manuscript proof PDF
│   └── HD_FUMA_vs_SUTTON_SAE_Report.md    # Detailed Huntington's Disease FUMA vs. SUTTON audit
├── figures/
│   ├── poster/                            # 6 final FT-editorial manuscript & poster figures (white background)
│   └── supporting/                        # Supporting multi-family scaling, ΔELBO, & GSE64810 GSEA figures
├── scripts/                               # Complete end-to-end training, evaluation, & plotting pipeline
│   ├── step6c_train_evo2_20b_human_sae.py # Odd-chr BatchTopK SAE training
│   ├── step6e_colab_score_20b_sae.py      # Odd-chr profiling & even-chr variant scoring
│   ├── step7b_eval_20diseases_lodo_eb_susie.py # 494-locus 5-fold LODO EB-SuSiE harness
│   ├── step9a_gcp_evo2_scaling.py         # Evo 2 multi-scale pipeline
│   ├── step9b_gcp_ntv2_scaling.py         # Nucleotide Transformer v1/v2 scaling pipeline
│   ├── step9g_gcp_dense_probe_control.py  # Fair dense linear probe controls (DP1/DP2/DP_static)
│   ├── step9h_gcp_more_families.py        # Carbon, GENERator, & HyenaDNA scaling pipeline
│   ├── step9l_plot_published_vs_sae.py    # Official songlab/TraitGym matched comparisons & bootstraps
│   ├── step9p_render_all_ft_poster_charts.py # Master script reproducing the 5 poster charts
│   ├── step9q_eval_dense_probe_p500.py    # 1B -> 20B fair dense probe 494-locus EB-SuSiE harness
│   ├── step10_gcp_multitask_transfer.py   # 16-model zero-shot multi-task transfer (OMIM, MPRA, GTEx eQTL)
│   ├── step10b_eval_multitask_scaling.py  # Multi-task scaling law evaluation & readout audit
│   ├── step10c_render_multitask_and_dp_charts.py # Renders the 4-panel multi-task & 20B dense probe charts
│   ├── render_manuscript_proof.py         # Deterministic HTML -> PDF typeset manuscript renderer
│   └── step10_redo_fuma_with_bayes_or.py  # Zero-shot GeM-HD 2025 & GSE64810 GSEA integration
└── results/                               # All summary tables, per-model scores, LODO tables, & dense probe results
```

*Note: Large binary model checkpoints (`*.pt`, 2.15 GB) and raw dense/sparse activation dumps (`*.npz`, 1.10 GB) are excluded from git; all derived per-variant score tables, evaluation summaries, and reproduction scripts are included.*
