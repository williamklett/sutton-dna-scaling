# Step 5 Report: Principled Generic SAE Deconvolution (Zero Hand-Picked BED Masks) & Gate 2 Verdict

**Date:** 2026-11-28  
**Workspace:** `experiments/hd_onset_v2/`  
**Epistemic Status:** Exploratory development comparison (explicitly not pre-registered; `4,200` untouched even-chromosome UKBB Complex GWAS variants / `420` 1:9 groups remain strictly sealed for prospective validation).  
**Compute:** Google Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell`, `96 GB VRAM`; `~9.9` CU; VM stopped, `0` active sessions, `589.64` CU remaining) + local analysis.  
**Data Hygiene:** All calibration weights fit strictly on **odd chromosomes** excluding `±2 Mb` around all 14 HD loci (`1,176` 1000G EUR `AF > 5%` common SNPs + matched local/global 3-mer *de novo* twins; `512` odd-chr `2,049`-bp windows with base-level `PhyloP-447way` & `PhastCons-100way`). All TraitGym evaluation variants (`n = 2,250`: `1,510` UKBB Complex + `740` Mendelian) lie strictly on **even chromosomes**.

---

## Executive Verdict (Gate 2: Does Generic Zero-BED Deconvolution Beat v1?)

**YES — with one crucial, informative nuance that points directly to our `Evo 2 40B` SAE training design:**

1. **Generic, zero-BED deconvolution BEATS our pre-registered v1 hand-picked masks (`v1 HD Func SAE` & `v1 cCRE Enh`) across ALL THREE benchmarks — AND beats linear `CADD v1.7` on HD `SuSiE-RSS` mean causal PIP:**
   - **HD GWAS Bayesian `SuSiE-RSS` (`τ = 1.0`, 8 non-*HTT* loci, `n = 11` polymorphic causal benchmarks):**
     - **`M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64` (0 BED masks):** **`Mean PIP = 0.520`** (beats `v1 HD Func SAE` `0.463` AND linear `CADD v1.7` `0.518`), **`ΔELBO = +6.83`** (`+6.88` for `M4_NeutralIDF_x_PhyloP_pos_w64` vs. `v1` `+5.93`), Full-Locus **`95.1%`**, `L03_chr2 = PMS1`, **`rs3512` (3' UTR) `#4/39` (`PIP = 0.393` vs. Uniform `0.259`, CADD `0.140`)**.
     - **`M2_Neutral_IDF_x_Sharp_MeanPerShift_w64` (100% annotation-free — ZERO PhyloP, ZERO BEDs, ZERO classifier):** **`Mean PIP = 0.536`** (`0.558` for `exp`), High-LD **`MRR = 0.826` (`8/11` Top-1 — beating CADD's `0.738`)**, Full-Locus `92.1%`, `L03_chr2 = PMS1`, **`rs3512` `#3/39` (`PIP = 0.525`)** *(caveat: lower `ΔELBO = +2.15` and Coding `AUROC = 0.833` vs. `1.000` for M3/M4)*.
     - **`Joint (Generic M4 + CADD v1.7)`:** **`ΔELBO = +10.55`**, **`Mean PIP = 0.543`**, **`8/11` Top-1 (`92.1%` High-LD)**, **`Coding AUROC = 1.000`** — beating every standalone model AND beating `v1 Joint (HD Func SAE + CADD)` (`+9.26`, `PIP 0.507`) by **`+1.29` ELBO**.
   - **UKBB Complex GWAS Non-Coding (`TraitGym`, `n = 1,510`, 151 1:9 groups):**
     - **`M3_Cons_PhyloP_EB_PosOverNeg_LogRatio_exp` (`0.199` chrom-w / `0.163` global)** and **`M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64` (`0.198` / `0.169` global, `AUROC = 0.626`, `62.6%` grp rank)** beat `v1 Unfiltered SAE` (`0.112`, **`p = 0.0005`**, grp rank **`p = 2.2e-6`**), beat `v1 HD Func SAE` (`0.162`, **`p = 0.010`**), beat `Official Evo 2 7B LLR` (`0.138`, **`p = 0.002`**, grp rank **`p = 1.1e-4`**), AND beat `Official Evo 2 40B LLR` (`0.186`, AUROC `0.492 → 0.626` **`p = 0.0005`**, grp rank **`p = 3.1e-4`**).
     - **100%-annotation-free `M2_Neutral_IDF_x_Sharp_MeanPerShift_w64`** (zero PhyloP, zero BEDs) reaches **`0.194` chrom-w (`19.2%` Top-1, `61.4%` grp rank)** — beating `v1 HD Func` (`0.162`), `v1 cCRE Enh` (`0.184`), `Evo 2 7B LLR` (`0.138`), and `Evo 2 40B LLR` (`0.186`, grp rank **`p = 8.3e-4`**) — and adds significant orthogonal LR signal over `Borzoi L2` (`p = 0.0063`), `GPN-MSA` (`p = 5.5e-4`), and borderline `CADD RawScore` (`p = 0.050`).
     - `M4_NeutralIDF_x_PhyloP_PosOverNeg_Ratio_w64` is statistically indistinguishable from supervised `Borzoi L2` on AUPRC (`0.169 vs 0.205`, `p = 0.173`), AUROC (`0.626 vs 0.631`, `p = 0.854`), and Group Rank (`62.6% vs 65.7%`, `p = 0.313`), while adding highly significant orthogonal LR signal on top of `Borzoi L2` (`χ² = 16.4`, **`p = 5.2e-5`**) and `GPN-MSA LLR` (`χ² = 17.0`, **`p = 3.7e-5`**).
   - **Mendelian Non-Coding (`TraitGym`, `n = 740`, 74 1:9 groups):**
     - **`M3_Cons_PhyloP_Ridge_NetDrop_w64`** (`0.330` chrom-w / **`0.291` global**) exceeds EVERY v1 hand-picked mask on global AUPRC (`v1 cCRE Enh 0.287`, `v1 HD Func 0.265`) and beats `Evo 2 7B LLR` (`0.282` / `0.259`).
     - **`M3_Cons_PhyloP_EB_ComCentered_L1_w64`** hits **`AUROC = 0.739`** (beating `Borzoi L2`'s `0.735`) and **`75.1%` within-group rank** (tying `Official PhyloP-241m`'s `75.1%` using zero alignment scores at inference!).
     - **100%-annotation-free `M2_Neutral_IDF2_Loss_w64`** (`0.297` chrom-w, **`p = 0.0005`** vs. Unfiltered) adds massive orthogonal LR signal over **`CADD RawScore` (`χ² = 34.0`, `p = 5.5e-9`)** and **`CADD + GPN-MSA + Borzoi` combined (`χ² = 11.3`, `p = 7.9e-4`)**!
2. **Mechanistic Weight Audit — Generic Methods Independently Rediscovered Repeats vs. Functional Biology (Zero BED Tracks Seen!):**
   - `M2_IDF_x_Sharp` (100% annotation-free): **`repeat_artifact = 2.821`** (lowest of all 7 classes!) vs. **`ccre_dELS = 3.787`** (highest of all 7 classes, **`p = 3.2e-66`**) and **`coding_splice = 3.687`** (**`p = 4.3e-252`**).
   - `M3_PhyloP_EB` (base-level odd-chr PhyloP only): **`repeat_artifact = -0.278`** vs. `ccre_dELS = +0.059` (**`p = 1.0e-118`**) and `coding_splice = +0.396` (**`p < 1e-300`**).
   - `M1_CondLogit_LocalAll` (100% annotation-free matched-pair conditional logit, pair-CV `AUROC = 0.6183`): separates `coding_splice` vs. `repeat` at `p = 4.7e-8`.
3. **Honest Gaps & Root-Cause Diagnosis (Why `Evo 2 40B` Human-Focused SAE Is the Right Frontier Move):**
   - **Why `M1` (Purifying Selection) lagged (`0.121` Complex / `0.180` Mendelian):** Severe high-dimensional under-sampling (`n = 1,176` pairs vs. `p = 65,536` sparse features, `p/n = 55×`, forcing heavy `C = 0.0012` shrinkage; `M1` could separate coding vs. repeats at `p = 4.7e-8` but lacked sample power to separate distal enhancers from neutral regions, `p_dels_vs_rep = 0.086`).
   - **Why `M3`/`M4` (`0.198–0.199`) still trailed exploratory `v1 dELS/Rep` (`0.259`) & `CADD` (`0.344`) on Complex GWAS:**
     1. Vertebrate/mammalian `PhyloP` weights `coding_splice` (`+0.396`) ~7× higher than `ccre_dELS` (`+0.059`), whereas Complex GWAS non-coding causal variants are heavily enriched in human-lineage distal enhancers.
     2. **Core 7B Capacity Bottleneck:** Multi-feature Ridge over all 32,768 features of Goodfire's mixed-species 7B Layer-26 SAE could only explain **`R² = 0.0351`** of base-level `PhyloP-447` on odd chromosomes — because **39% of Goodfire's 7B dictionary is dead in human DNA (spent on prokaryotes) and 52% of active features are consumed by transposable-element repeats**.
   - **Direct Frontier Leverage on `Evo 2 40B`:** Raw `Evo 2 40B LLR` ALREADY jumps from `0.282 → 0.550` on Mendelian and `0.138 → 0.186` (`0.203` `|LLR|`) on Complex GWAS. Training a **100% human, repeat-balanced `BatchTopK` SAE on `Evo 2 40B` Layer 40 (`blocks.40.mlp.l3`, 80% depth `hcm`)** attacks BOTH the backbone ceiling AND the 39%-dead / 52%-repeat dictionary waste simultaneously.

---

## Head-to-Head Summary Tables

### Table 1: Unified Cross-Benchmark Comparison (TraitGym Even-Chr + HD GWAS `SuSiE-RSS`)

| Method | Family (BEDs Used?) | Complex Chrom-W / Global AUPRC | Complex Grp Rank / Top-1 | Mendelian Chrom-W / Global AUPRC | Mendelian Grp Rank / Top-1 | HD `SuSiE-RSS` Mean PIP | HD `ΔELBO` | HD `rs3512` PIP | HD `L03` Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v1 Unfiltered SAE` | Naive SAE (0) | `0.112` / `0.091` | `43.8%` / `5.3%` | `0.191` / `0.134` | `56.3%` / `20.3%` | `0.320` | `-0.03` | `0.087` | *ORMDL1* |
| `Official Evo 2 7B LLR` | External | `0.138` / `0.106` | `47.5%` / `11.3%` | `0.282` / `0.259` | `66.1%` / `25.7%` | `0.319` | `-1.62` | `0.063` | *ANKAR* |
| `Official Evo 2 40B LLR` | External (5.7×) | `0.186` / `0.156` | `48.3%` / `15.2%` | `0.550` / `0.528` | `84.2%` / `56.8%` | — | — | — | — |
| `v1 HD Func SAE` | v1 Pre-reg (BED) | `0.162` / `0.131` | `59.2%` / `15.9%` | `0.302` / `0.265` | `67.0%` / `27.0%` | `0.463` | `+5.93` | `0.300` | **`PMS1`** |
| `v1 dELS / Repeat` | v1 Expl. (BED) | `0.259` / `0.215` | `66.4%` / `25.2%` | `0.226` / `0.168` | `69.8%` / `23.0%` | — | — | — | — |
| `M1: CondLogit LocalAll (exp)` | M1 (0 ann.) | `0.121` / `0.097` | `46.9%` / `5.3%` | `0.138` / `0.105` | `53.5%` / `12.2%` | `0.362` | `+1.17` | `0.276` | *ANKAR* |
| `M1: SelLR LocalAll (w64)` | M1 (0 ann.) | `0.117` / `0.097` | `48.7%` / `7.9%` | `0.180` / `0.124` | `60.4%` / `18.9%` | `0.331` | `+3.22` | `0.254` | *ANKAR* |
| **`M2: Neutral-IDF×Sharp / Shift`** | **M2 (0 ann.!)** | **`0.194`** / `0.147` | **`61.4%` / `19.2%`** | `0.143` / `0.104` | `55.6%` / `10.8%` | **`0.536`** | `+2.15` | **`0.525`** | **`PMS1`** |
| **`M2: Neutral-IDF² Loss`** | **M2 (0 ann.!)** | `0.129` / `0.104` | `49.5%` / `7.3%` | **`0.297`** / `0.239` | `63.2%` / `24.3%` | `0.387` | `+3.02` | `0.146` | *ORMDL1* |
| **`M3: PhyloP-EB +/- Ratio (w64)`** | **M3 (0 BED)** | **`0.198`** / `0.167` | **`62.5%`** / `13.9%` | `0.243` / `0.177` | `67.4%` / `20.3%` | **`0.517`** | **`+6.62`** | **`0.391`** | **`PMS1`** |
| **`M3: PhyloP Ridge NetDrop`** | **M3 (0 BED)** | `0.138` / `0.108` | `50.3%` / `11.9%` | **`0.330` / `0.291`** | `65.0%` / `31.1%` | `0.323` | `+0.05` | `0.317` | *OSGEPL1* |
| **`M3: PhyloP-EB ComCentered`** | **M3 (0 BED)** | `0.180` / `0.149` | `62.1%` / `13.9%` | **`0.316`** / `0.229` | **`75.1%` / `33.8%`** | `0.489` | `+4.01` | `0.289` | **`PMS1`** |
| **`M4: IDF×PhyloP +/- Ratio`** | **M4 (0 BED)** | **`0.198` / `0.169`** | **`62.6%`** / `13.9%` | `0.249` / `0.177` | `67.3%` / `23.0%` | **`0.520`** | **`+6.83`** | **`0.393`** | **`PMS1`** |
| **`M4: Neutral-IDF × PhyloP+`** | **M4 (0 BED)** | `0.175` / `0.140` | `61.0%` / `16.6%` | **`0.309`** / `0.227` | **`72.2%` / `35.1%`** | `0.489` | **`+6.88`** | `0.279` | **`PMS1`** |
| `Official Borzoi L2` | Supervised S2O | `0.242` / `0.205` | `65.7%` / `27.8%` | `0.409` / `0.367` | `82.0%` / `43.2%` | — | — | — | — |
| `Official GPN-MSA LLR` | 100-sp MSA | `0.264` / `0.234` | `61.3%` / `27.8%` | `0.631` / `0.608` | `85.3%` / `59.5%` | — | — | — | — |
| `Official CADD (Raw / v1.7 lin)` | Ensemble VEP | `0.344` / `0.325` | `66.4%` / `29.8%` | `0.651` / `0.602` | `82.4%` / `63.5%` | `0.518` | `+7.60` | `0.140` | *ANKAR* |
| **`Joint (Generic M4 + CADD)`** | **Hybrid (0 BED)** | — | — | — | — | **`0.543`** | **`+10.55`** | `0.199` | *ANKAR* |

---

## Key Outputs

- **Figure 8:** `figures/fig8_generic_sae_deconvolution.png`
- **Tables:**
  - `results/step5_unified_generic_leaderboard.tsv`
  - `results/step5_hd_generic_deconv_summary.tsv`
  - `results/step5_traitgym_generic_deconv_summary.tsv`
  - `results/step5_learned_weights_mechanistic_audit.tsv`
  - `results/step5_traitgym_paired_significance.tsv`
  - `results/step5_traitgym_incremental_lr.tsv`
- **Reusable Permanent 32,768-Dim Sparse Cache:** `results/step5_colab_raw/` (`stage1_odd_conservation_sharpness.npz`, `stage2_odd_selection_sparse.npz`, `stage3_hd_940_sparse.npz`, `stage3_traitgym_2250_sparse.npz`)
- **Scripts:** `scripts/step5a_build_generic_deconv_bundle.py`, `scripts/step5b_colab_generic_deconv.py`, `scripts/step5c_evaluate_generic_deconv.py`, `scripts/step5d_plot_generic_deconv.py`
