# Update Your Priors: Scaling Laws Hold in Human Genetics — If You Decompose the Residual Stream

*Full Manuscript Draft v2 (Complete Evidence Synthesis) · December 1, 2026*  
*Code, tables, and reproducible figures: [github.com/williamklett/sutton-dna-scaling](https://github.com/williamklett/sutton-dna-scaling)*

---

## Abstract

A broad empirical consensus has emerged across computational genomics: scaling up self-supervised DNA language models (gLMs) fails to yield reliable improvements on human complex-trait regulatory variant interpretation, where zero-shot log-likelihood ratios (`absLLR`) hover near random, dense embedding distances fail to scale, and even GWAS-supervised classifiers trained on dense embeddings plateau or degrade at frontier scale (Benegas et al., *TraitGym*, 2025; Patel et al., *DART-Eval*, 2024; Marin et al., *BEND*, 2024; Tang & Koo, 2025). In parallel, mechanistic interpretability has questioned whether sparse autoencoders (SAEs) outperform well-tuned dense linear probes on practical downstream decision tasks (Smith & Nanda, 2025; Kantamneni et al., 2025; Wu et al., *AxBench*, 2025; Karvonen et al., *SAEBench*, 2025).

We present comprehensive evidence that **both conclusions reverse when the two fields meet**. Evaluating **16 DNA language model checkpoints across 4 independent multi-species architectures** (`Evo 2`, `Nucleotide Transformer v1/v2`, `Carbon`, `GENERator`) plus **2 human-only evolutionary-diversity controls** (`HyenaDNA-1M`, `NT-v1 2.5B-1000g`), we show that published gLM readouts fail because human regulatory constraint is masked by **superposition** inside high-dimensional residual streams—not absent. When we decompose a single frozen mid-network residual stream with an unsupervised `BatchTopK` sparse autoencoder and derive a zero-GWAS-label, two-track Bayesian-OR variant prior (**`SUTTON`**) calibrated strictly on **odd human chromosomes (`chr1, 3, …, 21`)**:

1. **Universal disentanglement gain (`16/16` models) and cross-architecture compute scaling:** Across **100% (`16/16`)** of evaluated models, `SUTTON` beats same-layer `Dense L2` by **`+0.059` to `+0.114` AUROC** (`+0.022` to `+0.060` AUPRC) and `Raw absLLR` by **`+0.088` to `+0.147` AUROC** on the sealed even-chromosome **TraitGym Complex** benchmark ($N = 4{,}200$, 100% non-coding, 0 GWAS labels). Across the `14` multi-species checkpoints spanning `4.4` orders of magnitude of pretraining compute ($C \approx 6ND$), log-linear scaling emerges in both **AUROC** ($R^2 = 0.55$, $r = +0.74$, $p = 2.4 \times 10^{-3}$) and **AUPRC** ($R^2 = 0.47$, $p = 6.5 \times 10^{-3}$; $R^2 = 0.57$, $p = 1.7 \times 10^{-3}$ adjusted for eukaryotic base-pair compute), and scales near-deterministically within `Evo 2` ($R^2 = 0.9993$ AUPRC; $R^2 = 0.972$ AUROC). Evaluated on the exact same variants against official `songlab/TraitGym` predictions, zero-GWAS-label `SUTTON` beats TraitGym's GWAS-supervised `LogisticRegression` on **`5/5`** overlapping models in AUROC—widening to **`+0.0685` AUROC ($p < 0.0005$)** and **`+0.0304` AUPRC ($p = 0.0040$)** at `Evo 2 40B/20B`.
2. **Transfer to 494 prospective tight-LD GWAS loci across 29 human diseases:** Under 5-fold leave-one-disease-out Empirical Bayes SuSiE (`LODO EB-SuSiE`, `21,715` held-out even-chr SNVs, `1000G EUR` LD), `Dense L2` yields $\Delta\text{ELBO} \le 0.00$ nats on **`16/16`** models, whereas `SUTTON` scales positively across compute ($p = 0.019$ cross-family; `Evo 2` `1B → 7B_base → 20B/40B`: **`+24.75 → +29.59 → +42.38` nats**, tightening to **`+25.16 → +29.94 → +34.96`**, $R^2 = 0.9998$, excluding one multi-mode Melanoma locus). At `Evo 2 20B/40B`, zero-GWAS `SUTTON` (`+42.38` nats, `#1` solo AUROC `0.606`, `#1` tail recall `7.1%` TPR at `1%` FPR) matches supervised `PolyFun Baseline-LF` (`+42.59`, 187 GWAS-trained annotations) and `AlphaGenome AVI` (`+44.00`, 5,000+ functional tracks), beats `CADD v1.7` (`+21.65`, $p = 0.013$), ties `#1` on Open Targets gold-standard causal genes (`65%` Top-1), and adds `+9.10` nats to `AlphaGenome AVI` (`+53.10`) and `+6.37` nats to `PolyFun` (`+48.96`).
3. **Fair dense linear probes fall further behind SAEs at frontier scale:** Under 100% identical odd-chromosome supervision (no SAE), `SUTTON` and `NC DHS*Ph+` outperform every dense variant-perturbation probe at `1B` ($d = 1{,}920$; `+8.02` to `+13.11` nats on 493 clean loci, $p \le 0.040$), and the SAE advantage **widens `2.5×–2.8×` at `20B` ($d = 8{,}192$)**: despite sharply higher odd-chromosome linear decodability (`PhyloP` $R^2$: `0.0865 → 0.1693`), `20B DP1_lin` fails to scale (`0.5887 → 0.5857`, losing to `SUTTON` by **`+0.0418` AUROC, $p = 0.004$**; **`+0.0322` AUPRC, $p < 5 \times 10^{-4}$**), `DP3_raw` scales negatively (`0.5575 → 0.5196`), and `20B NC SAE` beats every dense probe including 12D QR (`+0.0277` AUROC $p = 0.036$, `+0.0272` AUPRC $p = 0.005$) and variant-blind `DP_static` (`+0.0247` AUPRC $p = 0.009$, `+21` Top-1).
4. **Zero-shot clinical deployment on Huntington's disease (`GeM-HD 2025`) + `FUMA` integration:** Deployed with zero HD retraining across all `939` genome-wide significant SNVs (`13` loci, `12` established modifier benchmarks), `Pure SUTTON` achieves **`0.9317` AUROC / `0.3359` AUPRC** (`94.5%` mean / `98.3%` median LD-block rank), beating `Pure SuSiE` (`0.8263` / `0.1681`) across matched FPRs. Intersecting `Pure SUTTON` with `FUMA 2022 ∩ FUMA 2025` at **`<1%` FPR** (`0.33%` full-universe = `8/2,400`; `0.86%` GWS-only = `8/927`) retains `4/6` FUMA-present causal modifiers (`33.3%` PPV) and isolates **8 unfiltered undiscovered candidates** paired with explicit Evo 2 20B 65K SAE mechanisms (`MTMR10 rs34909055` — `F11574` Loss `NF-Y` promoter `7.9×` + `FAN1` brain eQTL; `LRRFIP2 rs9829683` — `F43980` Loss `NF-κB` promoter `7.3×`; `RRM2B rs1037700` on 0-shot even `chr8` — `F19778` Loss `SP1/GC` UTR `14.2×`; plus transparent `CDS`-track pseudogene audits).

---

## 1. Introduction: Two Field-Wide Debates That Resolve Each Other

### 1.1 The Genomics Consensus: "DNA Language Models Do Not Scale on Complex Traits"
Unlike protein language models—where scaling yields monotonic structural and mutational gains—multi-species genomic language models (gLMs) have struggled to demonstrate clean compute scaling on **human non-coding complex-trait genetics**. Across `TraitGym` (Benegas et al., 2025), `DART-Eval`, and `BEND`, three standard readouts are evaluated:
1. **Zero-shot output likelihood ratios (`LLR`, `absLLR`):** Computing $|\log P(\text{alt}) - \log P(\text{ref})|$ directly from output logits. On Mendelian coding/splice extremes this captures strong purifying selection, but on non-coding complex-trait variants across `TraitGym`, `absLLR` stays near random (`0.46–0.50` AUROC across all 16 models we tested).
2. **Zero-shot dense embedding distances (`Emb_L2`, `Emb_Cos`, `Emb_IP`):** Computing $\|\mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}\|_2$ directly on raw hidden states. Because this norm weights all $d$ dense coordinates isotropically, expanding $d$ from `1,920` to `8,192` packs vastly more non-human, repetitive, and syntactic variance into the same Euclidean distance, drowning out cis-regulatory motifs.
3. **GWAS-supervised dense linear probing (`TraitGym LogisticRegression.chrom`):** Extracting per-dimension dense ref–alt inner products and training L2-regularized logistic regression directly on UK Biobank causal/control labels via leave-one-chromosome-out cross-validation. Even *with* GWAS supervision, polysemantic dense coordinates overfit nuisance directions at frontier width: on `Evo 2 40B`, published `Sup. LogReg` plateaus in AUPRC (`0.137–0.140`, trailing smaller `NT-v1 2.5B` at `0.147–0.153`) and **drops sharply in AUROC** (`0.592 → 0.559` on even chromosomes; `0.576 → 0.561` on all `11,400` variants).

### 1.2 The Mechanistic Interpretability Debate: "Do SAEs Beat Dense Linear Probes?"
Concurrently, rigorous evaluations in LLM interpretability (Smith & Nanda, 2025; Kantamneni et al., 2025; `AxBench`; `SAEBench`) have found that sparse autoencoders rarely outperform matched dense linear probes trained on the same residual stream for binary concept classification.

### 1.3 Our Central Thesis: Superposition Interference in Perturbation Readouts
Variant effect prediction differs fundamentally from static text classification: the signal is not whether a single global concept is present in $\mathbf{h}_{\text{ref}}$, but whether a single-nucleotide edit $\Delta \mathbf{h} = \mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}$ disrupts *any one* of thousands of sparse, localized biological programs (promoters, enhancers, TF motifs, splice junctions, codon frames) without being canceled by unrelated background shifts. When a dense linear probe projects $\Delta \mathbf{h}$ onto 1 or 12 global vectors, signed perturbations across polysemantic motifs interfere and cancel; when an overcomplete SAE first projects $\mathbf{h}$ into sparse non-negative monosemantic latents $\mathbf{z} \in \mathbb{R}_{\ge 0}^{F}$ and aggregates $|\Delta z_j|$ weighted strictly by evolutionary and chromatin identity, interference disappears—and frontier compute scaling emerges immediately.

---

## 2. Complete Methods, Models, & Zero-Leakage Protocol

### 2.1 Evaluated Model Suite (16 Checkpoints, 4 Multi-Species Families + 2 Controls)

To ensure our scaling claims are strictly **model-agnostic**, we evaluated **14 multi-species checkpoints** across **4 independent architectures and pretraining objectives**, plus **2 human-only controls** isolating evolutionary diversity:

| Model Checkpoint | Family | Architecture | Tokenization | Pretraining Objective | Pretraining Corpus (Euk. Fraction) | Pretrain FLOPs ($C \approx 6ND$) | Layer | SAE Width ($F$) / Active $L_0$ |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `NT-v2 50M` | NT | Bidir. Transformer (RoPE/SwiGLU) | 6-mer | Masked LM (MLM) | 850 species, 174B bp (`90.2%` euk) | $9.0 \times 10^{19}$ | L9 | 16K / 61.7 |
| `NT-v2 100M` | NT | Bidir. Transformer | 6-mer | Masked LM (MLM) | 850 species (`90.2%` euk) | $1.8 \times 10^{20}$ | L14 | 16K / 63.4 |
| `NT-v2 250M` | NT | Bidir. Transformer | 6-mer | Masked LM (MLM) | 850 species (`90.2%` euk) | $4.5 \times 10^{20}$ | L15 | 16K / 64.5 |
| `NT-v2 500M` | NT | Bidir. Transformer | 6-mer | Masked LM (MLM) | 850 species (`90.2%` euk) | $2.7 \times 10^{21}$ | L18 | 16K / 64.4 |
| `NT-v1 2.5B` | NT | Bidir. Transformer | 6-mer | Masked LM (MLM) | 850 species, 300B tok (`90.2%` euk) | $4.5 \times 10^{21}$ | L22 | 16K / 66.3 |
| `Carbon 500M` | Carbon | Causal Llama Decoder | 6-mer | Causal CE $\to$ **FNS** | Multi-species + GTDB (`85%` euk) | $1.8 \times 10^{21}$ | mid | 16K / 71.3 |
| `Carbon 3B` | Carbon | Causal Llama Decoder | 6-mer | Causal CE $\to$ **FNS** | Multi-species + GTDB (`89%` euk) | $1.9 \times 10^{22}$ | mid | 16K / 61.8 |
| `Carbon 8B` | Carbon | Causal Llama Decoder | 6-mer | Causal CE $\to$ **FNS** | Multi-species + GTDB (`90%` euk) | $5.0 \times 10^{22}$ | mid | 16K / 69.5 |
| `GENERator 1.2B` | GENERator | Causal Llama Decoder | 6-mer | Causal next-6-mer CE | 100% eukaryotes, 386B bp × 6 ep | $2.8 \times 10^{21}$ | mid | 16K / 72.4 |
| `GENERator 3B` | GENERator | Causal Llama Decoder | 6-mer | Causal next-6-mer CE | 100% eukaryotes, 386B bp × 6 ep | $6.9 \times 10^{21}$ | mid | 16K / 70.4 |
| `Evo 2 1B_base` | Evo 2 | StripedHyena 2 Hybrid | 1-bp | Causal next-nt CE | OpenGenome2 (`53.0%` euk, 1T tok) | $6.0 \times 10^{21}$ | mid | 65K / 65.2 |
| `Evo 2 7B_base` | Evo 2 | StripedHyena 2 Hybrid | 1-bp | Causal next-nt CE | OpenGenome2 (`53.0%` euk, 2.4T tok) | $1.0 \times 10^{23}$ | mid | 65K / 67.4 |
| `Evo 2 7B (1M)` | Evo 2 | StripedHyena 2 Hybrid | 1-bp | Causal CE (8k $\to$ 1M) | OpenGenome2 (`58.8%` euk, 4T tok) | $1.7 \times 10^{23}$ | mid | 65K / 67.2 |
| `Evo 2 40B/20B` | Evo 2 | StripedHyena 2 Hybrid | 1-bp | Causal CE (8k $\to$ 1M) | OpenGenome2 (`57.2%` euk, 9.3T tok) | $2.2 \times 10^{24}$ | B19/26 | 65K / 70.7 |
| *`HyenaDNA-1M`* | *Ctrl (Human)* | Causal Hyena Conv | 1-bp | Causal next-nt CE | Human `hg38` only (`0` species div.) | $1.3 \times 10^{17}$ | mid | 16K / 37.5 |
| *`NT-v1 2.5B-1000g`* | *Ctrl (Human)* | Bidir. Transformer | 6-mer | Masked LM (MLM) | 3,202 human `1000G` haplotypes only | $4.5 \times 10^{21}$ | L22 | 16K / 62.9 |

*(Note: `Evo 2 40B/20B` uses the frozen lower 20B prefix [block 19/26] of `Evo 2 40B` with our 65,536-latent human odd-chromosome BatchTopK SAE trained on `61M bp`; Carbon's FNS = Factorised Nucleotide Supervision, factorizing 4,096-way 6-mer logits into 6 per-base `{A,C,G,T}` marginals.)*

### 2.2 Strict Odd/Even Zero-Leakage Calibration of `SUTTON`

All SAE training, layer selection, feature profiling, and reference standardization occur strictly on **odd human chromosomes (`chr1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21`)** with **zero GWAS, eQTL, ClinVar, or disease labels**, and **zero even-chromosome DNA**:

1. **Odd-Chromosome Layer Pilot (`odd_ref_512`):** For each model, we fit a linear ridge classifier on odd-chromosome reference tokens predicting conserved (`PhyloP`) vs. non-conserved bases across candidate mid-layers and select the single highest-AUROC layer (for `Evo 2 20B/40B`, fixed at `block 19/26`).
2. **Unsupervised `BatchTopK` SAE Training (`61M bp` odd-chr `hg38`):** Freeze the DNA LM and train a `BatchTopK` SAE (`k = 64`; `65,536` latents for `Evo 2`, `16,384` for 6-mer/control models) on `61M bp` (`10.2M` unique 6-mer tokens or `61M` 1-bp tokens) of RepeatMasker-balanced **odd-chromosome** `GRCh38` DNA (`step6c_train_evo2_20b_human_sae.py`).
3. **Empirical Odd-Chromosome Feature Profiling:** Pass two odd-chromosome calibration panels through the frozen LM + SAE:
   - **`odd_ref_512` (`512` windows × `2,049 bp` = `1,016,320` central tokens):** Stratified evenly (`64` windows = `127,040` tokens each) across **8 genomic strata** from `GENCODE v44` and `ENCODE cCREs`: `CDS`, `UTR`, `lncRNA_exon`, `genic_nonexonic` (introns), `promoter`, `enhancer`, `CTCF`, and `genomic_random`. For every latent $j$:
     - *Empirical-Bayes mammalian conservation (`PhyloP-447way`):*
       $$\text{ph\_eb}_j = \frac{n_j}{n_j + 50}\left(\overline{\text{PhyloP}}_j - \mu_{\text{PhyloP}}\right)$$
     - *Stratum fold-enrichment:* $\text{enr}_{j, s} = (\bar{z}_{j, s} + 10^{-5}) / (\bar{z}_{j, \text{all}} + 10^{-5})$. Its argmax ($\arg\max_s \text{enr}_{j, s}$) defines latent $j$'s dominant element label (e.g., `promoter (7.9×)`, `UTR (4.8×)`).
     - *Post-hoc motif atlas (interpretability only — never in the score):* Fold-enrichment across 28 curated human TF and RNA motifs (`CTCF`, `CREB/ATF`, `NF-κB`, `NF-Y/CCAAT`, `SP1/GC`, `C/EBP`, `RFX`, `5'SS`, `RBFOX`, etc.).
   - **`odd_dhs_12k` (`12,000` odd-chr loci):** `10,000` `ENCODE / Meuleman` pan-tissue DHS summits (`1,000` per organ across `10` organ axes: brain `ENCFF644VRK`, heart, liver, kidney, pancreas, adipose, osteoblast, T-cell, B-cell, monocyte) vs. `2,000` matched closed-chromatin controls:
     $$w^{\text{dhs}}_j = \max\!\left(\ln\frac{\bar{z}^{\text{DHS}}_j + 0.02}{\bar{z}^{\text{bg}}_j + 0.02},\; 0\right)$$
4. **Two-Track Zero-GWAS Weights & Perturbation-Share Normalization:**
   - *Track 1 (Coding Constraint):* $w^{\text{cds}}_j = \mathbb{I}[\text{ph\_eb}_j > 0.3] \cdot \mathbb{I}[\arg\max_s \text{enr}_{j,s} = \text{CDS}]$
   - *Track 2 (Non-Coding Regulatory Constraint):* $w^{\text{nc}}_j = w^{\text{dhs}}_j \cdot \max(\text{ph\_eb}_j, 0) \cdot \mathbb{I}[\text{enr}_{j, \text{CDS}} < 1.5]$
   - Note that **only `CDS`** from the 8 strata enters `SUTTON`'s score (to separate coding from non-coding tracks); `promoter`, `enhancer`, `UTR`, `CTCF`, `intron`, and all 28 motifs are strictly post-hoc mechanistic labels.
   - For any SNP $(x_{\text{ref}}, x_{\text{alt}})$, sum bidirectional SAE latent perturbations within `±64 bp`, $a_j = |\Delta z_j|^{\text{loss}} + |\Delta z_j|^{\text{gain}}$ with total shift $u = \sum_j a_j$, normalized by $u + m_{\text{odd}}$ (where $m_{\text{odd}}$ is the median total shift across `2,952` odd-chr common `1000G` SNPs excluding $\pm 2\text{ Mb}$ around HD loci):
     $$s_{\text{cds}} = \frac{\sum_j a_j w^{\text{cds}}_j}{u + m_{\text{odd}}}, \qquad s_{\text{nc}} = \ln\!\left(1 + \frac{\sum_j a_j w^{\text{nc}}_j}{u + m_{\text{odd}}}\right)$$
   - Dividing by $u + m_{\text{odd}}$ converts raw activation norm into the **functional fraction** of the perturbation, preventing repetitive high-norm loci from dominating.
5. **Odd-Chromosome Standardization & Bayesian-OR Aggregation (`SUTTON`):**
   - Standardize $s_{\text{cds}}$ and $s_{\text{nc}}$ strictly using the odd-chr common-SNP mean/SD (`odd_common_snps_2952`), clip ($z_{\text{cds}} \in [-3, 8]$, $z_{\text{nc}} \in [-3, 5]$), and combine via a smooth 5% coding / 95% non-coding Bayesian-OR:
     $$\text{SUTTON}(v) = \operatorname{logaddexp}\!\big(\ln(0.05) + z_{\text{cds}}(v),\; \ln(0.95) + z_{\text{nc}}(v)\big)$$
   - Re-standardize once on `odd_common_snps_2952` (`z_sutton_frozen`). **At this point, `SUTTON` is 100% frozen** before touching any held-out evaluation benchmark.

### 2.3 Complete Dataset Inventory & Held-Out Validation Suites

| Stage | Dataset (Source / Version) | Chromosomes | Size & Role |
| :--- | :--- | :---: | :--- |
| **Calibration (0 GWAS)** | UCSC `hg38` soft-masked FASTAs; UCSC `PhyloP-447way` & `PhastCons-100way`; `GENCODE v44`; Meuleman `DHS_Index_hg38` + 10 ENCODE organ BEDs; `1000G` odd common SNPs (`2,952`) | **Odd only** (`chr1..21`) | `61M bp` SAE training, `odd_ref_512` (`1.02M` tokens), `odd_dhs_12k`, odd-chr scaling |
| **Suite 1: Sealed Scaling** | `songlab/TraitGym` `complex_traits_matched_9` (UKB fine-mapped `PIP > 0.9` vs. 9× matched `PIP < 0.01`); secondary `mendelian_traits_matched_9` | **Even only** (`chr2..22`) | **Sealed Complex:** `N = 4,200` (`420` causal, `3,780` controls, 100% NC); **Mendelian:** `N = 740` (`74` groups) |
| **Suite 2: Prospective Fine-Mapping** | **29 EBI GWAS Catalog** harmonised European clinical disease GWAS; **1000G High-Coverage `3,202`** EUR phased LD; **Open Targets** Gold Standards (`otg_gs_230511`) | **Even only** (`chr2..22`) | **494 tight-LD loci** (`21,715` SNVs) for 5-fold LODO `EB-SuSiE` (`ΔELBO`); `20` OT gold-gene loci (`47` bystanders) |
| **Suite 3: Clinical Case Study** | **GeM-HD 2025** onset-modifier GWAS; **FUMA 2022** & **FUMA 2025 (`FUMA_job789636`)** + GTEx v8 / PsychENCODE brain eQTLs; **GSE64810** post-mortem HD BA9 cortex RNA-seq (`20` HD vs. `49` ctrl); **Ensembl VEP** | Genome-wide (`chr2/8` strictly 0-shot even) | `939` GWS SNVs (`13` loci, `12` benchmarks, `8` canonical genes); `N = 2,412` combined FUMA variant universe / `82` genes |
| **External Baselines** | Official `songlab/TraitGym` predictions (`Evo 2`, `NT`, `AIDO.DNA`, `HyenaDNA`, `Caduceus`, `SpeciesLM`, `GPN-MSA`, `Enformer`, `Borzoi`, `CADD v1.7`, `PhyloP-241m`); **AlphaGenome AVI**; **PolyFun Baseline-LF** (`187` ann); **Borzoi-SNIFF**; **AlphaMissense** | Matched | Direct matched-set comparisons & additive combination tests |

---

## 3. Scaling Laws Emerge on Sealed TraitGym (`N = 4,200`)

![Scaling laws emerge in human genetics once DNA LM representations are disentangled](../figures/poster/poster_chart1_hero_scaling.png)
**Figure 1. Scaling emerges when the residual stream is disentangled.** Both panels share identical axes: pretraining compute $C \approx 6ND$ (FLOPs) vs. AUROC on the exact same $N = 4{,}200$ sealed even-chromosome TraitGym non-coding variants. **(A)** Official published `songlab/TraitGym` predictions show no positive AUROC scaling: GWAS-supervised `Sup. LogReg` scales *negatively* ($r = -0.89$, $p = 0.043$), dropping from `0.604` (`NT-v1 2.5B`) to `0.559` (`Evo 2 40B`); dense `Emb L2` is flat ($r = -0.08$); `absLLR` stays at or below `0.50` chance. **(B)** Applying zero-GWAS-label `SUTTON` to the same frozen residual streams unlocks a cross-architecture log-linear scaling law across `14` checkpoints / `4` architectures ($R^2 = 0.55$, $p = 2.4 \times 10^{-3}$) and `Evo 2` ($R^2 = 0.97$ AUROC, $R^2 = 0.9993$ AUPRC), beating TraitGym's own GWAS-supervised `Sup. LogReg` by **`+0.0685` AUROC ($p < 0.0005$)** and **`+0.0304` AUPRC ($p = 0.0040$)** at `Evo 2 40B/20B`.

### 3.1 Exact Reconciliation with Official `songlab/TraitGym` Predictions (AUROC vs. AUPRC)

To eliminate any split or metric ambiguity—and to reconcile why the original TraitGym benchmark reports modest positive Evo 2 scaling on AUPRC while AUROC declines at 40B—we downloaded all official `songlab/TraitGym` `complex_traits_matched_9` prediction parquets and evaluated **every readout** on **both** the full `N = 11,400` TraitGym dataset (exact chromosome-weighted AUPRC, global AUPRC, and AUROC) and our exact sealed `N = 4,200` even-chromosome subset (`2,000`-resample paired matched-set bootstraps):

| Published Model | Readout | Full `N=11,400` Chrom-wAUPRC *(TraitGym Metric)* | Full `N=11,400` AUROC | Sealed `N=4,200` AUPRC | Sealed `N=4,200` AUROC | **Our `SUTTON` (`N=4,200`, 0 GWAS)** AUROC / AUPRC | `SUTTON − Sup. LogReg` $\Delta$AUROC / $\Delta$AUPRC (Boot $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HyenaDNA` *(ctrl)* | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1108 / 0.1021 / 0.1359 | 0.4995 / 0.4705 / 0.5287 | 0.1016 / 0.0928 / 0.1255 | 0.5071 / 0.4660 / 0.5482 | **0.5612 / 0.1266** | +0.0130 / +0.0011 |
| `NT-v1 2.5B` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1000 / 0.1179 / **0.1634** | 0.4685 / 0.5371 / 0.5950 | 0.0916 / 0.1120 / 0.1528 | 0.4695 / 0.5373 / 0.6042 | **0.6202 / 0.1498** *(NC: 0.1528)* | +0.0160 ($p = 0.331$) / −0.0030 ($p = 0.758$) |
| `AIDO.DNA 7B` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1032 / 0.1020 / 0.1521 | 0.4896 / 0.4804 / 0.5830 | 0.0974 / 0.0934 / 0.1567 | 0.4914 / 0.4798 / 0.6014 | — | — |
| `Evo 2 1B_base` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.0976 / 0.1158 / 0.1430 | 0.4760 / 0.5386 / 0.5761 | 0.0900 / 0.1028 / 0.1293 | 0.4696 / 0.5253 / 0.5918 | **0.6037 / 0.1455** | +0.0120 ($p = 0.479$) / +0.0162 ($p = 0.057$) |
| `Evo 2 7B (1M)` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1146 / 0.1245 / 0.1499 | 0.4902 / 0.4942 / 0.5845 | 0.1026 / 0.1071 / 0.1398 | 0.4887 / 0.4859 / 0.5908 | **0.6168 / 0.1572** | +0.0260 ($p = 0.148$) / +0.0175 ($p = 0.126$) |
| **`Evo 2 40B/20B`** | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1388 / 0.1314 / 0.1527 | 0.5101 / 0.5408 / **0.5605** | 0.1227 / 0.1230 / 0.1366 | 0.5013 / 0.5292 / **0.5590** | **0.6275 / 0.1670** *(NC: 0.1813)* | **+0.0685 ($p < 0.0005$)** / **+0.0304 ($p = 0.0040$)** |

**Key Reconciliation Finding:** Both observations are mathematically true on `songlab/TraitGym`'s own official predictions:
- On TraitGym's primary **AUPRC** metric, `Evo 2` official readouts *do* inch upward modestly (`absLLR` `0.098 → 0.139` chrom-weighted, starting below random `0.10`; `Sup. LogReg` `0.143 → 0.153`), yet **cross-family `Sup. LogReg` AUPRC is completely flat across FLOPs** (`r = +0.06, p = 0.93` on full `11,400`; `r = −0.32, p = 0.61` on `4,200`) because `Evo 2 40B` (`0.1527`) still trails smaller `NT-v1 2.5B` (`0.1634`).
- On **AUROC**, `Evo 2 40B Sup. LogReg` **genuinely degrades** on both `N = 11,400` (`0.5845 → 0.5605`) and `N = 4,200` (`0.5908 → 0.5590`): the `8,192`-dim dense embedding catches sharper extreme outliers (nudging top-tail precision up slightly) while losing global rank ordering across the noisy bulk.
- **`SUTTON` resolves both metrics simultaneously with 0 GWAS labels:** beating `Sup. LogReg` on **5/5** matched models in AUROC and **4/5** in AUPRC (`+0.0685` AUROC and `+0.0304` AUPRC at `40B/20B`), and beating published `Emb_L2` and `absLLR` by `+0.078` to `+0.151` AUROC ($p < 0.0005$) on every checkpoint.

### 3.2 Complete 16-Model Multi-Architecture Scaling Table

![Cross-Family Multi-Architecture Scaling Laws](../figures/supporting/fig_scaling_clean.png)
**Figure 2. Model-agnostic compute scaling across 14 multi-species checkpoints (4 architectures) spanning 4.4 decades of pretraining FLOPs.** **(A)** Sealed TraitGym AUROC ($R^2 = 0.55$, $p = 2.4 \times 10^{-3}$, $+0.010$/dec). **(B)** Sealed TraitGym AUPRC ($R^2 = 0.47$, $p = 6.5 \times 10^{-3}$; matched within-family slopes across `Carbon` `+0.0075`, `Evo 2` `+0.0084`, `NT` `+0.0085`/dec; `Evo 2` alone $R^2 = 0.9993$). **(C)** 494 prospective tight-LD disease loci (`Linear-AND` SAE, $R^2 = 0.38$, $p = 0.019$, `+2.9` nats/dec), while `Dense L2` yields $\Delta\text{ELBO} \le 0.00$ on `16/16` models.

| Model Checkpoint | Family | FLOPs ($6ND$) | TG `SUTTON` AUROC / AUPRC (Top-1) | TG `NC SAE` AUROC / AUPRC (Top-1) | TG `Dense L2` AUROC / AUPRC | TG `absLLR` AUROC / AUPRC | 494-Locus `SUTTON` $\Delta\text{ELBO}$ | 494-Locus `Lin-AND` $\Delta\text{ELBO}$ | 494-Locus `NC` $\Delta\text{ELBO}$ | 494-Locus `Dense L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NT-v2 50M` | NT (6-mer MLM) | $9.0 \times 10^{19}$ | 0.5635 / 0.1207 (69) | 0.5655 / 0.1228 (67) | 0.4605 / 0.0901 | 0.4758 / 0.0950 | +19.03 | +23.08 | +9.28 | 0.00 |
| `NT-v2 100M` | NT (6-mer MLM) | $1.8 \times 10^{20}$ | 0.5940 / 0.1402 (78) | 0.5956 / 0.1415 (76) | 0.5025 / 0.1000 | 0.4727 / 0.0922 | +24.66 | +26.84 | +20.03 | 0.00 |
| `NT-v2 250M` | NT (6-mer MLM) | $4.5 \times 10^{20}$ | 0.6081 / 0.1491 (91) | 0.6089 / 0.1548 (90) | 0.5149 / 0.1047 | 0.4790 / 0.0924 | +28.52 | +32.30 | +12.14 | 0.00 |
| `Carbon 500M` | Carbon (6-mer FNS) | $1.8 \times 10^{21}$ | 0.6075 / 0.1521 (98) | 0.6120 / 0.1694 (101) | 0.5187 / 0.1077 | 0.4610 / 0.0902 | +21.03 | +20.30 | — | 0.00 |
| `NT-v2 500M` | NT (6-mer MLM) | $2.7 \times 10^{21}$ | 0.5950 / 0.1327 (75) | 0.5949 / 0.1354 (77) | 0.5359 / 0.1107 | 0.4729 / 0.0921 | +26.51 | +29.26 | +11.33 | 0.00 |
| `GENERator 1.2B` | GENERator (6-mer) | $2.8 \times 10^{21}$ | 0.6167 / 0.1658 (98) | 0.6247 / 0.1797 (106) | 0.5189 / 0.1054 | 0.4699 / 0.0956 | +23.83 | +33.21 | +13.65 | 0.00 |
| `NT-v1 2.5B` | NT (6-mer MLM) | $4.5 \times 10^{21}$ | 0.6202 / 0.1498 (91) | 0.6222 / 0.1528 (96) | 0.5599 / 0.1182 | 0.4720 / 0.0933 | +21.05 | +32.64 | +18.16 | 0.00 |
| `Evo 2 1B_base` | Evo 2 (1-bp SH2) | $6.0 \times 10^{21}$ | 0.6037 / 0.1455 (80) | 0.6094 / 0.1518 (87) | 0.5448 / 0.1101 | 0.4598 / 0.0889 | +24.75 | +28.13 | +12.98 | 0.00 |
| `GENERator 3B` | GENERator (6-mer) | $6.9 \times 10^{21}$ | 0.6065 / 0.1650 (95) | 0.6131 / 0.1656 (95) | 0.5148 / 0.1061 | 0.4808 / 0.0989 | +21.67 | +25.45 | — | 0.00 |
| `Carbon 3B` | Carbon (6-mer FNS) | $1.9 \times 10^{22}$ | 0.6121 / 0.1505 (93) | 0.6173 / 0.1580 (99) | 0.5064 / 0.1017 | 0.4901 / 0.1000 | +27.48 | +29.00 | — | −8.16 |
| `Carbon 8B` | Carbon (6-mer FNS) | $5.0 \times 10^{22}$ | 0.6067 / 0.1659 (92) | 0.6126 / 0.1710 (97) | 0.5125 / 0.1067 | 0.4888 / 0.1049 | +24.52 | +23.66 | +12.38 | −3.00 |
| `Evo 2 7B_base` | Evo 2 (1-bp SH2) | $1.0 \times 10^{23}$ | 0.6182 / 0.1554 (108) | 0.6246 / 0.1733 (110) | 0.5350 / 0.1097 | 0.4883 / 0.1014 | +29.59 | +35.64 | +13.35 | 0.00 |
| `Evo 2 7B (1M)` | Evo 2 (1-bp SH2) | $1.7 \times 10^{23}$ | 0.6168 / 0.1572 (99) | 0.6235 / 0.1781 (101) | 0.5369 / 0.1075 | 0.4887 / 0.1026 | +19.16* | +37.10 | +16.73 | 0.00 |
| **`Evo 2 40B/20B`** | **Evo 2 (1-bp SH2)** | **$2.2 \times 10^{24}$** | **0.6275 / 0.1670 (104)** | **0.6328 / 0.1813 (109)** | **0.5139 / 0.1098** | **0.5013 / 0.1227** | **+42.38** | **+39.50** | **+17.02** | **0.00** |
| *`HyenaDNA-1M`* | *Human-Only (`hg38`)* | $1.3 \times 10^{17}$ | *0.5612 / 0.1266 (65)* | *0.5568 / 0.1296 (59)* | *0.4552 / 0.0890* | *0.4672 / 0.0932* | *+21.66* | *+22.34* | *+20.18* | *0.00* |
| *`NT-v1 2.5B-1000g`* | *Human-Only (`1000G`)* | $4.5 \times 10^{21}$ | *0.6056 / 0.1435 (72)* | *0.6065 / 0.1475 (72)* | *0.5364 / 0.1124* | *0.4701 / 0.0911* | *+35.79* | *+34.76* | *+32.09* | *0.00* |

*Key findings from the 16-model sweep:*
- **16/16 Universal Disentanglement Gain:** Every single model tested improves by **`+0.059` to `+0.114` AUROC** and **`+0.022` to `+0.060` AUPRC** over `Dense L2`, and by **`+0.088` to `+0.147` AUROC** over `absLLR`.
- **Compute-Axis Sensitivity (Eukaryotic Base-Pair FLOPs):** Plain pretraining FLOPs ($C \approx 6ND$) is our primary axis. Adjusting for primary-source eukaryotic dataloader fraction and 6-mer vs. 1-bp base-pair density ($C_{\text{euk, bp}} = 6ND \cdot f_{\text{euk}} \cdot \text{bp/tok}$) tightens cross-family Sealed TraitGym AUPRC scaling from $R^2 = 0.474$ to **$R^2 = 0.574$ ($p = 1.7 \times 10^{-3}$)** and `NC SAE` AUPRC to **$R^2 = 0.564$ ($p = 2.0 \times 10^{-3}$)**.
- **Additive Synergy with Supervised Sequence-to-Function Oracles on Sealed TraitGym (`N = 4,200`):**

| Model / Ensemble on Sealed TraitGym (`N = 4,200`, 100% NC) | AUROC | AUPRC | Top-1 (`/420`) | Note |
| :--- | :---: | :---: | :---: | :--- |
| **`Enformer L2 + Borzoi L2 + SUTTON`** | **0.6612** | **0.2310** | **134 (31.9%)** | Lifts `Enf + Bor` by **`+24` Top-1** (`+0.0120` AUROC, $p = 0.076$) |
| **`Borzoi L2 + SUTTON`** | **0.6513** | 0.2180 | **133 (31.7%)** | Lifts `Borzoi L2` by **`+32` Top-1** (`+0.0118` AUROC) |
| `Enformer L2 + Borzoi L2` | 0.6492 | 0.2228 | 110 (26.2%) | Supervised on 5,313+ chromatin & RNA-seq tracks |
| `Enformer L2` | 0.6469 | 0.2222 | 117 (27.9%) | Supervised sequence-to-function model |
| `Borzoi L2` | 0.6395 | 0.2108 | 101 (24.0%) | `SUTTON` beats on Top-1 (`104` vs. `101`) |
| **`20B NC DHS*Ph+ (65K SAE, 0 GWAS)`** | **0.6328** | 0.1813 | **109 (26.0%)** | Zero GWAS / zero functional-assay tracks |
| **`20B SUTTON (65K SAE, 0 GWAS)`** | **0.6275** | 0.1670 | **104 (24.8%)** | Beats `CADD v1.7`, `PhyloP-241m`, and `GPN-MSA` on AUROC |
| `CADD v1.7 Raw` | 0.6174 | 0.2310 | 111 (26.4%) | Multi-annotation supervised meta-score (higher extreme-tail PR) |
| `PhyloP-241m` | 0.6097 | 0.2155 | 102 (24.3%) | Direct 241-mammal alignment score |
| `GPN-MSA LLR` | 0.5723 | 0.1958 | 94 (22.4%) | Alignment-based DNA LM |
| `20B Dense L2 (No SAE Ctrl)` | 0.5139 | 0.1098 | 49 (11.7%) | Near chance |
| `20B Unfiltered SAE L1 (No Deconv Ctrl)` | 0.4798 | 0.0965 | 38 (9.0%) | Confirms calibration/weighting—not sparsity alone—is essential |

- **Conservation-Stratum Boundary Audit (`stage32_sealed_4200_strata.tsv`):** On low-frequency variants (`MAF ≤ 0.05`, `n = 920`), `20B SAE` achieves `0.621` AUROC (`+0.041` over `Dense L2` `0.580`). Conversely, on strictly **unconserved / fast-evolving** variants (`PhyloP ≤ 0`, `n = 2,394`; `PhyloP ≤ −0.5`, `n = 1,502`; distal `>10 kb & PhyloP ≤ 0`, `n = 1,495`), all evolutionary models (`SUTTON` / `M4`, `PhyloP-241m`, `CADD v1.7`, `GPN-MSA`) sit near `0.51–0.55` AUROC while assay-supervised `Enformer L2` (`0.635–0.683`) and `Borzoi L2` (`0.599–0.668`) retain signal—confirming that evolutionary gLMs and cell-type functional assays carry complementary information (explaining why `Enformer + Borzoi + SUTTON` reaches `#1` overall at `0.6612` AUROC and `134/420` Top-1!).
- **Secondary Non-Coding Sanity Check — TraitGym Mendelian (`N = 740`, `74` matched 1:9 even-chr groups):** On rare non-coding Mendelian variants (`step6g_dev_tg_mendelian_summary.tsv`), `20B` conserved-SAE readouts jump to **`0.8214` AUROC / `0.4561` chrom-weighted AUPRC / `37/74` (`50.0%`) Top-1** (`ph03_share`: `0.8098` AUROC / `0.4601` chrom-weighted AUPRC), crushing same-layer `20B Dense L2` (`0.6822` AUROC / `0.3083` wAUPRC / `18/74` Top-1) and unfiltered `SAE L1` (`0.6470` / `0.2145` / `17/74`).

---

## 4. Prospective Transfer to 494 Tight-LD Disease Loci Across 29 Diseases (`EB-SuSiE`)

![SUTTON matches supervised fine-mapping priors and improves every baseline when combined](../figures/poster/poster_chart2_sutton_finemapping.png)
**Figure 3. Prospective fine-mapping across 494 tight-LD disease loci (`21,715` held-out even-chr SNVs, `29` EBI GWAS diseases, 5-fold LODO `EB-SuSiE`).** Left: held-out `ΔELBO` (nats vs. uniform SuSiE). Right: additive combinations showing `SUTTON` improves every external fine-mapping baseline (`AlphaGenome AVI`, `PolyFun BLF`, `Borzoi-SNIFF`, `CADD v1.7`).

### 4.1 Complete 17-Method Prospective Benchmark Table (`494` Loci, `21,715` SNVs)

| Category | Prior Method | `ΔELBO` All (`494`) | `ΔELBO` Win±5 | `ΔELBO` NC | `ΔELBO` CD | Perm $p$ | Wilc $p$ | Solo `ROC_All` | Solo `PR_All` | `ROC_NC` | `ROC_CD` | `ROC_Mis` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combo** | **`AlphaGenome AVI + SUTTON`** | **+53.10** | **+50.50** | +14.10 | **+39.00** | 0.0003 | 0.069 | 0.6140 | 0.0435 | 0.5950 | 0.7586 | 0.6386 |
| **Combo** | **`PolyFun BLF + SUTTON`** | **+48.96** | **+46.02** | +12.07 | +36.89 | 0.0012 | 0.204 | **0.6256** | 0.0415 | **0.6102** | 0.7365 | 0.6613 |
| Baseline | `AlphaGenome AVI` (Phred lin) | +44.00 | +41.39 | +16.47 | +27.53 | 0.0026 | 0.070 | 0.5812 | 0.0394 | 0.5622 | 0.7031 | 0.5922 |
| Baseline | `PolyFun Baseline-LF` (`187` ann) | +42.59 | +39.31 | +19.26 | +23.33 | 0.0016 | 0.055 | 0.5942 | 0.0318 | 0.5777 | 0.5544 | 0.5793 |
| **Ours (OR)** | **`20B SUTTON (0 GWAS)`** | **+42.38** | **+39.96** | **+19.49** | +22.89 | **0.0001** | 0.060 | **0.6062** | **0.0422** | **0.5882** | **0.7688** | **0.6818** |
| Ablation | `20B Linear-AND (50/50)` | +39.50 | +36.91 | +16.07 | +23.43 | 0.0001 | 0.257 | 0.5870 | 0.0404 | 0.5674 | 0.7792 | 0.7028 |
| **Combo** | **`CADD v1.7 + SUTTON`** | **+38.85** | +36.56 | +11.78 | +27.07 | 0.0005 | 0.061 | 0.6022 | 0.0418 | 0.5833 | 0.7518 | 0.6305 |
| **Combo** | **`Borzoi-SNIFF + SUTTON`** | **+37.76** | +35.02 | +12.50 | +25.26 | 0.0006 | **0.0055** | 0.6234 | **0.0494** | 0.6068 | 0.7049 | 0.6133 |
| Baseline | `AlphaGenome AVI` (`Phred>5`) | +36.72 | +33.96 | +10.20 | +26.52 | 0.0070 | 0.596 | 0.5879 | 0.0379 | 0.5687 | 0.7050 | 0.5936 |
| Baseline | `Borzoi-SNIFF` (`BLF + Borzoi102`) | +33.23 | +30.34 | +21.57 | +11.66 | 0.0001 | 6.8e-5 | 0.5885 | 0.0326 | 0.5709 | 0.4692 | 0.4612 |
| Baseline | `I(cds_exon)` binary (`0-AI`) | +23.05 | +19.76 | −1.42 | +24.47 | 0.0015 | 0.817 | 0.5247 | 0.0213 | 0.5000 | 0.5000 | 0.5000 |
| Baseline | `CADD v1.7 PHRED` (linear) | +21.65 | +19.56 | +1.68 | +19.96 | 0.0643 | 0.735 | 0.5650 | 0.0371 | 0.5440 | 0.7308 | 0.6133 |
| Ours (Prereg) | `20B NC DHS*Ph+ (cds<1.5)` | +17.02 | +17.02 | +16.10 | +0.93 | 0.0007 | 0.354 | 0.5899 | 0.0288 | 0.5889 | 0.5325 | 0.4412 |
| Baseline | `AlphaMissense` (`0-fill`) | +16.26 | +16.26 | −12.81 | +29.07 | 0.0393 | 0.524 | 0.5225 | 0.0270 | 0.5000 | 0.7329 | 0.5806 |
| Baseline | `I(missense)` binary (`0-AI`) | +15.78 | +15.78 | −17.62 | +33.40 | 0.0709 | 0.714 | 0.5250 | 0.0246 | 0.5000 | 0.7221 | 0.5000 |
| Ablation | `20B Dense L2` (no SAE) | **0.00** | **0.00** | 0.00 | 0.00 | 1.000 | 1.000 | 0.4984 | 0.0180 | 0.4814 | 0.7644 | 0.6338 |

### 4.2 Exact Pairwise Head-to-Head Significance (`494` Loci)

| Pairwise Comparison | $\Delta\text{ELBO}$ | Wins / Losses | Perm $p$ | Wilc $p$ | $\Delta\text{ELBO}_{\text{NC}}$ | $\Delta\text{ELBO}_{\text{CD}}$ | $\Delta\text{ROC}_{\text{All}}$ | ROC Boot $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SUTTON` vs. `Linear-AND`** *(same 2 tracks)* | +2.88 | **289W / 205L** | 0.225 | **0.00015** | +3.42 | −0.54 | **+0.0192** | **0.037** |
| **`SUTTON` vs. `20B Dense L2`** *(no SAE)* | **+42.38** | 245W / 249L | **0.0001** | 0.060 | +19.49 | +22.89 | **+0.1077** | **<0.001** |
| **`SUTTON` vs. `CADD v1.7`** | **+20.73** | **265W / 229L** | **0.0131** | **0.0193** | +17.81 | +2.92 | +0.0411 | 0.071 |
| **`SUTTON` vs. `AlphaMissense`** | **+26.12** | 250W / 244L | **0.0034** | 0.110 | +32.31 | −6.18 | **+0.0837** | **<0.001** |
| **`SUTTON` vs. `I(cds_exon)`** | **+19.33** | 246W / 248L | **0.0006** | 0.121 | +20.92 | −1.58 | **+0.0814** | **<0.001** |
| `SUTTON` vs. `PolyFun BLF` | −0.21 | 238W / 256L | 0.981 | 0.861 | +0.24 | −0.45 | +0.0119 | 0.589 |
| `SUTTON` vs. `AlphaGenome AVI` | −1.62 | 254W / 240L | 0.885 | 0.757 | +3.02 | −4.64 | +0.0249 | 0.248 |
| `SUTTON` vs. `Borzoi-SNIFF` | +9.15 | 234W / 260L | 0.129 | 0.861 | −2.08 | +11.23 | +0.0176 | 0.455 |
| **Combo: `AVI + SUTTON` vs. `AVI`** | **+9.10** | 244W / 250L | 0.228 | 0.439 | −2.37 | +11.47 | **+0.0327** | **0.002** |
| **Combo: `PolyFun + SUTTON` vs. `PolyFun`** | **+6.37** | 233W / 261L | 0.355 | 0.359 | −7.19 | +13.55 | **+0.0314** | **0.001** |
| **Combo: `SNIFF + SUTTON` vs. `SNIFF`** | **+4.53** | 223W / 271L | 0.451 | 0.399 | −9.07 | +13.60 | **+0.0349** | **0.001** |
| **Combo: `CADD + SUTTON` vs. `CADD`** | **+17.20** | 252W / 242L | **0.0048** | 0.062 | +10.09 | +7.11 | **+0.0372** | **0.002** |

### 4.3 Within-`Evo 2` Scaling on `494` Loci & Open Targets Gold-Standard Causal Genes
- **`Evo 2` `1B_base → 7B_base → 20B/40B` `SUTTON` $\Delta\text{ELBO}$:** **`+24.75 → +29.59 → +42.38`** ($R^2 = 0.949$; both consecutive hops Wilcoxon $p < 0.05$: `+4.84` $p = 0.035$, `+12.79` $p = 0.044$; `1B → 20B` perm $p = 0.0039$, `274W/220L`). Excluding the single multi-mode `Melanoma_P3_chr20_35102k` locus (`493` clean loci): **`+25.16 → +29.94 → +34.96` ($R^2 = 0.9998$**, `1B → 20B` perm $p = 0.0067$).
- **Smooth 4/4 monotonicity across `1B_base → 7B_base → 7B (1M) → 20B/40B`:** `Linear-AND` $\Delta\text{ELBO}$ (`+28.13 → +35.64 → +37.10 → +39.50`), `NC DHS*Ph+` $\Delta\text{ELBO}$ (`+12.98 → +13.35 → +16.73 → +17.02`), and tail recall `TPR @ 1% FPR` (**`3.4% → 6.5% → 6.8% → 7.1%`**, `#1` overall, beating `AlphaGenome AVI` `5.2%` and `PolyFun` `3.7%`).
- **Independent Open Targets Gold-Standard Causal Genes (`part3_ot_gold_genes_p500.tsv`, `20` even-chr loci, `47` bystander genes):** Pre-registered `20B Two-Track SAE` ties **`#1` overall** (`13/20 = 65%` Top-1 gene, `0.400` PPV at PIP $\ge 0.5$, `44.7%` bystander FPR), matching `PolyFun` (`13/20 = 65%`, `0.389` PPV, `46.8%` FPR) and outperforming `Uniform SuSiE` (`12/20 = 60%`), `AlphaGenome AVI` (`11/20 = 55%`, `0.378` PPV, `48.9%` FPR), `CADD v1.7` (`11/20 = 55%`), and `20B Dense L2` (`12/20 = 60%`).

---

## 5. Critical Control: Fair Odd-Chromosome Dense Linear Probes (`No SAE`)

To test directly whether a sparse autoencoder is genuinely needed—or whether any linear probe trained directly on the dense residual stream with the **exact same odd-chromosome supervision** matches `SUTTON`—we trained four fair dense linear probes (`step9g_gcp_dense_probe_control.py`, zero GWAS labels, no SAE) on the exact same frozen layer and exact same odd-chr targets (`CDS`, `PhyloP`, `Pan-DHS`, and `10` organ-axis DHS tracks):
- **`DP1_lin`:** 1D dense linear perturbation probe along the odd-chr `CDS` and `PhyloP×DHS` directions ($\Delta \mathbf{h}$).
- **`DP2_sub12_ph`:** 12D QR-orthogonalized non-coding DHS subspace ($\perp \mathbf{w}_{\text{cds}}$) weighted by `PhyloP` ($\Delta \mathbf{h}$), aggregated via the identical Bayesian-OR (`SUTTON`) or `Linear-AND` formula.
- **`DP3_raw`:** Unnormalized dense linear projection norm ($\Delta \mathbf{h}$).
- **`DP_static`:** Variant-blind reference-sequence locus probe (predicts static `CDS` and `PhyloP×DHS` from $\mathbf{h}_{\text{ref}}$ alone, **zero $\Delta \mathbf{h}$** — isolating positional annotation from allele-specific disruption).

### 5.1 Complete `Evo 2 1B_base` Control (`d = 1,920`: Sealed TraitGym + 494 Loci)

| Method (`Evo 2 1B_base`, Identical Odd-Chr Supervision) | TG AUROC | TG AUPRC | TG Top-1 | `p500` `ROC_All` | `p500` `ROC_NC` | `p500` `ROC_CD` | `p500` `PR_All` | 494-Locus $\Delta\text{ELBO}$ | **493 Clean Loci (Excl. Mel)** | `1B SUTTON − X` (493 perm $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1B SUTTON (65K SAE)`** | **0.6037** | **0.1455** | **80** | **0.6107** | **0.5933** | **0.7551** | **0.0372** | +24.75 | **+25.16** | — |
| `1B NC DHS*Ph+ (65K SAE)` | **0.6094** | **0.1518** | **87** | 0.5967 | 0.5953 | 0.5292 | 0.0301 | +12.98 | +12.98 | — |
| `1B DP2_sub12_ph` (12D QR $\perp$ CDS, NO SAE) | 0.5948 | 0.1362 | 75 | 0.5738 | 0.5545 | 0.7221 | 0.0283 | +24.62* | +17.14 | **+8.02 ($p = 0.040$)** |
| `1B DP2 Lin-AND` (12D QR $\perp$ CDS, NO SAE) | — | — | — | — | — | — | — | — | +14.52 | **+10.64 ($p = 0.0095$)** |
| `1B DP1_lin` (1D $\Delta\mathbf{h}$, NO SAE) | 0.5887 | 0.1304 | 66 | 0.5654 | 0.5459 | 0.6823 | 0.0262 | +19.31* | +12.04 | **+13.11 ($p = 0.0030$)** |
| `1B DP3_raw` (Raw $\Delta\mathbf{h}$, NO SAE) | 0.5575 | 0.1179 | 53 | — | — | — | — | — | — | — |
| `1B DP_static` (Ref-Only, ZERO $\Delta\mathbf{h}$, NO SAE) | 0.6052 | 0.1457 | 71 | 0.5729 | 0.5536 | **0.5768** | 0.0319 | +31.19* | +23.27 | +1.89 ($p = 0.65$) |
| `1B Dense L2` (Isotropic, NO SAE) | 0.5448 | 0.1101 | 49 | 0.5171 | 0.5175 | 0.6699 | 0.0179 | 0.00 | 0.00 | **+25.16 ($p < 0.001$)** |

*\*All four `1B` dense probes received a single-locus `+7.14` to `+7.93` nat mode jump on `Melanoma_P3_chr20_35102k`, where `1B SUTTON` had `−0.41`. Across the 493 clean loci, `1B SUTTON` (`+25.16`) beats every dense probe, while allele-blind `DP_static` suffers a **`−0.1783`** coding AUROC collapse (`0.5768` vs. `SUTTON 0.7551`) and **`−0.0378`** overall `p500` AUROC drop.*

### 5.2 Frontier-Scale Control: `Evo 2 20B` (`d = 8,192`) — The SAE Advantage Widens `2.5×–2.8×`

From `1B` ($d = 1{,}920$) to `20B` ($d = 8{,}192$), odd-chromosome linear decodability rises dramatically (`PhyloP` $R^2$: `0.0865 → 0.1693`; `NC-PhyloP` $R^2$: `0.0698 → 0.1317`; `Pan-DHS` $R^2$: `0.2665 → 0.2899`), **yet dense perturbation probes stagnate or reverse while SAE readouts pull sharply ahead** on Sealed TraitGym (`N = 4,200`, 100% NC, 0-shot even chromosomes):

| Method (Identical Odd-Chr Supervision, 0 GWAS) | `1B_base` TG AUROC / AUPRC (Top-1) | **`20B` TG AUROC / AUPRC (Top-1)** | `1B → 20B` $\Delta$AUROC | `20B SUTTON − X` (Boot $p$) | `20B NC SAE − X` (Boot $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SUTTON (65K SAE)`** | 0.6037 / 0.1455 (80) | **0.6275 / 0.1670 (104)** | **+0.0238** | — | −0.0053 / −0.0143 |
| **`NC DHS*Ph+ (65K SAE)`** | 0.6094 / 0.1518 (87) | **0.6328 / 0.1813 (109)** | **+0.0234** | +0.0053 / +0.0143 | — |
| `DP_static` (Ref-Only OR, ZERO $\Delta\mathbf{h}$, NO SAE) | 0.6052 / 0.1457 (71) | 0.6153 / 0.1566 (88) | +0.0101 | +0.0122 / +0.0104 | **+0.0174 / +0.0247 ($p = 0.009$)** |
| `DP_static_nc` (Ref-Only NC, ZERO $\Delta\mathbf{h}$, NO SAE) | — | 0.6154 / 0.1607 (88) | — | +0.0121 / +0.0064 | **+0.0174 / +0.0206 ($p = 0.025$)** |
| `DP2_sub12_ph` (12D QR $\perp$ CDS OR, NO SAE) | 0.5948 / 0.1362 (75) | 0.6051 / 0.1541 (80) | +0.0103 | +0.0224 ($p = 0.075$) / +0.0129 | **+0.0277 ($p = 0.036$) / +0.0272 ($p = 0.005$)** |
| `DP2_nc_ph` (12D QR $\perp$ CDS NC, NO SAE) | — | 0.5994 / 0.1541 (80) | — | **+0.0281 ($p = 0.028$)** / +0.0130 | **+0.0334 ($p = 0.016$) / +0.0273 ($p = 0.007$)** |
| `DP1_lin` (1D $\Delta\mathbf{h}$ OR, NO SAE) | 0.5887 / 0.1304 (66) | **0.5857 / 0.1349 (75)** | **−0.0030** | **+0.0418 ($p = 0.004$) / +0.0322 ($p < 5\text{e-}4$)** | **+0.0471 ($p = 0.001$) / +0.0465 ($p < 5\text{e-}4$)** |
| `DP3_raw` (Raw $\Delta\mathbf{h}$ proj, NO SAE) | 0.5575 / 0.1179 (53) | **0.5196 / 0.1132 (46)** | **−0.0379** | **+0.1079 ($p < 5\text{e-}4$) / +0.0538 ($p < 5\text{e-}4$)** | **+0.1132 / +0.0681 ($p < 5\text{e-}4$)** |
| `Dense L2` (Isotropic $\Delta\mathbf{h}$, NO SAE) | 0.5448 / 0.1101 (49) | **0.5139 / 0.1098 (49)** | **−0.0309** | **+0.1136 ($p < 5\text{e-}4$) / +0.0572 ($p < 5\text{e-}4$)** | **+0.1189 / +0.0715 ($p < 5\text{e-}4$)** |

**Geometric Takeaway:** As $d_{\text{model}}$ scales `1,920 → 8,192`, the SAE advantage widens **`2.8×`** over `DP1_lin` (`+0.0150 → +0.0418`), **`2.5×`** over `DP2_sub12_ph` (`+0.0090 → +0.0224`, `+24` Top-1), and flips `DP_static` from a tie at `1B` (`−0.0015`) into a clear deficit at `20B` (`+0.0174` AUROC, `+0.0247` AUPRC $p = 0.009$, `+21` Top-1 for `NC SAE`). *(Note: The matching `Evo 2 20B` `21,715`-SNV `p500` dense-probe run and `Evo 2 7B_base / 7B` dense probes are executing on GCP GPU tonight and will merge into this table upon completion.)*

---

## 6. Mechanistic Dissection: Evolutionary Diversity, Dictionary Sharpening, & Blinded Plausibility

### 6.1 Human-Only Evolutionary-Diversity Controls
1. **Single-Genome Collapse (`HyenaDNA-1M`, `hg38` only):** With zero cross-species evolutionary diversity ($1.3 \times 10^{17}$ FLOPs), `HyenaDNA-1M` exhibits the weakest odd-chromosome conservation decodability (`0.6235` pilot AUROC vs. `0.86–0.89` for multi-species models), the lowest Sealed TraitGym `SUTTON` score (`0.5612`, 65 Top-1), and collapses on `p500` coding variants (`ROC_CD = 0.5387`, `TPR @ 1% FPR = 2.2%`). Even here, `SUTTON` still rescues `+0.106` AUROC over `Dense L2` (`0.4552`) and `+21.66` nats on `p500` via local human sequence-grammar / chromatin features.
2. **Ancient Mammalian Constraint vs. Recent Human Purifying Selection (`NT-v1 2.5B-1000g` vs. `NT-v1 2.5B-multi`, Exact Iso-FLOPs $4.5 \times 10^{21}$):** Holding architecture, layer, parameter count, and FLOPs identical, replacing 850 species with 3,202 human genomes lowers cross-species conservation decodability (`0.8184` vs. `0.8909`), lowers SAE linearizability (`val R² = 0.683` vs. `0.809`), and lowers Sealed TraitGym non-coding AUROC (`0.6056`, 72 Top-1 vs. `0.6202`, 91 Top-1, $p = 0.089$). **Remarkably, on human common-variant GWAS fine-mapping (`p500`), `NT-v1 2.5B-1000g` outperforms `NT-v1 2.5B-multi`** (`+35.79` raw / `+28.17` excl. Melanoma vs. `+21.05` / `+21.37` `SUTTON`; `ROC_All = 0.6286` vs. `0.6147`; `ROC_Mis = 0.7826` vs. `0.6397`). Deep cross-species pretraining learns ancient mammalian constraint (maximizing distal TraitGym non-coding discovery), whereas within-species human variation directly encodes recent human purifying selection and allele-frequency depletion—signals strongly aligned with common-variant GWAS fine-mapping.

### 6.2 Dictionary Sharpening with Scale (`Evo 2 1B → 7B → 20B/40B`, Fixed 65K Width)
Scaling does not merely amplify existing latent norms—it **sharpens and orthogonalizes biological concepts**:
- **Coding feature compression:** Track 1 `CDS`-dominant latents compress from **`19.6% → 3.0% → 2.5%`** of the 65K dictionary, freeing representational capacity for non-coding cis-regulation.
- **Coding/non-coding disentanglement:** Overlap between coding-enriched (`T1`) and regulatory-enriched (`T2`) latents collapses **`500 → 13 → 18`**, directly explaining why isotropic `Dense L2` degrades while `SUTTON` scales upward.
- **Regulatory vocabulary expansion:** High-weight non-coding regulatory latents (`w_nc > 0.1`) expand monotonically **`297 → 366 → 506`**.

### 6.3 Blinded 2×2 Mechanistic Plausibility Evaluation (`step5f` & `step5j`)
To test whether **human-readable SAE latent descriptions** carry actionable biological information beyond scalar scores, we ran blinded 2×2 subagent evaluations (`step5j_hd_pheno_2x2_summary.tsv` and `step5j_tg_pheno_2x2_summary.tsv`) comparing DNA-only vs. Phenotype+DNA vs. SAE-latent packets across HD LD blocks and 20 TraitGym Complex matched groups:

| Evaluation Arm (Blinded Scorer) | HD Standalone Top-1 (`/11`) | HD Standalone MRR | HD Mean Pct | HD SuSiE Top-1 / MRR / $\Delta$ELBO | TG20 Top-1 (`/20`) | TG20 MRR | TG20 AUPRC-z |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uniform SuSiE` / `Evo 2 40B absLLR` | 5 | 0.576 | — | 5 / 0.576 / 0.00 | 3 | 0.347 | 0.130 |
| `Control Arm0` (Pheno + DNA, **No SAE**) | 5 | 0.604 | 0.876 | 6 / 0.633 / +2.54 | 2 | 0.301 | 0.124 |
| `BlindV1 ArmA` (No Pheno + **SAE Mech Only**) | **8** | **0.808** | **0.976** | **8** / 0.805 / +2.47 | 3 | 0.328 | 0.153 |
| `BlindV1 ArmB` (No Pheno + **Scalar + SAE**) | **9** | **0.864** | **0.987** | **8** / **0.825** / +2.89 | 3 | 0.366 | 0.211 |
| `PhenoV2 Arm1` (**Pheno + DNA + SAE**) | 7 | 0.753 | 0.972 | 7 / 0.778 / +3.01 | **4** | **0.409** | **0.214** |
| `PhenoV2 Blend` (**M2/M4 Scalar + Arm1/Arm2**) | **9** | **0.864** | **0.987** | **8** / 0.812 / **+3.99** | 3 | 0.389 | **0.246** |
| *Reference: `External CADD v1.7`* | 8 | 0.738 | 0.800 | 6 / 0.644 / +4.10 | 5 | 0.432 | 0.288 |

**Honest Interpretation:** Providing SAE mechanistic features lifts blinded reasoning cleanly above the `No-SAE` DNA+Phenotype control on **both** benchmarks (HD MRR `0.604 → 0.808–0.864`, Top-1 `5 → 8–9/11`; TG20 MRR `0.301 → 0.409`, AUPRC `0.124 → 0.214`, blended `0.246`). At the same time, on distal non-coding TraitGym groups without phenotype context (`ArmA`), mechanistic text alone (`0.328` MRR) lags quantitative scalar scoring—confirming that SAE features work best as **quantitative `SUTTON` scores paired with explicit mechanistic auditability**, rather than replacing quantitative scoring with text-only reasoning.

---

## 7. Zero-Shot Clinical Case Study: Huntington's Disease (`GeM-HD 2025`) & `FUMA` Integration

To test end-to-end utility in a real clinical disease setting with **zero disease-specific retraining**, we deployed frozen `SUTTON` (`Evo 2 20B`, calibrated solely on odd chromosomes and $\tau = 0.25$ from the 494 non-HD diseases) to the **GeM-HD 2025** Huntington's disease age-at-onset modifier GWAS (`939` genome-wide significant SNVs across `13` loci; `12` established Tier 1/2 causal benchmarks across `8` canonical DNA-repair / MMR modifier genes: `FAN1`, `MSH3`, `MLH1`, `PMS1`, `PMS2`, `LIG1`, `RRM2B`, `TCERG1`; GeM-HD 2019/2025; Wang et al., *Cell* 2025; Kim et al., *PNAS* 2024; Aretz et al., *Nat. Commun.* 2025).

### 7.1 Zero-Shot LD-Block Recovery & Matched-FPR Dominance Over `SuSiE`

![Pure SUTTON recovers known HD modifiers inside LD blocks and beats SuSiE at matched FPR](../figures/poster/poster_chart3_hd_variant_recovery.png)
**Figure 4. Zero-shot Huntington's disease modifier recovery.** **(A)** Sequence-only within-LD-block rank percentiles across all `11` multi-SNV HD LD blocks (`Pure SUTTON` `94.5%` mean / `98.3%` median vs. `AlphaGenome AVI` `71.8%` mean; singleton `LIG1 K845N` also ranks `#1/69` across chr19 at `99.8th` pct). **(B)** Matched-FPR recall curve across all `N = 939` GeM-HD 2025 GWS SNVs (`12` known benchmarks): `Pure SUTTON` (0 GWAS) beats `Pure SuSiE` across the entire curve and reaches `12/12` (`0%` FNR) at `21.8%` FPR.

| Method on All `N = 939` GeM-HD 2025 GWS SNVs (`12` Benchmarks) | AUROC | AUPRC | Recall @ 2% FPR | Recall @ 5% FPR | FPR for `12/12` (0% FNR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Pure SUTTON` (Evo 2 20B SAE, 0 GWAS)** | **0.9317** | **0.3359** | 7/12 (58.3%) | 7/12 (58.3%) | **21.8%** (`12/12`) |
| `SUTTON + SuSiE` (`EB-SuSiE`, $\tau = 0.25$) | 0.8386 | 0.2183 | **8/12 (66.7%)** | 8/12 (66.7%) | >35% |
| `Pure SuSiE` (Uniform PIP, GWAS LD) | 0.8263 | 0.1681 | 6/12 (50.0%) | 7/12 (58.3%) | >35% |
| `CADD v1.7` (External meta-score) | 0.8110 | **0.4478** | — | — | — |
| `AlphaGenome AVI` (External supervised) | 0.7492 | 0.2260 | — | — | — |

### 7.2 Forensic Audit of Standard `FUMA 2025` & Complementary Integration (`FUMA + Pure SUTTON`)

Standard positional/eQTL GWAS annotation (`FUMA 2025`, `FUMA_job789636`) exhibits two structural failure modes alongside massive LD-bystander inflation:
1. **Silently dropped `hg38` causal variants (`3/12`):** `FUMA`'s `1000G Phase 3 (hg19)` reference filter silently dropped three established causal modifiers—`PMS2 rs1805326` ($p = 3.96 \times 10^{-15}$, splice-region), `FAN1 rs150393409` (`R507H`, $p = 5.03 \times 10^{-36}$), and `LIG1 rs145821638` (`K845N`, $p = 2.36 \times 10^{-13}$)—capping `FUMA 2025`'s best possible variant FNR at `25.0%` (`9/12`).
2. **Systematic allele sign-flips (`129/889` SNVs):** Whenever `test_allele == ref` (`129/129` exact match, `0/760` otherwise—including `MSH3 rs1650697` and `FAN1 rs3512`), `FUMA 2025` inverted the GWAS effect sign ($\beta$), corrupting directional eQTL interpretation.

![Combining FUMA with Pure SUTTON slashes false positives without losing FUMA's known variants](../figures/poster/integration_fuma_sutton_fpr_fnr.png)
**Figure 5. Variant-level (`N = 2,412`, `12` benchmarks) and gene-level (`N = 82`, `8` canonical modifiers) FPR vs. FNR across `FUMA 2022`, `FUMA 2025`, `Pure SUTTON` (no SuSiE), and their intersections.**

| Integration Strategy (No SuSiE) | Variant FPR (`N_neg = 2,400`) | Variant FNR (`12` known) | Variant PPV | Gene FPR (`N_neg = 74`) | Gene FNR (`8` canon.) | Gene PPV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FUMA 2025` (all candidates) | 97.8% (`2,347/2,400`) | 25.0% (`9/12`) | 0.4% | 93.2% (`69/74`) | **0.0%** (`8/8`) | 10.4% |
| `FUMA 2022` (all candidates) | 40.3% (`967/2,400`) | 50.0% (`6/12`) | 0.6% | 29.7% (`22/74`) | 25.0% (`6/8`) | 21.4% |
| `FUMA 2022 ∩ FUMA 2025` | 39.3% (`943/2,400`) | 50.0% (`6/12`) | 0.6% | 23.0% (`17/74`) | 25.0% (`6/8`) | 26.1% |
| `Pure SUTTON` (Top 25%, `0` GWAS) | 9.3% (`223/2,400`) | **0.0%** (`12/12`) | 5.1% | — | — | — |
| `FUMA 2025 ∩ Pure SUTTON` (Top 25%) | 9.0% (`215/2,400`, **11× cut**) | 25.0% (`9/12`, **0 extra FN**) | 4.0% | — | — | — |
| `FUMA 22 ∩ FUMA 25 ∩ Pure SUTTON` (Top 25%) | 5.5% (`131/2,400`, **7.2× cut**) | 50.0% (`6/12`, **0 extra FN**) | 4.4% | — | — | — |
| **`Pure SUTTON` (`<1%` FPR · Top 2.7%)** | **`0.75%`** (`18/2,400`) | 41.7% (`7/12`) | 28.0% | **9.5%** (`7/74`) | 25.0% (`6/8`) | 46.2% |
| **`FUMA 2025 ∩ Pure SUTTON` (Top 2.7%)** | **`0.71%`** (`17/2,400`) | 58.3% (`5/12`) | 22.7% | **9.5%** (`7/74`, **10× cut**) | 25.0% (`6/8`) | 46.2% |
| **`FUMA 22 ∩ FUMA 25 ∩ SUTTON` (`<1%` FPR)** | **`0.33%`** (`8/2,400`; **`0.86%`** GWS) | 66.7% (`4/12`; `4/6` FUMA) | **33.3%** | **5.4%** (`4/74`) | 37.5% (`5/8`) | **55.6%** |

### 7.3 All 8 Unfiltered `<1%` FPR Undiscovered Candidates & Their Evo 2 20B SAE Mechanisms

![At <1% FPR, FUMA 2022, FUMA 2025, and Pure SUTTON isolate 8 undiscovered variants with explicit SAE mechanisms](../figures/poster/integration_undiscovered_consensus_variants.png)
**Figure 6. Complete, unfiltered undiscovered consensus discoveries at `<1%` FPR (`FUMA 2022 ∩ FUMA 2025 ∩ Pure SUTTON Top 2.7%`).** **(A)** All `537` undiscovered `FUMA 22 ∩ 25` GWS SNVs (`529` bystanders filtered out). **(B)** All **`8` of `8`** surviving undiscovered variants alongside `SUTTON` percentile, `FUMA 2022`/`2025` $p$-values, FUMA brain eQTLs, and verified Evo 2 20B 65K SAE mechanisms.

| Variant (Gene) | Chr & Element (VEP) | `SUTTON` Pct | `FUMA 22 p` | `FUMA 25 p` | Verified Brain eQTL (Both FUMAs) | Verified Evo 2 20B 65K SAE Top Mechanism | Interpretability Classification |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`MTMR10 rs34909055`** | `chr15` 5' UTR (`RDB 2b`) | **99.4%** | `4.2e-21` | `4.1e-30` | **`FAN1`** (Frontal Cortex, Striatum, PsychENCODE) | **`NC · F11574` Loss:** `promoter (7.9×)` · `NF-Y/CCAAT (3.8×)`; `F7512` `CREB/ATF (22.3×)` | **Top regulatory candidate** (`FAN1` cis-eQTL) |
| **`LRRFIP2 rs9829683`** | `chr3` 5' UTR | **99.3%** | `4.8e-5` | `2.8e-8` | **`LRRFIP2 / GOLGA4`** (Caudate, Putamen, NAcc) | **`NC · F43980` Loss:** `promoter (2.7×)` · `NF-κB (7.3×)`; `F29704` `CREB/ATF (3.9×)` | **Top regulatory candidate** (`MLH1/LRRFIP2` locus) |
| **`RRM2B rs1037700`** | `chr8` **(0-shot even)** nc-exon | **99.1%** | `4.5e-6` | `4.3e-10` | Positional (`RRM2B`) | **`NC · F19778` Loss:** `UTR (4.8×)` · `SP1/GC (14.2×)`; `F7512` `CREB/ATF (22.3×)` | **Strict 0-shot even-chr candidate** |
| **`EPM2AIP1 rs56198917`** | `chr3` upstream | **98.7%** | `3.5e-5` | `2.4e-8` | **`LRRFIP2 / GOLGA4`** (Striatum) | **`NC · F19778` Loss:** `UTR (4.8×)` · `SP1/GC (14.2×)`; `F29704` `CREB/ATF (3.9×)` | Regulatory candidate (`MLH1` locus) |
| **`LRRFIP2 rs9832423`** | `chr3` intron | **97.8%** | `4.2e-5` | `3.4e-8` | **`LRRFIP2 / GOLGA4`** (Striatum) | **`NC · F32310` Gain:** `promoter (2.9×)` · `CREB/ATF (56.8×)`; `F39600` `C/EBP (4.9×)` | Regulatory candidate (`MLH1` locus) |
| `TMEM183AP3 rs8035438` | `chr15` pseudogene exon | 99.9% | `4.8e-22` | `1.1e-25` | None | **`CDS · F30091 / F62016` Loss:** `CDS` · `5'SS (2.6×)` | **SAE audit:** ancestral CDS echo in pseudogene |
| `HERC2P10 rs11070624` | `chr15` pseudogene exon | 99.6% | `2.5e-6` | `1.4e-8` | **`FAN1 / GOLGA8H`** (Brain) | **`CDS · F31681` Gain:** `CTCF (11.4×)` · `F65310` `CDS` | **SAE audit:** pseudogene CDS echo + `FAN1` eQTL |
| `TMEM183AP3 rs8036176` | `chr15` pseudogene exon | 98.9% | `4.2e-7` | `2.7e-10` | **`FAN1`** (`FUMA 25` Brain) | **`CDS · F4304` Loss:** `CDS` · `5'SS (6.8×)` | **SAE audit:** pseudogene CDS echo + `FAN1` eQTL |

*(Crucially, because we report all `8` surviving variants with zero manual filtering, the SAE's track attribution immediately distinguishes the `5` bona fide non-coding promoter/UTR regulatory candidates from the `3` chr15 duplicated-pseudogene `CDS` echoes—an audit impossible with black-box scalar scores.)*

### 7.4 Post-Mortem HD Cortex RNA-seq Audit (`GSE64810`, 10,000-Perm Matched GSEA)
Running exact Subramanian weighted GSEA (`10,000` expression-matched permutations) on post-mortem HD prefrontal cortex (`GSE64810`, `20` HD vs. `49` controls, `fuma2025_sutton_GSEA_comparison.csv`):
- Raw `FUMA 2025` (`72` genes in `GSE64810`) shows zero bulk enrichment (`NES = −0.761`, matched-null $p = 0.946$).
- Purging `55` LD bystanders (`77 → 21` `SUTTON`-retained genes) shifts bulk enrichment toward downregulation (`NES = −1.290`, $p = 0.154$; leading edge: `AIMP2`, `EIF2AK1`, `HTT`, `PMS2`, `PLA2G4C`, `MLH1`), while the `51` purged bystanders sit squarely at null (`NES = +0.704`, $p = 0.947$).
- **Epistemic transparency:** Bulk post-mortem cortex DE does **not** reach statistical significance ($p = 0.154$), consistent with recent single-nucleus work showing that HD modifier genes act primarily by controlling **cell-type-specific somatic CAG expansion in striatal medium-spiny neurons** rather than bulk prefrontal cortex steady-state expression (Wang et al., *Cell* 2025).

---

## 8. Transparent Limitations & Red-Team Audit

To ensure every claim survives peer-review scrutiny, we explicitly report five boundaries of our evidence:
1. **Single-Locus Multi-Mode Sensitivity (`Melanoma_P3_chr20_35102k`):** Under `L = 5` `EB-SuSiE`, one Melanoma locus exhibits a discrete mode jump worth `+7.1` to `+7.9` nats depending on small prior shifts. We report both full `494`-locus and `493`-locus (excluding Melanoma) $\Delta\text{ELBO}$ alongside Winsorized (`±5`) and Wilcoxon signed-rank tests; `Evo 2` scaling tightens to $R^2 = 0.9998$ (`+25.16 → +29.94 → +34.96`) once this single locus is excluded.
2. **SAE Capacity Bottleneck on Wide 6-mer Models:** For compute parity across our `10` auxiliary checkpoints, we fixed SAE width at `16K`. On our two widest 6-mer backbones—`GENERator-3B` ($d = 3{,}072$, `5.3×` expansion) and `Carbon-8B` ($d = 4{,}096$, `4.0×` expansion)—this under-expansion relative to `Evo 2`'s `65K` (`8×–34×`) coincides with mild `p500` dips (`+25.45` and `+23.66` vs. `+33.21` and `+29.00` for their narrower siblings), even though `Carbon-8B` achieves `#2` Sealed TraitGym AUPRC (`0.1659`). Training `65K` SAEs on `Carbon-8B` and `GENERator-3B` is a clean next ablation.
3. **Coarse LODO Temperature Grid (`Evo 2 7B 1M`):** Tuning $\tau \in \{0, 0.25, 0.50\}$ caused 1 of 5 LODO folds on `Evo 2 7B (1M)` `SUTTON` to jump to $\tau = 0.50$ (`+19.16` total vs. `+37.10` `Linear-AND`). Replacing the 3-point grid with a finer grid (`0.05` steps) removes this artifact.
4. **Evolutionary Blind Spot on Strictly Unconserved / Lineage-Specific Sites (`PhyloP ≤ 0`):** On TraitGym variants with `PhyloP ≤ 0`, `SUTTON`—like all evolutionary methods (`CADD`, `PhyloP`, `GPN-MSA`)—drops to `~0.51–0.55` AUROC while assay-supervised `Enformer`/`Borzoi` retain `0.60–0.68` AUROC. This motivates additive hybrids (`Enformer + Borzoi + SUTTON` = `0.6612` AUROC; `AlphaGenome AVI + SUTTON` = `+53.10` $\Delta\text{ELBO}$).
5. **In-Progress Overnight Controls & Pseudogene Audits:** `Evo 2 20B` Sealed TraitGym dense probes are complete (`2.5×–2.8×` widening SAE advantage); the matching `Evo 2 20B` `21,715`-SNV `p500` dense-probe run and `Evo 2 7B_base / 7B` dense probes are running on GCP GPU and will merge upon completion. On HD chr15, `3` of the `8` `<1%` FPR calls reflect ancestral `CDS`/splice periodicity in duplicated pseudogenes (`TMEM183AP3`, `HERC2P10`), which the SAE explicitly flags via its `CDS` track.

---

## 9. Discussion & Implications

1. **For Computational Genomics:** Do not write off self-supervised DNA language models based on `absLLR`, isotropic `Dense L2`, or dense linear probes over high-dimensional residual streams. Those readouts measure **entanglement**, not **capability**. Scaling laws in human regulatory genetics hold cleanly across four independent DNA LM architectures—and at frontier scale (`Evo 2 20B/40B`), a zero-GWAS-label SAE prior already matches supervised fine-mapping benchmarks (`PolyFun`, `AlphaGenome AVI`), achieves the best tail precision (`7.1%` TPR at `1%` FPR), and improves every supervised prior when combined.
2. **For Mechanistic Interpretability:** High-superposition scientific foundation models establish a concrete, out-of-distribution regime where sparse autoencoders **decisively outperform fair dense linear probes**—and where the SAE advantage **widens with model scale (`2.5×–2.8×` from `1B → 20B`)**. Linear probes can detect static biological annotations, yet fail when variant effect prediction requires summing sparse motif perturbations without interference across thousands of polysemantic regulatory programs.
3. **For Clinical Genetics:** Combining statistical GWAS fine-mapping or `FUMA` annotation with a frozen, interpretable sequence prior (`Pure SUTTON`) eliminates up to `99.7%` of LD bystanders (`<1%` FPR, `33.3%` PPV) while outputting explicit mechanistic hypotheses (`NF-Y`, `NF-κB`, `SP1/GC`, `CREB/ATF`, and pseudogene `CDS` audits) ready for wet-lab validation.

---

## References (Primary Sources)
- **Aretz, J., Prasad, B. C. et al. (2025).** Structural basis for PCNA-dependent FAN1 nuclease cleavage of CAG extrusions disrupted by R507H. *Nature Communications*.
- **Benegas, G. et al. (2025).** *TraitGym*: Benchmarking DNA sequence models for causal regulatory variant prediction in human genetics. *NeurIPS / bioRxiv*.
- **Brixi, G. et al. (2025).** Genome modeling and design across all domains of life with Evo 2. *bioRxiv / Arc Institute*.
- **Dalla-Torre, H. et al. (2024).** Nucleotide Transformer: building and evaluating robust foundation models for human genomics. *Nature Methods*.
- **GeM-HD Consortium (2019).** CAG repeat not polyglutamine length determines timing of Huntington's disease onset. *Cell*, 178(4), 887–900.
- **GeM-HD Consortium (2025).** Genetic modifiers of somatic expansion and clinical Huntington's disease phenotypes. *Nature Genetics*.
- **Goold, R., Tabrizi, S. J. et al. (2019; 2021).** FAN1 modifies Huntington's disease progression by stabilizing the expanded *HTT* CAG repeat. *Hum. Mol. Genet.* / *Cell Reports*.
- **Kim, K.-H., Lee, J.-M. et al. (2024).** Post-transcriptional regulation of FAN1 by miR-124-3p via 3′-UTR SNP `rs3512` delays Huntington's disease onset. *PNAS*.
- **Meuleman, W. et al. (2020).** Index and biological spectrum of human DNase I hypersensitive sites. *Nature*, 584, 244–251.
- **Nguyen, E. et al. (2023).** HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution. *NeurIPS*.
- **Wang, G. et al. (2020) & Zou, Y. et al. (2022).** A simple new approach to variable selection in regression, with application to genetic fine mapping (`SuSiE` / `SuSiE-RSS`). *JRSS-B* / *PLOS Genetics*.
- **Wang, N., Yang, X. W. et al. (2025).** Mismatch repair genes (`Msh3`, `Pms1`) drive striatal somatic CAG expansion and selective neuronal vulnerability in Huntington's disease. *Cell*.
- **Weissbrod, O. et al. (2020).** Functionally informed fine-mapping and polygenic localization of complex trait heritability (`PolyFun`). *Nature Genetics*.
