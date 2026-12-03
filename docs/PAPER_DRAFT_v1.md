# Sparse Autoencoders Reveal Hidden Regulatory Scaling in Genomic Language Models

*Manuscript Draft v8 · December 3, 2026*  
*Code, frozen SAE weights, and full benchmark tables: [github.com/williamklett/sutton-dna-scaling](https://github.com/williamklett/sutton-dna-scaling)*

---

## Abstract

Scaling genomic language models (gLMs) has not reliably improved variant interpretation in complex human genetics: while large gLMs score coding variants and promoters accurately, performance collapses in distal enhancers and fails to improve with scale. Here we show that this collapse is largely a readout artifact. Decomposing frozen mid-layer activations with sparse autoencoders (SAEs) across 16 DNA language models—14 multi-species checkpoints spanning four architectures and four orders of magnitude in pretraining compute ($9\times 10^{19}$–$2.2\times 10^{24}$ FLOPs), plus two human-only controls—improves all 16 models on non-coding GWAS variants (TraitGym) and restores log-linear compute scaling on distal human enhancers ($R^2 = 0.65$, $p = 4.9\times 10^{-4}$) without GWAS supervision. Mechanistically, decoder singular-value decomposition refutes a simple coding-versus-enhancer rank difference; instead, distal enhancer perturbations are masked in dense space by background shifts, sign cancellation, and transition/transversion chemistry. Identically supervised dense linear and nonlinear MLP probes match SAEs on coding loci (`45` loci) yet stall or degrade from `Evo 2 1B` to `Evo 2 40B` (block 19; `~20B` active parameters) across `449` non-coding disease loci, whereas sparse decomposition doubles non-coding fine-mapping gain (`+9.2` to `+19.5` nats) and beats all `14/14` MLP variants. Our single-sequence readout, **SUTTON** (gated solely via odd-chromosome conservation and chromatin annotations), outperforms direct lookup of its calibration annotations (`+45.1` vs. `+26.2` nats), matches `AlphaGenome` (`+41.6`) and `PolyFun` (`+41.1`) while exceeding `GPN-Star` (`p ≤ 0.031`) across `494` tight-LD disease loci, and powers a three-way ensemble (`AlphaGenome + GPN-Star-M447 + SUTTON`) reaching `+62.7` nats (`p = 0.0011` over `AlphaGenome + GPN-Star`).

### Three Main Contributions
1. **Hidden regulatory scaling:** Self-supervised multi-species pretraining encodes distal human enhancer biology whose signal grows monotonically with pretraining compute across architectures once extracted via sparse feature decomposition.
2. **Mechanistic diagnosis of dense readout failure:** Distal enhancer perturbations are obscured in dense hidden states by non-regulatory background shifts (`>93%` of active latent shifts), linear sign cancellation, and base-substitution (`Ti/Tv`) variance—explaining why standard readouts and dense linear/MLP probes scale on exons and promoters while stalling or collapsing on distal enhancers and non-coding GWAS fine-mapping.
3. **Practical single-sequence fine-mapping readout (`SUTTON`):** Operating purely on single DNA sequences at inference with zero GWAS labels, `SUTTON` matches supervised fine-mapping priors across `494` tight-LD disease loci, exceeds direct lookup of its odd-chromosome calibration tracks, and adds significant orthogonal signal on top of `AlphaGenome`, `PolyFun`, and `GPN-Star`.

---

## 1. Introduction

### 1.1 Genomic Language Models and Scaling Laws

In natural language processing, predictable power-law relationships between pretraining compute ($C \approx 6ND$), parameter count, and downstream accuracy shifted modeling from task-specific feature engineering to general-purpose foundation models (Kaplan et al., 2020; Hoffmann et al., 2022; Sutton, 2019). Protein language models exhibited a parallel transition: self-supervised models scaled to billions of parameters capture evolutionary, structural, and mutational constraints directly from unaligned amino-acid sequences (Lin et al., 2023).

Single-strand genomic language models (gLMs) extend this paradigm to raw DNA across the tree of life, spanning masked $k$-mer encoders (`Nucleotide Transformer`, Dalla-Torre et al., 2024; `GPN`, Benegas et al., 2023), bidirectional state-space models (`Caduceus`, Schiff et al., 2024), long-context single-nucleotide convolutional and hybrid models (`HyenaDNA`, Nguyen et al., 2023; `Evo 1`, Nguyen et al., 2024; `Evo 2`, Brixi et al., 2025), and causal 6-mer transformers (`GENERator`, Wu et al., 2025; `Carbon`, HuggingFaceBio, 2026). Their architectural simplicity raises a central question for computational genomics: does compute scaling on unlabeled DNA induce regulatory representations strong enough to advance complex-trait human genetics?

### 1.2 Performance on Complex Regulatory Tasks

Recent benchmarks have largely answered no. While large gLMs perform strongly on protein-coding variants, canonical splice junctions, and gene-proximal promoters, performance drops sharply on **distal non-coding regulatory variants (enhancers)**—which account for `~76%` of complex-trait variants in TraitGym and `90.9%` of the prospective GWAS loci studied here—and scaling compute by orders of magnitude appears to help little:

- **GPN-Star** (Ye et al., *Nature*, 2026): *"However, gLMs based on standard language modelling frameworks still underperform compared with much simpler classical phylogenetic models on certain variant interpretation tasks—particularly in complex eukaryotic genomes such as in humans and in distal regulatory elements such as enhancers—even with massive model sizes."*
- **TraitGym** (Benegas, Eraslan, & Song, 2025): *"Distal non-exonic variants (potential enhancers) comprise a small proportion (10%) in the Mendelian traits dataset but the vast majority (76%) in the complex traits dataset... On distal non-exonic (enhancer-like) regions, however, scaling Evo2 does not seem to help much."*
- **Tang & Koo** (*Genome Biology*, 2025): *"Notably, GPN and HyenaDNA are also significantly smaller in parameter size than other gLMs, suggesting that simply scaling model size may only incrementally improve performance in regulatory genomics."*
- **BEND** (Marin et al., *ICLR*, 2024) and **DART-Eval** (Patel et al., *NeurIPS*, 2024): *"However, no LM consistently outperforms all others, and reasoning over very long contexts, as e.g. required for finding enhancers, is still challenging."* *(A parallel gap in distal enhancers has been documented for supervised sequence-to-function expression models; Karollus, Mauermeier, & Gagneur, 2023; Sasse et al., 2023; Huang et al., 2023.)*

Auditing official `songlab/TraitGym` predictions on held-out even-chromosome complex-trait enhancers (`dELS + pELS`, `N = 1,500`) confirms this pattern: `Evo 2 40B` raw log-likelihood ratios (`LLR 0.490`, `absLLR 0.473`) sit below chance (`0.500`), `Evo 2` dense Euclidean shift (`Dense L2`) drops from `0.537` (`1B`) to `0.499` (`20B`), and even TraitGym's GWAS-supervised linear classifier (`Sup. LogReg`) degrades from `Evo 2 7B` (`0.591`) to `Evo 2 40B` (`0.559`) on overall TraitGym AUROC.

### 1.3 Explanations in the Literature—and the Unexamined Readout Bottleneck

Six primary explanations have been proposed for this failure, nearly all attributing it to pretraining rather than readout:

1. **Functional data sparsity and curation bias** (Benegas et al., 2025b; Patel et al., 2024; Tang & Koo, 2025): Exons and promoters occupy rigid local grammars and were up-weighted in Evo 2's pretraining mix, whereas distal enhancers make up a sparse, dispersed fraction of vertebrate genomes.
2. **Repetitive DNA dominating pretraining loss and tokenization** (Benegas et al., 2025c; Tang & Koo, 2025): Roughly half of the human genome consists of repeats, absorbing capacity under token prediction and splitting short TF motifs across $k$-mer boundaries.
3. **Absence of explicit multi-species alignments** (Benegas et al., 2025a; Ye et al., 2026): Because enhancer motifs undergo faster turnover than coding triplets, single-sequence models were thought unable to match alignment-based models (`GPN-MSA`, `GPN-Star`) that directly inspect 100–447 aligned species.
4. **Mutational bias in raw likelihood ratios** (Ye et al., 2026; Benegas et al., 2025b): Uncalibrated `LLR` conflates neutral mutation-rate variation (CpG mutability, transition/transversion chemistry, GC composition) with purifying selection.
5. **Context length and 3D chromatin looping** (Marin et al., 2024; Karollus et al., 2023): Distal enhancers act across tens to hundreds of kilobases, exceeding short receptive fields.
6. **Cell-type and epigenetic specificity** (Patel et al., 2024; Mostafavi et al., 2023): Raw DNA contains no cellular state, favoring multi-assay supervised sequence-to-function models (`Enformer`, Avsec et al., 2021; `Borzoi`, Linder et al., 2025; `AlphaGenome`, Avsec et al., 2025).

Across all of these evaluations, however, variant effects were extracted using only three readout families: output-head likelihood ratios (`LLR` / `absLLR`), unweighted dense embedding norms (`Dense L2`, cosine distance), or linear classifiers on dense representations.

### 1.4 Statement of Our Finding

We show that the apparent collapse of gLMs on human disease enhancers is largely a **readout artifact**. Without updating any pretrained gLM weights, decomposing a frozen mid-layer residual stream with a sparse autoencoder (SAE)—followed by odd-chromosome regulatory feature masking, unsigned perturbation aggregation, and background-shift normalization—uncovers distal enhancer representations that scale monotonically with pretraining compute across four architectures (`14` multi-species models; TraitGym Enhancers $R^2 = 0.65$, $p = 4.9\times 10^{-4}$; `494`-locus fine-mapping $\Delta\text{ELBO}$ $R^2 = 0.57$, $p = 1.9\times 10^{-3}$, and $R^2 = 0.82$, $p = 9.2\times 10^{-6}$ excluding one multi-mode locus). On `Evo 2 40B` (block 19; `~20B` active parameters), our two-track SAE readout **SUTTON** (named in homage to Sutton, 2019) lifts TraitGym Complex enhancers from `0.499` (`Dense L2`) to `0.683`, beats direct lookup of its own calibration annotations on every metric, matches `AlphaGenome` and `PolyFun` across `494` tight-LD disease loci (`+45.1` nats), and drives a three-way ensemble (`AlphaGenome + GPN-Star-M447 + SUTTON`) to `+62.7` nats (`p = 0.0011` over `AlphaGenome + GPN-Star`).

---

## 2. SAE Readout Architecture and Where the Signal Gets Lost

### 2.1 Unsupervised SAE Training and Odd-Chromosome Feature Profiling

Sparse autoencoders have recently been used to inspect features in protein language models (`InterPLM`, Simon & Zou, 2025) and single `Evo 2 7B` checkpoints (Brixi et al., 2025), while text-LLM interpretability work has debated whether SAEs improve downstream probing over dense baselines (Bricken et al., 2023; Gao et al., 2024; Smith & Nanda, 2025; Kantamneni et al., 2025). Here we apply an identical, strictly **odd-chromosome (`chr1, 3, …, 21`)** SAE training and feature-profiling pipeline to all 16 checkpoints, with **zero GWAS, disease, eQTL, or MPRA labels** and **zero even-chromosome DNA** seen prior to evaluation (Methods):

1. **Frozen mid-layer extraction:** For each checkpoint, we select the mid-layer maximizing odd-chromosome linear `PhyloP` AUROC on a balanced reference panel. For the largest checkpoint (`Evo 2 40B`, pretraining compute $2.23\times 10^{24}$ FLOPs), we extract activations at mid-layer `block 19` of the 50-layer trunk (`~20B` active parameters, $d = 8{,}192$; denoted `Evo 2 20B*` / `Evo 2 40B/20B` throughout, plotted at the parent `40B` pretraining compute that produced those weights).
2. **Unsupervised `BatchTopK` SAE training:** We train a `BatchTopK` SAE (Bussmann, Leask, & Nanda, 2024; $k = 64$, dictionary width $F = 65{,}536$ for `Evo 2` models and $F = 16{,}384$ for smaller/auxiliary models) on `61M bp` of RepeatMasker-balanced odd-chromosome `GRCh38` DNA. No biological labels enter SAE training.
3. **Odd-chromosome feature profiling:** Passing two odd-chromosome panels through the frozen gLM + SAE assigns each latent $j \in \{1, \dots, F\}$:
   - Empirical-Bayes mammalian conservation $\text{ph\_eb}_j$ (`PhyloP-447way`; Sullivan et al., 2023; Kuderna et al., 2024) and fold-enrichment $\text{enr}_{j,s}$ across 8 `GENCODE v44` / `ENCODE cCRE` sequence strata on `1.02M` balanced odd-chromosome tokens;
   - Chromatin accessibility enrichment $w^{\text{dhs}}_j = \max\!\left(\ln\frac{\bar{z}^{\text{DHS}}_j + 0.02}{\bar{z}^{\text{bg}}_j + 0.02}, 0\right)$ from binary peak membership across `10,000` odd-chromosome ENCODE/Meuleman organ DNase I hypersensitive summits (`10` organs; Meuleman et al., 2020) vs. `2,000` closed-chromatin controls.

At inference time on held-out even chromosomes, **SUTTON is 100% single-sequence**: it takes only the reference and alternate DNA windows (`±64 bp`), with zero multi-species alignment, conservation, or epigenomic lookups.

### 2.2 Signal Masking, Sign Cancellation, and Background Normalization

Why do `LLR`, `Dense L2`, and dense linear probes succeed on coding exons and promoters yet collapse on distal enhancers?

#### Falsifying the Higher-Rank Enhancer Hypothesis
A natural hypothesis is that enhancers span a higher-rank subspace in hidden space than coding sequences. Direct singular-value decomposition of the unit-normalized `Evo 2 20B*` SAE decoder $\mathbf{W}_{\text{dec}} \in \mathbb{R}^{65{,}536 \times 8{,}192}$ across strictly size-matched sets ($n = 300$) of the purest conserved ($\text{ph\_eb} \ge 0.30$) stratum-dominant latents refutes this:

| Conserved SAE Feature Set (`Evo 2 20B*`, matched $n = 300$) | Participation Ratio (Eff. Rank) | 90% Variance Rank | Mean Pairwise Cosine | Total Conserved Features (`frac ≥ 40%`) |
| :--- | :---: | :---: | :---: | :---: |
| **CDS (coding)** | **249.4** | 244 | `+0.0052` | `1,208` (`PR_full = 733.1`) |
| **Promoter** | **258.1** | 246 | `+0.0038` | `260` (`PR_full = 226.9`) |
| **Enhancer** | **220.0** | 237 | `+0.0072` | `95` (`PR_full = 90.3`) |
| *Random active latents (null)* | *278.1* | *254* | *`+0.0009`* | *`39,019`* |

All three feature classes span `220–258` nearly orthogonal effective dimensions per 300 features. Enhancers are not higher-rank than coding regions; the failure occurs during variant perturbation (`Δh`) readout.

#### Experiment 1: Six-Step Mechanistic Ablation and Direct Annotation Controls (`Evo 2 20B*`)
Tracing the exact path from `Dense L2` (`0.499`) to `SUTTON` (`0.683`) on held-out TraitGym Complex enhancers (`dELS + pELS`, `N = 1,500`) isolates every component, alongside both the allele-blind **Reference-only SAE** and **direct even-chromosome lookups** of the exact calibration annotations:

| Step / Control | Readout Mechanism (`Evo 2 20B*` or Direct Even-Chr Annotation) | Enhancers (`1,500`) AUROC (AUPRC) | Step $\Delta$ | Promoters (`130`) | Intron+Interg (`1,930`) | ALL (`4,200`) | `AUROC → is_tv` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `Dense L2` ($\lVert\mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}\rVert_2$, no SAE) | **0.499** (`0.102`) | — | 0.759 | 0.523 | 0.514 | **0.761** |
| **1** | Sparsity alone: unweighted SAE $L_1$ shift ($u$) across all 65,536 latents | **0.444** | `−0.055` | 0.700 | 0.516 | 0.489 | 0.656 |
| **2** | Linear conservation probe inside SAE ($\lvert\boldsymbol{\alpha}\cdot\Delta\mathbf{z}\rvert$) | **0.553** | `+0.054` | 0.677 | 0.493 | 0.531 | 0.528 |
| **3** | Hard sparse masking (signed): retain only `1,422` conserved NC latents | **0.585** | `+0.032` | 0.740 | 0.585 | 0.579 | 0.578 |
| **4** | Unsigned `loss + gain` aggregation (**`SAE-Mag`**): $\sum_{j\in S} w_j(\lvert\Delta z_j^{\text{loss}}\rvert + \lvert\Delta z_j^{\text{gain}}\rvert)$ | **0.629** | **`+0.044`** | **0.803** | 0.575 | 0.594 | 0.627 |
| **5** | Background-shift normalization: $S_{\text{nc}} / (u + m_{\text{odd}})$ | **0.668** | **`+0.039`** | 0.777 | 0.583 | 0.614 | **0.563** |
| **6** | **Full `SUTTON`** (+ odd-chr binary DHS enrichment weight) | **0.683** (**`0.228`**) | `+0.015` | **0.776** | **0.611** | **0.628** | **0.541** |
| *Ctrl A* | *`Ref-only SAE` (exact `SUTTON` weights on reference DNA; zero Alt)* | *0.656 (`0.208`)* | *`−0.028` ($p=0.004$)* | *0.649 ($p=0.036$)* | *0.607* | *0.617 ($p=0.032$)* | *0.536* |
| *Ctrl B* | *`Direct PhyloP+ × DHS_bin` (exact even-chr annotation product)* | *0.641 (`0.255`)* | *`−0.042`* | *0.615* | *0.579* | *0.604* | *—* |
| *Ctrl C* | *`Direct PhyloP+ × log(DHS_sig)` (continuous DHS intensity)* | *0.646 (`0.280`)* | *`−0.037`* | *0.617* | *0.580* | *0.605* | *—* |
| *Ctrl D* | *`Direct Binary Meuleman DHS` (exact DHS format used in profiling)* | *0.559 (`0.112`)* | *`−0.124`* | *0.543* | *0.610* | *0.574* | *—* |
| *Ctrl E* | *`Direct PhyloP-447` (even-chr 447-mammal MSA lookup)* | *0.660 (`0.278`)* | *`−0.023`* | *0.650* | *0.581* | *0.606* | *—* |

Four mechanistic findings emerge directly from this table:
1. **Sparsity enables surgical masking (`0.499 → 0.444 → 0.585`):** Across a `±64 bp` window around an enhancer SNP, a median of `2,247` SAE latents change; `>93%` (`~2,095`) reflect non-regulatory background, repeat, or chemical shifts that swamp the `~152` conserved regulatory latents. Even a pure binary `{0, 1}` mask over those `1,422` conserved non-coding latents—without continuous PhyloP weights—reaches `0.604` raw and `0.655` normalized.
2. **Unsigned aggregation breaks linear sign cancellation (`0.585 → 0.629`):** Summing feature losses and gains unsigned prevents opposing motif disruptions from canceling, adding `+0.044` on enhancers and `+0.063` on promoters—an operation unavailable to any linear projection $\mathbf{w}\cdot\Delta\mathbf{h}$.
3. **Background-shift normalization removes base-chemistry (`Ti/Tv`) scale noise (`0.629 → 0.668 → 0.683`):** `Dense L2` tracks transversions at AUROC `0.74–0.81` across all four benchmarks. Dividing regulatory sparse shift by total sparse shift ($u + m_{\text{odd}}$) reduces `AUROC → is_tv` from `0.761` (`Dense L2`) and `0.627` (unnormalized SAE) to `0.541` (`SUTTON`). This also predicts a clear task boundary: normalizing by total shift $u$ is optimal for genome-wide GWAS classification (separating regulatory from neutral variants across heterogeneous genomic backgrounds), whereas **unnormalized regulatory shift magnitude (`SAE-Mag`, Step 4)** is expected to be better matched to within-element saturation-mutagenesis assays (such as CAGI5 MPRA) where every variant lies inside a pre-selected active tile and total perturbation amplitude carries the continuous effect size `|log2FC|`. We test both heads directly across all four benchmarks in Section 3.2.
4. **Perturbation signal exceeds static position and direct annotation lookup:** Adding the alternate-allele perturbation lifts `SUTTON` over its own reference-only SAE by `+0.028` on enhancers (`p = 0.004`, distal `dELS` `+0.029`, `p = 0.009`), `+0.127` on promoters (`p = 0.036`), and `+0.011` overall (`p = 0.032`). Likewise, `SUTTON` exceeds direct even-chromosome lookup of `PhyloP-447`, binary `Meuleman DHS`, and `PhyloP+ × DHS` in AUROC across every TraitGym stratum (only `PhyloP-447`'s extreme upper tail yields higher enhancer AUPRC `0.278` vs. `0.228`, while collapsing on fine-mapping in Section 4.1).

#### Experiment 2: Identically Supervised Linear and Nonlinear MLP Dense Probe Controls (`Evo 2 1B → 20B*`)
To test whether dense probes trained with the **exact same frozen layer, identical odd-chromosome labels (`PhyloP-447`, 8 strata, `Pan-DHS`, 10-organ DHS), and matched background-shift normalization** can match SAEs, we evaluated both linear probes (`Linear 1D Δh`, `Linear 12D ⊥ CDS Δh`, `Linear Static Ref-only`) and two steelmanned nonlinear MLP architectures (`MLP-2048` and skip-connected `Residual-MLP-1024`, tuned on odd-chromosome validation where both beat closed-form Ridge: `Residual-MLP-1024` `PhyloP` $R^2 = 0.1822$ vs. Ridge `0.1693`, `NC-PhyloP` `0.1560` vs. `0.1317`, `Pan-DHS` `0.3003` vs. `0.2899`; Methods) across `Evo 2 1B` ($d = 1{,}920$) and `Evo 2 20B*` ($d = 8{,}192$).

![Linear and nonlinear dense probes match SAEs on coding exons—but stall or collapse on non-coding GWAS](../figures/poster/fig_dense_probe_interference_20b.png)
**Figure 2. Identically supervised odd-chromosome linear and nonlinear MLP dense probes vs. `SUTTON (65K SAE)` from `Evo 2 1B` to `Evo 2 20B*` across `494` prospective tight-LD disease loci.** **(A) `449` Non-Coding Disease Loci (`90.9%`):** `SUTTON` doubles from `1B` to `20B*` (`+9.2` to `+19.5` nats), whereas static nonlinear MLPs stall (`MLP-2048 Static`: `+11.5` to `+14.2`, `p = 0.069`; `Res-MLP Static`: `+11.6` to `+11.7`, `p = 0.011`), perturbation MLPs lag or collapse (`MLP-2048 Δout`: `+8.7`, `p = 6\times 10^{-4}`), and linear perturbation probes turn negative (`Linear 1D Δh`: `+1.9` to `−3.6`, `p < 10^{-4}`). **(B) `45` Coding Disease Loci (`9.1%` · Positive Control):** Every linear and nonlinear dense probe scales cleanly (`+13–22` to `+22–28` nats) and matches or exceeds `SUTTON` (`+22.9`).

| Readout (`Evo 2 1B → 20B*`, Identical Odd-Chr Labels + Norm.) | TG Prom (`130`) | TG Enh (`1,500`) | TG ALL (`4,200`) | Fine-Map `449` NC $\Delta\text{ELBO}$ | Fine-Map `45` CD $\Delta\text{ELBO}$ | `20B* SUTTON − X` (`449` NC Boot $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SUTTON (65K SAE)`** | `0.669 →` **0.776** | `0.648 →` **0.683** | `0.604 →` **0.628** | `+9.2 →` **+19.5** | `+15.6 →` +22.9 | — |
| `MLP-2048 Static` *(Ref-only, zero Alt)* | `0.681 →` 0.642 | `0.647 →` 0.659 | `0.612 →` 0.619 | `+11.5 →` +14.2 | `+21.1 →` +22.2 | `+5.34` (`p = 0.069`) |
| `Residual-MLP-1024 Static` *(Ref-only)* | `0.667 →` 0.661 | `0.647 →` 0.661 | `0.612 →` 0.624 | `+11.6 →` **+11.7** | `+20.3 →` +23.1 | **`+7.82` (`p = 0.011`)** |
| `Residual-MLP-1024 Product Δ` *(best perturb MLP)* | `0.671 →` 0.725 | `0.655 →` 0.665 | `0.614 →` **0.628** | `+3.7 →` +12.8 | `+9.6 →` +23.1 | `+6.70` (`p = 0.083`) |
| `MLP-2048 Hidden Δ (PhyloP-wt)` | `0.684 →` 0.734 | `0.640 →` 0.647 | `0.605 →` 0.613 | `+5.0 →` +12.2 | `+14.3 →` +22.0 | **`+7.34` (`p = 0.028`)** |
| `MLP-2048 Output Δ` *(pure Ref–Alt)* | `0.696 →` 0.700 | `0.634 →` 0.642 | `0.602 →` 0.610 | `−1.8 →` +8.7 | `+12.7 →` +23.3 | **`+10.80` (`p = 6\times 10^{-4}`)** |
| `Residual-MLP-1024 Output Δ` *(pure Ref–Alt)* | `0.702 →` 0.747 | `0.638 →` 0.649 | `0.600 →` 0.618 | `+5.4 →` +6.7 | `+13.5 →` +24.0 | **`+12.82` (`p = 2\times 10^{-4}`)** |
| `MLP-2048 Product Δ` | `0.654 →` 0.684 | `0.640 →` 0.663 | `0.605 →` 0.623 | `+4.6 →` **−3.3** | `+10.0 →` **+28.2** | **`+22.78` (`p < 10^{-4}`)** |
| `Linear Static` *(Ref-only)* | `0.640 →` 0.626 | `0.631 →` 0.650 | `0.605 →` 0.615 | `+9.0 →` +9.4 | `+22.2 →` +24.0 | **`+10.11` (`p = 0.0026`)** |
| `Linear 12D (⊥ CDS Δh)` | `0.654 →` 0.700 | `0.616 →` 0.631 | `0.595 →` 0.605 | `+5.3 →` **+3.4** | `+19.3 →` +24.2 | **`+16.07` (`p = 2\times 10^{-4}`)** |
| `Linear 1D (Δh)` | `0.613 →` 0.648 | `0.609 →` 0.606 | `0.589 →` **0.586** | `+1.9 →` **−3.6** | `+17.4 →` +23.3 | **`+23.09` (`p < 10^{-4}`)** |
| `Linear 1D PhyloP (Δh)` | `0.623 →` **0.810** | `0.578 →` 0.580 | `0.562 →` 0.550 | `0.0 →` **−8.1** | `→` +16.4 | **`+27.62` (`p < 10^{-4}`)** |
| `Dense L2` *(isotropic Δh, no probe)* | `0.641 →` 0.759 | `0.537 →` **0.499** | `0.545 →` **0.514** | `0.0 →` **0.0** | `0.0 →` 0.0 | **`+19.49` (`p = 0.0034`)** |

This experiment separates the roles of **nonlinearity** and **sparsity** sharply:
1. **Nonlinearity rescues static positional decoding—not non-coding perturbation scaling:** Nonlinear MLPs reverse the linear dense collapse on overall TraitGym (`Residual-MLP-1024 Product Δ` ties `SUTTON` at `0.628` vs. `0.628`, `p = 0.88`) and tie `SUTTON` on `494`-locus fine-mapping at `1B` (`+11.5–11.6` vs. `+9.2` NC). Yet on TraitGym enhancers, `Ref`-only `Residual-MLP-1024 Static` (`0.661`) accounts for almost the entire MLP score (`+0.004` from `Alt` perturbation, vs. `+0.028` for `SUTTON`, `p = 0.004`), and `SUTTON` scales `3×` steeper on enhancers from `1B → 20B*` (`+0.035` vs. `+0.010–0.012`), outperforming all `14/14` MLPs on enhancer AUROC (`0.683` vs. `0.665`) and AUPRC (`0.228` vs. `0.210`).
2. **Sparsity separates non-coding `Ref vs. Alt` perturbations at `20B*` scale:** Across `449` non-coding fine-mapping loci, `SUTTON` beats **all `14/14` nonlinear MLP variants** at `20B*` (`12/14` significant at `p < 0.03`, and the top two at `p = 0.069` and `p = 0.083`). Static MLPs fail to scale from `1B` to `20B*` (`+11.6 → +11.7` for `Res-MLP`; `+11.5 → +14.2` for `MLP-2048`), while perturbation MLPs either lag (`+6.7` to `+12.8`) or collapse (`−2.1` to `−13.1`).
3. **Coding positive control rules out probe under-fitting:** On the `45` coding loci, every linear and nonlinear probe scales cleanly from `1B` to `20B*` and matches or exceeds `SUTTON` (`+21.1` to `+28.2` vs. `+22.9`), and on TraitGym promoters linear `PhyloP Δh` reaches `0.810` (`Residual-MLP-1024 Hidden Δ` reaches `0.780`). Inside `Evo 2`'s `65,536`-latent SAEs from `1B → 7B → 20B*`, coding-dominant latents compress from `19.6% → 3.0% → 2.5%`, coding/regulatory overlap drops (`500 → 13 → 18`), and high-weight non-coding regulatory latents expand (`297 → 366 → 506`).

### 2.3 Two-Track Coding / Non-Coding Architecture (`SUTTON` Bayesian-OR)

Because coding and non-coding causal variants act via disjoint mechanisms, `SUTTON` defines two non-overlapping odd-chromosome latent tracks:
- **Track 1 (Coding):** $w^{\text{cds}}_j = \mathbb{I}[\text{ph\_eb}_j > 0.3] \cdot \mathbb{I}[\arg\max_s \text{enr}_{j,s} = \text{CDS}]$
- **Track 2 (Non-Coding Regulatory):** $w^{\text{nc}}_j = w^{\text{dhs}}_j \cdot \max(\text{ph\_eb}_j, 0) \cdot \mathbb{I}[\text{enr}_{j,\text{CDS}} < 1.5]$

For any variant $(x_{\text{ref}}, x_{\text{alt}})$, bidirectional unsigned SAE perturbations within `±64 bp`, $a_j = |\Delta z_j|^{\text{loss}} + |\Delta z_j|^{\text{gain}}$ with total shift $u = \sum_j a_j$, are normalized by $u + m_{\text{odd}}$ (median $u$ over `2,952` odd-chromosome common 1000G SNPs):
$$s_{\text{cds}} = \frac{\sum_j a_j w^{\text{cds}}_j}{u + m_{\text{odd}}}, \qquad s_{\text{nc}} = \ln\!\left(1 + \frac{\sum_j a_j w^{\text{nc}}_j}{u + m_{\text{odd}}}\right)$$
Both tracks are z-scored strictly on those `2,952` odd-chromosome common SNPs, clipped ($z_{\text{cds}} \in [-3, 8]$, $z_{\text{nc}} \in [-3, 5]$), and combined via a fixed 5% coding / 95% non-coding Bayesian-OR mixture:
$$\text{SUTTON}(v) = \operatorname{logaddexp}\!\big(\ln(0.05) + z_{\text{cds}}(v),\; \ln(0.95) + z_{\text{nc}}(v)\big)$$
All statistics are frozen strictly on odd chromosomes. Under fine-grid (`0.05`-step $\tau$) LODO fine-mapping across all 14 multi-species models (Section 3.1), this Bayesian-OR combination yields strong cross-family scaling ($R^2 = 0.57$, $p = 0.0019$; clean 493 loci $R^2 = 0.82$, $p = 9.2\times 10^{-6}$)—whereas an identical-track `50/50 Linear-AND` ablation fails to scale significantly ($R^2 = 0.22$, $p = 0.088$) and trails `SUTTON` at scale (`+36.54` vs. `+45.07` on `Evo 2 20B*`; `+32.31` vs. `+43.09` on `Evo 2 7B 1M`).

---

## 3. Returns to Scale Across Models and Regulatory Benchmarks

### 3.1 Universal `16/16` Gain and Cross-Architecture Compute Scaling

We applied the identical odd-chromosome `SUTTON` pipeline to **16 DNA LM checkpoints**: **14** multi-species models spanning four architectures (`Evo 2`, `Nucleotide Transformer`, `GENERator`, `Carbon`) across `4.4` orders of magnitude in pretraining compute ($9\times 10^{19}$ to $2.23\times 10^{24}$ FLOPs), plus **2** human-only controls (`HyenaDNA-1M` on `hg38`; `NT-v1 2.5B-1000g` on 3,202 human genomes at exact iso-FLOPs to `NT-v1 2.5B-multi`).

![Scaling laws emerge in human genetics once DNA LM representations are disentangled](../figures/poster/poster_chart1_hero_scaling.png)
**Figure 1. Official published `songlab/TraitGym` readouts vs. `SUTTON` on the same `N = 4,200` held-out even-chromosome TraitGym variants.** **(A)** Official published readouts show negative AUROC scaling for GWAS-supervised `Sup. LogReg` ($r = -0.89$, $p = 0.043$, dropping to `0.559` at `Evo 2 40B`), flat `Dense L2` ($r = -0.08$), and chance `absLLR` (`≤ 0.501`). **(B)** `SUTTON` restores log-linear compute scaling across `14` multi-species models ($R^2 = 0.55$, $p = 2.4\times 10^{-3}$; paired `Evo 2 1B → 20B*` bootstrap `+0.024` ALL `p = 0.001`, `+0.036` enhancers `p = 0.017`), outperforming GWAS-supervised `Evo 2 40B Sup. LogReg` by `+0.0685` AUROC (`p < 0.0005`) and `+0.0304` AUPRC (`p = 0.0040`).

![Cross-Family Multi-Architecture Scaling Laws](../figures/supporting/fig_scaling_clean.png)
**Figure 3. Cross-architecture compute scaling of `SUTTON` across 14 multi-species DNA LMs (4 families, $9\times 10^{19}$–$2.2\times 10^{24}$ FLOPs).** **(A)** Held-out TraitGym AUROC ($R^2 = 0.55$, $p = 2.4\times 10^{-3}$, `+0.010`/decade). **(B)** Held-out TraitGym AUPRC ($R^2 = 0.47$, $p = 6.5\times 10^{-3}$; $R^2 = 0.57$, $p = 1.7\times 10^{-3}$ under eukaryotic base-pair-adjusted compute $C_{\text{euk,bp}}$). **(C)** `494` prospective tight-LD disease loci using the exact same `SUTTON` readout under 5-fold LODO `EB-SuSiE` (`0.05`-step $\tau$: $R^2 = 0.57$, $p = 1.9\times 10^{-3}$, `+5.8` nats/decade; clean `493` loci $R^2 = 0.82$, $p = 9.2\times 10^{-6}$), while `Dense L2` yields `≤ 0.00` on all `16` models.

| Model Checkpoint | Architecture & Pretraining | Pretrain FLOPs ($6ND$) | TG `SUTTON` AUROC / AUPRC (Top-1) | TG `NC SAE` AUROC / AUPRC | TG `Dense L2` AUROC / AUPRC | TG `absLLR` AUROC / AUPRC | `494`-Locus `SUTTON` / `Lin-AND` $\Delta\text{ELBO}$ (`0.05`-step $\tau$) | `494`-Locus `Dense L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NT-v2 50M` | Bidir. 6-mer MLM (`850` sp) | $9.0 \times 10^{19}$ | 0.5635 / 0.1207 (69) | 0.5655 / 0.1228 | 0.4605 / 0.0901 | 0.4758 / 0.0950 | +17.57 / +22.64 | 0.00 |
| `NT-v2 100M` | Bidir. 6-mer MLM | $1.8 \times 10^{20}$ | 0.5940 / 0.1402 (78) | 0.5956 / 0.1415 | 0.5025 / 0.1000 | 0.4727 / 0.0922 | +24.58 / +26.73 | 0.00 |
| `NT-v2 250M` | Bidir. 6-mer MLM | $4.5 \times 10^{20}$ | 0.6081 / 0.1491 (91) | 0.6089 / 0.1548 | 0.5149 / 0.1047 | 0.4790 / 0.0924 | +30.51 / +32.23 | 0.00 |
| `Carbon 500M` | Causal 6-mer Llama + FNS | $1.8 \times 10^{21}$ | 0.6075 / 0.1521 (98) | 0.6120 / 0.1694 | 0.5187 / 0.1077 | 0.4610 / 0.0902 | +17.81 / +19.48 | 0.00 |
| `NT-v2 500M` | Bidir. 6-mer MLM | $2.7 \times 10^{21}$ | 0.5950 / 0.1327 (75) | 0.5949 / 0.1354 | 0.5359 / 0.1107 | 0.4729 / 0.0921 | +24.77 / +27.83 | 0.00 |
| `GENERator 1.2B` | Causal 6-mer Llama (`100%` euk) | $2.8 \times 10^{21}$ | 0.6167 / 0.1658 (98) | 0.6247 / 0.1797 | 0.5189 / 0.1054 | 0.4699 / 0.0956 | +22.19 / +34.74 | 0.00 |
| `NT-v1 2.5B` | Bidir. 6-mer MLM | $4.5 \times 10^{21}$ | 0.6202 / 0.1498 (91) | 0.6222 / 0.1528 | 0.5599 / 0.1182 | 0.4720 / 0.0933 | +34.13 / +34.19 | 0.00 |
| `Evo 2 1B_base` | Causal 1-bp StripedHyena2 | $6.0 \times 10^{21}$ | 0.6037 / 0.1455 (80) | 0.6094 / 0.1518 | 0.5448 / 0.1101 | 0.4598 / 0.0889 | +22.20 / +28.13 | 0.00 |
| `GENERator 3B` | Causal 6-mer Llama | $6.9 \times 10^{21}$ | 0.6065 / 0.1650 (95) | 0.6131 / 0.1656 | 0.5148 / 0.1061 | 0.4808 / 0.0989 | +19.80 / +21.16 | 0.00 |
| `Carbon 3B` | Causal 6-mer Llama + FNS | $1.9 \times 10^{22}$ | 0.6121 / 0.1505 (93) | 0.6173 / 0.1580 | 0.5064 / 0.1017 | 0.4901 / 0.1000 | +35.09 / +29.17 | −8.16 |
| `Carbon 8B` | Causal 6-mer Llama + FNS | $5.0 \times 10^{22}$ | 0.6067 / 0.1659 (92) | 0.6126 / 0.1710 | 0.5125 / 0.1067 | 0.4888 / 0.1049 | +25.38 / +22.82 | −3.00 |
| `Evo 2 7B_base` | Causal 1-bp StripedHyena2 | $1.0 \times 10^{23}$ | 0.6182 / 0.1554 (108) | 0.6246 / 0.1733 | 0.5350 / 0.1097 | 0.4883 / 0.1014 | +39.08 / +39.66 | 0.00 |
| `Evo 2 7B (1M)` | Causal 1-bp SH2 (`1M` ctx) | $1.7 \times 10^{23}$ | 0.6168 / 0.1572 (99) | 0.6235 / 0.1781 | 0.5369 / 0.1075 | 0.4887 / 0.1026 | +43.09 / +32.31 | 0.00 |
| **`Evo 2 40B/20B*`** | **Causal 1-bp SH2 (block 19)** | **$2.2 \times 10^{24}$** | **0.6275 / 0.1670 (104)** | **0.6328 / 0.1813** | **0.5139 / 0.1098** | **0.5013 / 0.1227** | **+45.07 / +36.54** | **0.00** |
| *`HyenaDNA-1M`†* | *Human-only 1-bp (`hg38`)* | $1.3 \times 10^{17}$ | *0.5612 / 0.1266 (65)* | *0.5568 / 0.1296* | *0.4552 / 0.0890* | *0.4672 / 0.0932* | *+21.66 / +22.34* | *0.00* |
| *`NT-v1 2.5B-1000g`†* | *Human-only 6-mer (`3,202` 1000G)* | $4.5 \times 10^{21}$ | *0.6056 / 0.1435 (72)* | *0.6065 / 0.1475* | *0.5364 / 0.1124* | *0.4701 / 0.0911* | *+35.79 / +34.76* | *0.00* |

*†Human-only controls evaluated on the standard coarse $\tau$ grid and excluded from multi-species compute regressions. On `Evo 2 1B → 20B*`, `SUTTON` increases 494-locus fine-mapping $\Delta\text{ELBO}$ by `+22.87` nats (`p = 0.0083`; clean 493 loci `+14.82` nats, `p = 0.0157`).*

Key observations across the 16 checkpoints:
- **Universal `16/16` lift:** Every checkpoint gains `+0.059` to `+0.114` AUROC over `Dense L2` and `+0.088` to `+0.147` AUROC over `absLLR` on TraitGym. On TraitGym Complex alone (which is 100% non-coding), the standalone non-coding track (`NC SAE`) edges two-track `SUTTON` on `13/14` models in AUROC and `14/14` in AUPRC (`0.181` vs. `0.167` at `20B*`), reflecting the small cost of including Track 1 for genome-wide coding+non-coding GWAS coverage.
- **SAE expansion ratio check:** All `Evo 2` checkpoints used `65K` SAEs while other families used `16K` SAEs. Within `Evo 2`, the dictionary expansion ratio $F/d$ actually *decreases* (`34×` at `1B`, `16×` at `7B`, `8×` at `20B*`) while performance climbs across every metric, showing the scaling trend is not an artifact of higher expansion ratios. Conversely, `Carbon 8B` (`16K` SAE, $4\times$ expansion) and `GENERator 3B` ($5.3\times$) dip below their smaller siblings (`Carbon 3B`, `GENERator 1.2B`) on fine-mapping, pointing to under-expanded dictionaries as a likely bottleneck at large $d$ (Section 5).
- **Evolutionary diversity controls:** Single-genome `HyenaDNA-1M` (`hg38`) exhibits weak conservation decodability (`0.624` odd-chr pilot AUROC vs. `0.86–0.89` multi-species) and fails on coding variants (`494`-locus coding AUROC `0.539`), showing that evolutionary diversity is required. At identical pretraining compute ($4.5\times 10^{21}$ FLOPs), `NT-v1 2.5B-1000g` (3,202 human genomes) trails `NT-v1 2.5B-multi` (850 species) on deep conservation (`0.818` vs. `0.891`) and TraitGym non-coding AUROC (`0.606` vs. `0.620`), yet outperforms it on common-variant GWAS fine-mapping (`+35.79` vs. `+21.05` coarse-grid nats; missense AUROC `0.783` vs. `0.640`), cleanly separating deep cross-species constraint from recent human purifying selection.

### 3.2 Easy (Promoters & Transcribed DNA) vs. Hard (Enhancers) Scaling Across Four Zero-Shot Tasks

To test the enhancer-collapse claim across independent assays, we evaluated all 14 frozen multi-species odd-chromosome SAEs across **four held-out zero-shot benchmarks** (`11,235` even-chromosome `+chrX` SNVs), splitting every benchmark into **Easy (Promoters / Transcribed DNA)** vs. **Hard (Enhancers)**. Because background-shift normalization (`SUTTON`) removes total shift amplitude $u$ (Section 2.2), we evaluate both normalized `SUTTON` and unnormalized regulatory shift magnitude (`SAE-Mag`) consistently across tasks.

![Standard gLM readouts scale on promoters and exons—but collapse on disease enhancers](../figures/poster/fig_enhancers_vs_easy_scaling.png)
**Figure 4. Easy (Promoters & Transcribed DNA, left) vs. Hard (Enhancers, right) compute scaling across all four zero-shot benchmarks and 14 multi-species DNA LMs ($10^{20}$–$10^{24}$ FLOPs).** Standard readouts scale on promoters and transcribed regions but lose scaling on human disease enhancers, where sparse decomposition (`SUTTON` for genome-wide GWAS; `SAE-Mag` for within-element amplitude and Mendelian enhancers) restores log-linear compute scaling.

#### TraitGym Complex GWAS (`N = 4,200`, Panels A–B)
- *Promoters (`PLS`, `N = 130`):* `Dense L2` already scales cleanly (`All-14 R² = 0.66`, $p = 4.1\times 10^{-4}$; `Evo 2` `0.634 → 0.759`), alongside `SUTTON` (`20B* = 0.776`) and `GPN-Star-M447` (`0.775`).
- *Enhancers (`dELS + pELS`, `N = 1,500`):* `Dense L2` ($R^2 = 0.02$, n.s.; drops in `Evo 2` `0.536 → 0.499`) and `absLLR` ($R^2 = 0.00$, n.s.) sit flat at chance, whereas `SUTTON` scales strongly across all 14 models ($R^2 = 0.65$, $p = 4.9\times 10^{-4}$; paired `Evo 2 1B → 20B*` `+0.036`, $p = 0.017$, reaching `0.683`).
- *Comparison against published baselines on the identical `N = 4,200` even-chromosome subset (`N = 1,500` enhancers):* Multi-assay supervised models (`Enformer 0.738`, `Borzoi 0.734`, `AlphaGenome 0.729`; GWAS-trained `CADD+LogReg 0.768`) and 100–447 species alignment models (`GPN-Star-V100 0.700`, `GPN-Star-M447 0.694`) still lead `SUTTON` (`0.683`; `NC SAE 0.684`) on distal enhancers (`dELS`: `0.675`). On proximal enhancers (`pELS`, `N = 320`), `SUTTON` matches `AlphaGenome` (`0.727` vs. `0.730`) and exceeds `Enformer` (`0.717`), `Borzoi` (`0.700`), and `GPN-Star` (`0.668–0.697`). Across all `1,500` enhancers, `SUTTON` outperforms `GPN-Star-P243` (`0.677`), `CADD Raw` (`0.676`), `GPN-MSA` (`0.661`), `PhyloP-M447` (`0.660`), `PhastCons` (`0.660`), and every single-sequence gLM by `+0.14` to `+0.21` AUROC (including GWAS-supervised `Evo 2 7B LogReg` `0.609`).

#### TraitGym Mendelian Non-Coding (`N = 1,240`, Panels C–D)
- *Transcribed & Proximal (`UTR + Promoter + ncRNA`, `N = 1,090`):* Signed `−LLR` already scales strongly ($R^2 = 0.84$, $p = 4.4\times 10^{-6}$; `Evo 2 40B = 0.862`), exceeding `SAE-Mag` (`0.744`, $R^2 = 0.65$) and `SUTTON` (`0.670`).
- *Distal Enhancers & Introns (`N = 150`, `15` OMIM positives; `70` enhancers):* `Evo 2 40B −LLR` drops to `0.572` (below `7B`'s `0.617`), `Dense L2` reaches `0.663`, and multi-assay models score `0.636–0.673` (`Enformer 0.673`, `AlphaGenome 0.672`, `Borzoi 0.636`). Exact normalized `SUTTON` scales cleanly ($R^2 = 0.34$, $p = 0.027$; `20B* = 0.788`; `NC SAE` $R^2 = 0.43$, $p = 0.011$, `20B* = 0.799`), and unnormalized `SAE-Mag` reaches **`0.874`** ($R^2 = 0.35$, $p = 0.026$; `0.864` on enhancer-only), outperforming `CADD` (`0.839`), `PhastCons` (`0.831`), `PhyloP-M447` (`0.798`), and supervised assay models by `+0.20` AUROC, trailing only explicit alignment models (`GPN-Star-V100 0.923`, `GPN-MSA 0.920`, `GPN-Star-M447 0.899`).

#### CAGI5 Saturation-Mutagenesis MPRA (`Kircher et al., 2019`, `N = 1,949`, Panels E–F)
- On `4` promoters (`N = 782`), `Dense L2` scales ($R^2 = 0.31$, $p = 0.038$; `20B* = 0.320`) alongside both `SUTTON` ($R^2 = 0.49$, $p = 0.005$; `20B* = 0.235`) and `SAE-Mag` ($R^2 = 0.45$, $p = 0.009$; `20B* = 0.307`).
- On `4` enhancers (`N = 1,167`), `Dense L2` loses scaling ($R^2 = 0.26$, n.s.; drops in `Evo 2` `0.309 → 0.276`). As predicted by Section 2.2, dividing out total perturbation mass ($u$) inside pre-selected active `~300 bp` tiles eliminates effect-size scaling (`SUTTON` $R^2 = 0.00$, `20B* = 0.204`), whereas unnormalized `SAE-Mag` restores scaling cleanly (`All-14 R² = 0.63`, $p = 7.6\times 10^{-4}$; `20B* = 0.290`).

#### GTEx v8 Fine-Mapped eQTLs (`49` tissues, `N = 3,854`, Panels G–H)
- On TSS-proximal promoters (`N = 392`), `SUTTON` scales ($R^2 = 0.35$, $p = 0.025$; `20B* = 0.539`; `SAE-Mag 20B* = 0.554`) while `Dense L2` (`0.507`) and `absLLR` (`0.492`) remain near chance. On enhancers (`dELS + pELS`, `N = 1,116`), both `SAE-Mag` ($R^2 = 0.36$, $p = 0.022$, `20B* = 0.575`; `SUTTON 0.573`) and `Dense L2` ($R^2 = 0.66$, $p = 4.4\times 10^{-4}$, `20B* = 0.580`) exceed `absLLR` (`0.495`) while plateauing near `~0.58`.
- **Reconciling `Dense L2` and `Ti/Tv` chemistry across MPRA and GTEx:** Why does `Dense L2` appear competitive on both CAGI5 MPRA (`~0.28`) and GTEx enhancers (`0.580`) while collapsing on TraitGym (`0.499`) and fine-mapping (`0.00`)? In both MPRA and GTEx, transversions carry systematically stronger biochemical effects than transitions: in MPRA, `is_tv` alone correlates with wet-lab `|log2FC|` at $\rho = 0.291$ (higher than `Dense L2` itself); in GTEx enhancers, causal eQTLs are `35–37%` transversions vs. `27%` in matched controls (`is_tv` alone AUROC `0.54–0.55`). Because `Dense L2` tracks transversions at AUROC `0.74–0.81`, it borrows that chemical correlation whenever transversions are enriched for larger effects. Controlling for substitution class breaks this crutch: on MPRA enhancer transitions, `Dense L2` falls from `0.276` to `0.164` while `SAE-Mag` holds at `0.285` (within MPRA transversions, where nearly all substitutions disrupt activity inside active elements, both drop to `~0.09`); on GTEx enhancer transversions, `Dense L2` collapses to chance (`0.514`) while `SAE-Mag` reaches `0.606` (`NC SAE 0.622`). Biologically, common GTEx eQTLs (median MAF `0.26`) are depleted for purifying selection (Mostafavi et al., 2023), setting an evolutionary ceiling near `~0.58` for any conservation-based DNA LM and explaining why evolutionary `SUTTON` and functional-assay `AlphaGenome` act complementarily in GWAS fine-mapping.

---

## 4. Unlocking Practical GWAS Fine-Mapping

### 4.1 Prospective Fine-Mapping Across `494` Tight-LD Disease Loci (`29` Diseases)

We evaluated frozen `SUTTON` (`Evo 2 20B*`, single-sequence at inference, zero GWAS labels) across **`494` strictly held-out even-chromosome tight-LD disease loci** (`21,715` unique SNVs, `29` EBI GWAS Catalog diseases; `449` non-coding and `45` coding loci) under **5-fold disease-disjoint leave-one-disease-group-out (LODO) `EB-SuSiE`** (`1000G EUR` LD, `0.05`-step $\tau$ grid; Wang et al., 2020; Zou et al., 2022). Baselines span supervised sequence-to-function models (`AlphaGenome AVI`, Avsec et al., 2025; `Borzoi-SNIFF`, Linder et al., 2025), GWAS-trained functional priors (`PolyFun Baseline-LF` across `187` annotations, Weissbrod et al., 2020), alignment-based gLMs (`GPN-Star-M447 / P243 / V100` at `100.0%` coverage, Ye et al., 2026), composite variant scores (`CADD v1.7`, Schubach et al., 2024; `AlphaMissense`, Cheng et al., 2023), and **direct even-chromosome lookups of the exact annotations used to gate `SUTTON`'s odd-chromosome features**.

![SUTTON reaches frontier fine-mapping parity solo and improves every baseline in combination](../figures/poster/poster_chart2_sutton_finemapping.png)
**Figure 5. Prospective fine-mapping validation across `494` held-out even-chromosome tight-LD disease loci (`21,715` SNVs, `29` diseases, 5-fold LODO `EB-SuSiE` on a `0.05`-step $\tau$ grid).** **(A)** Total, non-coding (`449` loci), and coding (`45` loci) $\Delta\text{ELBO}$ vs. uniform `SuSiE`, with paired permutation $p$-values for combinations vs. their baseline without `SUTTON`. **(B)** Sequence-only causal-variant AUROC (`324` causal at uniform $\text{PIP} \ge 0.50$ vs. `18,389` background at $\text{PIP} < 0.05$; `18,713` total SNVs; 95% locus-cluster bootstrap CIs).

#### Unified 494-Locus Fine-Mapping Leaderboard (`0.05`-Step $\tau$ Grid)

| Category | Model / Prior | All $\Delta\text{ELBO}$ (`494`) | Clean `493` / Winsorized ±5 | `449` NC $\Delta\text{ELBO}$ | `45` CD $\Delta\text{ELBO}$ | AUROC (All) | AUROC (NC) | AUROC (CD) | AUPRC (All) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3-Way Combo** | **`AlphaGenome AVI + GPN-M447(−LLR) + SUTTON`** | **`+62.71`** | **`+54.95` / `+59.95`** | **`+31.20`** | `+31.52` | **`0.6388`** | **`0.6214`** | 0.7562 | **`0.0512`** |
| **2-Way Combo** | `AlphaGenome AVI + SUTTON` | **`+55.07`** | `+47.41` / `+52.41` | `+20.77` | **`+34.30`** | `0.6140` | `0.5950` | 0.7586 | `0.0435` |
| **2-Way Combo** | `PolyFun BLF + SUTTON` | **`+53.48`** | `+45.58` / `+50.58` | `+21.42` | `+32.06` | `0.6256` | `0.6102` | 0.7365 | `0.0415` |
| **Ours (0 GWAS)** | **`SUTTON (Evo 2 20B* SAE)`** | **`+45.07`** | **`+37.63` / `+42.63`** | `+13.72` | `+31.36` | **`0.6062`** | **`0.5882`** | **`0.7688`** | **`0.0422`** |
| 2-Way (no SUTTON) | `AlphaGenome AVI + GPN-Star-M447 (−LLR)` | `+44.42` | `+36.66` / `+41.66` | `+24.97` | `+19.44` | `0.6119` | `0.5989` | 0.7084 | `0.0456` |
| Baseline (S2F) | `AlphaGenome AVI` | `+41.64` | `+33.98` / `+38.98` | `+13.65` | `+27.99` | `0.5812` | `0.5622` | 0.7031 | `0.0394` |
| Baseline (GWAS) | `PolyFun Baseline-LF` (`187` ann.) | `+41.08` | `+32.85` / `+37.85` | `+19.07` | `+22.01` | `0.5942` | `0.5777` | 0.5544 | `0.0318` |
| NC-Only Combos | `PolyFun + NC SAE` / `AVI + NC SAE` | `+39.11` / `+38.85` | `+31.66` / `+31.60` | **`+27.54`** / `+23.18` | `+11.57` / `+15.67` | — | — | — | — |
| Ablation | `Evo 2 20B* Linear-AND` (same 2 tracks) | `+36.54` | `+28.92` / `+33.92` | `+9.41` | `+27.13` | `0.5870` | `0.5674` | 0.7792 | `0.0404` |
| Baseline (S2F+GWAS) | `Borzoi-SNIFF`† | `+33.23` | `+25.34` / `+30.34` | `+21.57` | `+11.66` | `0.5885` | `0.5709` | 0.4692 | `0.0326` |
| **Annot. Mirror** | **`Direct Track OR: Bayes-OR(CDS×Ph, Ph+×DHS)`** | **`+26.20`** | `+18.13` / `+23.13` | `+11.47` | `+14.73` | `0.5634` | `0.5461` | 0.6980 | `0.0347` |
| Annot. Control | `Direct PhyloP+ × log(DHS_sig)` / `Binary DHS` | `+22.09` / `+11.64` | `+13.85` / `+12.21` | `+13.56` / `+13.76` | `+8.53` / `−2.12` | `0.554` / `0.579` | `0.546` / `0.579` | `0.620` / `0.491` | `0.0256` / `0.0213` |
| Annot. Control | `Direct PhyloP-447` (MSA lookup) | `+2.02` | `+2.01` / `+2.02` | `−10.70` | `+12.72` | `0.5502` | `0.5334` | 0.6936 | `0.0304` |
| Annot. (733-tissue) | `Direct Continuous Meuleman DHS (log_nsamp)` | `+25.88` | `+26.50` / `+25.88` | `+26.29` | `−0.41` | `0.5965` | `0.5953` | 0.5545 | `0.0271` |
| Baseline (MSA) | `GPN-Star-M447 (−LLR)` / `(absLLR)`† | `+23.01` / `+26.82` | `+15.58` / `+19.57` | `+17.71` / `+12.67` | `+5.29` / `+14.14` | `0.5903` / `0.5445` | `0.5769` / `0.5205` | `0.708` / `0.782` | `0.0427` / `0.0402` |
| Baseline (MSA) | `GPN-Star-P243 (−LLR)`† / `V100 (−LLR)`† | `+20.87` / `+18.37` | `+13.34` / `+11.08` | `+16.15` / `+11.77` | `+4.72` / `+6.60` | `0.5934` / `0.5810` | `0.5821` / `0.5679` | `0.654` / `0.666` | `0.0385` / `0.0385` |
| Baselines | `CADD v1.7`† / `AlphaMissense`† / `I(cds_exon)`† | `+21.65` / `+16.26` / `+23.05` | `+19.56` / `+16.26` / `+19.76` | `+1.68` / `−12.81` / `−1.42` | `+19.96` / `+29.07` / `+24.47` | `0.565` / `0.522` / `0.525` | `0.544` / `0.500` / `0.500` | `0.731` / `0.733` / `0.500` | `0.037` / `0.027` / `0.021` |
| Ablation | `Evo 2 20B* Dense L2` (no SAE) | **`0.00`** | `0.00` / `0.00` | `0.00` | `0.00` | `0.4984` | `0.4814` | 0.7644 | `0.0180` |

*†Evaluated on the standard coarse $\tau$ grid (`0.0–2.0`); all headline models, combinations, and calibration controls evaluated identically on the fine `0.05`-step $\tau$ grid (`Clean 493` excludes `Melanoma_P3_chr20_35102k`; `Winsorized ±5` caps per-locus $\Delta\text{ELBO}$ at `±5` nats).*

Key fine-mapping results:
1. **Standalone parity with supervised priors and decisive wins over `GPN-Star`, `CADD`, and direct calibration controls:** Solo `SUTTON` (`+45.07` nats; clean `493` `+37.63`) reaches statistical parity with `AlphaGenome AVI` (`+41.64`, `+3.43` nats, paired permutation `p = 0.77`; NC `+13.72` vs. `+13.65`) and `PolyFun BLF` (`+41.08`, `+4.00` nats, `p = 0.66`), while significantly beating `GPN-Star-M447 (−LLR)` (`+22.06` nats, `p = 0.031`), `GPN-Star-M447 (absLLR)` (`+15.56` coarse-grid, `p = 0.011`), `GPN-Star-V100` (`p = 0.0023`), `GPN-Star-P243` (`p = 0.0079`), `CADD v1.7` (`p = 0.013`), `AlphaMissense` (`p = 0.0034`), and `Dense L2` (`p = 10^{-4}`).
2. **SUTTON outperforms the exact annotation-only controls:** When the annotations used to gate `SUTTON`'s odd-chromosome features are looked up directly on the held-out even chromosomes—individually (`PhyloP-447` `+2.02`, `p = 0.0006`; binary `Meuleman DHS` `+11.64`, `p = 0.019`), as the Track-2 product (`PhyloP+ × log(DHS_sig)` `+22.09`, `p = 0.039`), or combined in `SUTTON`'s exact two-track Bayesian-OR mirror (`Direct Track OR` `+26.20`, `p = 0.067`)—`SUTTON` beats all of them across All $\Delta\text{ELBO}$, NC $\Delta\text{ELBO}$, CD $\Delta\text{ELBO}$, AUROC (`0.606` vs. `0.563`), and AUPRC (`0.0422` vs. `0.0347`; NC AUPRC `0.0272` vs. `0.0214`). Continuous 733-biosample `Meuleman DHS` breadth (`log_nsamp`, an assay intensity `SUTTON` never used) is a strong positional prior on standalone non-coding $\Delta\text{ELBO}$ (`+26.29`, exceeding `AlphaGenome`, `PolyFun`, `GPN-Star`, and `SUTTON` solo), yet fails on coding (`−0.41`), trails `SUTTON` overall (`+25.88` vs. `+45.07`) and on both overall and non-coding AUPRC (`0.0271 / 0.0251` vs. `0.0422 / 0.0272`), and is surpassed on non-coding $\Delta\text{ELBO}$ by both `PolyFun + NC SAE` (`+27.54`) and the `3`-way ensemble (`+31.20`).
3. **Orthogonal gains in both non-coding and coding loci:** On the fine `0.05`-step $\tau$ grid, every `SUTTON` combination improves **both** the `449` non-coding loci and the `45` coding loci simultaneously. `AlphaGenome AVI + SUTTON` reaches **`+55.07`** (`+13.43` over `AVI`, `p = 0.055`; NC `+13.65 → +20.77`, CD `+27.99 → +34.30`; AUROC `+0.033`, `p = 0.002`), rising to **`+57.99`** (`+14.39` over `2D AVI`, `p = 0.015`) under in-fold stratified 2-parameter calibration $(\tau_{\text{nc}}, \tau_{\text{cd}})$. `PolyFun BLF + SUTTON` reaches **`+53.48`** (**`+12.40` over `PolyFun`, `p = 0.028`**; NC `+19.07 → +21.42`, CD `+22.01 → +32.06`; AUROC `+0.031`, `p < 0.0005`), and pairing `PolyFun` or `AVI` with `NC SAE` alone lifts non-coding $\Delta\text{ELBO}$ to `+27.54` (`+8.47`, `p = 0.060`) and `+23.18` (`+9.52`), respectively. Combining all three modalities (**`AlphaGenome AVI + GPN-Star-M447(−LLR) + SUTTON`**) reaches **`+62.71` nats** (`NC +31.20`, `CD +31.52`, AUROC `0.6388`, AUPRC `0.0512`)—significantly exceeding `AVI + GPN-Star-M447` (`+44.42`) by **`+18.30` nats (`p = 0.0011`; NC `+6.22`, CD `+12.07 p = 0.0001`)** and `+0.0269` AUROC (`p = 0.001`), while exceeding `AlphaGenome AVI` alone by `+21.07` nats (`p = 0.014`; NC `+17.54, p = 0.027`) and `PolyFun` alone by `+21.64` nats (`p = 0.024`). Under `2D` $(\tau_{\text{nc}}, \tau_{\text{cd}})$, the 3-way gain remains `+14.82` nats (`+62.73` vs. `+47.90`, `p = 0.0024`). *(Using `GPN-Star absLLR` instead of `−LLR` weakens the 3-way ELBO combination because `absLLR` has weaker non-coding tight-LD AUROC `0.521` vs. `−LLR` `0.577`, though 3-way AUROC still rises `+0.023, p < 0.0005`.)*
4. **Low-FPR follow-up precision, gold-standard genes, and interpretable features:** Across the `18,713` tight-LD SNVs (`324` causal at uniform $\text{PIP} \ge 0.50$; base rate `1.73%`), the `3`-way prior delivers `2.0×–2.7×` the Top-50/100 causal hit rate of `PolyFun` and `1.5×–1.6×` `CADD v1.7`:

| Model | Top-25 PPV (`~0.1%` FPR) | Top-50 PPV (`~0.25%` FPR) | Top-100 PPV (`~0.5%` FPR) | TPR @ `1%` FPR | TPR @ `5%` FPR | Loci `PIP ≥ 0.50` (`494`) | AUPRC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PolyFun BLF` | `3/25` (12%) | `6/50` (12%) | `7/100` (7%) | `3.7%` (12) | `13.9%` (45) | 233 | `0.0318` |
| `CADD v1.7` | `4/25` (16%) | `8/50` (16%) | `12/100` (12%) | `5.6%` (18) | `13.0%` (42) | 227 | `0.0371` |
| `AlphaGenome AVI` | `4/25` (16%) | `9/50` (18%) | `12/100` (12%) | `5.2%` (17) | `13.9%` (45) | 245 | `0.0394` |
| `GPN-Star-M447 (−LLR)` | `4/25` (16%) | `9/50` (18%) | `17/100` (17%) | `6.5%` (21) | `12.7%` (41) | 215 | `0.0427` |
| **`SUTTON` (`Evo 2 20B*`)** | `5/25` (20%) | `9/50` (18%) | `17/100` (17%) | **`7.1%` (23)** | **`16.4%` (53)** | 237 | `0.0422` |
| `AVI + GPN-Star-M447` | `6/25` (24%) | `10/50` (20%) | `15/100` (15%) | `7.1%` (23) | `13.3%` (43) | 234 | `0.0456` |
| **`3-Way: AVI + GPN + SUTTON`** | **`7/25` (28%)** | **`12/50` (24%)** | **`19/100` (19%)** | `6.8%` (22) | `15.7%` (51) | **238** | **`0.0512`** |

On an independent Open Targets gold-standard gene benchmark (`20` even-chromosome loci, `47` bystanders; Mountjoy et al., 2021), `SUTTON` ties for first (`13/20 = 65%` Top-1, `0.400` PPV at `PIP ≥ 0.5`), matching `PolyFun` (`65%`) and exceeding uniform `SuSiE` (`60%`), `AlphaGenome AVI` (`55%`), and `CADD v1.7` (`55%`). Unlike opaque dense probes, every `SUTTON` score decomposes directly into sparse active latents annotated with post-hoc regulatory motifs (such as `CTCF`, `CREB/ATF`, `SP1/GC`, `NF-Y/CCAAT`, `NF-κB`, and canonical `5'` splice sites).

### 4.2 Compute-Scaling Outlook and Physical Ceilings

Fitting our 14-model cross-family regressions up to `~10^{25}` FLOPs (`~4.5×` current `Evo 2 40B` pretraining compute) provides near-term, falsifiable projections with 95% confidence intervals: TraitGym Complex enhancers project to **`0.702` (`[0.675, 0.729]`)**, overall TraitGym Complex AUROC to **`0.637` (`[0.619, 0.656]`)**, and 494-locus fine-mapping $\Delta\text{ELBO}$ to **`+47.0` nats (`[+36.3, +57.7]`**; clean 493 loci `+42.4 [+36.7, +48.2]`).

Three empirical ceilings bound pure multi-species pretraining scale:
1. **Weakly selected and human-specific regulatory variants:** Common GTEx eQTLs and evolutionarily neutral sites (`PhyloP ≤ 0`) cap purely cross-species DNA LMs near `~0.58` AUROC; pushing beyond this requires combining multi-species models with population-scale human WGS (supported by our `NT-v1 2.5B-1000g` iso-FLOPs control) and functional-assay predictors (as demonstrated by the `+62.7`-nat `3`-way ensemble).
2. **SAE expansion ratio at large hidden width:** Under-expanded `16K` dictionaries (`Carbon 8B` at $4\times$, `GENERator 3B` at $5.3\times$) re-introduce readout interference unless dictionary width scales alongside hidden dimension ($F \ge 8\times d_{\text{model}}$).
3. **Finite GWAS linkage disequilibrium:** Once tight-LD variants share $r^2 > 0.99$, statistical genetics requires functional priors or experimental perturbations to break symmetry.

---

## 5. Limitations

1. **Odd-chromosome feature gating vs. fully unsupervised scoring:** Although SAE training uses zero biological labels and zero GWAS/disease data enter `SUTTON`, feature gating uses odd-chromosome `PhyloP-447`, `GENCODE` strata, and binary `ENCODE` DHS peaks. Direct even-chromosome annotation controls and identically supervised linear/MLP dense probes show that `SUTTON`'s performance comes from sparse allele-perturbation extraction rather than memorizing those annotations; whether fully unsupervised feature selection can match odd-chromosome gating remains open.
2. **SAE dictionary width and fixed-backbone sweep:** `Evo 2` checkpoints used `65K` SAEs whereas auxiliary families used `16K` SAEs. Although `Evo 2`'s expansion ratio decreases (`34× → 8×`) while accuracy rises, a fixed-backbone width sweep ($F = 4\text{K}, 8\text{K}, 65\text{K}$ on `Evo 2 20B*`) and a `32K` (`8×`) SAE on `Carbon 8B` are needed to separate overcomplete superposition ($F > d$) from complete-basis sparse gating ($F = d$).
3. **Single-locus multi-mode sensitivity:** One locus (`Melanoma_P3_chr20_35102k`) exhibits a discrete `~7–8` nat `L = 5` `EB-SuSiE` mode jump under small prior perturbations; we therefore report full `494`-locus, clean `493`-locus, and Winsorized (`±5`) totals alongside paired permutation tests throughout.
4. **Evolutionary ceiling on neutral eQTLs and tail-count variance:** Purely evolutionary gLMs cap near `~0.58` AUROC on common GTEx eQTLs, and low-FPR fine-mapping hit counts (`7–19` true positives in Top-25/100) have wider finite-sample variance than the full-cohort $\Delta\text{ELBO}$ (`p = 0.0011`) and AUROC (`p = 0.001`) tests.
5. **Single-layer half-depth lower bound:** `SUTTON` reads out a single frozen mid-layer (`block 19`) of half-depth `Evo 2 40B`. Multi-layer fusion, full 50-layer depth, or jointly trained sparse heads may unlock substantially higher performance.

---

## 6. Methods

### 6.1 Models, Layer Selection, and Compute Accounting
We evaluated 16 publicly released pretrained DNA language models without fine-tuning any backbone weights: `Nucleotide Transformer` (`NT-v2 50M, 100M, 250M, 500M`; `NT-v1 2.5B-multi`; human-only `NT-v1 2.5B-1000g`), `GENERator` (`1.2B`, `3B`), `Carbon` (`500M`, `3B`, `8B`), `Evo 2` (`1B_base`, `7B_base`, `7B 1M`, and `40B` truncated after mid-layer `block 19` with `~20B` active parameters and $d = 8{,}192$), and human-only `HyenaDNA-1M`. Pretraining compute was assigned from published parameter counts and training token totals as $C = 6ND$ FLOPs; for `Evo 2 40B` block 19, compute reflects the parent `40B` pretraining run ($2.23\times 10^{24}$ FLOPs). Eukaryotic base-pair-adjusted compute $C_{\text{euk,bp}} = C \cdot f_{\text{euk}} \cdot b_{\text{tok}}$ accounts for primary-source eukaryotic dataloader fractions (`0.53–0.59` for `Evo 2`, `0.85–0.90` for `Carbon`, `0.902` for `NT-multi`, `1.00` for `GENERator`) and bases per token (`1` for 1-bp models, `6` for 6-mer models). For each checkpoint, a single mid-layer was selected solely on odd-chromosome `PhyloP-447` ridge AUROC (`block 19` for `Evo 2 40B`).

### 6.2 Unsupervised SAE Training and Odd-Chromosome Profiling
On each selected frozen layer, we trained a `BatchTopK` SAE (Bussmann, Leask, & Nanda, 2024; target active latents $k = 64$, dictionary width $F = 65{,}536$ for `Evo 2` and $F = 16{,}384$ for auxiliary models) on `61M bp` of RepeatMasker-balanced odd-chromosome (`chr1, 3, …, 21`) `GRCh38` reference sequence. Decoder columns were unit-normalized. Feature weights were computed strictly on odd chromosomes from two frozen panels: (i) `512` windows × `2,049 bp` (`1,016,320` central tokens, evenly balanced across `8` `GENCODE v44` + `ENCODE cCRE` strata: `CDS`, `UTR`, `lncRNA_exon`, `genic_nonexonic`, `promoter`, `enhancer`, `CTCF`, and `genomic_random`), yielding Empirical-Bayes conservation $\text{ph\_eb}_j = \frac{n_j}{n_j+50}(\overline{\text{PhyloP}}_j - \mu_{\text{PhyloP}})$ and stratum enrichment $\text{enr}_{j,s}$; and (ii) `10,000` odd-chromosome ENCODE/Meuleman organ DNase I hypersensitive summits (`1,000` per organ across `10` organs) vs. `2,000` closed-chromatin background windows, yielding $w^{\text{dhs}}_j = \max(\ln((\bar{z}^{\text{DHS}}_j + 0.02)/(\bar{z}^{\text{bg}}_j + 0.02)), 0)$. Twenty-eight curated TF and RNA motifs were profiled strictly post-hoc for interpretability and never entered any score.

### 6.3 Variant Scoring Heads and Direct Annotation Controls
For each variant, forward passes of reference and alternate sequences (`±64 bp` scoring window around the variant) yield per-latent unsigned perturbation $a_j = |\Delta z_j|^{\text{loss}} + |\Delta z_j|^{\text{gain}}$ and total sparse shift $u = \sum_j a_j$. Track 1 (`CDS`) and Track 2 (`NC`) are normalized by $u + m_{\text{odd}}$ (median $u$ across `2,952` odd-chromosome common 1000G SNPs, $\text{AF} \ge 0.05$), z-scored on those `2,952` SNPs, clipped to $[-3, 8]$ and $[-3, 5]$, and merged by `SUTTON` (`Bayes-OR`, $w_{\text{cds}} = 0.05$). Unnormalized regulatory shift magnitude (`SAE-Mag`) sums unsigned shifts over conserved regulatory-dominant latents without dividing by $u$. `Ref-only SAE` evaluates the identical `SUTTON` feature weights on reference-sequence activations alone (zero alternate-allele input). Direct annotation controls look up `PhyloP-447way`, `GENCODE v44` CDS indicators, and `Meuleman 2020` pan-tissue DHS intervals (`binary` overlap, `log1p(mean_signal)`, `log1p(numsamples)`) directly on the held-out even chromosomes, combined via both multiplicative (`max(PhyloP, 0) × DHS`) and `Direct Track OR` (`Bayes-OR(I(CDS)·PhyloP+, PhyloP+·log(DHS_sig))`, $w_{\text{cds}} = 0.05$) mirrors.

### 6.4 Linear and Nonlinear Dense Probe Controls
On `Evo 2 1B` ($d = 1{,}920$) and `Evo 2 20B*` ($d = 8{,}192$), linear and nonlinear probes were trained on the exact same frozen layer and odd-chromosome reference/DHS panels (`PhyloP-447`, 8 strata, `Pan-DHS`, and 10-organ DHS; zero GWAS labels). Linear controls included `Linear 1D Δh`, `Linear 12D (⊥ CDS) Δh` (QR-orthogonalized against the coding direction), and `Linear Static` (reference-only). Nonlinear controls trained two multi-task architectures (`MLP-2048`: two-layer GELU MLP with `2,048` hidden units; `Residual-MLP-1024`: closed-form Ridge skip connection plus `1,024`-unit residual MLP) tuned over weight decay `{0.1, 0.5, 1.5}` and dropout `{0.3, 0.5}` on held-out odd-chromosome validation. All perturbation probes (`Linear 1D/12D`, `MLP Output Δ`, `MLP Product Δ`, and `MLP Hidden Δ`) received matched background-shift normalization dividing by $\|\Delta \mathbf{h}_z\|_2 + m_{\text{odd}}$ (or hidden-layer $\sum |\Delta u| + m_{\text{odd}}$), followed by identical odd-chromosome `Bayes-OR(0.05, 0.95)` aggregation.

### 6.5 Zero-Shot Benchmarks and Prospective 494-Locus Fine-Mapping
All evaluations were conducted strictly on held-out even chromosomes (`chr2, 4, …, 22`, plus `chrX` where present in CAGI5/Mendelian):
- **Zero-shot non-coding benchmarks (`11,235` SNVs):** `TraitGym Complex` (`N = 4,200`, `420` matched groups; `1,500` enhancers, `130` promoters), `TraitGym Mendelian Non-Coding` (`N = 1,240`; `150` distal enhancers/introns, `1,090` transcribed/proximal), `CAGI5 MPRA` (`N = 1,949`; `4` promoters, `4` enhancers; per-element mean Spearman $\rho$ with `|log2FC|`), and `GTEx v8` fine-mapped eQTLs (`N = 3,854`; `392` promoters, `1,116` enhancers). Official `songlab/TraitGym` baselines (`Enformer`, `Borzoi`, `AlphaGenome`, `GPN-Star`, `GPN-MSA`, `CADD`, `PhyloP`, `Evo 2 40B LLR`) were evaluated on the identical `N = 4,200` even-chromosome subset. Because `Evo 2 40B` block 19 truncates before the LM head, `MPRA` and `GTEx` raw `absLLR` regressions span the `13` full-head models (`n = 13`), while TraitGym uses official `Evo 2 40B` `LLR` (`n = 14`).
- **Prospective `494` tight-LD disease loci:** Selected from `29` EBI GWAS Catalog diseases on even autosomes requiring lead $|z| \ge 5.4513$ ($p \le 5\times 10^{-8}$), $\ge 2$ LD partners at $r^2 \ge 0.5$, and $\ge 0.95$ allele-sign agreement with `1000G EUR` LD (`21,715` unique SNVs; `449` non-coding loci and `45` coding loci containing a coding exon variant with uniform `SuSiE` $\text{PIP} \ge 0.10$). Each prior was evaluated via 5-fold disease-disjoint leave-one-disease-group-out (LODO) `EB-SuSiE` (`SuSiE-RSS`, $L = 5$): inside each training fold (4 disease groups), raw scores were z-scored, clipped to $[-3, 5]$, blended with equal z-score weight for multi-modal combinations, and calibrated via softmax prior weights $\pi_i \propto \exp(\tau z_i)$ selecting $\tau$ on a `0.05`-step grid (and verified with in-fold stratified `2D` $(\tau_{\text{nc}}, \tau_{\text{cd}})$). Out-of-fold $\Delta\text{ELBO} = \text{ELBO}_{\text{prior}} - \text{ELBO}_{\text{uniform}}$ was summed across all `494` held-out loci; pairwise differences were tested by `20,000`-iteration paired locus sign-flip permutations. Sequence-only AUROC/AUPRC and `95%` CIs (`2,000` locus-cluster bootstraps) evaluated the `18,713` SNVs with full baseline coverage (`324` causal at uniform $\text{PIP} \ge 0.50$ vs. `18,389` background at $\text{PIP} < 0.05$). `GPN-Star` (`M447`, `P243`, `V100`) scores were streamed from canonical `songlab/gpn-star-scores` Parquet shards (`100.0%` coverage, verified $r = 0.9999996$ on `chr22` against official TraitGym predictions).

---

## References

- **Avsec, Ž. et al. (2021).** Effective gene expression prediction from sequence by integrating long-range interactions (Enformer). *Nature Methods*, 18, 1196–1203.
- **Avsec, Ž. et al. (2025).** AlphaGenome: advancing regulatory variant effect prediction with a unified DNA sequence model. *Google DeepMind / bioRxiv*.
- **Benegas, G., Batra, S. S., & Song, Y. S. (2023).** DNA language models are powerful predictors of genome-wide variant effects (GPN). *PNAS*, 120(44), e2311219120.
- **Benegas, G., Albors, C., Aw, A. J., Ye, C., & Song, Y. S. (2025a).** A DNA language model based on multispecies alignment predicts the effects of genome-wide variants (GPN-MSA). *Nature Biotechnology*.
- **Benegas, G., Eraslan, G., & Song, Y. S. (2025b).** TraitGym: Benchmarking DNA sequence models for causal regulatory variant prediction in human genetics. *NeurIPS / bioRxiv* (`PMC11844472`).
- **Benegas, G., Ye, C., Albors, C., Li, J. C., & Song, Y. S. (2025c).** Genomic language models: opportunities and challenges. *Trends in Genetics*, 41(4), 286–302.
- **Bricken, T. et al. (2023).** Towards monosemanticity: decomposing language models with dictionary learning. *Transformer Circuits Thread*.
- **Brixi, G. et al. (2025).** Genome modeling and design across all domains of life with Evo 2. *Arc Institute / bioRxiv*.
- **Bussmann, B., Leask, P., & Nanda, N. (2024).** BatchTopK Sparse Autoencoders. *arXiv:2412.06410*.
- **Byrska-Bishop, M. et al. (2022).** High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell*, 185(18), 3426–3440.
- **Cheng, J. et al. (2023).** Accurate proteome-wide missense variant effect prediction with AlphaMissense. *Science*, 381(6664), eadg7492.
- **Dalla-Torre, H. et al. (2024).** Nucleotide Transformer: building and evaluating robust foundation models for human genomics. *Nature Methods*, 22, 287–297.
- **Gao, L. et al. (2024).** Scaling and evaluating sparse autoencoders. *arXiv:2406.04093*.
- **GTEx Consortium (2020) & Kerimov, N. et al. (2021).** The GTEx Consortium atlas of genetic regulatory effects across human tissues (*Science*, 369, 1318–1330) & eQTL Catalogue (*Nature Genetics*, 53, 1290–1299).
- **Hoffmann, J. et al. (2022).** Training compute-optimal large language models (Chinchilla). *NeurIPS*.
- **Huang, C. et al. (2023).** Personal transcriptome variation is poorly explained by current genomic deep learning models. *Nature Genetics*, 55, 2056–2059.
- **HuggingFaceBio (2026).** Carbon (`500M`, `3B`, `8B`): Causal 6-mer DNA language models with Factorised Nucleotide Supervision. *Hugging Face Model Hub* (`HuggingFaceBio/Carbon-*`).
- **Kantamneni, S. et al. (2025).** Are sparse autoencoders useful? A case study in sparse probing. *arXiv:2502.16681*.
- **Kaplan, J. et al. (2020).** Scaling laws for neural language models. *arXiv:2001.08361*.
- **Karollus, A., Mauermeier, T., & Gagneur, J. (2023).** Current sequence-based models capture gene expression determinants in promoters but mostly ignore distal enhancers. *Genome Biology*, 24, 56 (`PMC10045630`).
- **Kircher, M. et al. (2019).** Saturation mutagenesis of twenty disease-associated regulatory elements at single base-pair resolution (CAGI5 MPRA). *Nature Communications*, 10, 3583.
- **Kuderna, L. F. K. et al. (2024).** Identification of constrained sequence elements across 239 primate genomes (`PhyloP-447way`). *Nature*, 625, 735–742.
- **Lin, Z. et al. (2023).** Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2). *Science*, 379(6637), 1123–1130.
- **Linder, J. et al. (2025).** Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics*.
- **Marin, F. I. et al. (2024).** BEND: Benchmarking DNA language models on biologically meaningful tasks. *ICLR* (`arXiv:2311.12570`).
- **Meuleman, W. et al. (2020).** Index and biological spectrum of human DNase I hypersensitive sites. *Nature*, 584, 244–251.
- **Mostafavi, H., Spence, J. P., Naqvi, S., & Pritchard, J. K. (2023).** Systematic differences in discovery of genetic effects on gene expression and complex traits. *Nature Genetics*, 55, 1866–1875.
- **Mountjoy, E. et al. (2021).** An open approach to systematically prioritize causal variants and genes at all published human GWAS trait-associated loci (Open Targets Genetics). *Nature Genetics*, 53, 1527–1533.
- **Nguyen, E. et al. (2023).** HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution. *NeurIPS*.
- **Nguyen, E. et al. (2024).** Sequence modeling and design from molecular to genome scale with Evo. *Science*, 386(6723), eado9336.
- **Patel, A., Kundaje, A. et al. (2024).** DART-Eval: A comprehensive DNA language model evaluation benchmark on regulatory DNA. *NeurIPS*.
- **Sasse, A. et al. (2023).** Benchmarking of deep neural networks for predicting personal gene expression from DNA sequence highlights shortcomings. *Nature Genetics*, 55, 2060–2064.
- **Schiff, Y. et al. (2024).** Caduceus: Bi-directional equivariant long-range DNA sequence modeling. *ICML*.
- **Schubach, M. et al. (2024).** CADD v1.7: Using protein language models, regulatory CNNs and other nucleotide-level scores to improve genome-wide variant predictions. *Nucleic Acids Research*, 52(D1), D1143–D1154.
- **Simon, E. & Zou, J. (2025).** InterPLM: Discovering interpretable features in protein language models via sparse autoencoders. *Nature Methods*.
- **Smith, L. & Nanda, N. (2025).** Negative results for SAEs on downstream tasks and deprioritising SAE research. *Google DeepMind Interpretability Blog*.
- **Sullivan, P. F. et al. (2023).** Leveraging base-pair mammalian constraint to understand genetic variation and human disease (Zoonomia). *Science*, 380(6643), eabn2937.
- **Sutton, R. (2019).** The Bitter Lesson. *Incomplete Ideas*.
- **Tang, Z. & Koo, P. K. (2025).** Evaluating the representational power of pre-trained DNA language models for regulatory genomics. *Genome Biology* (`PMC12261763`).
- **Wang, G., Sarkar, A., Carbonetto, P., & Stephens, M. (2020) & Zou, Y. et al. (2022).** A simple new approach to variable selection in regression, with application to genetic fine mapping (`SuSiE`, *JRSS-B*, 82, 1273–1300) & Fine-mapping from summary data (`SuSiE-RSS`, *PLOS Genetics*, 18, e1010299).
- **Weissbrod, O. et al. (2020).** Functionally informed fine-mapping and polygenic localization of complex trait heritability (`PolyFun`). *Nature Genetics*, 52, 1355–1363.
- **Wu, W. et al. (2025).** GENERator: A long-context generative genomic foundation model. *arXiv:2502.07272*.
- **Ye, Z., Benegas, G., Albors, C., Li, C., ..., & Song, Y. S. (2026).** Predicting genome-wide functional constraints with GPN-Star. *Nature* (`10.1038/s41586-026-11005-5`, `PMC13736532`).
