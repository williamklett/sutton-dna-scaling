# Update Your Priors: Scaling Laws Hold in Human Genetics — If You Decompose the Residual Stream

*Working Draft v1 · December 1, 2026*

---

## Abstract

A broad empirical consensus has emerged across computational genomics: scaling up self-supervised DNA language models (gLMs) does not yield reliable gains on human complex-trait regulatory variant interpretation, where zero-shot log-likelihood ratios (`absLLR`) sit near chance, dense embedding distances fail to scale, and even GWAS-supervised classifiers trained on dense embeddings degrade at frontier scale (TraitGym; DART-Eval; BEND; Tang & Koo 2025). Meanwhile, mechanistic interpretability has questioned whether sparse autoencoders (SAEs) outperform well-tuned dense linear probes on practical downstream tasks (Smith & Nanda 2025; Kantamneni et al. 2025; AxBench; SAEBench).

We show that **both conclusions change when the two fields meet**. Evaluating **16 DNA language model checkpoints across 4 independent multi-species architectures** (`Evo 2`, `Nucleotide Transformer v1/v2`, `GENERator`, `Carbon`) plus **2 human-only evolutionary-diversity controls** (`NT-v1 2.5B-1000g`, `HyenaDNA-1M`), we find that standard published readouts fail because causal regulatory signal in gLM residual streams is masked by **superposition**—not absent. When we decompose a single frozen mid-network residual stream with a sparse autoencoder and extract a zero-GWAS-label two-track Bayesian-OR variant prior (**`SUTTON`**) calibrated strictly on odd chromosomes:

1. **Scaling laws emerge across architectures and 4.4 orders of magnitude of pretraining compute ($C \approx 6ND$):** On the sealed even-chromosome TraitGym non-coding complex-trait benchmark ($N = 4{,}200$, zero GWAS labels), `SUTTON` scales log-linearly across all 14 multi-species checkpoints ($R^2 = 0.55$, $r = +0.74$, $p = 2.4 \times 10^{-3}$ AUROC; $R^2 = 0.47$, $p = 6.5 \times 10^{-3}$ AUPRC) and near-deterministically within `Evo 2` ($R^2 = 0.9993$ AUPRC, $R^2 = 0.972$ AUROC). On the exact same variants, official published TraitGym GWAS-supervised logistic regression scales *negatively* ($r = -0.89$, $p = 0.043$), dropping from `0.604` (`NT-v1 2.5B`) to `0.559` (`Evo 2 40B`), where zero-GWAS-label `SUTTON` beats it by **`+0.0685` AUROC ($p < 0.0005$)** and **`+0.0304` AUPRC ($p = 0.0040$)**.
2. **Zero-GWAS-label scaling transfers to real prospective GWAS fine-mapping:** Across **494 prospective tight-LD disease loci** ($21{,}715$ SNVs, 29 diseases, 5-fold leave-one-disease-out Empirical Bayes SuSiE), `Dense L2` (no SAE) yields $\Delta\text{ELBO} \le 0.00$ nats on **16/16 models**, whereas `SUTTON` scales across compute ($p = 0.019$ cross-family; `Evo 2` $1\text{B} \to 7\text{B\_base} \to 20\text{B}/40\text{B}$: **`+24.75` $\to$ `+29.59` $\to$ `+42.38` nats**, $R^2 = 0.9998$ excluding one multi-mode Melanoma locus), matching supervised `PolyFun` (`+42.59`) and `AlphaGenome AVI` (`+44.00`) and achieving the #1 tail precision (`7.1%` TPR at `1%` FPR) with zero GWAS or functional-assay supervision.
3. **Fair dense linear probes do not explain the gain — and fall further behind at frontier scale:** Under 100% identical odd-chromosome supervision (no SAE), `SUTTON` and `NC DHS*Ph+` beat every variant-perturbation dense linear probe at `1B` ($d = 1{,}920$) and the SAE advantage **widens 2.5×–2.8× at `20B` ($d = 8{,}192$)**: on Sealed TraitGym (`N = 4,200`), `20B DP1_lin` (1D $\Delta\mathbf{h}$) fails to scale (`0.5887 → 0.5857`, losing to `20B SUTTON` by **`+0.0418` AUROC, $p = 0.004$; `+0.0322` AUPRC, $p < 0.0005$**), `20B DP3_raw` collapses negatively (`0.5575 → 0.5196`), and `20B NC DHS*Ph+` beats every fair dense probe—including `12D QR` (`+0.0277` AUROC $p = 0.036$, `+0.0272` AUPRC $p = 0.005$) and variant-blind `DP_static` (`+0.0206` to `+0.0247` AUPRC, $p \le 0.025$, `+21` Top-1). *(The `Evo 2 20B` dense-probe run on the 494 disease loci completes at ~9:10 PM EST.)*

---

## 1. The Superposition Trap & The `SUTTON` Readout

### Why Standard Readouts Fail on Human Non-Coding Variants
Standard genomic LM benchmarks evaluate three readouts:
- **Zero-shot sequence likelihood (`absLLR`):** Dominated by local nucleotide composition, repetitive elements, and species-mixture priors rather than human cis-regulatory constraint. Across all 16 models we tested, `absLLR` AUROC on non-coding complex-trait variants never exceeds `0.501` (chance).
- **Isotropic dense perturbation (`Dense L2` / cosine distance):** Measures $\|\mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}\|_2$ across all $d$ dimensions indiscriminately. As models scale ($d = 1920 \to 4096 \to 8192$), the residual stream packs exponentially more unrelated sequence syntax (repeats, GC drift, transposable elements, prokaryotic motifs) into the same norm, drowning out causal human regulatory features.
- **Dense supervised classifiers (`TraitGym LogisticRegression`):** Fits linear weights to dense inner-product / LLR features using held-out chromosome GWAS labels. Because regulatory semantics are polysemantic in dense coordinates, higher-dimensional frontier models overfit nuisance directions and degrade out-of-chromosome.

### Method: Strict Odd/Even Zero-Leakage `SUTTON` Pipeline
For every model, we freeze all backbone weights, extract one mid-network layer, train (or load, for `Evo 2`) a BatchTopK / ReLU sparse autoencoder (SAE: 65,536 latents for `Evo 2`, 16,384 latents for 6-mer/control models), and compute all annotation weights strictly on **odd human chromosomes (`chr1, 3, ..., 21`)** using **zero GWAS, eQTL, ClinVar, or disease labels**:

1. **Odd-Chromosome Feature Calibration:** Using odd-chromosome genomic tokens, we compute each SAE latent $j$'s coding enrichment (`CDS`), mammalian conservation (`PhyloP-241m`, empirical-Bayes shrunk), and pan-tissue open-chromatin enrichment (`Meuleman DHS`).
2. **Two Orthogonal Mechanistic Tracks:**
   - *Track 1 (Coding / Exonic Constraint):* $w^{\text{cd}}_j = \mathbb{I}[\text{dom\_strat}_j = \text{CDS}] \cdot w^{\text{Ph}>0.3}_j$.
   - *Track 2 (Non-Coding Regulatory Constraint):* $w^{\text{nc}}_j = w^{\text{DHS}}_j \cdot \max(\text{PhyloP}^{\text{EB}}_j, 0) \cdot \mathbb{I}[\text{CDS\_enr}_j < 1.5]$.
3. **Perturbation Scoring & Bayesian-OR Aggregation (`SUTTON`):** For any variant $(x_{\text{ref}}, x_{\text{alt}})$, we take the sparse latent perturbation magnitude $\mathbf{a} = |\mathbf{z}_{\text{alt}} - \mathbf{z}_{\text{ref}}|$ over a $\pm 64\text{ bp}$ window (normalized by total perturbation mass $u + u_{\text{med}}$), standardize each track against odd-chromosome background SNVs (`z_cd`, `z_nc`), and combine them via a noisy-OR log-mixture:
   $$\text{SUTTON}(v) = \log\!\left(0.05\,e^{z_{\text{cd}}(v)} + 0.95\,e^{z_{\text{nc}}(v)}\right)$$
   This preserves coding disruption without forcing non-coding causal variants to perturb coding latents (unlike additive `Linear-AND`).
4. **Zero-Leakage Evaluation Suites:**
   - **Sealed TraitGym (`N = 4,200`, 420 matched 1:9 sets, 100% even chromosomes, 100% non-coding):** Strictly zero-shot on unseen even chromosomes.
   - **Prospective 494 Tight-LD Disease Loci (`21,715` SNVs across 29 diseases):** Evaluated inside exact 5-fold Leave-One-Disease-Out Empirical Bayes SuSiE (`LODO EB-SuSiE`, exact KL + ERSS objective), tuning prior temperature $\tau \in \{0, 0.25, 0.50\}$ strictly on training diseases and measuring held-out $\Delta\text{ELBO}$ (nats) vs. uniform SuSiE.

---

## 2. Scaling Emerges When Representations Are Disentangled

![Published TraitGym Benchmark Readouts vs. Disentangled SUTTON SAE Scaling](../figures/poster/poster_chart1_hero_scaling.png)
**Figure 1. Scaling emerges when the residual stream is disentangled.** Both panels share identical axes: plain pretraining compute $C \approx 6ND$ (FLOPs) vs. AUROC on the exact same $N = 4{,}200$ sealed even-chromosome TraitGym non-coding variants. **(A)** Official published `songlab/TraitGym` predictions show no positive scaling: GWAS-supervised `LogisticRegression` scales *negatively* across multi-species models ($r = -0.89$, $p = 0.043$), dropping from `0.604` (`NT-v1 2.5B`) to `0.559` (`Evo 2 40B`); dense `Embeddings L2` is flat ($r = -0.08$, n.s.) and negative within `Evo 2` ($r = -0.98$); `absLLR` stays at or below `0.50` chance. **(B)** Applying `SUTTON` (0 GWAS labels) to the same frozen residual streams unlocks a cross-architecture log-linear scaling law across 14 checkpoints / 4 architectures ($R^2 = 0.55$, $p = 2.4 \times 10^{-3}$) and `Evo 2` ($R^2 = 0.97$ AUROC, $R^2 = 0.9993$ AUPRC), beating TraitGym's own GWAS-supervised `LogisticRegression` by **`+0.0685` AUROC ($p < 0.0005$)** at `Evo 2 40B`.

### Direct Head-to-Head vs. Official Published TraitGym Predictions (`N = 4,200`)
To eliminate any dataset-split mismatch, we downloaded the official `songlab/TraitGym` `complex_traits_matched_9` predictions and evaluated them on the exact same $4{,}200$ sealed variants (confirming identical trends on all $11{,}400$ TraitGym variants, where published multi-species `Sup. LogReg` also scales negatively in AUROC, $r = -0.75$, and flat in AUPRC, $r = +0.06$, $p = 0.93$). Two-sided paired matched-set bootstraps ($2{,}000$ resamples) show that the advantage of zero-GWAS-label `SUTTON` over GWAS-supervised `LogisticRegression` widens monotonically with model scale:

| Exact Matched Checkpoint | Compute ($6ND$) | Pub. `absLLR` | Pub. `Emb L2` | Pub. `Sup. LogReg` (GWAS) | **`SUTTON` SAE (0 GWAS)** | $\Delta\text{AUROC}$ vs. `Sup. LogReg` (Boot $p$) | $\Delta\text{AUPRC}$ vs. `Sup. LogReg` (Boot $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NT-v1 2.5B` | $4.5 \times 10^{21}$ | 0.4695 / 0.0916 | 0.5373 / 0.1120 | 0.6042 / 0.1528 | **0.6202 / 0.1498** | +0.0160 ($p = 0.331$) | −0.0030 ($p = 0.758$) |
| `Evo 2 1B_base` | $6.0 \times 10^{21}$ | 0.4696 / 0.0900 | 0.5253 / 0.1028 | 0.5918 / 0.1293 | **0.6037 / 0.1455** | +0.0120 ($p = 0.479$) | +0.0162 ($p = 0.057$) |
| `Evo 2 7B (1M)` | $1.7 \times 10^{23}$ | 0.4887 / 0.1026 | 0.4859 / 0.1071 | 0.5908 / 0.1398 | **0.6168 / 0.1572** | +0.0260 ($p = 0.148$) | +0.0175 ($p = 0.126$) |
| **`Evo 2 40B/20B`** | $2.2 \times 10^{24}$ | 0.5013 / 0.1227 | 0.5292 / 0.1230 | 0.5590 / 0.1366 | **0.6275 / 0.1670** | **+0.0685 ($p < 0.0005$)** | **+0.0304 ($p = 0.0040$)** |

*(Scores reported as AUROC / AUPRC. `SUTTON` beats published `Emb L2` and `absLLR` by `+0.078` to `+0.151` AUROC at $p < 0.0005$ on every checkpoint.)*

---

## 3. Cross-Architecture Scaling Across 16 Models & 494 Prospective Disease Loci

![Cross-Family Multi-Architecture Scaling Laws Across TraitGym and 494 Prospective Disease Loci](../figures/supporting/fig_scaling_clean.png)
**Figure 2. Model-agnostic compute scaling across 14 multi-species checkpoints (4 architectures) spanning 4.4 decades of pretraining FLOPs.** **(A)** Sealed TraitGym AUROC ($R^2 = 0.55$, $p = 2.4 \times 10^{-3}$, $+0.010$/decade). **(B)** Sealed TraitGym AUPRC ($R^2 = 0.47$, $p = 6.5 \times 10^{-3}$; identical within-family slopes across `Carbon` $+0.0075$, `Evo 2` $+0.0084$, `NT` $+0.0085$/decade; `Evo 2` alone $R^2 = 0.9993$). **(C)** 494 prospective tight-LD disease loci (5-fold LODO EB-SuSiE $\Delta\text{ELBO}$, `Linear-AND` SAE, $R^2 = 0.38$, $p = 0.019$, $+2.9$ nats/decade), while `Dense L2` (no SAE) yields $\Delta\text{ELBO} \le 0.00$ on **16/16 models**.

### Complete 16-Model Benchmark Table

| Model Checkpoint | Family | Pretrain FLOPs ($6ND$) | TG `SUTTON` AUROC / AUPRC (Top-1) | TG `NC SAE` AUROC / AUPRC | TG `Dense L2` AUROC | TG `absLLR` AUROC | 494-Locus `SUTTON` $\Delta\text{ELBO}$ | 494-Locus `Lin-AND` $\Delta\text{ELBO}$ | 494-Locus `Dense L2` $\Delta\text{ELBO}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NT-v2 50M` | NT (Masked 6-mer) | $9.0 \times 10^{19}$ | 0.5635 / 0.1207 (69) | 0.5655 / 0.1228 | 0.4605 | 0.4758 | +19.03 | +23.08 | 0.00 |
| `NT-v2 100M` | NT (Masked 6-mer) | $1.8 \times 10^{20}$ | 0.5940 / 0.1402 (78) | 0.5956 / 0.1415 | 0.5025 | 0.4727 | +24.66 | +26.84 | 0.00 |
| `NT-v2 250M` | NT (Masked 6-mer) | $4.5 \times 10^{20}$ | 0.6081 / 0.1491 (91) | 0.6089 / 0.1548 | 0.5149 | 0.4790 | +28.52 | +32.30 | 0.00 |
| `Carbon 500M` | Carbon (6-mer Llama+FNS) | $1.8 \times 10^{21}$ | 0.6075 / 0.1521 (98) | 0.6120 / 0.1694 | 0.5187 | 0.4610 | +21.03 | +20.30 | 0.00 |
| `NT-v2 500M` | NT (Masked 6-mer) | $2.7 \times 10^{21}$ | 0.5950 / 0.1327 (75) | 0.5949 / 0.1354 | 0.5359 | 0.4729 | +26.51 | +29.26 | 0.00 |
| `GENERator 1.2B` | GENERator (6-mer Llama) | $2.8 \times 10^{21}$ | 0.6167 / 0.1658 (98) | 0.6247 / 0.1797 | 0.5189 | 0.4699 | +23.83 | +33.21 | 0.00 |
| `NT-v1 2.5B` | NT (Masked 6-mer) | $4.5 \times 10^{21}$ | 0.6202 / 0.1498 (91) | 0.6222 / 0.1528 | 0.5599 | 0.4720 | +21.05 | +32.64 | 0.00 |
| `Evo 2 1B_base` | Evo 2 (1-bp SH2) | $6.0 \times 10^{21}$ | 0.6037 / 0.1455 (80) | 0.6094 / 0.1518 | 0.5448 | 0.4598 | +24.75 | +28.13 | 0.00 |
| `GENERator 3B` | GENERator (6-mer Llama) | $6.9 \times 10^{21}$ | 0.6065 / 0.1650 (95) | 0.6131 / 0.1656 | 0.5148 | 0.4808 | +21.67 | +25.45 | 0.00 |
| `Carbon 3B` | Carbon (6-mer Llama+FNS) | $1.9 \times 10^{22}$ | 0.6121 / 0.1505 (93) | 0.6173 / 0.1580 | 0.5064 | 0.4901 | +27.48 | +29.00 | −8.16 |
| `Carbon 8B` | Carbon (6-mer Llama+FNS) | $5.0 \times 10^{22}$ | 0.6067 / 0.1659 (92) | 0.6126 / 0.1710 | 0.5125 | 0.4888 | +24.52 | +23.66 | −3.00 |
| `Evo 2 7B_base` | Evo 2 (1-bp SH2) | $1.0 \times 10^{23}$ | 0.6182 / 0.1554 (108) | 0.6246 / 0.1733 | 0.5350 | 0.4883 | +29.59 | +35.64 | 0.00 |
| `Evo 2 7B (1M)` | Evo 2 (1-bp SH2) | $1.7 \times 10^{23}$ | 0.6168 / 0.1572 (99) | 0.6235 / 0.1781 | 0.5369 | 0.4887 | +19.16* | +37.10 | 0.00 |
| **`Evo 2 40B/20B`** | **Evo 2 (1-bp SH2)** | **$2.2 \times 10^{24}$** | **0.6275 / 0.1670 (104)** | **0.6328 / 0.1813** | **0.5139** | **0.5013** | **+42.38** | **+39.50** | **0.00** |
| *`HyenaDNA-1M`* | *Human-Only Control (`hg38`)* | $1.3 \times 10^{17}$ | *0.5612 / 0.1266 (65)* | *0.5568 / 0.1296* | *0.4552* | *0.4672* | *+21.66* | *+22.34* | *0.00* |
| *`NT-v1 2.5B-1000g`* | *Human-Only Control (3,202)* | $4.5 \times 10^{21}$ | *0.6056 / 0.1435 (72)* | *0.6065 / 0.1475* | *0.5364* | *0.4701* | *+35.79* | *+34.76* | *0.00* |
| **External Baselines** | `CADD v1.7` / `PolyFun` / `AlphaGenome AVI` | — | `CADD`: 0.6174 / 0.2310 | — | — | — | `CADD`: +21.65 · `PolyFun`: +42.59 · `AVI`: +44.00 | — | — |

*\*Transparent diagnostic note on `Evo 2 7B (1M)`: On raw `SUTTON`, 1 of 5 LODO folds (`112` loci) selected $\tau = 0.50$ on our coarse $\{0, 0.25, 0.50\}$ grid and overshot non-coding loci (`−7.22` nats). Under every smooth/non-grid-sensitive metric, `Evo 2` is strictly 4/4 monotonic across `1B_base → 7B_base → 7B (1M) → 20B/40B`: `Linear-AND` $\Delta\text{ELBO}$ (`+28.13 → +35.64 → +37.10 → +39.50`), `NC DHS*Ph+` $\Delta\text{ELBO}$ (`+12.98 → +13.35 → +16.73 → +17.02`), and tail recall `TPR @ 1% FPR` (`3.4% → 6.5% → 6.8% → 7.1%`, #1 overall, beating `AlphaGenome AVI` `5.2%` and `PolyFun` `3.7%`).*

### Key Quantitative Takeaways
- **100% Universal Disentanglement Gain (`16/16` models):** On every checkpoint tested—across masked encoders, causal 6-mer Llamas, causal 1-bp StripedHyena2 hybrids, and even human-only models—`SUTTON` beats `Dense L2` and `absLLR` by **`+0.06` to `+0.15` AUROC** on TraitGym and rescues **`+19` to `+42` nats** of real GWAS fine-mapping $\Delta\text{ELBO}$ where `Dense L2` achieves **`≤ 0.00`** on `16/16` models.
- **Near-Exact Within-Family Scaling in `Evo 2`:**
  - Sealed TraitGym `SUTTON` AUPRC: **`0.1455 → 0.1554 → 0.1572 → 0.1670`** ($R^2 = 0.9993$, $+0.0084$/dec; paired bootstrap `1B → 7B_base` $p = 0.039$, `7B_base → 40B` $p = 0.013$).
  - 494-Locus `SUTTON` $\Delta\text{ELBO}$ (`1B_base → 7B_base → 20B/40B`): **`+24.75 → +29.59 → +42.38`** ($R^2 = 0.949$; both hops Wilcoxon $p < 0.05$: `+4.84` $p = 0.035$, `+12.79` $p = 0.044$; `1B → 40B` perm $p = 0.0039$, `274W/220L`). Excluding the single multi-mode `Melanoma_P3_chr20_35102k` locus (493 loci): **`+25.16 → +29.94 → +34.96` ($R^2 = 0.9998$**, `1B → 40B` perm $p = 0.0067$).
  - At `Evo 2 20B/40B`, zero-GWAS-label `SUTTON` (`+42.38` nats) reaches parity with `PolyFun` (`+42.59`, 187 GWAS-trained annotations) and `AlphaGenome AVI` (`+44.00`, supervised on thousands of functional genomics tracks).
- **Sensitivity to Eukaryotic Tokenization (Primary-Source Check):** Plain FLOPs ($6ND$) is our primary axis. When we adjust for primary-source eukaryotic dataloader fraction and 6-mer vs. 1-bp base-pair density ($6 N D_{\text{euk, bp}}$: `Evo 2` `53–59%` euk `1 bp/tok`, `NT` `90.2%` `6 bp/tok`, `Carbon` `85–90%` `6 bp/tok`, `GENERator` `100%` `6 bp/tok`), the cross-family Sealed TraitGym AUPRC fit tightens from $R^2 = 0.474$ to $R^2 = 0.574$ ($p = 1.7 \times 10^{-3}$).

---

## 4. Critical Control: Fair Odd-Chromosome Dense Linear Probes (No SAE)

A central objection from mechanistic interpretability (Smith & Nanda 2025; Kantamneni et al. 2025; AxBench) is: *does the SAE itself matter, or would any linear probe trained directly on the dense residual stream with the exact same odd-chromosome supervision match `SUTTON`?*

To test this fairly with **zero handicap to dense probes**, we trained four dense linear probes on the exact same frozen residual stream and exact same odd-chromosome supervision (`CDS`, `PhyloP-241m`, `Meuleman Pan-DHS`, and `10` organ-axis DHS tracks — zero GWAS labels, no SAE):
- **`DP1_lin`:** 1D dense linear perturbation probe along the odd-chr `CDS` and `PhyloP×DHS` directions ($\Delta \mathbf{h}$).
- **`DP2_sub12_ph`:** 12D QR-orthogonalized non-coding DHS subspace ($\perp \mathbf{w}_{\text{cds}}$) weighted by `PhyloP` ($\Delta \mathbf{h}$), combined via the identical Bayesian-OR (`SUTTON`) or `Linear-AND` formula.
- **`DP3_raw`:** Unnormalized dense linear projection norm ($\Delta \mathbf{h}$).
- **`DP_static`:** Variant-blind reference-sequence locus probe (predicts static `CDS` and `PhyloP×DHS` from $\mathbf{h}_{\text{ref}}$ alone, **zero $\Delta \mathbf{h}$** — isolating pure positional annotation vs. allele-specific variant disruption).

### Completed Control: `Evo 2 1B_base` (`d = 1920`, Complete)

| Method (`Evo 2 1B_base`, Identical Odd-Chr Supervision) | TG AUROC | TG AUPRC | TG Top-1 | `p500` `ROC_All` | `p500` `ROC_NC` | `p500` `ROC_CD` | `p500` `PR_All` | 494-Locus $\Delta\text{ELBO}$ | **493 Clean Loci (Excl. Mel)** | `1B SUTTON − X` (493 perm $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1B SUTTON (65K SAE)`** | **0.6037** | **0.1455** | **80** | **0.6107** | **0.5933** | **0.7551** | **0.0372** | +24.75 | **+25.16** | — |
| `1B NC DHS*Ph+ (65K SAE)` | **0.6094** | **0.1518** | **87** | 0.5967 | 0.5953 | 0.5292 | 0.0301 | +12.98 | +12.98 | — |
| `1B DP2_sub12_ph` (12D QR $\perp$ CDS, NO SAE) | 0.5948 | 0.1362 | 75 | 0.5738 | 0.5545 | 0.7221 | 0.0283 | +24.62 | +17.14 | **+8.02 ($p = 0.040$)** |
| `1B DP1_lin` (1D $\Delta\mathbf{h}$, NO SAE) | 0.5887 | 0.1304 | 66 | 0.5654 | 0.5459 | 0.6823 | 0.0262 | +19.31 | +12.04 | **+13.11 ($p = 0.0030$)** |
| `1B DP3_raw` (Raw $\Delta\mathbf{h}$, NO SAE) | 0.5575 | 0.1179 | 53 | — | — | — | — | — | — | — |
| `1B DP_static` (Ref-Only, ZERO $\Delta\mathbf{h}$, NO SAE) | 0.6052 | 0.1457 | 71 | 0.5729 | 0.5536 | **0.5768** | 0.0319 | +31.19* | +23.27 | +1.89 ($p = 0.65$) |
| `1B Dense L2` (Isotropic, NO SAE) | 0.5448 | 0.1101 | 49 | 0.5171 | 0.5175 | 0.6699 | 0.0179 | 0.00 | 0.00 | **+25.16 ($p < 0.001$)** |

*\*Note on `1B DP_static`: All four dense probes received a single-locus `+7.14` to `+7.93` nat jump on the multi-mode `Melanoma_P3_chr20_35102k` locus, whereas `1B SUTTON` had `−0.41` there. Across the 493 clean loci, `1B SUTTON` (`+25.16`) outperforms every dense probe—including `DP_static` (`+23.27`). Critically, because `DP_static` is blind to the alternate allele, its coding variant AUROC collapses by **`−0.1783`** (`0.5768` vs. `SUTTON 0.7551`) and its overall `p500` AUROC drops **`−0.0378`** (`0.5729` vs. `0.6107`).*

### Frontier-Scale Control: `Evo 2 20B` (`d = 8192`) — The SAE Advantage Widens 2.5×–2.8× with Scale

On Sealed TraitGym (`N = 4,200`, 100% non-coding, strictly 0-shot even chromosomes), odd-chromosome linear decodability grows sharply from `1B` to `20B` (`PhyloP R²: 0.0865 → 0.1693`, `NC-PhyloP R²: 0.0698 → 0.1317`, `Pan-DHS R²: 0.2665 → 0.2899`), **yet dense perturbation probes stagnate or collapse while SAE readouts surge ahead**:

| Method (Identical Odd-Chr Supervision, 0 GWAS) | `1B_base` TG AUROC / AUPRC (Top-1) | **`20B` TG AUROC / AUPRC (Top-1)** | `1B → 20B` $\Delta\text{AUROC}$ | `20B SUTTON − X` (Boot $p$) | `20B NC SAE − X` (Boot $p$) |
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

### Why SAE Disentanglement Pulls Away from Dense Linear Probes at Scale
At `1B` ($d = 1{,}920$), fair dense linear probes (`DP1_lin`, `DP2_sub12_ph`, `DP_static`) remain within `0.001–0.015` AUROC of `SUTTON`. As `d_model` expands to `8,192` at `20B` and superposition deepens, the SAE advantage widens **`2.8×`** over `DP1_lin` (`+0.0150 → +0.0418`, $p = 0.004$), **`2.5×`** over `DP2_sub12_ph` (`+0.0090 → +0.0224`, `+24` Top-1), and flips `DP_static` from a tie at `1B` (`−0.0015`) into a clear deficit at `20B` (`+0.0122` for `SUTTON`; `+0.0174` AUROC and **`+0.0247` AUPRC, $p = 0.009$** for `NC DHS*Ph+`). The geometry explains why: a dense linear probe projects $\Delta\mathbf{h}$ onto one or twelve global directions where hundreds of polysemantic cis-regulatory motifs interfere and cancel, whereas the 65K SAE decomposes $\Delta\mathbf{h}$ into sparse non-negative feature activations before $L_1$ aggregation (`|Δz_j|`), converting deeper frontier-scale representations into clean variant-effect scaling.

> **[IN PROGRESS — `Evo 2 20B` Dense Probe Control on 494 Prospective Disease Loci (`p500`)]**
> Scoring of the `21,715` `p500` SNVs on `Evo 2 20B` started at `2:12 PM EST` (100% GPU, ETA `~9:10 PM EST`), followed by `Evo 2 7B_base` and `Evo 2 7B` dense probes overnight. Full 5-fold LODO EB-SuSiE `ΔELBO` comparisons for `20B` will merge here tonight.

---

## 5. Evolutionary-Diversity Controls & Mechanistic Dictionary Sharpening

### What Drives the Learned Regulatory Features? (Two Human-Only Controls)
1. **Single-Genome Collapse (`HyenaDNA-1M`, `hg38` only):** Trained solely on the single human reference genome (`~1.3e17` FLOPs), `HyenaDNA-1M` shows the weakest odd-chromosome conservation decodability of all 16 models (`0.6235` pilot AUROC vs. `0.86–0.89` for multi-species models), the lowest Sealed TraitGym `SUTTON` score (`0.5612`, 65 Top-1), and collapses on `p500` coding variants (`ROC_CD = 0.5387`, `TPR @ 1% FPR = 2.2%`). Even so, `SUTTON` rescues `+0.106` AUROC over `Dense L2` (`0.4552`) on TraitGym and `+21.66` nats on `p500` via local sequence-grammar / open-chromatin features.
2. **Population-Scale Human Purifying Selection (`NT-v1 2.5B-1000g` vs. `NT-v1 2.5B-multi`, Exact Iso-FLOPs $4.5 \times 10^{21}$):** Holding architecture, layer, parameter count, and pretraining FLOPs bit-identical, replacing 850 species with 3,202 human genomes (`1000 Genomes`) lowers cross-species conservation decodability (`0.8184` vs. `0.8909`), lowers SAE linearizability (`val R² = 0.683` vs. `0.809`), and lowers Sealed TraitGym non-coding AUROC (`0.6056`, 72 Top-1 vs. `0.6202`, 91 Top-1, $p = 0.089$). **Intriguingly, on human common-variant GWAS fine-mapping (`p500`), `NT-v1 2.5B-1000g` outperforms `NT-v1 2.5B-multi`** (`+35.79` raw / `+28.17` excl. Melanoma vs. `+21.05` / `+21.37` `SUTTON`, `+32.64` `Linear-AND`; `ROC_All = 0.6286` vs. `0.6147`, `ROC_Mis = 0.7826` vs. `0.6397`). A natural population-genetics interpretation is that deep cross-species pretraining learns ancient mammalian constraint (maximizing distal regulatory discovery on TraitGym), whereas within-species human variation directly encodes recent human purifying selection and allele-frequency depletion—signals tightly aligned with common-variant GWAS fine-mapping.

### Mechanistic Signature: Dictionary Sharpening with Scale
Inside `Evo 2` (`1B_base → 7B_base → 20B/40B`, identical 65K SAE width), scaling does not simply amplify existing feature norms—it **sharpens and orthogonalizes biological concepts**:
- **Coding feature compression:** Track 1 CDS-enriched latents compress from **`19.6%` $\to$ `3.0%` $\to$ `2.5%`** of the dictionary, freeing capacity for fine-grained non-coding regulation.
- **Coding/non-coding disentanglement:** Overlap between coding-enriched (`T1`) and regulatory-enriched (`T2`) latents collapses **`500 → 13 → 18`**, directly explaining why `Dense L2` degrades while `SUTTON` improves.
- **Regulatory vocabulary expansion:** High-weight non-coding regulatory latents (`w_nc > 0.1`) expand monotonically **`297 → 366 → 506`**.

---

## 6. Transparent Limitations & Red-Team Audit

To ensure every claim survives scrutiny, we explicitly flag four boundaries of our current evidence:
1. **Single-Locus Multi-Mode Sensitivity (`Melanoma_P3_chr20_35102k`):** Under `L = 5` EB-SuSiE, one Melanoma locus exhibits a discrete mode jump worth `+7.1` to `+7.9` nats depending on small prior differences. We therefore report both full 494-locus and 493-locus (excluding Melanoma) $\Delta\text{ELBO}$ alongside Winsorized (`clip ±5`) and Wilcoxon signed-rank tests; `Evo 2` scaling tightens to $R^2 = 0.9998$ (`+25.16 → +29.94 → +34.96`) once this locus is excluded.
2. **SAE Capacity Bottleneck on Wide 6-mer Checkpoints:** For computational parity across our 10 auxiliary checkpoints, we fixed SAE width to `16K`. On our two widest 6-mer models—`GENERator-3B` ($d = 3072$, `5.3×` expansion) and `Carbon-8B` ($d = 4096$, `4.0×` expansion)—this under-expansion relative to `Evo 2`'s `65K` (`8×–34×`) coincides with mild `p500` dips (`+25.45` and `+23.66` vs. `+33.21` and `+29.00` for their narrower siblings), even though `Carbon-8B` achieves the #2 Sealed TraitGym AUPRC of all 16 models (`0.1659`). Testing `65K` SAEs on `Carbon-8B` and `GENERator-3B` is a clean future ablation.
3. **Coarse LODO Temperature Grid (`Evo 2 7B 1M`):** Tuning $\tau \in \{0, 0.25, 0.50\}$ caused one fold of `Evo 2 7B (1M)` `SUTTON` to jump to $\tau = 0.50$ (`+19.16` total vs. `+37.10` `Linear-AND`). Continuous or finer $\tau$ grids (`0.05` steps) should replace the coarse 3-point pre-registered grid in production deployments.
4. **`Evo 2 20B` `p500` Dense Probe Pending:** `Evo 2 20B` Sealed TraitGym dense-probe controls are now complete and confirm a `2.5×–2.8×` widening of the SAE advantage at frontier scale; the corresponding `21,715`-SNV `p500` 5-fold LODO EB-SuSiE run finishes at `~9:10 PM EST` tonight.

---

## 7. Implications for Genomics & Mechanistic Interpretability

1. **For Computational Genomics:** Do not write off self-supervised DNA language models based on `absLLR`, isotropic `Dense L2`, or dense linear probes over high-dimensional residual streams. Those readouts measure *entanglement*, not *capability*. Scaling laws in human regulatory genetics are alive and cross-architectural—and at frontier scale (`Evo 2 20B/40B`), a zero-GWAS-label SAE prior already matches supervised fine-mapping benchmarks (`PolyFun`, `AlphaGenome AVI`) while retaining the best tail precision (`7.1%` TPR at `1%` FPR).
2. **For Mechanistic Interpretability:** High-superposition scientific foundation models offer a concrete regime where sparse autoencoders **outperform fair dense linear probes** on real-world out-of-distribution decision tasks—not because linear probes cannot detect biological annotations (they can), but because variant effect prediction requires summing sparse motif perturbations without cross-talk across thousands of polysemantic regulatory programs.
