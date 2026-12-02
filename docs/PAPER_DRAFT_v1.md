# Update Your Priors: SAEs Uncover Hidden Scaling Laws in Human Genetics and Reach the Fine-Mapping Frontier

*Manuscript Draft v4 · December 1, 2026*  
*Code, full tables, and reproducible figures: [github.com/williamklett/sutton-dna-scaling](https://github.com/williamklett/sutton-dna-scaling)*

---

## Abstract

Prior work has found that training larger genomic language models (gLMs) does not necessarily produce better performance on complex tasks in human genetics. We argue that this pessimism about scaling is motivated by a readout artifact. We present three contributions. First, decomposing the residual stream with a zero-GWAS-calibrated sparse autoencoder across 16 gLMs (4 multi-species architectures and 2 human-only controls) improves all 16 models on TraitGym and prospective fine-mapping, revealing a hidden log-linear scaling law between pretraining compute and biological performance. Second, we introduce **SUTTON**, an SAE-based variant readout whose `Evo 2 20B` instantiation reaches state-of-the-art parity on prospective fine-mapping across 494 tight-LD disease loci (29 diseases) and provides orthogonal signal that improves frontier methods when combined. Third, we show that human genetics presents a concrete out-of-distribution regime where sparse feature decomposition outperforms matched dense linear readouts, with the gap widening at frontier scale. In all, this paper is an argument for the breadth of *The Bitter Lesson*, as presented by Richard Sutton: over time, abundant data and general-purpose computation will likely beat out hand-crafted inductive bias in genomics. To this point, the paper closes with quantitative forecasts for what future, larger biological foundation models may unlock—alongside the physical ceilings that will bound pure sequence scaling.

---

## 1. Finding: Biological Predictive Capabilities Exhibit Previously Obscured Returns to Scale

### 1.1 The Apparent Failure of Scaling Under Published Benchmarks
In natural language and protein modeling, increasing pretraining compute $C \approx 6ND$ yields predictable, monotonic improvements in downstream reasoning and structural accuracy. In human regulatory genetics, however, flagship benchmarks have reported a strikingly different picture. On `TraitGym` (`complex_traits_matched_9`; Benegas et al., 2025), multi-species DNA language models appear to stall or regress as they scale from `1B` to `40B` parameters.

To verify this baseline without any split or metric mismatch, we downloaded all official `songlab/TraitGym` prediction parquets and evaluated every published readout (`absLLR`, `LLR`, `Emb_L2`, and GWAS-trained `Sup. LogReg`) on both the **full `N = 11,400`** benchmark (exact chromosome-weighted AUPRC, global AUPRC, and AUROC) and our **sealed even-chromosome `N = 4,200`** evaluation subset (`420` UK Biobank fine-mapped non-coding causal SNPs `PIP > 0.9` vs. `3,780` MAF/distance/consequence-matched controls `PIP < 0.01`):

| Published Model (`songlab/TraitGym`) | Readout | Full `N=11,400` Chrom-wAUPRC *(TraitGym Metric)* | Full `N=11,400` AUROC | Sealed `N=4,200` AUPRC | Sealed `N=4,200` AUROC | **Our `SUTTON` (`N=4,200`, 0 GWAS)** AUROC / AUPRC | `SUTTON − Sup. LogReg` $\Delta$AUROC / $\Delta$AUPRC (Boot $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `HyenaDNA` *(human-only ctrl)* | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1108 / 0.1021 / 0.1359 | 0.4995 / 0.4705 / 0.5287 | 0.1016 / 0.0928 / 0.1255 | 0.5071 / 0.4660 / 0.5482 | **0.5612 / 0.1266** | +0.0130 / +0.0011 |
| `NT-v1 2.5B` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1000 / 0.1179 / **0.1634** | 0.4685 / 0.5371 / 0.5950 | 0.0916 / 0.1120 / 0.1528 | 0.4695 / 0.5373 / 0.6042 | **0.6202 / 0.1498** *(NC: 0.1528)* | +0.0160 ($p = 0.331$) / −0.0030 ($p = 0.758$) |
| `AIDO.DNA 7B` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1032 / 0.1020 / 0.1521 | 0.4896 / 0.4804 / 0.5830 | 0.0974 / 0.0934 / 0.1567 | 0.4914 / 0.4798 / 0.6014 | — | — |
| `Evo 2 1B_base` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.0976 / 0.1158 / 0.1430 | 0.4760 / 0.5386 / 0.5761 | 0.0900 / 0.1028 / 0.1293 | 0.4696 / 0.5253 / 0.5918 | **0.6037 / 0.1455** | +0.0120 ($p = 0.479$) / +0.0162 ($p = 0.057$) |
| `Evo 2 7B (1M)` | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1146 / 0.1245 / 0.1499 | 0.4902 / 0.4942 / 0.5845 | 0.1026 / 0.1071 / 0.1398 | 0.4887 / 0.4859 / 0.5908 | **0.6168 / 0.1572** | +0.0260 ($p = 0.148$) / +0.0175 ($p = 0.126$) |
| **`Evo 2 40B/20B`** | `absLLR` / `Emb_L2` / `Sup. LogReg` | 0.1388 / 0.1314 / 0.1527 | 0.5101 / 0.5408 / **0.5605** | 0.1227 / 0.1230 / 0.1366 | 0.5013 / 0.5292 / **0.5590** | **0.6275 / 0.1670** *(NC: 0.1813)* | **+0.0685 ($p < 0.0005$)** / **+0.0304 ($p = 0.0040$)** |

This direct audit clarifies a crucial nuance between AUROC and AUPRC:
- On TraitGym's primary **AUPRC** metric, `Evo 2` official readouts *do* rise modestly (`absLLR`: `0.098 → 0.139` full chrom-weighted, starting below the `0.10` random baseline; `Sup. LogReg`: `0.143 → 0.153`), yet **cross-family `Sup. LogReg` AUPRC is completely flat across FLOPs** (`r = +0.06, p = 0.93` on full `11,400`; `r = −0.32, p = 0.61` on `N = 4,200`) because `Evo 2 40B` (`0.1527`) still trails smaller `NT-v1 2.5B` (`0.1634`).
- On **AUROC**, published GWAS-supervised `Sup. LogReg` **genuinely degrades at `Evo 2 40B`** on both `N = 11,400` (`0.5845 → 0.5605`, cross-family $r = -0.75$) and `N = 4,200` (`0.5908 → 0.5590`, cross-family $r = -0.89, p = 0.043$), while zero-shot `absLLR` never exceeds `0.510` AUROC and dense `Emb_L2` hovers around `0.48–0.54`.

### 1.2 The Core Finding: Strong Compute Scaling Was Present All Along

![Scaling laws emerge in human genetics once DNA LM representations are disentangled](../figures/poster_chart1_hero_scaling.png)
**Figure 1. Scaling laws in human genetics are obscured by entangled readouts and revealed by residual-stream decomposition.** Both panels share identical axes: pretraining compute $C \approx 6ND$ (FLOPs) vs. AUROC on the exact same $N = 4{,}200$ sealed even-chromosome TraitGym non-coding variants. **(A)** Official published `songlab/TraitGym` readouts show negative AUROC scaling for GWAS-supervised `Sup. LogReg` ($r = -0.89$, $p = 0.043$, dropping to `0.559` at `Evo 2 40B`), flat dense `Emb_L2` ($r = -0.08$), and near-chance `absLLR` (`≤ 0.501`). **(B)** Applying zero-GWAS-label `SUTTON` to the same frozen residual streams recovers a log-linear scaling law across `14` multi-species models spanning `4` architectures ($R^2 = 0.55$, $r = +0.74$, $p = 2.4 \times 10^{-3}$, `+0.0096` AUROC/decade) and near-deterministic scaling within `Evo 2` ($R^2 = 0.972$ AUROC, $R^2 = 0.9993$ AUPRC), beating published GWAS-supervised `Evo 2 40B Sup. LogReg` by **`+0.0685` AUROC ($p < 0.0005$)** and **`+0.0304` AUPRC ($p = 0.0040$)**.

Crucially, `SUTTON` uses **zero GWAS labels, zero disease labels, and zero even-chromosome DNA**. The biological scaling law in Figure 1B was already encoded inside the frozen weights of these models; only the readout changed.

---

## 2. Explanation: Why Conventional Readouts Fail — Representational Interference

Why do `absLLR`, isotropic `Dense L2`, and even GWAS-supervised dense linear probes miss scaling signals that are demonstrably present in the exact same frozen hidden layer?

### 2.1 Three Failure Modes of Entangled Dense Readouts
1. **Output probability (`absLLR`) collapses diverse constraints into a single scalar:** Next-token probability shifts are dominated by local nucleotide composition, repetitive elements, codon periodicity, and the model's multi-species pretraining mixture (e.g., `~40%–47%` prokaryotic DNA in `Evo 2`) rather than human cis-regulatory constraint.
2. **Isotropic embedding distance (`Dense L2`) dilutes signal as capacity grows:** Measuring $\|\mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}\|_2$ weights all $d$ dense coordinates equally. As model width grows (`1,920 → 4,096 → 8,192`), the residual stream absorbs vastly more non-regulatory sequence syntax (transposable elements, GC drift, lineage-specific repeats), swamping causal regulatory perturbations. Indeed, on our `494` prospective GWAS loci, `Dense L2` yields **`ΔELBO ≤ 0.00` nats on `16/16` models**—and within `Evo 2`, Sealed TraitGym `Dense L2` AUROC scales *negatively* from `0.5448` (`1B`) to `0.5139` (`20B`).
3. **Low-rank dense linear probes suffer representational interference in perturbation space:** Human cis-regulation is not a 1D or 12D linear subspace—it is a high-rank union of hundreds of localized motif and chromatin programs (`506` high-weight non-coding latents in `Evo 2 20B`). Projecting a single-nucleotide perturbation $\Delta\mathbf{h} = \mathbf{h}_{\text{alt}} - \mathbf{h}_{\text{ref}}$ onto a small set of global dense directions causes signed perturbations across distinct motifs to interfere and lets irrelevant background variance leak in. By contrast, decomposing $\mathbf{h}$ through a `BatchTopK` SAE applies nonlinear gating (`ReLU + TopK`) that zeroes inactive background features before summing weighted magnitudes $|\Delta z_j|$. *Epistemic note:* this behavior is consistent with **overcomplete superposition** ($F > d$), but could also arise from **high-rank sparse gating** over nearly orthogonal regulatory features inside $\mathbb{R}^{8192}$ ($506 \ll 8{,}192$); cleanly separating those two mechanisms requires an undercomplete-vs-overcomplete SAE width ablation ($F = 4\text{K}, 8\text{K}, 65\text{K}$ at fixed $d = 8{,}192$), which we flag in Section 6.

### 2.2 Critical Mechanistic Test: Fair Odd-Chromosome Dense Linear Probes (`No SAE`)
To test this explanation directly—and address the central mechanistic-interpretability critique that well-tuned dense linear probes might match SAEs (Smith & Nanda, 2025; Kantamneni et al., 2025; *AxBench*)—we trained **four fair dense linear probes** (`step9g_gcp_dense_probe_control.py`, **no SAE**, zero GWAS labels) on the **exact same frozen layer** and **exact same odd-chromosome supervision** (`CDS`, `PhyloP-447`, `Meuleman Pan-DHS`, and `10` organ-axis DHS tracks):
- **`DP1_lin`:** 1D dense linear perturbation probe along odd-chr `CDS` and `PhyloP×DHS` directions ($\Delta\mathbf{h}$).
- **`DP2_sub12_ph`:** 12D QR-orthogonalized non-coding DHS subspace ($\perp \mathbf{w}_{\text{cds}}$) weighted by `PhyloP` ($\Delta\mathbf{h}$), aggregated via the identical Bayesian-OR (`SUTTON`) or `Linear-AND` formula.
- **`DP3_raw`:** Unnormalized dense linear projection norm ($\Delta\mathbf{h}$).
- **`DP_static`:** Variant-blind reference-sequence locus probe (predicts static `CDS` and `PhyloP×DHS` from $\mathbf{h}_{\text{ref}}$ alone, **zero $\Delta\mathbf{h}$**, isolating positional annotation from allele-specific disruption).

#### Result A — `Evo 2 1B_base` (`d = 1,920`, Complete Sealed TraitGym + 494 Disease Loci)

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

*\*All four `1B` dense probes received a single-locus `+7.14` to `+7.93` nat mode jump on `Melanoma_P3_chr20_35102k`, where `1B SUTTON` had `−0.41`. On the `493` clean loci, `1B SUTTON` (`+25.16`) beats every dense probe, while allele-blind `DP_static` suffers a **`−0.1783`** coding AUROC collapse (`0.5768` vs. `SUTTON 0.7551`) and **`−0.0378`** overall `p500` AUROC drop.*

#### Result B — Frontier Scale `Evo 2 20B` (`d = 8,192`): The SAE Advantage Widens `2.5×–4.9×` Across Both TraitGym and 494 Disease Loci

From `1B` to `20B`, odd-chromosome linear decodability rises dramatically (`PhyloP` $R^2$: `0.0865 → 0.1693`; `NC-PhyloP` $R^2$: `0.0698 → 0.1317`; `Pan-DHS` $R^2$: `0.2665 → 0.2899`), **confirming the `20B` residual stream encodes substantially richer biological features**. Yet on both Sealed TraitGym (`N = 4,200`) and all `494` prospective tight-LD disease loci (`21,715` SNVs, 5-fold LODO EB-SuSiE), **dense perturbation probes stall or regress on non-coding variants while SAE readouts surge ahead**:

| Method (Identical Odd-Chr Supervision, 0 GWAS) | `1B → 20B` TG AUROC (AUPRC) | `20B` `p500` `ROC_All` / `NC` / `CD` | `1B → 20B` 494-Locus $\Delta\text{ELBO}$ | `1B → 20B` Clean-493 $\Delta\text{ELBO}$ | **`20B` NC (454) / CD (40) $\Delta\text{ELBO}$** | `20B SUTTON − X` (All 494 / Clean 493 Boot $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SUTTON (65K SAE)`** | `0.6037 →` **0.6275** (`0.1670`, 104 T1) | **0.6062 / 0.5882 / 0.7688** | `+24.75 →` **+42.38** | `+25.16 →` **+34.96** | **+19.49** / +22.89 *(1B NC: +9.16)* | — |
| `NC DHS*Ph+ (65K SAE)` | `0.6094 →` **0.6328** (`0.1813`, 109 T1) | 0.5899 / **0.5889** / 0.5325 | `+12.98 →` +17.02 | `+12.98 →` +17.23 | +16.10 / +0.93 | — |
| `DP_static` (Ref-Only OR, ZERO $\Delta\mathbf{h}$, NO SAE) | `0.6052 →` 0.6153 (`0.1566`, 88 T1) | 0.5650 / 0.5461 / 0.5872 | `+31.19 →` +33.37 | `+23.27 →` +25.64 | +9.39 / +23.98 *(1B NC: +8.95)* | **+9.01 ($p = 0.013$)** / **+9.31 ($p = 0.014$)** |
| `DP2_sub12_ph` (12D QR $\perp$ CDS OR, NO SAE) | `0.5948 →` 0.6051 (`0.1541`, 80 T1) | 0.5469 / 0.5261 / 0.7345 | `+24.62 →` +27.65 | `+17.14 →` +19.81 | **+3.43** / +24.23 *(1B NC: +5.32)* | **+14.73 ($p < 5\text{e-}4$)** / **+15.14 ($p < 5\text{e-}4$)** |
| `DP1_lin` (1D $\Delta\mathbf{h}$ OR, NO SAE) | `0.5887 →` **0.5857** (`0.1349`, 75 T1) | 0.5288 / **0.5069** / 0.7468 | `+19.31 →` +19.75 | `+12.04 →` **+12.01** | **−3.60** / +23.34 *(1B NC: +1.90)* | **+22.63 ($p < 5\text{e-}4$)** / **+22.95 ($p < 5\text{e-}4$)** |
| `DP2_sub12` (12D QR unwt OR, NO SAE) | — | 0.5338 / 0.5119 / 0.7394 | `−3.12 →` +15.82 | `−3.12 →` +8.33 | **−3.30** / +19.13 | **+26.56 ($p < 5\text{e-}4$)** / **+26.63 ($p = 5\text{e-}4$)** |
| `DP3_raw` (Raw $\Delta\mathbf{h}$ proj OR, NO SAE) | `0.5575 →` **0.5196** (`0.1132`, 46 T1) | 0.5090 / **0.4883** / 0.7584 | `0.00 →` **−5.36** | `0.00 →` **−5.36** | **−9.76** / +4.40 | **+47.74 ($p < 5\text{e-}4$)** / **+40.31 ($p < 5\text{e-}4$)** |
| `DP_ph_only` / `DP_dhs_only` (linear, NO SAE) | — | 0.5514 / 0.4662 *(All)* | `0.00 →` +8.31 / 0.00 | `0.00 →` +8.41 / 0.00 | **−8.13** / 0.00 *(NC)* | **+34.07 / +42.38 ($p < 5\text{e-}4$)** |
| `Dense L2` (Isotropic $\Delta\mathbf{h}$, NO SAE) | `0.5448 →` **0.5139** (`0.1098`, 49 T1) | 0.4980 / **0.4810** / 0.7644 | `0.00 →` **0.00** | `0.00 →` **0.00** | **0.00** / 0.00 | **+42.38 ($p < 5\text{e-}4$)** / **+34.96 ($p < 5\text{e-}4$)** |

This provides direct, decisive confirmation of the non-coding interference mechanism across both benchmarks:
- **Widening SAE advantage with scale:** On Sealed TraitGym (`N = 4,200`), the `SUTTON` lead widens **`2.8×`** over `DP1_lin` (`+0.0150 → +0.0418`, $p = 0.004$) and **`2.5×`** over `DP2_sub12_ph` (`+0.0090 → +0.0224`; `NC SAE` beats `DP2_sub12_ph` by `+0.0277` AUROC $p = 0.036$, `+0.0272` AUPRC $p = 0.005$, `+29` Top-1, and beats `DP_static` by `+0.0247` AUPRC $p = 0.009$, `+21` Top-1). On `493` clean prospective fine-mapping loci, `SUTTON`'s lead over `DP_static` widens **`4.9×`** (`+1.89` n.s. at `1B` → **`+9.31` nats, $p = 0.0135$ at `20B`**), its lead over `DP2_sub12_ph` nearly **doubles** (`+8.02` → **`+15.14` nats, $p < 5\text{e-}4$**), and its lead over `DP1_lin` widens **`1.75×`** (`+13.11` → **`+22.95` nats, $p < 5\text{e-}4$**).
- **Smoking-gun coding vs. non-coding split (`1B → 20B`):** On the `40` coding loci, dense probes scale *positively* (`DP1_lin`: `+17.42 → +23.34` nats, `ROC_CD 0.682 → 0.747`; `DP2_sub12_ph`: `+19.30 → +24.23` nats), matching `SUTTON` (`+22.89` nats). On the **`454` non-coding disease loci (`92%` of GWAS)**, every dense perturbation probe **collapses with scale** (`DP1_lin`: `+1.90 → −3.60` nats, `ROC_NC 0.546 → 0.507`; `DP2_sub12_ph`: `+5.32 → +3.43` nats, `ROC_NC 0.554 → 0.526`; `DP_static`: flat `+8.95 → +9.39`), whereas **`SUTTON` more than doubles (`+9.16 → +19.49` nats—`2.1×` `DP_static` and `5.7×` `DP2_sub12_ph`)**. Dense linear probes can extract low-rank coding conservation, but high-rank non-coding regulatory geometry requires sparse decomposition.

### 2.3 Direct Mechanistic Evidence: Dictionary Sharpening Inside `Evo 2`
Comparing identical-width `65,536`-latent SAEs across `Evo 2 1B_base → 7B_base → 20B/40B` reveals the internal representational transition driving scaling:
- **Coding feature compression:** Track 1 `CDS`-dominant latents compress from **`19.6% → 3.0% → 2.5%`** of the dictionary, freeing representational capacity for non-coding cis-regulation.
- **Coding/non-coding orthogonalization:** Overlap between coding-enriched (`T1`) and regulatory-enriched (`T2`) latents collapses **`500 → 13 → 18`**, explaining why isotropic `Dense L2` fails as concepts disentangle into finer sparse axes.
- **Regulatory vocabulary expansion:** High-weight non-coding regulatory latents (`w_nc > 0.1`) expand monotonically **`297 → 366 → 506`**.

---

## 3. Demonstration: Sparse Feature Decomposition Recovers Universal Compute Scaling Across Model Families

### 3.1 The Zero-Leakage Odd-Chromosome `SUTTON` Pipeline
To test whether sparse decomposition recovers scaling across arbitrary DNA LM architectures without GWAS supervision, we apply an identical **odd-chromosome-only (`chr1, 3, …, 21`)** pipeline to all **16 checkpoints**:

1. **Layer Selection (`odd_ref_512`):** Select the single frozen mid-layer with highest odd-chr ridge-probe `PhyloP` AUROC (`block 19/26` fixed for `Evo 2 20B/40B`).
2. **Unsupervised `BatchTopK` SAE Training (`61M bp` odd-chr `hg38`):** Train a `BatchTopK` SAE (`k = 64`; `65,536` latents for `Evo 2`, `16,384` for 6-mer/control models) on `61M bp` of RepeatMasker-balanced odd-chr `GRCh38` DNA (`step6c_train_evo2_20b_human_sae.py`). Zero labels enter SAE training.
3. **Odd-Chromosome Empirical Feature Profiling:** Pass two odd-chr panels through the frozen LM + SAE:
   - **`odd_ref_512` (`512` windows × `2,049 bp` = `1,016,320` central tokens):** Stratified evenly (`64` windows = `127,040` tokens each) across **8 genomic strata** from `GENCODE v44` + `ENCODE cCREs`: `CDS`, `UTR`, `lncRNA_exon`, `genic_nonexonic` (introns), `promoter`, `enhancer`, `CTCF`, and `genomic_random`. We compute Empirical-Bayes mammalian conservation (`PhyloP-447way`, $\text{ph\_eb}_j = \frac{n_j}{n_j + 50}(\overline{\text{PhyloP}}_j - \mu_{\text{PhyloP}})$) and stratum fold-enrichment ($\text{enr}_{j,s} = (\bar{z}_{j,s}+10^{-5})/(\bar{z}_{j,\text{all}}+10^{-5})$). Separately, we profile 28 curated human TF/RNA motifs (`CTCF`, `CREB/ATF`, `NF-κB`, `NF-Y/CCAAT`, `SP1/GC`, `C/EBP`, `RFX`, `5'SS`, `RBFOX`) purely as post-hoc interpretability labels (never in the score).
   - **`odd_dhs_12k` (`12,000` odd-chr loci):** `10,000` `ENCODE / Meuleman` organ DHS summits (`1,000` per organ across `10` organs) vs. `2,000` closed-chromatin controls: $w^{\text{dhs}}_j = \max\!\left(\ln\frac{\bar{z}^{\text{DHS}}_j + 0.02}{\bar{z}^{\text{bg}}_j + 0.02}, 0\right)$.
4. **Two-Track Latent Weights & Perturbation-Share Normalization:**
   - *Track 1 (Coding):* $w^{\text{cds}}_j = \mathbb{I}[\text{ph\_eb}_j > 0.3] \cdot \mathbb{I}[\arg\max_s \text{enr}_{j,s} = \text{CDS}]$
   - *Track 2 (Non-Coding Regulatory):* $w^{\text{nc}}_j = w^{\text{dhs}}_j \cdot \max(\text{ph\_eb}_j, 0) \cdot \mathbb{I}[\text{enr}_{j,\text{CDS}} < 1.5]$
   - For any variant $(x_{\text{ref}}, x_{\text{alt}})$, sum bidirectional SAE perturbations within `±64 bp`, $a_j = |\Delta z_j|^{\text{loss}} + |\Delta z_j|^{\text{gain}}$ ($u = \sum_j a_j$), and normalize by $u + m_{\text{odd}}$ (median shift across `2,952` odd-chr common `1000G` SNPs excluding $\pm 2\text{ Mb}$ around HD loci):
     $$s_{\text{cds}} = \frac{\sum_j a_j w^{\text{cds}}_j}{u + m_{\text{odd}}}, \qquad s_{\text{nc}} = \ln\!\left(1 + \frac{\sum_j a_j w^{\text{nc}}_j}{u + m_{\text{odd}}}\right)$$
5. **Odd-Chromosome Standardization & Bayesian-OR Aggregation (`SUTTON`):** Z-score $s_{\text{cds}}$ and $s_{\text{nc}}$ strictly on `odd_common_snps_2952`, clip ($z_{\text{cds}} \in [-3, 8]$, $z_{\text{nc}} \in [-3, 5]$), and combine via a fixed 5% coding / 95% non-coding Bayesian-OR:
   $$\text{SUTTON}(v) = \operatorname{logaddexp}\!\big(\ln(0.05) + z_{\text{cds}}(v),\; \ln(0.95) + z_{\text{nc}}(v)\big)$$
   Re-standardize once on odd chromosomes (`z_sutton_frozen`), then **freeze 100%** before any even-chromosome or clinical evaluation.

### 3.2 Model Taxonomy & Complete 16-Model Compute-Scaling Demonstration

![Cross-Family Multi-Architecture Scaling Laws](../figures/fig_scaling_clean.png)
**Figure 2. Cross-architecture compute scaling across 14 multi-species DNA LMs (4 families) spanning 4.4 decades of pretraining FLOPs.** **(A)** Sealed TraitGym AUROC ($R^2 = 0.55$, $p = 2.4 \times 10^{-3}$, `+0.0096`/dec). **(B)** Sealed TraitGym AUPRC ($R^2 = 0.47$, $p = 6.5 \times 10^{-3}$; matched within-family slopes across `Carbon` `+0.0075`, `Evo 2` `+0.0084`, `NT` `+0.0085`/dec; `Evo 2` $R^2 = 0.9993$). **(C)** 494 prospective tight-LD disease loci (`Linear-AND` SAE, $R^2 = 0.38$, $p = 0.019$, `+2.89` nats/dec), while `Dense L2` yields `≤ 0.00` on `16/16` models.

| Model Checkpoint | Architecture & Objective (Euk. Corpus) | Pretrain FLOPs ($6ND$) | SAE $F / L_0$ | TG `SUTTON` AUROC / AUPRC (Top-1) | TG `NC SAE` AUROC / AUPRC | TG `Dense L2` AUROC / AUPRC | TG `absLLR` AUROC / AUPRC | 494-Locus `SUTTON` $\Delta\text{ELBO}$ | 494-Locus `Lin-AND` $\Delta\text{ELBO}$ | 494-Locus `Dense L2` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NT-v2 50M` | Bidir. 6-mer MLM (850 sp, `90%` euk) | $9.0 \times 10^{19}$ | 16K / 61.7 | 0.5635 / 0.1207 (69) | 0.5655 / 0.1228 | 0.4605 / 0.0901 | 0.4758 / 0.0950 | +19.03 | +23.08 | 0.00 |
| `NT-v2 100M` | Bidir. 6-mer MLM (`90%` euk) | $1.8 \times 10^{20}$ | 16K / 63.4 | 0.5940 / 0.1402 (78) | 0.5956 / 0.1415 | 0.5025 / 0.1000 | 0.4727 / 0.0922 | +24.66 | +26.84 | 0.00 |
| `NT-v2 250M` | Bidir. 6-mer MLM (`90%` euk) | $4.5 \times 10^{20}$ | 16K / 64.5 | 0.6081 / 0.1491 (91) | 0.6089 / 0.1548 | 0.5149 / 0.1047 | 0.4790 / 0.0924 | +28.52 | +32.30 | 0.00 |
| `Carbon 500M` | Causal 6-mer Llama + **FNS** (`85%` euk) | $1.8 \times 10^{21}$ | 16K / 71.3 | 0.6075 / 0.1521 (98) | 0.6120 / 0.1694 | 0.5187 / 0.1077 | 0.4610 / 0.0902 | +21.03 | +20.30 | 0.00 |
| `NT-v2 500M` | Bidir. 6-mer MLM (`90%` euk) | $2.7 \times 10^{21}$ | 16K / 64.4 | 0.5950 / 0.1327 (75) | 0.5949 / 0.1354 | 0.5359 / 0.1107 | 0.4729 / 0.0921 | +26.51 | +29.26 | 0.00 |
| `GENERator 1.2B` | Causal 6-mer Llama (`100%` euk) | $2.8 \times 10^{21}$ | 16K / 72.4 | 0.6167 / 0.1658 (98) | 0.6247 / 0.1797 | 0.5189 / 0.1054 | 0.4699 / 0.0956 | +23.83 | +33.21 | 0.00 |
| `NT-v1 2.5B` | Bidir. 6-mer MLM (`90%` euk) | $4.5 \times 10^{21}$ | 16K / 66.3 | 0.6202 / 0.1498 (91) | 0.6222 / 0.1528 | 0.5599 / 0.1182 | 0.4720 / 0.0933 | +21.05 | +32.64 | 0.00 |
| `Evo 2 1B_base` | Causal 1-bp StripedHyena2 (`53%` euk) | $6.0 \times 10^{21}$ | 65K / 65.2 | 0.6037 / 0.1455 (80) | 0.6094 / 0.1518 | 0.5448 / 0.1101 | 0.4598 / 0.0889 | +24.75 | +28.13 | 0.00 |
| `GENERator 3B` | Causal 6-mer Llama (`100%` euk) | $6.9 \times 10^{21}$ | 16K / 70.4 | 0.6065 / 0.1650 (95) | 0.6131 / 0.1656 | 0.5148 / 0.1061 | 0.4808 / 0.0989 | +21.67 | +25.45 | 0.00 |
| `Carbon 3B` | Causal 6-mer Llama + **FNS** (`89%` euk) | $1.9 \times 10^{22}$ | 16K / 61.8 | 0.6121 / 0.1505 (93) | 0.6173 / 0.1580 | 0.5064 / 0.1017 | 0.4901 / 0.1000 | +27.48 | +29.00 | −8.16 |
| `Carbon 8B` | Causal 6-mer Llama + **FNS** (`90%` euk) | $5.0 \times 10^{22}$ | 16K / 69.5 | 0.6067 / 0.1659 (92) | 0.6126 / 0.1710 | 0.5125 / 0.1067 | 0.4888 / 0.1049 | +24.52 | +23.66 | −3.00 |
| `Evo 2 7B_base` | Causal 1-bp StripedHyena2 (`53%` euk) | $1.0 \times 10^{23}$ | 65K / 67.4 | 0.6182 / 0.1554 (108) | 0.6246 / 0.1733 | 0.5350 / 0.1097 | 0.4883 / 0.1014 | +29.59 | +35.64 | 0.00 |
| `Evo 2 7B (1M)` | Causal 1-bp SH2 (`59%` euk, 1M ctx) | $1.7 \times 10^{23}$ | 65K / 67.2 | 0.6168 / 0.1572 (99) | 0.6235 / 0.1781 | 0.5369 / 0.1075 | 0.4887 / 0.1026 | +19.16* | +37.10 | 0.00 |
| **`Evo 2 40B/20B`** | **Causal 1-bp SH2 (`57%` euk, 1M ctx)** | **$2.2 \times 10^{24}$** | **65K / 70.7** | **0.6275 / 0.1670 (104)** | **0.6328 / 0.1813** | **0.5139 / 0.1098** | **0.5013 / 0.1227** | **+42.38** | **+39.50** | **0.00** |
| *`HyenaDNA-1M`* | *Human-only 1-bp Causal (`hg38`)* | $1.3 \times 10^{17}$ | 16K / 37.5 | *0.5612 / 0.1266 (65)* | *0.5568 / 0.1296* | *0.4552 / 0.0890* | *0.4672 / 0.0932* | *+21.66* | *+22.34* | *0.00* |
| *`NT-v1 2.5B-1000g`* | *Human-only 6-mer MLM (`3,202` 1000G)* | $4.5 \times 10^{21}$ | 16K / 62.9 | *0.6056 / 0.1435 (72)* | *0.6065 / 0.1475* | *0.5364 / 0.1124* | *0.4701 / 0.0911* | *+35.79* | *+34.76* | *0.00* |

### 3.3 Key Scaling Diagnostics, Evolutionary-Diversity Controls, & Boundary Audits
- **100% Universal Disentanglement Gain (`16/16`):** Every single checkpoint—across masked 6-mer encoders, causal 6-mer Llamas with or without Factorised Nucleotide Supervision (`FNS`), 1-bp StripedHyena2 hybrids, and human-only controls—improves by **`+0.059` to `+0.114` AUROC** and **`+0.022` to `+0.060` AUPRC** over `Dense L2`, and by **`+0.088` to `+0.147` AUROC** over `absLLR`.
- **Compute-Axis Robustness:** Adjusting plain FLOPs ($6ND$) for primary-source eukaryotic dataloader fraction and 6-mer vs. 1-bp base-pair density ($C_{\text{euk, bp}}$) tightens cross-family Sealed TraitGym AUPRC scaling from $R^2 = 0.474$ to **$R^2 = 0.574$ ($p = 1.7 \times 10^{-3}$)** (`NC SAE`: $R^2 = 0.564, p = 2.0 \times 10^{-3}$).
- **What Drives the Learned Signal? (Two Human-Only Evolutionary Controls):**
  1. *Single-genome collapse (`HyenaDNA-1M`, `hg38` only):* Weakest conservation decodability (`0.6235` pilot AUROC vs. `0.86–0.89` multi-species), lowest Sealed TraitGym `SUTTON` (`0.5612`, 65 Top-1), and coding collapse on `p500` (`ROC_CD = 0.5387`, `2.2%` TPR @ 1% FPR)—confirming multi-species sequence diversity is necessary to learn deep constraint.
  2. *Ancient mammalian constraint vs. recent human purifying selection (`NT-v1 2.5B-1000g` vs. `NT-v1 2.5B-multi`, exact iso-FLOPs $4.5 \times 10^{21}$):* Replacing 850 species with 3,202 human genomes lowers cross-species conservation decodability (`0.8184` vs. `0.8909`), lowers SAE linearizability (`val R² = 0.683` vs. `0.809`), and lowers TraitGym non-coding AUROC (`0.6056` vs. `0.6202`, $p = 0.089$), **yet outperforms `NT-v1 2.5B-multi` on common-variant GWAS fine-mapping (`p500`)** (`+35.79` / `+28.17` excl. Mel vs. `+21.05` / `+21.37`; `ROC_All = 0.6286` vs. `0.6147`; `ROC_Mis = 0.7826` vs. `0.6397`). Cross-species pretraining captures deep ancient constraint, whereas population-scale human variation encodes recent human purifying selection.
- **Secondary Non-Coding Sanity Check — TraitGym Mendelian (`N = 740`, `74` even-chr groups):** `20B` conserved-SAE readouts reach **`0.8214` AUROC / `0.4561` chrom-weighted AUPRC / `37/74` (`50.0%`) Top-1** (`ph03_share`: `0.8098 / 0.4601`), far above `20B Dense L2` (`0.6822 / 0.3083 / 18`) and unfiltered `SAE L1` (`0.6470 / 0.2145 / 17`).
- **Conservation-Stratum Boundary Audit (`stage32_sealed_4200_strata.tsv`):** On low-frequency variants (`MAF ≤ 0.05`, `n = 920`), `20B SAE` reaches `0.621` AUROC (`+0.041` over `Dense L2`). On strictly **unconserved / fast-evolving** non-coding sites (`PhyloP ≤ 0`, `n = 2,394`; `PhyloP ≤ −0.5`, `n = 1,502`; distal `>10 kb & PhyloP ≤ 0`, `n = 1,495`), all evolutionary models (`SUTTON`/`M4`, `PhyloP-241m`, `CADD v1.7`, `GPN-MSA`) sit near `0.51–0.55` AUROC whereas assay-supervised `Enformer L2` (`0.635–0.683`) and `Borzoi L2` (`0.599–0.668`) retain signal—identifying the precise physical boundary where evolutionary sequence modeling and functional-genomics assays are complementary.

---

## 4. Validation: Recovered Scaling Translates Into Genuine Biological & Clinical Utility

Benchmark scaling would matter little if the recovered representations were an evaluation artifact. We validate genuine biological and clinical utility across three independent, progressively stricter downstream settings: (1) **prospective multi-disease GWAS fine-mapping (`494` loci, `29` diseases)**, (2) **additive synergy with supervised functional-genomics oracles**, and (3) **zero-shot clinical deployment on Huntington's disease (`GeM-HD 2025` + `FUMA` integration)**.

### 4.1 Prospective Fine-Mapping Across 494 Tight-LD Disease Loci (`29` EBI GWAS Diseases)

![SUTTON matches supervised fine-mapping priors and improves every baseline when combined](../figures/poster_chart2_sutton_finemapping.png)
**Figure 3. Prospective fine-mapping validation across 494 held-out even-chromosome tight-LD loci (`21,715` SNVs, `29` EBI GWAS diseases, 5-fold LODO `EB-SuSiE`, `1000G EUR` LD).** Zero-GWAS-label `SUTTON` reaches parity with supervised fine-mapping benchmarks (`PolyFun`, `AlphaGenome AVI`) and improves every external prior when combined.

| Category | Prior Method | `ΔELBO` All (`494`) | **`ΔELBO` Clean (`493`, Excl. Mel)** | `ΔELBO` NC | `ΔELBO` CD | Perm $p$ | Solo `ROC_All` | Solo `PR_All` | `ROC_NC` | `ROC_CD` | `ROC_Mis` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combo** | **`AlphaGenome AVI + SUTTON`** | **+53.10** | **+45.50** | +14.10 | **+39.00** | 0.0003 | 0.6140 | 0.0435 | 0.5950 | 0.7586 | 0.6386 |
| **Combo** | **`PolyFun BLF + SUTTON`** | **+48.96** | **+41.02** | +12.07 | +36.89 | 0.0012 | **0.6256** | 0.0415 | **0.6102** | 0.7365 | 0.6613 |
| Baseline | `AlphaGenome AVI` (Phred lin) | +44.00 | +36.39 | +16.47 | +27.53 | 0.0026 | 0.5812 | 0.0394 | 0.5622 | 0.7031 | 0.5922 |
| Baseline | `PolyFun Baseline-LF` (`187` ann) | +42.59 | +34.31 | +19.26 | +23.33 | 0.0016 | 0.5942 | 0.0318 | 0.5777 | 0.5544 | 0.5793 |
| **Ours (OR)** | **`20B SUTTON (0 GWAS)`** | **+42.38** | **+34.96** | **+19.49** | +22.89 | **0.0001** | **0.6062** | **0.0422** | **0.5882** | **0.7688** | **0.6818** |
| Ablation | `20B Linear-AND (50/50)` | +39.50 | +31.91 | +16.07 | +23.43 | 0.0001 | 0.5870 | 0.0404 | 0.5674 | 0.7792 | 0.7028 |
| **Combo** | **`CADD v1.7 + SUTTON`** | **+38.85** | +31.56 | +11.78 | +27.07 | 0.0005 | 0.6022 | 0.0418 | 0.5833 | 0.7518 | 0.6305 |
| **Combo** | **`Borzoi-SNIFF + SUTTON`** | **+37.76** | +30.02 | +12.50 | +25.26 | 0.0006 | 0.6234 | **0.0494** | 0.6068 | 0.7049 | 0.6133 |
| Baseline | `Borzoi-SNIFF` (`BLF + Borzoi102`) | +33.23 | +25.34 | +21.57 | +11.66 | 0.0001 | 0.5885 | 0.0326 | 0.5709 | 0.4692 | 0.4612 |
| Baseline | `I(cds_exon)` binary (`0-AI`) | +23.05 | — | −1.42 | +24.47 | 0.0015 | 0.5247 | 0.0213 | 0.5000 | 0.5000 | 0.5000 |
| Baseline | `CADD v1.7 PHRED` (linear) | +21.65 | +14.56 | +1.68 | +19.96 | 0.0643 | 0.5650 | 0.0371 | 0.5440 | 0.7308 | 0.6133 |
| Ours (Prereg) | `20B NC DHS*Ph+ (cds<1.5)` | +17.02 | +17.23 | +16.10 | +0.93 | 0.0007 | 0.5899 | 0.0288 | 0.5889 | 0.5325 | 0.4412 |
| Baseline | `AlphaMissense` (`0-fill`) | +16.26 | +16.26 | −12.81 | +29.07 | 0.0393 | 0.5225 | 0.0270 | 0.5000 | 0.7329 | 0.5806 |
| Ablation | `20B Dense L2` (no SAE) | **0.00** | **0.00** | 0.00 | 0.00 | 1.000 | 0.4984 | 0.0180 | 0.4814 | 0.7644 | 0.6338 |

**Key Prospective Validation Evidence:**
- **Within-`Evo 2` Fine-Mapping Scaling Transfers Directly:** `1B_base → 7B_base → 20B/40B` `SUTTON` scales **`+24.75 → +29.59 → +42.38` nats** ($R^2 = 0.949$; both consecutive hops Wilcoxon $p < 0.05$: `+4.84` $p = 0.035$, `+12.79` $p = 0.044$; `1B → 20B` perm $p = 0.0039$, `274W/220L`). On the **`493` clean loci** (excluding `Melanoma_P3_chr20_35102k`), scaling tightens to **`+25.16 → +29.94 → +34.96` ($R^2 = 0.9998$**, perm $p = 0.0067$), **already surpassing `PolyFun BLF` (`+34.31`)** and closing to within `1.43` nats of `AlphaGenome AVI` (`+36.39`). Across all 4 checkpoints (`1B_base → 7B_base → 7B 1M → 20B/40B`), smooth metrics are strictly 4/4 monotonic: `Linear-AND` (`+28.13 → +35.64 → +37.10 → +39.50`), `NC DHS*Ph+` (`+12.98 → +13.35 → +16.73 → +17.02`), and tail recall `TPR @ 1% FPR` (**`3.4% → 6.5% → 6.8% → 7.1%`**, `#1` overall vs. `AlphaGenome AVI 5.2%` and `PolyFun 3.7%`).
- **Pairwise Statistical Verification (`or_gate_head_to_head_p500.tsv`):** `20B SUTTON` beats `Linear-AND` (`+2.88` nats, `289W/205L`, Wilcoxon $p = 1.5 \times 10^{-4}$, `+0.0192` ROC $p = 0.037$), `Dense L2` (`+42.38`, $p = 10^{-4}$), `CADD v1.7` (`+20.73`, $p = 0.013$), `AlphaMissense` (`+26.12`, $p = 0.0034$), and `I(cds_exon)` (`+19.33`, $p = 0.0006$), while statistically tying `PolyFun BLF` (`−0.21, p = 0.98`) and `AlphaGenome AVI` (`−1.62, p = 0.89`).
- **Orthogonal Additive Synergy With Supervised Oracles:** Combining `SUTTON` lifts **every** external baseline on `p500` (`AVI + SUTTON`: **`+53.10`** [`+9.10` nats, `+0.033` ROC $p = 0.002$]; `PolyFun + SUTTON`: **`+48.96`** [`+6.37` nats, `+0.031` ROC $p = 0.001$]; `Borzoi-SNIFF + SUTTON`: **`+37.76`** [`+4.53` nats, `+0.035` ROC $p = 0.001$]; `CADD + SUTTON`: **`+38.85`** [`+17.20` nats $p = 0.0048$, `+0.037` ROC $p = 0.002$]). Identical synergy appears on Sealed TraitGym (`N = 4,200`): **`Enformer L2 + Borzoi L2 + SUTTON`** reaches **`0.6612` AUROC / `0.2310` AUPRC / `134/420` (`31.9%`) Top-1** (lifting `Enformer + Borzoi` `0.6492 / 110` by **`+24` Top-1** and `Borzoi` alone `0.6395 / 101` by **`+32` Top-1**; vs. `CADD v1.7 Raw 0.6174 / 0.2310 / 111`, `PhyloP-241m 0.6097 / 0.2155 / 102`, `GPN-MSA 0.5723 / 0.1958 / 94`).
- **Direct *Bitter Lesson* Foil — Alignment-Free `SUTTON` vs. Phylogeny-Guided `GPN-Star` (*Nature*, 2026):** `GPN-Star` (Ye et al., *Nature* 2026) represents the strongest alignment-guided inductive bias in genomics—taking explicit **447-mammal / 243-primate whole-genome alignments + phylogenetic trees** directly at inference time—and explicitly dismissed single-sequence `Evo 2` on Fig. 2g (`songlab/ukb_finemapped_nc_traitgym`) based on raw `LLR` (`0.5188` AUROC / `0.1224` glAUPRC on `N = 4,200`). Evaluated head-to-head on the exact same sealed `N = 4,200` variants (zero alignments, zero task supervision, single mid-layer SAE on half-depth `Evo 2 20B`): **`20B NC SAE` (`0.6328` AUROC, `109` Top-1, `219` Top-3) beats `GPN-Star-P243` (`0.6237`, `108`, `204`) and `GPN-Star-V100` (`0.6186`, `102`, `188`)**, beats `GPN-Star-M447` on Top-3 (`219` vs. `211`), and closes **94%** of the AUROC gap to `GPN-Star-M447` (`0.6406`). Stratifying by `PhyloP-M447` pinpoints the exact division of labor: across the **`91.1%` non-ultra-conserved variants (`PhyloP ≤ 1.0`, `N = 3,825`)**, alignment-free **`20B NC SAE` (`0.5898`) and `20B SUTTON` (`0.5846`) actually beat `GPN-Star-M447` (`0.5776`) on AUROC**, whereas `GPN-Star-M447`'s decisive AUPRC advantage (`0.2617` vs. `0.1813`) comes almost entirely from the **`8.8%` ultra-conserved tail (`PhyloP > 1.0`, `N = 368`)** where the 447-mammal alignment column is provided directly (`0.5784` vs. `0.3995` AUPRC). Crucially, `SUTTON` is an **unsupervised, single-layer lower bound** on half of `Evo 2 40B`—leaving multi-layer SAE/transcoder fusion, full 40B depth, and supervised sparse latent heads completely untapped.
- **Independent Open Targets Gold-Standard Causal Gene Recovery (`20` even-chr loci, `47` bystanders):** Pre-registered `20B Two-Track SAE` ties **`#1`** (`13/20 = 65%` Top-1, `0.400` PPV at PIP $\ge 0.5$, `44.7%` bystander FPR), matching `PolyFun` (`65%`, `0.389` PPV) and exceeding `Uniform SuSiE` (`60%`), `AlphaGenome AVI` (`55%`, `0.378` PPV), and `CADD v1.7` (`55%`).

### 4.2 Zero-Shot Clinical Deployment: Huntington's Disease (`GeM-HD 2025`) & `FUMA` Integration

Deploying frozen `SUTTON` (`Evo 2 20B`, $\tau = 0.25$ frozen on non-HD loci, zero HD retraining) to the **GeM-HD 2025** onset-modifier GWAS (`939` GWS SNVs, `13` loci, `12` experimentally/genetically established benchmarks across `8` canonical MMR/DNA-repair genes: `FAN1`, `MSH3`, `MLH1`, `PMS1`, `PMS2`, `LIG1`, `RRM2B`, `TCERG1`; GeM-HD 2019/2025; Wang et al., *Cell* 2025; Kim et al., *PNAS* 2024; Aretz et al., *Nat. Commun.* 2025):

![Pure SUTTON recovers known HD modifiers inside LD blocks and beats SuSiE at matched FPR](../figures/poster_chart3_hd_variant_recovery.png)
**Figure 4. Zero-shot Huntington's disease modifier recovery (`N = 939` GeM-HD 2025 GWS SNVs).** **(A)** Within-LD-block sequence-only percentiles across `11` multi-SNV HD blocks (`Pure SUTTON 94.5%` mean / `98.3%` median vs. `AlphaGenome AVI 71.8%`; singleton `LIG1 K845N` ranks `#1/69` on chr19 at `99.8th` pct). **(B)** Matched-FPR recall curve: `Pure SUTTON` (`AUROC 0.9317`, `AUPRC 0.3359`, `12/12 = 0% FNR` at `21.8%` FPR) outperforms `Pure SuSiE` (`0.8263 / 0.1681`) across the curve, with `SUTTON + SuSiE` (`0.8386 / 0.2183`) peaking at `8/12` at `2%` FPR (`AlphaGenome AVI: 0.7492 / 0.2260`; `CADD v1.7: 0.8110 / 0.4478`).

![Combining FUMA with Pure SUTTON slashes false positives without losing FUMA's known variants](../figures/integration_fuma_sutton_fpr_fnr.png)
**Figure 5. Variant-level (`N = 2,412`, `12` benchmarks) and gene-level (`N = 82`, `8` canonical genes) FPR vs. FNR combining `FUMA 2022`, `FUMA 2025`, and `Pure SUTTON` (zero SuSiE).**

- **Forensic Audit of Standard `FUMA 2025` (`FUMA_job789636`):** `FUMA`'s `1000G hg19` filter silently dropped `3/12` established causal modifiers (`PMS2 rs1805326`, `FAN1 rs150393409` R507H, `LIG1 rs145821638` K845N) and inverted the GWAS $\beta$ sign on `129/889` SNVs whenever `test_allele == ref` (including `MSH3 rs1650697` and `FAN1 rs3512`).
- **Complementary Integration (`FUMA + Pure SUTTON`, No SuSiE):**
  - *Zero-extra-FN filtering (`Top 25%`):* `FUMA 2025 ∩ Pure SUTTON` cuts variant FPR **`11×`** (`97.8% → 9.0%`, keeping `9/9` FUMA-present causal variants); `FUMA 22 ∩ FUMA 25 ∩ Pure SUTTON` cuts FPR **`7.2×`** (`39.3% → 5.5%`, keeping `6/6`); `Pure SUTTON` alone on `hg38` hits **`0.0%` FNR (`12/12`) at `9.3%` FPR**.
  - *`<1%` FPR calibration (`Top 2.7%`, `≥97.4th` pct):* `Pure SUTTON` alone achieves **`0.75%` FPR** (`18/2,400`, `7/12` TP, `28.0%` PPV); **`FUMA 22 ∩ FUMA 25 ∩ Pure SUTTON`** hits **`0.33%` full-universe FPR** (`8/2,400`) and **`0.86%` GWS-only FPR** (`8/927`)—keeping `4/6` FUMA-present causal modifiers at **`33.3%` PPV**. At the gene level (same cutoff), `FUMA 2025 ∩ Pure SUTTON` cuts gene FPR **`10×`** (`93.2% → 9.5%`, `6/8` TP, `46.2%` PPV), and the triple intersection reaches **`5.4%` FPR** (`4/74` FP, **`55.6%` PPV**).

![At <1% FPR, FUMA 2022, FUMA 2025, and Pure SUTTON isolate 8 undiscovered variants with explicit SAE mechanisms](../figures/integration_undiscovered_consensus_variants.png)
**Figure 6. Complete, unfiltered set of all `8` undiscovered variants surviving `<1%` FPR (`FUMA 22 ∩ FUMA 25 ∩ Pure SUTTON Top 2.7%`) with verified Evo 2 20B 65K SAE mechanisms.**

| Variant (Gene) | Chr & VEP Element | `SUTTON` Pct | `FUMA 22 p` | `FUMA 25 p` | Verified Brain eQTL (Both FUMAs) | Verified Evo 2 20B 65K SAE Top Mechanism | Mechanistic Audit |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- | :--- |
| **`MTMR10 rs34909055`** | `chr15` 5' UTR (`RDB 2b`) | **99.4%** | `4.2e-21` | `4.1e-30` | **`FAN1`** (Frontal Cortex, Striatum, PsychENCODE) | **`NC · F11574` Loss:** `promoter (7.9×)` · `NF-Y/CCAAT (3.8×)`; `F7512` `CREB/ATF (22.3×)` | **Top regulatory hit** (`FAN1` cis-eQTL) |
| **`LRRFIP2 rs9829683`** | `chr3` 5' UTR | **99.3%** | `4.8e-5` | `2.8e-8` | **`LRRFIP2 / GOLGA4`** (Caudate, Putamen, NAcc) | **`NC · F43980` Loss:** `promoter (2.7×)` · `NF-κB (7.3×)`; `F29704` `CREB/ATF (3.9×)` | **Top regulatory hit** (`MLH1` locus) |
| **`RRM2B rs1037700`** | `chr8` **(0-shot even)** nc-exon | **99.1%** | `4.5e-6` | `4.3e-10` | Positional (`RRM2B`) | **`NC · F19778` Loss:** `UTR (4.8×)` · `SP1/GC (14.2×)`; `F7512` `CREB/ATF (22.3×)` | **Strict 0-shot even-chr hit** |
| **`EPM2AIP1 rs56198917`** | `chr3` upstream | **98.7%** | `3.5e-5` | `2.4e-8` | **`LRRFIP2 / GOLGA4`** (Striatum) | **`NC · F19778` Loss:** `UTR (4.8×)` · `SP1/GC (14.2×)`; `F29704` `CREB/ATF (3.9×)` | Regulatory hit (`MLH1` locus) |
| **`LRRFIP2 rs9832423`** | `chr3` intron | **97.8%** | `4.2e-5` | `3.4e-8` | **`LRRFIP2 / GOLGA4`** (Striatum) | **`NC · F32310` Gain:** `promoter (2.9×)` · `CREB/ATF (56.8×)`; `F39600` `C/EBP (4.9×)` | Regulatory hit (`MLH1` locus) |
| `TMEM183AP3 rs8035438` | `chr15` pseudogene exon | 99.9% | `4.8e-22` | `1.1e-25` | None | **`CDS · F30091 / F62016` Loss:** `CDS` · `5'SS (2.6×)` | **SAE audit:** ancestral CDS echo |
| `HERC2P10 rs11070624` | `chr15` pseudogene exon | 99.6% | `2.5e-6` | `1.4e-8` | **`FAN1 / GOLGA8H`** (Brain) | **`CDS · F31681` Gain:** `CTCF (11.4×)` · `F65310` `CDS` | **SAE audit:** CDS echo + `FAN1` eQTL |
| `TMEM183AP3 rs8036176` | `chr15` pseudogene exon | 98.9% | `4.2e-7` | `2.7e-10` | **`FAN1`** (`FUMA 25` Brain) | **`CDS · F4304` Loss:** `CDS` · `5'SS (6.8×)` | **SAE audit:** CDS echo + `FAN1` eQTL |

- **Blinded 2×2 Mechanistic Plausibility Validation (`step5j`):** Across blinded scorers given DNA + phenotype packets with vs. without SAE mechanisms, adding SAE features lifted HD Top-1 from `5/11` (`No-SAE`, MRR `0.604`) to **`8–9/11`** (MRR `0.808–0.864`, SuSiE $\Delta\text{ELBO}$ `+3.99` blended), and lifted `20`-group TraitGym Complex Top-1 from `2/20` (`No-SAE`, MRR `0.301`, AUPRC `0.124`) to **`4/20`** (`Pheno+DNA+SAE`, MRR `0.409`, AUPRC `0.214`; blended `0.246`).
- **Post-Mortem HD Cortex (`GSE64810`) 10,000-Perm Matched GSEA Audit:** Purging `55` LD bystanders (`77 → 21` `SUTTON`-retained genes) shifts enrichment from null (`FUMA 2025`: `NES = −0.761, p = 0.946`) toward downregulation (`NES = −1.290, p = 0.154`), while purged bystanders remain null (`NES = +0.704, p = 0.947`). Bulk post-mortem cortex DE is honestly underpowered ($p = 0.154$), consistent with cell-type-specific striatal somatic CAG expansion biology (Wang et al., *Cell* 2025).

---

## 5. Implication & Quantitative Forecasts: The Bitter Lesson in Genomics

### 5.1 Updating Two Priors Simultaneously
1. **The Bitter Lesson Holds in Human Genetics:** Richard Sutton's *Bitter Lesson* observes that general methods leveraging abundant data and computation consistently outperform hand-crafted domain inductive biases as scale grows. Prior negative or flat scaling curves in genomic language models appeared to be a counterexample—suggesting that sequence-only self-supervised pretraining could not rival heavily engineered functional-genomics pipelines (`PolyFun`, `Enformer`, `Borzoi`, `AlphaGenome`). Our results show that pessimism was a **readout artifact**: once residual-stream interference is removed, pure sequence pretraining exhibits reliable log-linear returns to compute across four independent architectures and already reaches fine-mapping parity with supervised `PolyFun` and `AlphaGenome AVI` at `Evo 2 20B/40B` (`2.2 × 10^{24}` FLOPs).
2. **Practical Value of Sparse Decomposition in Interpretability:** High-dimensional scientific foundation models provide a concrete, out-of-distribution regime where sparse autoencoders **outperform matched dense linear readouts**—and where the SAE advantage **widens with scale (`2.5×–2.8×` from `1B → 20B`)**.

### 5.2 Quantitative Trend Extrapolations ($10^{25}$–$10^{27}$ FLOPs)

To translate our empirical scaling laws into concrete, falsifiable forecasts for the next three orders of magnitude of biological pretraining compute—spanning **`10^{25}` FLOPs** (`4.5×` `Evo 2 40B`, achievable in the next training cycle), **`10^{26}` FLOPs** (`45×` `Evo 2 40B`, comparable to current frontier text LLMs), and **`10^{27}` FLOPs** (`450×` `Evo 2 40B`)—we extrapolate our fitted OLS log-linear scaling curves directly from our measured `10^{20}`–`2.2 × 10^{24}` FLOPs data with exact 95% confidence bands. **We strictly separate measured data ($C \le 2.2 \times 10^{24}$) from log-linear projections ($C \ge 10^{25}$):**

| Metric & Empirical Scaling Fit *(Measured $10^{20}$–$2.2 \times 10^{24}$ FLOPs)* | Empirical Slope / Decade ($R^2$, $p$) | Measured @ `Evo 2 40B/20B` (`2.2e24`) | Forecast @ **`10^{25}` FLOPs** (`4.5×`) `[95% CI]` | Forecast @ **`10^{26}` FLOPs** (`45×`) `[95% CI]` | Forecast @ **`10^{27}` FLOPs** (`450×`) `[95% CI]` | Projected Supervised Benchmark Crossovers *(Zero-GWAS Sequence Alone)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sealed TG AUROC** (`All-14 SUTTON`, $n=14$) | `+0.00963` (`0.549`, `2.4e-3`) | `0.6275` | **`0.6373`** `[0.619, 0.656]` | **`0.6469`** `[0.623, 0.671]` | **`0.6565`** `[0.628, 0.686]` | `Borzoi L2` (`0.6395`) @ **`10^{25.2}` (`8×`)** · `Enformer L2` (`0.6469`) @ **`10^{26.0}` (`45×`)** |
| **Sealed TG AUROC** (`Evo 2 SUTTON`, $n=4$) | `+0.00915` (`0.972`, `1.4e-2`) | `0.6275` | **`0.6341`** `[0.624, 0.644]` | **`0.6432`** `[0.629, 0.658]` | **`0.6524`** `[0.633, 0.671]` | `Borzoi L2` @ **`10^{25.6}` (`18×`)** · `Enformer L2` @ **`10^{26.4}` (`113×`)** |
| **Sealed TG AUROC** (`All-14 NC SAE`, $n=14$) | `+0.01087` (`0.589`, `1.4e-3`) | `0.6328` | **`0.6455`** `[0.626, 0.665]` | **`0.6564`** `[0.632, 0.681]` | **`0.6672`** `[0.637, 0.697]` | `Borzoi L2` @ **`10^{24.5}` (`1.3×`)** · `Enformer L2` @ **`10^{25.1}` (`6×`)** |
| **Sealed TG AUPRC** (`Evo 2 SUTTON`, $n=4$) | `+0.00837` (`0.9993`, `3.5e-4`) | `0.1670` | **`0.1723`** `[0.171, 0.174]` | **`0.1807`** `[0.179, 0.183]` | **`0.1890`** `[0.186, 0.192]` | *Stays below `Borzoi` (`0.211`) / `CADD` (`0.231`) — see Ceiling #1 below* |
| **Sealed TG AUPRC** (`All-14 NC SAE`, $n=14$) | `+0.01108` (`0.564`, `2.0e-3`) | `0.1813` | **`0.1946`** `[0.174, 0.215]` | **`0.2057`** `[0.179, 0.232]` | **`0.2168`** `[0.184, 0.249]` | `Borzoi L2` (`0.2108`) @ **`10^{26.5}` (`129×`)** |
| **493-Locus Clean `ΔELBO`** (`Evo 2 SUTTON`, excl. Mel) | `+3.811` (`0.9998`, `8.6e-3`) | `+34.96` | **`+37.47`** `[+36.0, +38.9]` | **`+41.28`** `[+39.2, +43.3]` | **`+45.10`** `[+42.4, +47.8]` | **`PolyFun` (`+34.31`) already crossed** · **`AlphaGenome AVI` (`+36.39`) @ `10^{24.7}` (`2.3×`)** · `AVI+SUTTON` (`+45.50`) @ `10^{27.1}` |
| **494-Locus `ΔELBO`** (`Evo 2 Lin-AND`, $n=4$) | `+4.477` (`0.923`, `3.9e-2`) | `+39.50` | **`+43.65`** `[+35.3, +52.0]` | **`+48.13`** `[+36.2, +60.1]` | **`+52.60`** `[+36.8, +68.4]` | `PolyFun` (`+42.59`) @ **`10^{24.8}` (`2.6×`)** · `AlphaGenome AVI` (`+44.00`) @ **`10^{25.1}` (`5.4×`)** |

### 5.3 What Larger Biological Foundation Models Could Unlock — and Where Pure Scaling Will Bend

#### What $10^{25}$–$10^{27}$ FLOPs Sequence Models Could Unlock
1. **Near-term (`~10^{25}` FLOPs, `~2–5×` `Evo 2 40B`): Zero-Assay Fine-Mapping Leadership.** Along our cleanest empirical trajectory (`493` disease loci, $R^2 = 0.9998$), a mere **`2.3×–5×` increase in pretraining compute** suffices for a zero-GWAS, zero-functional-assay DNA LM to surpass `AlphaGenome AVI` (`+36.39` clean / `+44.00` all-494) on prospective human disease fine-mapping (`+37.5` to `+43.7` nats) and match `Borzoi L2` on non-coding AUROC (`0.637–0.646`). Crucially, because such models require **no cell-type-specific ChIP/DNase/RNA-seq atlases**, they immediately unlock causal fine-mapping in **under-sampled human ancestries, rare private clinical variants, developmental stages, and non-model tissues** where experimental assay tracks do not exist.
2. **Medium-term (`~10^{26}` FLOPs, `~45×` `Evo 2 40B` — Current Frontier LLM Scale): Genome-Wide Mechanistic Regulatory Grammars.** Extrapolating both performance (`0.647–0.656` non-coding AUROC, matching `Enformer L2`; `+41.3` to `+48.1` nats on 494 GWAS loci) and our observed dictionary sharpening (`297 → 366 → 506` high-weight regulatory latents across `2.6` decades of Evo 2 FLOPs), a `10^{26}`-FLOPs multi-species DNA LM decomposed with a proportional SAE (`≥ 256K` latents) should isolate **`~800–1,000+` orthogonal, human-interpretable cis-regulatory programs**—turning single-nucleotide variant interpretation from black-box prioritization into direct hypothesis generation (TF motif gain/loss, promoter/enhancer grammar, and automated pseudogene auditing).
3. **Long-term (`~10^{27}` FLOPs, `~450×` `Evo 2 40B`): Approaching Today's Best Multimodal Ensembles From Sequence Alone.** Log-linear extrapolation places a `10^{27}`-FLOPs unsupervised DNA LM at `+45.1` clean / `+52.6` all-494 nats—matching today's best supervised multimodal hybrid (`AlphaGenome AVI + SUTTON`: `+45.50` clean / `+53.10` all-494)—and at `0.656–0.667` non-coding AUROC, approaching `Enformer + Borzoi + SUTTON` (`0.6612`).

#### Three Explicit Physical Ceilings & Falsifiable Predictions
Log-linear extrapolations never continue forever. Our empirical evidence directly pinpoints **three ceilings** that will bend pure multi-species DNA scaling—and tells us exactly how to break them:
1. **Ceiling 1 — Evolutionary Information Limit on Human-Specific (`PhyloP ≤ 0`) Regulatory Sites:** Notice the sharp divergence in the Forecast Table: while `SUTTON` crosses `Enformer`/`Borzoi` on AUROC by `10^{25}`–`10^{26}` FLOPs, pure multi-species `SUTTON` AUPRC (`+0.0084`/dec) stays at `0.181–0.189` even at `10^{26}`–`10^{27}` FLOPs—well below `CADD v1.7` (`0.231`) and `Enformer` (`0.222`). Our conservation-stratum audit explains why: `57%` of TraitGym non-coding variants have `PhyloP ≤ 0` (human-lineage-specific or fast-evolving elements where multi-species evolutionary models plateau at `0.51–0.55` AUROC). **Falsifiable prediction:** breaking past `~0.21–0.22` AUPRC will require **co-scaling pretraining corpora with population-scale human whole-genome sequencing** (which already boosted `NT-v1 2.5B-1000g` over `NT-v1 2.5B-multi` by `+14.7` nats on `p500`!) and/or **multimodal chromatin/expression hybrids** (which already jump to `+53.10` ΔELBO and `0.6612` AUROC today).
2. **Ceiling 2 — Readout Capacity (SAE Expansion Ratio Scaling Law):** As residual stream width $d_{\text{model}}$ grows past `8,192` toward `16,384+`, our `Carbon-8B` (`16K` = `4×` expansion) and `GENERator-3B` (`5.3×` expansion) bottleneck shows that fixing SAE width re-introduces superposition inside the readout itself. **Falsifiable prediction:** sustaining the `+0.009–0.011`/dec AUROC and `+3.8–4.5` nat/dec ELBO slopes at `10^{25}`–`10^{27}` FLOPs requires co-scaling SAE dictionary width at **`F ≥ 8×–16× d_model`** (`131K–524K` latents).
3. **Ceiling 3 — Finite GWAS & LD Identifiability:** Once causal and bystander SNPs sit in near-perfect LD ($r^2 > 0.99$), statistical GWAS `ΔELBO` saturates regardless of prior strength. Beyond `10^{26}` FLOPs, the primary clinical return of frontier biological foundation models will shift from aggregate ELBO gains to **single-base causal variant disambiguation and testable mechanistic attribution inside irreducible LD blocks**—exactly the regime demonstrated on Huntington's disease in Section 4.2.

---

## 6. Transparent Limitations & Red-Team Audit

1. **Single-Locus Multi-Mode Sensitivity (`Melanoma_P3_chr20_35102k`):** Under `L = 5` `EB-SuSiE`, one Melanoma locus undergoes a discrete `+7.1` to `+7.9` nat mode jump depending on small prior differences. We report both full `494`-locus and clean `493`-locus (excluding Melanoma) $\Delta\text{ELBO}$ alongside Winsorized (`±5`) and Wilcoxon signed-rank tests; `Evo 2` scaling tightens to $R^2 = 0.9998$ (`+25.16 → +29.94 → +34.96`) on the `493` clean loci.
2. **SAE Capacity Bottleneck & Superposition vs. Sparse Gating:** Fixing SAE width at `16K` across auxiliary models under-expanded `Carbon-8B` (`4.0×`) and `GENERator-3B` (`5.3×`), coinciding with mild `p500` dips despite strong TraitGym AUPRC (`Carbon-8B 0.1659`, `#2` overall). Training `65K` SAEs on both checkpoints—and running a fixed-backbone width ablation (`F = 4K, 8K, 65K` on `Evo 2 20B`, $d = 8{,}192$) alongside higher-rank nonlinear dense probes—will directly separate **overcomplete superposition ($F > d$)** from **complete-basis sparse nonlinear gating ($F = d$)**.
3. **Coarse LODO Temperature Grid (`Evo 2 7B 1M`):** Tuning $\tau \in \{0, 0.25, 0.50\}$ caused 1 of 5 folds on `Evo 2 7B (1M)` `SUTTON` to overshoot (`+19.16` vs. `+37.10` `Linear-AND`). Production deployments should use a finer continuous grid (`0.05` steps).
4. **Multi-Task Generalization & Unsupervised Lower-Bound Scope:** Both endpoint fair dense-probe controls (`Evo 2 1B_base` and `Evo 2 20B`, TraitGym + 494 prospective loci) are complete and confirm widening non-coding interference at scale. Zero-shot multi-task transfer of all 16 frozen SAEs to three orthogonal held-out non-GWAS benchmarks (**TraitGym Mendelian Non-Coding** `N = 1,240`, **GTEx v8 Fine-Mapped eQTLs** `N = 3,854`, and **CAGI5 Saturation-Mutagenesis MPRA** `N = 1,949`) is actively executing and will extend Section 3 across molecular regulation and monogenic disease. Further, our current `SUTTON` scores represent a conservative **single-layer, unsupervised lower bound** on half-depth `Evo 2 40B` (`block 19`); multi-layer fusion, full 40B depth, and supervised sparse latent heads remain open avenues for substantial further gains.
5. **Bulk Tissue GSEA Power & Pseudogene `CDS` Echoes:** Bulk post-mortem HD cortex RNA-seq (`GSE64810`) does not reach statistical significance ($p = 0.154$), reflecting cell-type-specific striatal CAG expansion biology. On HD chr15, `3` of the `8` `<1%` FPR calls arise from ancestral coding/splice periodicity in duplicated pseudogenes (`TMEM183AP3`, `HERC2P10`), which the SAE's `CDS` track explicitly surfaces for filtering.

---

## References
- **Aretz, J., Prasad, B. C. et al. (2025).** Structural basis for PCNA-dependent FAN1 nuclease cleavage of CAG extrusions disrupted by R507H. *Nature Communications*.
- **Avsec, Ž. et al. (2021).** Effective gene expression prediction from sequence by integrating long-range interactions (Enformer). *Nature Methods*, 18, 1196–1203.
- **Avsec, Ž. et al. (2025).** AlphaGenome: advancing regulatory variant effect prediction with a unified DNA sequence model. *Google DeepMind / bioRxiv*.
- **Benegas, G. et al. (2025).** *TraitGym*: Benchmarking DNA sequence models for causal regulatory variant prediction in human genetics. *NeurIPS / bioRxiv*.
- **Brixi, G. et al. (2025).** Genome modeling and design across all domains of life with Evo 2. *Arc Institute / bioRxiv*.
- **Byrska-Bishop, M. et al. (2022).** High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell*, 185(18), 3426–3440.
- **Dalla-Torre, H. et al. (2024).** Nucleotide Transformer: building and evaluating robust foundation models for human genomics. *Nature Methods*.
- **GeM-HD Consortium (2019; 2025).** Genetic modifiers of Huntington's disease onset (*Cell*, 178, 887–900) & somatic expansion (*Nature Genetics*, 2025).
- **Goold, R., Tabrizi, S. J. et al. (2019; 2021).** FAN1 modifies Huntington's disease progression by stabilizing the expanded *HTT* CAG repeat. *Hum. Mol. Genet.* / *Cell Reports*.
- **Kim, K.-H., Lee, J.-M. et al. (2024).** Post-transcriptional regulation of FAN1 by miR-124-3p via 3′-UTR SNP `rs3512` delays Huntington's disease onset. *PNAS*.
- **Labadorf, A. et al. (2015).** RNA sequence analysis of human Huntington disease brain (`GSE64810`). *PLOS ONE*, 10(12), e0143563.
- **Linder, J. et al. (2025).** Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation (Borzoi). *Nature Genetics*.
- **Meuleman, W. et al. (2020).** Index and biological spectrum of human DNase I hypersensitive sites. *Nature*, 584, 244–251.
- **Mountjoy, E. et al. (2021).** Open Targets Genetics causal gene prioritization. *Nature Genetics*, 53, 1527–1533.
- **Nguyen, E. et al. (2023).** HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution. *NeurIPS*.
- **Schubach, M. et al. (2024).** CADD v1.7. *Nucleic Acids Research*, 52(D1), D1143–D1154.
- **Sullivan, P. F. et al. (2023) & Kuderna, L. F. K. et al. (2024).** Zoonomia mammalian conservation (`PhyloP-241m` / `447-way`). *Science* / *Nature*.
- **Wang, G. et al. (2020) & Zou, Y. et al. (2022).** `SuSiE` / `SuSiE-RSS` Bayesian fine-mapping. *JRSS-B* / *PLOS Genetics*.
- **Wang, N., Yang, X. W. et al. (2025).** Mismatch repair genes (`Msh3`, `Pms1`) drive striatal somatic CAG expansion and selective neuronal vulnerability in Huntington's disease. *Cell*.
- **Watanabe, K. et al. (2017).** FUMA GWAS. *Nature Communications*, 8, 1826.
- **Weissbrod, O. et al. (2020).** Functionally informed fine-mapping (`PolyFun`). *Nature Genetics*, 52, 1355–1363.
- **Ye, Z., Benegas, G., Albors, C., Li, C., ..., & Song, Y. S. (2026).** Predicting genome-wide functional constraints with GPN-Star. *Nature* (`10.1038/s41586-026-11005-5`).
