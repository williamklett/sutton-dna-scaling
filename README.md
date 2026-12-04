# Sparse Autoencoders Reveal Hidden Regulatory Scaling in Genomic Language Models

Code, derived benchmark tables, manuscript figures, and proof PDF for **"Sparse Autoencoders Reveal Hidden Regulatory Scaling in Genomic Language Models"** (*Manuscript Draft v9, Nature Machine Intelligence format*).

- **Typeset Manuscript Proof (22 pages):** [`docs/SUTTON_Manuscript_Proof_v2.pdf`](docs/SUTTON_Manuscript_Proof_v2.pdf)
- **Full Manuscript Markdown:** [`docs/PAPER_DRAFT_v1.md`](docs/PAPER_DRAFT_v1.md)

> **Core finding:** Large genomic language models (gLMs) score exons and promoters accurately yet appear to collapse on distal enhancers without compute scaling. Decomposing frozen mid-layer activations with `BatchTopK` sparse autoencoders (SAEs) across **16 frozen DNA language models**—14 multi-species checkpoints spanning four architectures (`9×10¹⁹` to `2.2×10²⁴` FLOPs) plus two human-only controls—improves all `16/16` models on held-out even-chromosome non-coding GWAS variants and restores log-linear enhancer compute scaling (`R² = 0.65`, `p = 4.9×10⁻⁴`) with zero GWAS supervision. Operating purely on single sequences at inference, our two-track SAE readout (**SUTTON**) outperforms direct even-chromosome lookup of its odd-chromosome calibration annotations (`+45.1` vs. `+26.2` nats), matches `AlphaGenome AVI` (`+41.6`) and `PolyFun` (`+41.1`) solo across `494` tight-LD disease loci on a unified `0.05`-step $\tau$ grid, and drives a three-way consensus ensemble (`AlphaGenome + GPN-Star-M447 + SUTTON`) to `+62.7` nats (`p = 0.0011` over `AlphaGenome + GPN-Star`).

---

## Key Results

### 1. Cross-Architecture Compute Scaling Without GWAS Labels

![Official published TraitGym readouts versus disentangled SUTTON scaling](figures/manuscript/fig1_scaling.png)

- **All 16/16 frozen checkpoints** (`14` multi-species across `NT-v1/v2`, `Carbon`, `GENERator`, `Evo 2`, plus `2` human-only controls `HyenaDNA-1M` and `NT-v1 2.5B-1000g`) improve on held-out even-chromosome TraitGym Complex (`N = 4,200`) by `+0.059` to `+0.114` AUROC over mid-layer `Dense L2` and `+0.088` to `+0.147` over raw `|LLR|`.
- **Log-linear compute scaling (`N = 14` multi-species):** TraitGym Enhancers `R² = 0.65` (`p = 4.9×10⁻⁴`, `ρ = +0.82`), TraitGym ALL AUROC `R² = 0.55` (`p = 0.0024`, `ρ = +0.67`), and `494`-locus tight-LD fine-mapping `R² = 0.57` (`p = 0.0019`, Clean `493` `R² = 0.82`, `p = 9.2×10⁻⁶`).
- **Confounding & sensitivity audits:** Scaling persists under Spearman rank correlation, family fixed effects, leave-one-family-out, dropping both compute endpoints (`N = 12`), and restricting strictly to the `10` pure `16K`-SAE non-Evo2 models (`R² = 0.54`, `p = 0.016` enhancers; `R² = 0.58`, `p = 0.010` clean fine-mapping). SAE reconstruction fidelity (`val_var_exp`) correlates **negatively** with compute (`r = −0.80`), refuting an upward `65K` reconstruction confound.

---

### 2. Mechanism of Dense Enhancer Collapse and Sparse Feature Biology

![Mechanistic enhancer ablation, held-out GWAS rescues, and Evo 2 latent specialization](figures/manuscript/fig2_sae_biology.png)

- **Not a higher-rank enhancer subspace:** Decoder SVD across matched `n = 300` conserved latents in `Evo 2 40B/20B*` shows comparable near-orthogonal geometry for coding (`PR = 249.4`), promoter (`258.1`), and enhancer (`220.0`) features.
- **Three dense interference mechanisms (`Dense L2 0.499 → SUTTON 0.683`):** Background shift masking (`>93%` of perturbed latents are unannotated background; `0.499 → 0.585`), linear sign cancellation (unsigned `loss + gain` rectification `0.585 → 0.629`), and `Ti/Tv` substitution-chemistry normalization (`is_tv` AUROC drops from `0.761 → 0.541`; `0.629 → 0.683`).
- **Single-latent GWAS rescues & specialization:** Concrete held-out rescues (e.g., T2D `chr10:79205218` via `HNF1 14.7×` latent `F44705`, `#1/16` vs. `Dense L2 #11/16`; Prostate Cancer `chr2:63050708` via `CREB/ATF 75.9×` latent `F32310`, `#1/49` vs. `#22/49` despite `94.4%` sign cancellation), alongside threefold `CDS` compression (`23.5% → 8.3%`) and `+62.5%` growth in conserved non-coding DHS latents (`88 → 143`) from `Evo 2 1B` to `40B/20B*`.

---

### 3. Identically Supervised Dense Linear & Nonlinear MLP Controls (`0.05`-Step τ Grid)

![Linear and nonlinear MLP probes versus SUTTON from Evo 2 1B to 40B/20B*](figures/manuscript/fig3_mlp_controls.png)

- Evaluated on the **identical `0.05`-step $\tau$ grid** across `494` tight-LD loci from `Evo 2 1B` (`d = 1,920`) to `40B/20B*` (`d = 8,192`):
  - **45 coding loci (positive control):** Every linear and nonlinear dense probe scales cleanly (`+24.2` to `+30.9` nats), matching `SUTTON` (`+31.4`).
  - **449 non-coding loci:** All linear probes degrade with scale (`+1.0`, `−1.1`, `−6.5`; `p = 0.004–0.020`), nonlinear perturbation MLPs lag `SUTTON` (`+0.8` to `+6.4` NC; `MLP-2048 Output-Δ` `p = 0.044`, `Res-MLP Output-Δ` `p = 0.0073` All / `0.018` NC, `Res-MLP Prod-Δ NC solo` `+0.84` vs. `NC SAE solo +14.81`, `p = 0.0065`), and two-track static MLPs trail (`+8.05`–`+9.67` vs. `+13.72` NC; `+35.9`–`+37.8` vs. `+45.1` All).

---

### 4. Multi-Task Transfer & Substitution-Chemistry (`Ti/Tv`) Stratification

![Easy vs. hard scaling and Ti/Tv-stratified enhancer transfer across four benchmarks](figures/manuscript/fig4_multitask_titv.png)

- Evaluated uniformly across `11,235` held-out even-chromosome (`+chrX`) SNVs (`TraitGym Complex`, `TraitGym Mendelian`, `CAGI5 MPRA`, `GTEx v8 eQTLs`) with both normalized (`SUTTON`, `NC SAE`) and unnormalized amplitude (`NC SAE-Mag`, `SAE-Mag`) readouts.
- Stratifying out raw `Tv > Ti` substitution-chemistry confounding breaks `Dense L2` (`CAGI5 MPRA Enhancer Transitions`: `1B 0.181 → 20B* 0.164`; `GTEx Enhancer Transversions`: `R² = 0.18` n.s., `20B* = 0.514`), whereas `SAE-Mag` scales cleanly (`R² = 0.70`, `p = 1.7×10⁻⁴`, `20B* = 0.284`; `R² = 0.60`, `p = 0.0012`, `20B* = 0.606`).

---

### 5. Prospective Fine-Mapping Across `494` Tight-LD Disease Loci (`0.05`-Step τ Grid)

![Unified 0.05-step tau 494-locus prospective fine-mapping leaderboard and sequence-only AUROC](figures/manuscript/fig5_finemapping.png)

- Across `494` held-out even-chromosome tight-LD disease loci (`21,715` SNVs, `29` EBI GWAS Catalog diseases, `5`-fold LODO `EB-SuSiE`, `1000G EUR` LD; median `estimate_s_rss` $\hat{s} = 0.0047$):
  - **Solo `SUTTON` (`0` GWAS labels):** `+45.07` nats (`+13.72` NC / `+31.36` CD; Clean `493` `+37.63`), matching `AlphaGenome AVI` (`+41.64`) and `PolyFun BLF` (`+41.08`), while beating `Direct Track OR` (`+26.20`), `GPN-Star-M447` (`+23.01`, `p = 0.032`), `AlphaMissense` (`+21.60`, `p = 0.026`), and `Dense L2` (`+0.46`, `p = 1.5×10⁻⁴`).
  - **Three-way synergy:** `AlphaGenome AVI + GPN-Star-M447 + SUTTON` reaches **`+62.71` nats** (`+18.30` over `AVI + GPN-M447`, `p = 0.0011`; `AUROC 0.6388`, `AUPRC 0.0512`, `108` loci at `PIP ≥ 0.90`). Replacing two-track `SUTTON` with `NC SAE` lifts non-coding `ΔELBO` to **`+33.98` nats** (`+9.01` over `AVI + GPN-M447` on the `449` NC loci, paired permutation **`p = 0.025`**).

---

## Repository Structure

```text
├── docs/
│   ├── PAPER_DRAFT_v1.md                  # Full manuscript Draft v9 (NMI format, 5 figures, 1 main + 6 Extended Data tables)
│   └── SUTTON_Manuscript_Proof_v2.pdf     # Typeset 22-page manuscript proof PDF
├── figures/
│   ├── manuscript/                        # 5 final NMI-style manuscript figures (fig1–fig5)
│   ├── poster/                            # Earlier conference poster figures
│   └── supporting/                        # Supporting diagnostic figures
├── scripts/                               # End-to-end training, profiling, fine-mapping, sensitivity, & plotting pipeline
│   ├── step6c_train_evo2_20b_human_sae.py # Odd-chr BatchTopK SAE training
│   ├── step6e_colab_score_20b_sae.py      # Odd-chr profiling & even-chr variant scoring
│   ├── step9a_gcp_evo2_scaling.py         # Evo 2 multi-scale pipeline
│   ├── step9b_gcp_ntv2_scaling.py         # Nucleotide Transformer v1/v2 pipeline
│   ├── step9h_gcp_more_families.py        # Carbon, GENERator, & HyenaDNA pipeline
│   ├── step10_gcp_multitask_transfer.py   # 16-model zero-shot transfer (OMIM, MPRA, GTEx)
│   ├── step13a_unified_fine_tau_all.py    # SuSiE-RSS LD mismatch (estimate_s_rss), CS95, W/L, PIP>=0.50/0.90
│   ├── step13b_sae_biology_and_ext_table.py # Concrete GWAS rescues, Evo 2 latent specialization, Ti/Tv audit
│   ├── step13c_build_extended_tables.py   # Extended Data Tables 1–3 & 84 scaling sensitivity regressions
│   ├── step13d_fast_fine_tau_mlps_and_missing.py # Unified 0.05-step tau EB-SuSiE for MLPs, AlphaMissense, Borzoi, CADD, 3-Way NC
│   ├── step14a_render_nmi_figs_1_3_4.py   # Renders Figures 1, 2, & 4
│   ├── step14b_render_nmi_figs_2_5.py     # Renders Figures 3 & 5 (unified 0.05-step tau + 2,000-bootstrap CIs)
│   └── render_manuscript_proof.py         # Deterministic HTML -> 22-page PDF proof renderer
└── results/                               # Derived benchmark tables, Extended Data TSVs, & per-locus EB-SuSiE outputs
```

*Note: Large binary model checkpoints (`*.pt`) and raw activation dumps (`*.npz`) are excluded from git; all derived per-variant score tables, Extended Data TSVs, and reproduction scripts are included.*
