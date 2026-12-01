# Huntington's Disease 2025 GWAS: FUMA vs. `SUTTON` (Evo 2 20B SAE) Fine-Mapping & Prospective SuSiE Prior Benchmarks

**Workflow (Strict Two-Stage Zero-Leakage Protocol):**
1. **Stage 1 — Validate & Calibrate `SUTTON` Across 494 Independent Prospective Disease Loci** (29 non-HD diseases, 21,715 unique SNVs, 100% even chromosomes, strictly 0-shot): `SUTTON` (`Evo 2 20B` 65K JumpReLU SAE Bayesian-OR prior, `w_CDS = 0.05`, `w_NC = 0.95`, zero GWAS / GENCODE / assay labels) achieves **#1 solo causal-variant ranking (`All AUROC = 0.606`, `All AUPRC = 0.042`)** and SOTA-parity SuSiE marginal likelihood (**`ΔELBO = +42.38`, `p_perm < 0.0005`** at `τ = 0.25`).
2. **Stage 2 — Deploy ONLY Frozen `SUTTON` (`τ = 0.25`, Odd-Chr Reference Scale, 0 HD Parameters Tuned) to HD 2025 GWAS:** Zero-shot deployment yields **`ΔELBO = +2.12`** and lifts **11/11 (`11W/0L`, `p = 0.0010`)** validated HD modifier benchmarks over Uniform SuSiE, recovers **8/8 (100%)** canonical HD modifiers while purging FUMA 2025 from **77 → 21 genes** (19 excl. `HTT`; canonical precision **10.4% → 42.1%**, `5/23` KEGG `hsa03430` DNA Mismatch Repair genes = **223×**, $p = 1.6 \times 10^{-11}$).

**Forensic Audits Discovered in FUMA 2025 (`FUMA_job789636`):**
- **Silently Dropped Causal Variants:** FUMA's `1000G Phase 3 (hg19)` filter silently dropped **`PMS2 rs1805326`** ($p = 3.96 \times 10^{-15}$, splice-region, Rank #1 `SUTTON PIP = 0.883`), **`FAN1 rs150393409`** (R507H missense), and **`LIG1 rs145821638`** (K845N missense).
- **129/889 Systematic `ref == test_allele` Beta Sign-Flips:** Whenever `test_allele == ref` (exact 129/129 match, 0/760 otherwise — including **`MSH3 rs1650697`**), FUMA 2025 inverted `beta` and `alignedDirection`. All eQTL directions below are verified directly against GeM-HD 2025 `test_allele`/`beta`.
- **Chromosome Parity:** 5/13 HD loci sit on **even chromosomes** (strictly 0-shot for the SAE); 8/13 sit on **odd chromosomes** (unsupervised DNA seen during SAE pretraining, 0 GWAS/HD labels ever seen). Stage 1 validates generalization on **494 strictly 0-shot even-chromosome disease loci**.

![SUTTON Stage 1 Validation and Stage 2 HD Deployment](/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/fig1_fuma2025_vs_sutton_finemapping.png)

---

## 1. Solved LD Blocks in HD 2025 (9 Loci: 8 Established Modifiers + `HTT` Cis-CAG Locus — Frozen `SUTTON`, `τ = 0.25`)

### Locus 2 — chr2 (`PMS1`) · EVEN (0-shot)
- **LD Block Scale:** FUMA 2025 raw = **160 SNPs / 7 genes** → Uniform SuSiE 95% CS = **34 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 33 SNPs / 3 strict genes (4 Pos+eQTL)**.
- **FUMA 2025 Candidates (7):** `AC013468.1`, `ANKAR`, `ASNSD1`, `C2orf88`, `ORMDL1`, `OSGEPL1`, `PMS1`
- **SUTTON SAE Candidates:** `ORMDL1` (pos PIP=1.21, eQTL PIP=0.95 [-]), `ANKAR` (pos PIP=0.41), `PMS1` (pos PIP=0.33) + eQTL-linked: `ASNSD1` (eQTL PIP=0.95 [+])
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `ANKAR`, `ORMDL1`, `PMS1` | Pos+eQTL = `ANKAR`, `ASNSD1`, `ORMDL1`, `PMS1`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 3 dropped — `AC013468.1`, `C2orf88`, `OSGEPL1`
- **Established / Candidate Biology:** MMR heterodimer MutLβ (MLH1-PMS1) modulates somatic HTT CAG expansion; even-chr strictly 0-shot for SUTTON.
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = `ASNSD1` (stat=+3.66, padj=0.0035, eQTL=+) | Purged LD bystanders = none.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs76405401](https://deepmind.google.com/science/alphagenome/atlas?q=chr2%3A189775136%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `ORMDL1` | 3_prime_UTR_variant | Yes | 1.000 → **1.000** | 33.6% | 2.5 | 0.7 | `NC:F52186[enhancer,TF_RFX(1.9x),L]; NC:F32652[enhancer,TF_HNF1(2.2x),G]` |
| [rs5742933](https://deepmind.google.com/science/alphagenome/atlas?q=chr2%3A189784590%3AG%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PMS1` | 5_prime_UTR_variant | Yes | 0.037 → **0.122** | 99.5% | 15.4 | 10.2 | `NC:F43980[promoter,TF_NFKB(7.3x),L]; NC:F53477[UTR,TF_PDX1_HOMEODOM(2.0x),L]` |

### Locus 4 — chr3 (`MLH1`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **411 SNPs / 6 genes** → Uniform SuSiE 95% CS = **8 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 8 SNPs / 2 strict genes (2 Pos+eQTL)**.
- **FUMA 2025 Candidates (6):** `C3orf35`, `EPM2AIP1`, `GOLGA4`, `LRRFIP2`, `MLH1`, `TRANK1`
- **SUTTON SAE Candidates:** `MLH1` (pos PIP=0.49), `LRRFIP2` (pos PIP=0.47, eQTL PIP=0.99 [+])
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `LRRFIP2`, `MLH1` | Pos+eQTL = `LRRFIP2`, `MLH1`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 4 dropped — `C3orf35`, `EPM2AIP1`, `GOLGA4`, `TRANK1`
- **Established / Candidate Biology:** MMR core subunit (MutLα/β/γ); canonical missense rs1799977 (p.Ile219Val) delays motor onset.
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = `MLH1` (stat=-3.92, padj=0.00161, eQTL=none) | Purged LD bystanders = none.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs1799977](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37012077%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MLH1` | missense_variant (`p.Ile219Val`) | Yes | 0.186 → **0.339** | 97.7% | 15.6 | 16.0 | `CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),G]; CD:F41044[CDS,RNA_SPLICE_5SS(3.3x),L]` |
| [rs144287831](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37026588%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MLH1` | intron_variant | Yes | 0.192 → **0.154** | 5.2% | 3.7 | 4.1 | `NC:F54797[enhancer,TF_CTCF_CORE(10.3x),G]; NC:F23163[CDS,RNA_SPLICE_5SS(18.3x),G]` |
| [rs147891316](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37090324%3AG%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LRRFIP2` | intron_variant | Yes | 0.173 → **0.139** | 4.5% | 1.4 | 0.9 | `NC:F32917[UTR,TF_SP1_GC(5.4x),L]; NC:F32652[enhancer,TF_HNF1(2.2x),L]` |
| [rs116483964](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37061205%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LRRFIP2` | intron_variant | Yes | 0.131 → **0.107** | 18.0% | 0.1 | 0.2 | `NC:F36794[enhancer,TF_SP1_GC(5.8x),L]; NC:F56861[enhancer,TF_CREB_ATF(32.1x),L]` |
| [rs148648107](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37076854%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LRRFIP2` | intron_variant | Yes | 0.114 → **0.092** | 9.6% | 1.0 | 1.3 | `NC:F52186[enhancer,TF_RFX(1.9x),L]; NC:F32652[enhancer,TF_HNF1(2.2x),G]` |

### Locus 5 — chr4 (`HTT (cis-CAG)`) · EVEN (0-shot)
- **LD Block Scale:** FUMA 2025 raw = **78 SNPs / 18 genes** → Uniform SuSiE 95% CS = **3 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 3 SNPs / 2 strict genes (2 Pos+eQTL)**.
- **FUMA 2025 Candidates (18):** `ADD1`, `AL590235.1`, `DOK7`, `FAM193A`, `GRK4`, `HGFAC`, `HTT`, `LINC00955`, `LRPAP1`, `MFSD10`, `NOP14`, `POLN`, `RGS12`, `RNF4`, `RP11-503N18.3`, `SH3BP2`, `TNIP2`, `ZFYVE28`
- **SUTTON SAE Candidates:** `SH3BP2` (pos PIP=0.81), `HTT` (pos PIP=0.00)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `HTT`, `SH3BP2` | Pos+eQTL = `HTT`, `SH3BP2`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 16 dropped — `ADD1`, `AL590235.1`, `DOK7`, `FAM193A`, `GRK4`, `HGFAC`, `LINC00955`, `LRPAP1`, `MFSD10`, `NOP14`, `POLN`, `RGS12`, `RNF4`, `RP11-503N18.3`, `TNIP2`, `ZFYVE28`
- **Established / Candidate Biology:** Cis-HTT CAG/CAA repeat architecture on chr4p16.3 (loss/duplication of CAA interruption); SNP-only tags flank the repeat.
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = `HTT` (stat=-2.72, padj=0.0377, eQTL=none) | Purged LD bystanders = `TNIP2` (stat=+2.75, padj=0.0353).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs752206068](https://deepmind.google.com/science/alphagenome/atlas?q=chr4%3A2796552%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `SH3BP2` | non_coding_transcript_exon_variant | **No (dropped!)** | 0.763 → **0.815** | 95.0% | 7.1 | 1.0 | `NC:F56409[enhancer,TF_CTCF_CORE(9.2x),L]; NC:F09097[enhancer,TF_NFKB(5.7x),L]` |
| [rs753501582](https://deepmind.google.com/science/alphagenome/atlas?q=chr4%3A3286734%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RGS12` | upstream_gene_variant | **No (dropped!)** | 0.055 → **0.059** | 95.1% | 6.6 | 1.8 | `NC:F44705[enhancer,TF_HNF1(12.8x),G]; NC:F56409[enhancer,TF_CTCF_CORE(9.2x),G]` |
| [rs993019491](https://deepmind.google.com/science/alphagenome/atlas?q=chr4%3A2532387%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAM193A` | upstream_gene_variant | **No (dropped!)** | 0.080 → **0.056** | 12.1% | 2.1 | 2.4 | `NC:F24753[promoter,TF_SP1_GC(13.0x),G]; NC:F52195[enhancer,TF_CTCF_CORE(7.8x),G]` |

### Locus 6 — chr5 (`MSH3`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **430 SNPs / 5 genes** → Uniform SuSiE 95% CS = **12 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 8 SNPs / 2 strict genes (2 Pos+eQTL)**.
- **FUMA 2025 Candidates (5):** `DHFR`, `MSH3`, `MTRNR2L2`, `RASGRF2`, `ZFYVE16`
- **SUTTON SAE Candidates:** `MSH3` (pos PIP=1.24, eQTL PIP=0.90 [-]), `DHFR` (pos PIP=0.58)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `DHFR`, `MSH3` | Pos+eQTL = `DHFR`, `MSH3`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 3 dropped — `MTRNR2L2`, `RASGRF2`, `ZFYVE16`
- **Established / Candidate Biology:** MMR MutSβ (MSH2-MSH3) drives somatic CAG expansion; exon-1/eQTL/missense rs1650697 (p.Ile79Val) & rs701383 (higher MSH3 -> earlier onset).
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = none | Purged LD bystanders = `MTRNR2L2` (stat=-3.08, padj=0.0166).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs113361582](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80790685%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MSH3` | intron_variant | Yes | 1.000 → **1.000** | 76.3% | 9.5 | 14.3 | `NC:F07512[UTR,TF_CREB_ATF(22.3x),L]; NC:F63688[promoter,RNA_KOZAK_ATG(7.5x),L]` |
| [rs34235624](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80618955%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LINC01337` | intron_variant | Yes | 0.885 → **0.875** | 36.7% | 2.1 | 3.6 | `NC:F02869[promoter,TF_HNF4A(3.0x),G]; NC:F03340[enhancer,TF_PDX1_HOMEODOM(5.4x),L]` |
| [rs701383](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80617456%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LINC01337` | intron_variant | Yes | 0.247 → **0.255** | 91.2% | 7.1 | 4.1 | `NC:F44364[enhancer,TF_CTCF_CORE(8.8x),L]; NC:F15412[CTCF,CTCF,L]` |
| [rs1650697](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80654962%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MSH3` | missense_variant (`p.Ile79Val`) | Yes | 0.085 → **0.178** | 98.3% | 15.6 | 8.0 | `CD:F30091[CDS,TF_NFKB(2.8x),L]; CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]` |
| [rs245100](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80637274%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `DHFR` | intron_variant | Yes | 0.188 → **0.151** | 19.4% | 3.0 | 4.5 | `NC:F16277[CDS,CDS,G]; NC:F56105[CDS,TF_CREB_ATF(3.3x),L]` |

### Locus 7 — chr5 (`TCERG1`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **2 SNPs / 2 genes** → Uniform SuSiE 95% CS = **1 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 1 SNPs / 1 strict genes (1 Pos+eQTL)**.
- **FUMA 2025 Candidates (2):** `GPR151`, `TCERG1`
- **SUTTON SAE Candidates:** `TCERG1` (pos PIP=1.00)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `TCERG1` | Pos+eQTL = `TCERG1`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 1 dropped — `GPR151`
- **Established / Candidate Biology:** Transcriptional elongation regulator; rs79727797 tags the causal hexamer-repeat length polymorphism in TCERG1.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs79727797](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A146507273%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `TCERG1` | non_coding_transcript_exon_variant | Yes | 1.000 → **1.000** | 72.3% | 1.5 | 1.4 | `NC:F19714[CTCF,TF_IRF(4.1x),G]; NC:F64647[enhancer,TF_HNF1(10.8x),G]` |

### Locus 9 — chr7 (`PMS2`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **174 SNPs / 7 genes** → Uniform SuSiE 95% CS = **5 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 4 SNPs / 3 strict genes (3 Pos+eQTL)**.
- **FUMA 2025 Candidates (7):** `AIMP2`, `ANKRD61`, `CCZ1`, `EIF2AK1`, `OCM`, `PMS2`, `RSPH10B`
- **SUTTON SAE Candidates:** `PMS2` (pos PIP=0.93, eQTL PIP=0.02 [+]), `AIMP2` (pos PIP=0.55), `EIF2AK1` (pos PIP=0.43)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `AIMP2`, `EIF2AK1`, `PMS2` | Pos+eQTL = `AIMP2`, `EIF2AK1`, `PMS2`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 4 dropped — `ANKRD61`, `CCZ1`, `OCM`, `RSPH10B`
- **Established / Candidate Biology:** MMR MutLα (MLH1-PMS2) balances somatic expansion; splice-region rs1805326 (p=3.96e-15, PIP=0.883) was silently dropped by FUMA 2025 hg19/1KG filter!
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = `PMS2` (stat=-2.89, padj=0.0262, eQTL=+) | Purged LD bystanders = none.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs1805326](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A5982995%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PMS2` | splice_region_variant | **No (dropped!)** | 0.853 → **0.883** | 93.9% | 1.4 | 6.6 | `CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]; CD:F14105[CDS,TF_CTCF_CORE(2.7x),G]` |
| [rs2345055](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A6020987%3AA%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `AIMP2` | intron_variant | Yes | 0.448 → **0.446** | 76.1% | 11.5 | 4.5 | `NC:F16277[CDS,CDS,L]; NC:F56105[CDS,TF_CREB_ATF(3.3x),L]` |
| [rs3779109](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A6016853%3AG%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `AIMP2` | intron_variant | Yes | 0.097 → **0.093** | 56.2% | 2.1 | 4.7 | `NC:F32652[enhancer,TF_HNF1(2.2x),G]; NC:F40649[enhancer,TF_TAL1_EBOX(2.0x),G]` |

### Locus 10 — chr8 (`RRM2B`) · EVEN (0-shot)
- **LD Block Scale:** FUMA 2025 raw = **126 SNPs / 2 genes** → Uniform SuSiE 95% CS = **28 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 28 SNPs / 1 strict genes (1 Pos+eQTL)**.
- **FUMA 2025 Candidates (2):** `RRM2B`, `UBR5`
- **SUTTON SAE Candidates:** `RRM2B` (pos PIP=1.00)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `RRM2B` | Pos+eQTL = `RRM2B`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 1 dropped — `UBR5`
- **Established / Candidate Biology:** Ribonucleotide reductase regulatory subunit M2B (mitochondrial/DNA-damage dNTP supply); even-chr strictly 0-shot for SUTTON.
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = none | Purged LD bystanders = `UBR5` (stat=+4.23, padj=0.0006).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs79136984](https://deepmind.google.com/science/alphagenome/atlas?q=chr8%3A102201412%3AG%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RRM2B` | upstream_gene_variant | Yes | 0.148 → **0.144** | 57.0% | 1.6 | 0.7 | `NC:F64536[enhancer,TF_IRF(11.4x),G]; NC:F16277[CDS,CDS,L]` |
| [rs10505019](https://deepmind.google.com/science/alphagenome/atlas?q=chr8%3A102202000%3AT%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RRM2B` | upstream_gene_variant | Yes | 0.145 → **0.138** | 44.7% | 5.2 | 6.9 | `NC:F12317[CDS,RNA_SPLICE_5SS(1.8x),L]; NC:F37600[CDS,TF_CREB_ATF(3.7x),L]` |
| [rs74589258](https://deepmind.google.com/science/alphagenome/atlas?q=chr8%3A102203000%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RRM2B` | upstream_gene_variant | Yes | 0.106 → **0.101** | 41.6% | 3.2 | 3.2 | `NC:F16277[CDS,CDS,L]; NC:F32652[enhancer,TF_HNF1(2.2x),G]` |
| [rs78020802](https://deepmind.google.com/science/alphagenome/atlas?q=chr8%3A102204458%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RRM2B` | upstream_gene_variant | Yes | 0.067 → **0.066** | 63.0% | 1.4 | 1.1 | `NC:F20352[lncRNA_exon,TF_CTCF_CORE(4.2x),G]; NC:F32446[UTR,UTR,L]` |

### Locus 12 — chr15 (`FAN1`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **721 SNPs / 8 genes** → Uniform SuSiE 95% CS = **18 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 16 SNPs / 2 strict genes (2 Pos+eQTL)**.
- **FUMA 2025 Candidates (8):** `ARHGAP11B`, `CHRFAM7A`, `FAN1`, `GOLGA8H`, `KLF13`, `MTMR10`, `OTUD7A`, `TRPM1`
- **SUTTON SAE Candidates:** `FAN1` (pos PIP=3.14, eQTL PIP=0.90 [+]), `MTMR10` (pos PIP=0.89)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `FAN1`, `MTMR10` | Pos+eQTL = `FAN1`, `MTMR10`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 6 dropped — `ARHGAP11B`, `CHRFAM7A`, `GOLGA8H`, `KLF13`, `OTUD7A`, `TRPM1`
- **Established / Candidate Biology:** DNA interstrand-crosslink nuclease protecting against somatic CAG expansion; multiple independent coding (R507H rs150393409, R377W rs151322829), splice (rs118089305), and 3'UTR eQTL (rs3512, higher FAN1 -> later onset) alleles.
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = none | Purged LD bystanders = `TRPM1` (stat=-3.01, padj=0.0195).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs150393409](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30910758%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | missense_variant (`p.Arg507His`) | **No (dropped!)** | 0.769 → **0.924** | 99.7% | 18.2 | 22.8 | `CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]; CD:F31695[CDS,RNA_SPLICE_5SS(3.7x),L]` |
| [rs151322829](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30905792%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | missense_variant (`p.Arg377Trp`) | Yes | 0.715 → **0.906** | 100.0% | 12.7 | 20.5 | `CD:F30091[CDS,TF_NFKB(2.8x),G]; CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]` |
| [rs118089305](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30912434%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | splice_polypyrimidine_tract_variant | Yes | 0.747 → **0.761** | 83.8% | 6.6 | 7.8 | `NC:F18108[CDS,TF_CTCF_CORE(15.7x),G]; NC:F44364[enhancer,TF_CTCF_CORE(8.8x),G]` |
| [rs3512](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30942802%3AG%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | 3_prime_UTR_variant | Yes | 0.259 → **0.264** | 77.2% | 0.4 | 1.0 | `NC:F09596[genic_nonexonic,TF_IRF(3.3x),G]; NC:F05693[UTR,TF_CREB_ATF(3.5x),G]` |
| [rs79213781](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30990408%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MTMR10` | intron_variant | Yes | 0.253 → **0.239** | 73.8% | 8.4 | 5.0 | `NC:F29772[enhancer,TF_IRF(8.4x),L]; NC:F09596[genic_nonexonic,TF_IRF(3.3x),L]` |

### Locus 13 — chr19 (`LIG1`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **188 SNPs / 5 genes** → Uniform SuSiE 95% CS = **50 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 50 SNPs / 2 strict genes (2 Pos+eQTL)**.
- **FUMA 2025 Candidates (5):** `C19orf68`, `CARD8`, `LIG1`, `PLA2G4C`, `ZNF114`
- **SUTTON SAE Candidates:** `LIG1` (pos PIP=1.09, eQTL PIP=0.97 [-]), `PLA2G4C` (pos PIP=0.58)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `LIG1`, `PLA2G4C` | Pos+eQTL = `LIG1`, `PLA2G4C`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 3 dropped — `C19orf68`, `CARD8`, `ZNF114`
- **Established / Candidate Biology:** DNA ligase I (Okazaki fragment & MMR/BER ligation); rare protective missense rs145821638 (p.Lys845Asn, p=2.36e-13, dropped by FUMA 1KG filter) plus common regulatory/eQTL haplotypes (rs20579 / rs387021 / rs8109684).
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = `PLA2G4C` (stat=-3.71, padj=0.00307, eQTL=none) | Purged LD bystanders = `C19orf68` (stat=-3.26, padj=0.0107), `CARD8` (stat=+4.39, padj=0.000347).
- **Note on FUMA-dropped rare coding variant:** `rs145821638` (`LIG1` `p.Lys845Asn`, $p = 2.36 \times 10^{-13}$, $\beta = +1.23$) was excluded from both FUMA's 1000G Phase 3 panel and the 1000G EUR LD matrix (`AF < 0.002`); standalone SUTTON scores it at the **99.8th percentile** ([AlphaGenome Atlas](https://deepmind.google.com/science/alphagenome/atlas?q=chr19%3A48117686%3AC%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF), AVI Phred = 25.6).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs387021](https://deepmind.google.com/science/alphagenome/atlas?q=chr19%3A48100380%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PLA2G4C` | intron_variant | Yes | 0.388 → **0.354** | 7.8% | 5.8 | 2.9 | `NC:F04452[CDS,TF_CREB_ATF(8.3x),G]; NC:F32917[UTR,TF_SP1_GC(5.4x),G]` |
| [rs8109684](https://deepmind.google.com/science/alphagenome/atlas?q=chr19%3A48102213%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PLA2G4C` | intron_variant | Yes | 0.107 → **0.106** | 37.6% | 0.5 | 3.6 | `NC:F19428[promoter,TF_SP1_GC(15.1x),L]; NC:F43692[enhancer,TF_TAL1_EBOX(9.3x),G]` |
| [rs3730926](https://deepmind.google.com/science/alphagenome/atlas?q=chr19%3A48144980%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `LIG1` | intron_variant | Yes | 0.085 → **0.078** | 17.2% | 0.4 | 1.7 | `NC:F04452[CDS,TF_CREB_ATF(8.3x),G]; NC:F32917[UTR,TF_SP1_GC(5.4x),G]` |
| [rs16981771](https://deepmind.google.com/science/alphagenome/atlas?q=chr19%3A48182620%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `ZSWIM9` | synonymous_variant (`p.Pro147=`) | Yes | 0.036 → **0.059** | 96.0% | 0.0 | 0.1 | `CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]; CD:F57946[CDS,RNA_SPLICE_5SS(7.4x),L]` |


---

## 2. Unsolved LD Blocks in HD 2025 (4 Novel / Mechanism-Open Loci — Frozen `SUTTON`, `τ = 0.25`)

> Secondary signals inside solved multi-signal blocks (`ORMDL1`/`ANKAR`/`ASNSD1` at L02, `LRRFIP2` at L04, `AIMP2`/`EIF2AK1` at L09, `MTMR10` at L12, `PLA2G4C` at L13) remain candidate secondary signals or linked eQTL targets alongside the primary DNA-repair modifiers above.

### Locus 1 — chr1 (`SLC66A1 / PQLC2?`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **2 SNPs / 3 genes** → Uniform SuSiE 95% CS = **1 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 1 SNPs / 1 strict genes (1 Pos+eQTL)**.
- **FUMA 2025 Candidates (3):** `AKR7A2`, `PAX7`, `PQLC2`
- **SUTTON SAE Candidates:** `PQLC2` (pos PIP=1.00)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `PQLC2` | Pos+eQTL = `PQLC2`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 2 dropped — `AKR7A2`, `PAX7`
- **Established / Candidate Biology:** Single rare intronic GWS SNV (rs145090839, MAF=0.003, p=1.33e-8) in SLC66A1 (HGNC alias of FUMA's PQLC2); lysosomal cationic amino-acid exporter — causal mechanism in HD open.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs145090839](https://deepmind.google.com/science/alphagenome/atlas?q=chr1%3A19321465%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `SLC66A1` | intron_variant | Yes | 1.000 → **1.000** | 18.9% | 4.8 | 4.1 | `NC:F19428[promoter,TF_SP1_GC(15.1x),G]; NC:F57989[enhancer,TF_TCF7(3.5x),G]` |

### Locus 3 — chr2 (`UGT1A8?`) · EVEN (0-shot)
- **LD Block Scale:** FUMA 2025 raw = **11 SNPs / 7 genes** → Uniform SuSiE 95% CS = **1 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 1 SNPs / 1 strict genes (1 Pos+eQTL)**.
- **FUMA 2025 Candidates (7):** `DGKD`, `EFHD1`, `GIGYF2`, `HJURP`, `TRPM8`, `UGT1A8`, `USP40`
- **SUTTON SAE Candidates:** `UGT1A8` (pos PIP=1.00)
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `UGT1A8` | Pos+eQTL = `UGT1A8`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 6 dropped — `DGKD`, `EFHD1`, `GIGYF2`, `HJURP`, `TRPM8`, `USP40`
- **Established / Candidate Biology:** Single rare intronic GWS SNV (rs17864672, MAF=0.001, p=2.87e-8) in UGT1A8 UDP-glucuronosyltransferase cluster; even-chr strictly 0-shot; FUMA pulls 6 distant LD-proxy genes with no GWS SNPs.

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs17864672](https://deepmind.google.com/science/alphagenome/atlas?q=chr2%3A233619108%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `UGT1A8` | intron_variant | Yes | 1.000 → **1.000** | 22.8% | 3.1 | 1.4 | `NC:F58378[enhancer,enhancer,G]; NC:F14955[enhancer,TF_NFE2_AP1(2.0x),G]` |

### Locus 8 — chr6 (`Intergenic chr6`) · EVEN (0-shot)
- **LD Block Scale:** FUMA 2025 raw = **23 SNPs / 4 genes** → Uniform SuSiE 95% CS = **1 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 1 SNPs / 0 strict genes (0 Pos+eQTL)**.
- **FUMA 2025 Candidates (4):** `FKBP1C`, `LGSN`, `PHF3`, `PTP4A1`
- **SUTTON SAE Candidates:** *(no protein-coding positional GWS PIP — intergenic lead)*
- **Intersection (`FUMA ∩ SUTTON`):** Strict = *(none)* | Pos+eQTL = *(none)*
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 4 dropped — `FKBP1C`, `LGSN`, `PHF3`, `PTP4A1`
- **Established / Candidate Biology:** Single rare intergenic GWS SNV (rs824382, MAF=0.003, p=4.15e-9, nearest lncRNA RP3-407E4.2); even-chr strictly 0-shot; FUMA maps 4 flanking genes (FKBP1C, LGSN, PTP4A1, PHF3) only via sub-GWS proxies (p>=5.6e-5).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs824382](https://deepmind.google.com/science/alphagenome/atlas?q=chr6%3A63379778%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RP3-407E4.2` | intron_variant | Yes | 1.000 → **1.000** | 39.7% | 0.1 | 0.7 | `NC:F23773[promoter,TF_CREB_ATF(72.8x),G]; NC:F32652[enhancer,TF_HNF1(2.2x),G]` |

### Locus 11 — chr11 (`CCDC82?`) · ODD (0-GWAS)
- **LD Block Scale:** FUMA 2025 raw = **30 SNPs / 3 genes** → Uniform SuSiE 95% CS = **21 SNPs** → **Frozen SUTTON (`τ = 0.25`) 95% CS = 21 SNPs / 1 strict genes (1 Pos+eQTL)**.
- **FUMA 2025 Candidates (3):** `CCDC82`, `JRKL`, `MAML2`
- **SUTTON SAE Candidates:** `CCDC82` (pos PIP=0.76, eQTL PIP=0.98 [+])
- **Intersection (`FUMA ∩ SUTTON`):** Strict = `CCDC82` | Pos+eQTL = `CCDC82`
- **Purged FUMA Bystanders (`FUMA \ SUTTON`):** 2 dropped — `JRKL`, `MAML2`
- **Established / Candidate Biology:** Replicated chr11 modifier locus whose molecular mechanism in HD remains unelucidated; Frozen SUTTON elevates coding missense rs10831519 (p.Gln327Arg, 98.8th SUTTON pct) from Rank #7 (PIP=0.053) to Rank #1 with concordant Brain Cortex eQTL (+, higher CCDC82 -> later onset).
- **Post-Mortem HD Cortex (`GSE64810`, FDR < 0.05):** Retained = none | Purged LD bystanders = `MAML2` (stat=+4.14, padj=0.000821), `JRKL` (stat=+2.96, padj=0.0218).

| Variant (Atlas Link) | Gene | Consequence / HGVSp | In FUMA? | PIP Unif → **SUTTON (τ=0.25)** | SUTTON Pct | AVI Phred | CADD | Top Firing 20B SAE Latents (`Track:ID[stratum,motif,L/G]`) |
|---|---|---|---|---:|---:|---:|---:|---|
| [rs10831519](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96383280%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | missense_variant (`p.Gln327Arg`) | Yes | 0.053 → **0.158** | 98.8% | 16.2 | 16.1 | `CD:F30091[CDS,TF_NFKB(2.8x),G]; CD:F40374[CDS,RNA_SPLICE_5SS(1.9x),L]` |
| [rs12273522](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96386441%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | 5_prime_UTR_variant | Yes | 0.084 → **0.073** | 58.2% | 0.4 | 2.0 | `NC:F15412[CTCF,CTCF,L]; NC:F09596[genic_nonexonic,TF_IRF(3.3x),L]` |
| [rs7936234](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96373573%3AC%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | intron_variant | Yes | 0.069 → **0.073** | 88.2% | 5.8 | 4.1 | `NC:F15412[CTCF,CTCF,L]; NC:F38824[CTCF,TF_PDX1_HOMEODOM(2.7x),L]` |
| [rs10831514](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96363122%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | intron_variant | Yes | 0.063 → **0.053** | 11.3% | 4.5 | 2.3 | `NC:F37600[CDS,TF_CREB_ATF(3.7x),L]; NC:F34514[CDS,CDS,G]` |
| [rs2155574](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96380277%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | intron_variant | Yes | 0.062 → **0.053** | 35.2% | 1.5 | 0.3 | `NC:F02869[promoter,TF_HNF4A(3.0x),G]; NC:F52186[enhancer,TF_RFX(1.9x),G]` |


### Stage 2 Zero-Shot HD Verification (Frozen `SUTTON`, 0 HD Parameters Tuned)

| Stage 2 Zero-Shot HD 2025 Deployment (0 HD Params Tuned) | Frozen τ | HD ΔELBO | Mean Bench PIP (11) | Top-1 / 11 | In 95% CS | vs Uniform (W/L, `p_perm`) |
|---|---:|---:|---:|---:|---:|---|
| Uniform SuSiE (GWAS LD only) | 0.00 | +0.00 | 0.334 | 2/11 | 8/11 | — |
| **Frozen SUTTON (tau=0.25 from 494 Loci, PRIMARY)** | 0.25 | **+2.12** | **0.402** | 4/11 | 8/11 | 11W/0L, `p=0.0010` |
| Frozen SUTTON (tau=0.50 sensitivity) | 0.50 | +3.86 | 0.469 | 4/11 | 8/11 | 11W/0L, `p=0.0010` |

| Locus | Variant (Atlas Link) | Gene | Tier | Uniform SuSiE | **Frozen SUTTON (τ=0.25)** | Frozen SUTTON (τ=0.50) |
|---|---|---|---|---:|---:|---:|
| `L05_chr3` | [rs1799977](https://deepmind.google.com/science/alphagenome/atlas?q=chr3%3A37012077%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MLH1` | Tier2_Coding | 0.186 | **0.339** | 0.535 |
| `L07_chr5` | [rs1650697](https://deepmind.google.com/science/alphagenome/atlas?q=chr5%3A80654962%3AA%3EG&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `MSH3` | Tier2_Coding_Splice | 0.085 | **0.178** | 0.334 |
| `L10_chr7` | [rs1805326](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A5982995%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PMS2` | Tier2_Splice | 0.853 | **0.883** | 0.908 |
| `L10_chr7` | [rs1805321](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A5987357%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PMS2` | Tier2_Coding | 0.002 | **0.002** | 0.003 |
| `L10_chr7` | [rs62456182](https://deepmind.google.com/science/alphagenome/atlas?q=chr7%3A5999091%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `PMS2` | Tier2_Coding | 0.001 | **0.001** | 0.001 |
| `L11_chr8` | [rs1037699](https://deepmind.google.com/science/alphagenome/atlas?q=chr8%3A102238702%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `RRM2B` | Tier2_Coding | 0.001 | **0.002** | 0.005 |
| `L12_chr11` | [rs10831519](https://deepmind.google.com/science/alphagenome/atlas?q=chr11%3A96383280%3AT%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `CCDC82` | Tier2_Coding | 0.053 | **0.158** | 0.383 |
| `L13_chr15` | [rs150393409](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30910758%3AG%3EA&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | Tier1_Coding | 0.769 | **0.924** | 0.981 |
| `L13_chr15` | [rs151322829](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30905792%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | Tier1_Coding | 0.715 | **0.906** | 0.976 |
| `L13_chr15` | [rs3512](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30942802%3AG%3EC&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | Tier1_Noncoding_UTR | 0.259 | **0.264** | 0.267 |
| `L13_chr15` | [rs118089305](https://deepmind.google.com/science/alphagenome/atlas?q=chr15%3A30912434%3AC%3ET&m=variant&lItems=avi,section:RNA_SEQ,section:DNASE,section:CHIP_TF) | `FAN1` | Tier2_Splice | 0.747 | **0.761** | 0.768 |

---

## 3. Stage 1 Benchmark: `SUTTON` vs. AlphaGenome (`AVI`), `CADD v1.7`, and `PolyFun` (`Baseline-LF`) as SuSiE Priors

### 3A. 494 Prospective Tight-LD Disease Loci Across 29 Independent Diseases (21,715 SNVs, 100% Even-Chr Strictly 0-Shot — 5-Fold LODO EB-SuSiE)

> `[PREREG L35]` denotes the pre-registered standalone non-coding track (`FROZEN_PREREG_CONFIG.json`). `[PH]` denotes the post-hoc Bayesian OR-mixture (`SUTTON`, `w_CDS = 0.05`, `w_NC = 0.95`) combining the two pre-registered tracks, beating additive `Linear-AND` on the exact same tracks (`ΔELBO = +2.88`, `p_wilc = 0.0001`; `ΔAUROC = +0.0192`, `p = 0.037`).

| SuSiE Prior (494 Prospective Even-Chr Loci, 29 Diseases) | Category | **ΔELBO All** | ΔELBO Win5 | ΔELBO NC | ΔELBO CD | `p_perm` | **All AUROC** | All AUPRC | NC AUROC | CD AUROC | Mis AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AlphaGenome AVI + SUTTON [PH]** | Combo | **+53.10** | +50.50 | +14.10 | +39.00 | <0.0005 | **0.614** | 0.043 | 0.595 | 0.759 | 0.639 |
| **PolyFun BLF + SUTTON [PH]** | Combo | **+48.96** | +46.02 | +12.07 | +36.89 | 0.0012 | **0.626** | 0.042 | 0.610 | 0.737 | 0.661 |
| AlphaGenome AVI (Phred linear) | Baseline | +44.00 | +41.39 | +16.47 | +27.53 | 0.0026 | 0.581 | 0.039 | 0.562 | 0.703 | 0.592 |
| PolyFun Baseline-LF (187 ann) | Baseline | +42.59 | +39.31 | +19.26 | +23.33 | 0.0016 | 0.594 | 0.032 | 0.578 | 0.554 | 0.579 |
| **SUTTON (Evo 2 20B SAE, w=0.05) [PH]** | Ours (OR) | **+42.38** | +39.96 | +19.49 | +22.89 | <0.0005 | **0.606** | 0.042 | 0.588 | 0.769 | 0.682 |
| 20B Linear-AND (same 2 tracks) [PH] | Ablation | +39.50 | +36.91 | +16.07 | +23.43 | <0.0005 | 0.587 | 0.040 | 0.567 | 0.779 | 0.703 |
| **CADD v1.7 + SUTTON [PH]** | Combo | **+38.85** | +36.56 | +11.78 | +27.07 | <0.0005 | **0.602** | 0.042 | 0.583 | 0.752 | 0.631 |
| **Borzoi-SNIFF + SUTTON [PH]** | Combo | **+37.76** | +35.02 | +12.50 | +25.26 | 0.0006 | **0.623** | 0.049 | 0.607 | 0.705 | 0.613 |
| Borzoi-SNIFF (BLF+Borzoi-102) | Baseline | +33.23 | +30.34 | +21.57 | +11.66 | <0.0005 | 0.589 | 0.033 | 0.571 | 0.469 | 0.461 |
| I(cds_exon) binary (0-AI) | Baseline | +23.05 | +19.76 | -1.42 | +24.47 | 0.0015 | 0.525 | 0.021 | 0.500 | 0.500 | 0.500 |
| CADD v1.7 PHRED (linear) | Baseline | +21.65 | +19.56 | +1.68 | +19.96 | 0.0643 | 0.565 | 0.037 | 0.544 | 0.731 | 0.613 |
| **SUTTON NC Track (DHS*Ph+, cds<1.5) [PREREG L35]** | Ours (PREREG) | **+17.02** | +17.02 | +16.10 | +0.93 | 0.0007 | **0.590** | 0.029 | 0.589 | 0.533 | 0.441 |
| AlphaMissense (0-fill) | Baseline | +16.26 | +16.26 | -12.81 | +29.07 | 0.0393 | 0.522 | 0.027 | 0.500 | 0.733 | 0.581 |
| 20B Dense L2 (no SAE) | Ablation | +0.00 | +0.00 | +0.00 | +0.00 | 1.0000 | 0.498 | 0.018 | 0.481 | 0.764 | 0.634 |

#### Head-to-Head Statistical Tests & Complementarity (494 Prospective Loci)

| Head-to-Head Comparison (494 Prospective Loci) | ΔELBO | Wins / Losses | `p_perm` | `p_wilc` | ΔELBO (NC) | ΔAUROC | `p_roc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUTTON vs Linear-AND (same 2 tracks) | +2.88 | 289W / 205L | 0.2252 | 0.0001 | +3.42 | +0.0192 | 0.037 |
| SUTTON vs 20B Dense L2 (no SAE) | +42.38 | 245W / 249L | 0.0001 | 0.0597 | +19.49 | +0.1077 | <0.0005 |
| SUTTON vs AlphaGenome AVI (lin) | -1.62 | 254W / 240L | 0.8854 | 0.7567 | +3.02 | +0.0249 | 0.248 |
| SUTTON vs PolyFun BLF | -0.21 | 238W / 256L | 0.9809 | 0.8608 | +0.24 | +0.0119 | 0.589 |
| SUTTON vs Borzoi-SNIFF | +9.15 | 234W / 260L | 0.1291 | 0.8611 | -2.08 | +0.0176 | 0.455 |
| SUTTON vs CADD v1.7 (lin) | +20.73 | 265W / 229L | 0.0131 | 0.0193 | +17.81 | +0.0411 | 0.071 |
| SUTTON vs AlphaMissense | +26.12 | 250W / 244L | 0.0034 | 0.1098 | +32.31 | +0.0837 | <0.0005 |
| SUTTON vs I(cds_exon) | +19.33 | 246W / 248L | 0.0006 | 0.1205 | +20.92 | +0.0814 | <0.0005 |
| Combo: AVI + SUTTON       vs AVI (lin) | +9.10 | 244W / 250L | 0.2282 | 0.4392 | -2.37 | +0.0327 | 0.002 |
| Combo: PolyFun + SUTTON   vs PolyFun BLF | +6.37 | 233W / 261L | 0.3554 | 0.3594 | -7.19 | +0.0314 | 0.001 |
| Combo: SNIFF + SUTTON     vs Borzoi-SNIFF | +4.53 | 223W / 271L | 0.4511 | 0.3988 | -9.07 | +0.0349 | 0.001 |
| Combo: CADD + SUTTON      vs CADD v1.7 | +17.20 | 252W / 242L | 0.0048 | 0.0616 | +10.09 | +0.0372 | 0.002 |
| Combo: PolyFun + DHS  vs PolyFun BLF | -10.73 | 237W / 257L | 0.1160 | 0.3970 | +2.47 | +0.0270 | 0.004 |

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

![Post-Mortem HD Cortex GSE64810 DE and GSEA](/Users/williamklett/.gemini/antigravity/brain/2d716468-2279-4cf4-b650-33764169e544/fig2_fuma2025_sutton_GSE64810_GSEA.png)

| Method | Gene Set | `N` in GSE64810 | Observed ES | NES | Matched Null `p` (10k perms) | Leading-Edge Genes |
|---|---|---:|---:|---:|---:|---|
| FUMA 2022 (raw, n=28) | All onset genes | 28 | -0.355 | -1.191 | 0.240 | `TRPM1;MTRNR2L2;C19orf68;SUMF2;PLA2G4C;MLH1` |
| FUMA 2022 (raw, n=28) | Later if high (+) | 10 | -0.381 | -0.969 | 0.508 | `SUMF2;PLA2G4C` |
| FUMA 2022 (raw, n=28) | Earlier if high (-) | 6 | +0.676 | +1.376 | 0.095 | `CARD8;ARHGAP11B;MTMR10;RRM2B` |
| FUMA 2025 (raw, n=77) | All onset genes | 72 | -0.189 | -0.761 | 0.946 | `DOK7;DGKD;KLF13;RP11-503N18.3;PTP4A1;AIMP2;EIF2AK1;ZFYVE28;TRANK1;PAX7;H...` |
| FUMA 2025 (raw, n=77) | Later if high (+) | 6 | -0.397 | -0.841 | 0.671 | `TRANK1;PMS2` |
| FUMA 2025 (raw, n=77) | Earlier if high (-) | 3 | +0.617 | +0.996 | 0.484 | `DHFR` |
| Uniform SuSiE 2025 | All onset genes | 20 | -0.426 | -1.290 | 0.154 | `AIMP2;EIF2AK1;HTT;PMS2;PLA2G4C;MLH1` |
| Frozen SUTTON Strict | All onset genes | 20 | -0.426 | -1.290 | 0.154 | `AIMP2;EIF2AK1;HTT;PMS2;PLA2G4C;MLH1` |
| Frozen SUTTON Pos+eQTL | All onset genes | 21 | -0.366 | -1.121 | 0.309 | `AIMP2;EIF2AK1;HTT;PMS2;PLA2G4C;MLH1` |
| Frozen SUTTON Pos+eQTL | Later if high (+) | 5 | +0.355 | +0.713 | 0.834 | `ASNSD1` |
| Frozen SUTTON Pos+eQTL | Earlier if high (-) | 4 | +0.485 | +0.863 | 0.621 | `DHFR;ORMDL1` |
| Purged LD Bystanders | Dropped from FUMA 25 | 51 | +0.191 | +0.704 | 0.947 | `CARD8;UBR5;MAML2;JRKL;TNIP2;GOLGA4;ARHGAP11B;PHF3;CCZ1;GPR151;ZNF114;OSG...` |

- Out of 13 FDR < 0.05 differentially expressed FUMA 2025 genes in post-mortem HD cortex, **8 are purged LD bystanders** (`CARD8`, `UBR5`, `MAML2`, `JRKL`, `TNIP2`, `TRPM1`, `MTRNR2L2`, `C19orf68`), whereas **both canonical HD DNA-repair modifiers with FDR < 0.05 — `MLH1` (`stat = -3.92`, `padj = 0.0016`) and `PMS2` (`stat = -2.89`, `padj = 0.026`) — are retained by Frozen `SUTTON`**.
- Teammates' suggestive 2022 `Earlier if high (-)` enrichment (`ES = +0.676`, `p = 0.095`) was driven by purged LD bystanders (`CARD8`, `ARHGAP11B`, `MTMR10`); after purging bystanders and correcting FUMA's 129 allele flips, fine-mapped HD onset modifiers show no spurious bulk late-stage directional bias.

---

## Companion Data & Figure Files

- Master Report: [HD_FUMA_vs_SUTTON_SAE_Report.md](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/HD_FUMA_vs_SUTTON_SAE_Report.md)
- Solved vs. Unsolved LD Blocks (CSV): [fuma2025_solved_vs_unsolved_blocks.csv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_solved_vs_unsolved_blocks.csv)
- All 13 Loci Summary (TSV): [fuma2025_sutton_locus_summary.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_sutton_locus_summary.tsv)
- Variant-Level Fine-Mapping + SAE Latents (TSV): [fuma2025_sutton_variants.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_sutton_variants.tsv)
- Gene-Level Bystander Purging & Verified eQTLs (TSV): [fuma2025_sutton_genes.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_sutton_genes.tsv)
- Stage 2 Zero-Shot HD Verification (TSV): [hd2025_frozen_sutton_deployment.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/hd2025_frozen_sutton_deployment.tsv) · [hd2025_11benchmarks_frozen_sutton.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/hd2025_11benchmarks_frozen_sutton.tsv)
- Stage 1 494-Locus Benchmark Tables (TSV): [or_gate_master_table_p500.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/prospective_500/eval_prereg/or_gate_master_table_p500.tsv) · [or_gate_head_to_head_p500.tsv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/prospective_500/eval_prereg/or_gate_head_to_head_p500.tsv)
- GSE64810 DE & GSEA Tables (CSV): [fuma2025_sutton_DE_GSE64810.csv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_sutton_DE_GSE64810.csv) · [fuma2025_sutton_GSEA_comparison.csv](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fuma2025_sutton_GSEA_comparison.csv)
- Figures: [fig1_fuma2025_vs_sutton_finemapping.png](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fig1_fuma2025_vs_sutton_finemapping.png) · [fig2_fuma2025_sutton_GSE64810_GSEA.png](file:///Users/williamklett/Documents/ChatGPT/QCB 455/experiments/hd_onset_v2/results/fuma_bayes_or_redo/fig2_fuma2025_sutton_GSE64810_GSEA.png)
