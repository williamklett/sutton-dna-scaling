# Stage 3.0 Pilot Report: Evo 2 20B (= Evo 2 40B Active Layers `blocks.0..23`)

**Date:** 2026-11-28 | **Hardware:** Colab `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `102 GB` VRAM, `188 SMs`, `sm_120`, `11.20 CU/hr`) | **Pilot Cost:** `2.67 CU` (VM stopped cleanly; `579.32 CU` remaining)

## 1. Critical Architectural & Hardware Discoveries
1. **Dead Layers `24–49` in Official `evo2_40b.pt` → `evo2_20b` Is Identical Active Backbone at 2× Speed:**
   - Inspected SHA256-verified `arcinstitute/evo2_40b` (`evo2_40b.pt`, 82.25 GB): blocks `24–49` are weight-decayed (`pre_norm ≈ 0.00137`, `mlp.l3 ≈ 2e-5`).
   - Arc Institute's official `arcinstitute/evo2_20b` (`47.95 GB` on disk, `35.25 GB` GPU VRAM with pre-quantized FP8 weights) is `evo2_40b` pruned to its 24 live blocks (`blocks.0..23`) with zero retraining, matching 40B on `test_evo2` (`0.2167` vs `0.2159`), TraitGym Mendelian (`0.558` vs `0.557` AUPRC), and TraitGym Complex (`0.138` vs `0.137` AUPRC).
2. **Hopper FP8 Bug Cracked & Fixed on Blackwell (`mmaemu`, Ding & Qin arXiv:2610.39415):**
   - Native Blackwell FP8 (`TE 2.9` and `torch._scaled_mm`) and `bfloat16` both collapse `evo2_40b` / `evo2_20b` to random chance (`loss = 1.4057`, `acc = 25.74%`).
   - Replacing the Hyena input projections with bit-exact Hopper H100 PCIe FP8 emulation (`mmaemu`, `profile="hopper-te"`, reading checkpoint `scale_fwd[:2]` from `_extra_state`, zero Transformer Engine build):

| Mode on Colab `G4` Blackwell | `prompts.csv` Loss (`exp 0.2167`) | Accuracy (`exp 91.666%`) | 27.4k tok time (`B=1`) | `B=4` `L=2049` Throughput | Peak VRAM (`B=4`) |
|---|---:|---:|---:|---:|---:|
| **`all21_mmaemu`** (all 21 Hyena projections) | **0.2166** | **91.657%** | 16.30s (`1,679 tok/s`) | `1,859 tok/s` | `40.85 GB` |
| **`blk0_only_mmaemu`** (only `blocks.0` emulated; 20 native Blackwell FP8) | **0.2186** | **91.675%** | **4.96s (`5,529 tok/s`)** | **`6,408 tok/s`** (`B=8`: **`6,606 tok/s`**, `46.0 GB`) | `40.84 GB` |
| `blk0_2_mmaemu` (`blocks.0..2` emulated) | 0.2181 | 91.653% | 6.00s | — | — |
| `native_fp8_none` (unpatched Blackwell) | 1.4057 | 25.735% | 4.44s | — | — |

   - **Activation fidelity of `blk0_only_mmaemu` vs `all21_mmaemu`** (Prompt 0, 2,048 bp):
     - `blocks.19`: **`cos = 0.99841`** (`rel_L2 = 0.0568`)
     - `blocks.19.mlp.l3`: **`cos = 0.99781`** (`rel_L2 = 0.0667`)
     - `blocks.20`: **`cos = 0.99895`** (`rel_L2 = 0.0458`)
     - `blocks.21`: **`cos = 0.99988`** (`rel_L2 = 0.0177`)
   - Truncating forward passes at `blocks.19` (20 blocks instead of 24 + unembed) with cached long-Hyena filters boosts `blk0_only_mmaemu` extraction to **~7,500–8,200 tok/s**, cutting a 100M-unique-token (`200M` seen-token) frontier SAE run from ~15 hr (`~168 CU`) down to **~3.5–4.0 hr (`~40–45 CU`)**!

## 2. CRITICAL Layer Selection Result: Why Layer 21 Collapses & Layer 19 Wins!
Evaluated across 64 stratified odd-chromosome 2,049-bp human windows (`92,208` train / `30,736` held-out odd-chr val tokens; standardized Ridge vs base-level `PhyloP-447way` & `PhastCons-100way`, compared to `Evo 2 7B SAE blocks.26.mlp.l3` baseline `PhyloP R² = 0.0351`):

| Hook Point | Depth (of 24) | Mean `L2` Norm | Max Abs | Corr `effRank` | **PhyloP-447 `R²`** (`ρ`) | **PhastCons-100 `R²`** (`ρ`) | SAE Suitability |
|---|---:|---:|---:|---:|---:|---:|---|
| `blocks.12` (hcm) | 50% | `27.07` | `34.5` | `322.1` | `0.0813` (`0.245`) | `0.1744` (`0.254`) | Too early |
| `blocks.15` (hcm) | 63% | `40.44` | `39.2` | `408.8` | `0.0957` (`0.258`) | `0.1925` (`0.267`) | Climbing |
| `blocks.17` (Attn) | 71% | `64.80` | `49.0` | `342.2` | `0.1098` (`0.285`) | `0.2281` (`0.281`) | Climbing |
| `blocks.18` (hcs) | 75% | `83.73` | `65.0` | `402.5` | `0.1238` (`0.283`) | `0.2444` (`0.271`) | Strong |
| **`blocks.19` (hcm)** | **79%** | **`115.83`** | **`93.0`** | **`461.5` (PEAK)** | **`0.1618` (`0.300`) — 4.6× 7B!** | **`0.2672` (`0.260`)** | **RECOMMENDED #1 (Peak residual rank + near-peak R² + clean norm)** |
| **`blocks.20` (hcl)** | **83%** | `250.13` | `168.0` | `56.5` (8× drop) | **`0.1780` (`0.303`) — 5.1× 7B!** | `0.2547` (`0.284`) | Peak raw R², but rank already collapsing 8× |
| `blocks.21` (hcs) | 88% | **`53,502.76`** | **`9,024`** | **`4.2` (COLLAPSED)** | `0.1387` (`0.253`) | `0.2707` (`0.264`) | **AVOID: 214× norm cliff & rank-4 collapse!** |
| `blocks.22` (hcm) | 92% | `78,444.00` | `8,960` | `4.9` (COLLAPSED) | `0.1481` (`0.262`) | `0.2696` (`0.260`) | **AVOID: rank-5 collapse** |
| `blocks.15.mlp.l3` | 63% | `11.44` | `16.2` | `800.6` | `0.0503` (`0.165`) | `0.1371` (`0.212`) | Too early |
| `blocks.18.mlp.l3` | 75% | `36.32` | `22.6` | `593.6` | `0.1005` (`0.241`) | `0.2027` (`0.225`) | Clean |
| **`blocks.19.mlp.l3`** | **79%** | **`57.09`** | **`41.5`** | **`609.4` (PEAK)** | **`0.1389` (`0.260`) — 4.0× 7B!** | **`0.2526` (`0.249`)** | **RECOMMENDED #2 (Exact Goodfire `mlp.l3` twin; highest rank)** |
| `blocks.20.mlp.l3` | 83% | `177.83` | `38.5` | `30.8` (20× drop) | `0.1484` (`0.269`) | `0.2450` (`0.274`) | Rank drops 20× |
| `blocks.21.mlp.l3` | 88% | **`53,192.14`** | **`9,024`** | **`4.2` (COLLAPSED)** | **`0.0673` (crashes!)** | `0.2256` (`0.213`) | **DO NOT TRAIN HERE!** |
| `blocks.22.mlp.l3` | 92% | `38,105.38` | `2,224` | `3.3` (COLLAPSED) | `0.0080` (dead!) | `0.1170` (`0.196`) | **DEAD** |

**Takeaway:** Right at `blocks.21`, Evo 2 20B/40B hits its pre-unembedding norm cliff (`L2: 250 → 53,503`), collapsing correlation effective rank to `4.2` and crashing `mlp.l3` `PhyloP R²` (`0.148 → 0.067`). **`blocks.19`** (residual stream, `hcm` at 79% depth — exact twin of 7B's `blocks.26` `hcm` at 81% depth) delivers **`4.6×` higher `PhyloP-447 R²` than 7B (`0.1618` vs `0.0351`)** with **peak effective rank (`461.5`)** and completely clean norms (`L2 = 115.8`).
