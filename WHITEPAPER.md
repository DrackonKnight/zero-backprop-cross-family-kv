# Closed-Form Orthogonal Procrustes Alignment and Portable Neural KV Continuity on Consumer Hardware

**Author:** Kenneth Burns Lanham III (Omega Cipher Labs)  
**Date:** December 20, 2026  
**Repository:** `https://github.com/DrackonKnight/zero-backprop-cross-family-kv` (Companion C++17 KV Runtime: `https://github.com/DrackonKnight/Omega-Continuity`)  
**License:** PolyForm Noncommercial License 1.0.0 (Non-commercial research & verification only; commercial use requires written permission)  
**Hardware Tested:** Apple M4 MacBook Air (16 GB unified memory, MLX 0.32.2) · Consumer Laptop (Intel i5-11400H, 16 GB DDR4, NVIDIA RTX 3050 Ti 4 GB VRAM, Intel 670p QLC NVMe SSD)

---

> **Methodological Boundary — Pure Zero-Backprop (`0` SGD) vs. Optional Trained `r=16` Folded-KL Calibration:**  
> To keep all claims strictly bounded and defensible, we separate two distinct regimes throughout this repository:
> 1. **Pure Zero-Backprop Closed-Form Geometric Alignment (`ARM2`, `0` gradient steps):** Pure linear algebra (FWHT whitening + Functional Top-8 layer selection + sequential Ridge + Reynolds $\Omega\cdot K$ projection). **Zero backpropagation and zero trained neural adapter.** Recorded **`15–16/17` (`88.2–94.1%`)** on **Microsoft Phi-4-mini** across two pure-arm receipts (Exp 13: `15/17`; Exp 15 rerun: `16/17`, with `7/8` Single, `3/3` Mesh, `6/6` Rules), **`12/17` (`70.6%`)** on **Meta Llama-3.2-3B**, and **`10/17` (`58.8%`)** on **Alibaba Qwen2.5-3B**. Cross-passage shuffled controls recorded `1–2/17` depending on the run. The Phi-4-mini range is reported as run-to-run variance, not as a settled single score.
> 2. **Optional Trained Low-Rank Calibration Ablation (`r=16` E2E KL, folded into `W_eff = W_final + U @ V`):** Uses gradient descent during offline calibration (so it is **not** zero-backprop, even though folding eliminates extra inference-time layers/overhead). Included strictly as a clearly labeled upper-bound ablation showing how low-KVH receivers (`Qwen2.5-3B`, `2` KVH) lift from `10/17 → 16/17` (`94.1%`) and `Llama-3.2-3B` lifts from `12/17 → 13/17` (`76.5%`).


## Abstract

We present a reproducible, strictly blind empirical evaluation of **zero-retraining, closed-form linear state transfer across heterogeneous Transformer families** (`Qwen2.5-3B-Instruct-4bit`, hidden dimension 2048 ↔ `Gemma-4-E4B-it-4bit`, hidden dimension 2560; distinct tokenizers and layer counts), alongside a portable C++17 **Neural KV Continuity** library (`Omega-Continuity`) for consumer 4 GB VRAM / 16 GB RAM workstations.

Using strictly disjoint anchor/validation/test splits, complete donor-model unloading prior to recipient loading, and zero subject tokens in recipient prompts, we establish eight empirical results:

1. **Cross-Family World-Fact Transfer (`Qwen2.5-3B L31 → Gemma-4-E4B L33`):** Full-rank centered Orthogonal Procrustes fitted on 843 disjoint anchors achieves **65.7% Top-1 / 91.4% Top-5** (unscaled) and **54.3% Top-1 / 97.1% Top-5** (Frobenius-scaled, $s = 0.4233$) on 35 held-out blind prompts, against **0.0% Top-1 / 5.7% Top-5** blind baseline and **0.0% / 0.0%** shuffled-donor control (recipient self-swap ceiling: 97.1% / 100.0%).
2. **Cross-Family In-Context Working-Memory Transfer (`Gemma-4-E4B → Qwen2.5-3B`):** Aligning on 2,000 disjoint in-context reading anchors and introducing **2-Layer Causal-Blended Orthogonal Procrustes** (`L35 → L32` full replacement + `L36 → L33` residual blend $\beta = 0.35$, Frobenius-scaled $s = 3.271$) lifts strictly blind in-context accuracy on 30 novel items (LLM architecture specs, counterfactual overrides, and fictional secrets) to **43.3% Top-1 / 76.7% Top-5** (MRR 0.5694; **82.2%** of the recipient's 93.3% Top-5 self-swap ceiling) against **0.0% / 0.0%** on both blind and shuffled-donor controls. Strict Orthogonal Procrustes ($R^T R = I$) outperforms unconstrained closed-form Ridge regression (**26.7% / 70.0%** vs. **13.3% / 50.0%** single-layer).
3. **Single-Shot Seeded Multi-Token Generation (`Qwen2.5-3B L31 → Gemma-4-E4B L33`):** Injecting a single rotated vector at generation step 0 on a blind prompt yields exact multi-token autoregressive completions on **40.0% (4/10)** of held-out multi-word capitals (`Buenos Aires`, `Mexico City`, `Ulaanbaatar`, `Reykjavik`) vs. **0.0% (0/25)** shuffled-donor control.
4. **Zero-Backprop Full 36-Layer Cross-Family KV Cache Transfer (`Gemma-4-E4B → Qwen2.5-3B`):** By resolving the three mechanical bottlenecks of cross-family KV transfer without gradient descent—(i) character-boundary word-span alignment for mismatched tokenizers ($T_S \neq T_R$), (ii) pre-QK-Norm / pre-RoPE key extraction with native recipient RoPE re-application, and (iii) z-scored (standardized) closed-form Ridge regression ($\lambda = 0.005$, selected on a disjoint zero-shot validation split, fitted in ~2 seconds with zero SGD)—we achieve **100.0% Top-1 / 100.0% Top-5 (30/30, MRR 1.0000)** on strictly blind novel bindings (matching the recipient self-KV ceiling vs. 3.3% shuffled control) and **26.7% Top-1 / 76.7% Top-5 (MRR 0.4878)** on **strictly zero-shot unseen entities** (zero overlap with calibration or validation; peaking at **80.0% Top-5** at $\lambda = 0.001$, beating Post-RoPE Ridge by **+10.0 pp Top-1 / +6.7 pp Top-5** and shuffled control 3.3% / 10.0%).
5. **Whole-Idea Multi-Token Autoregressive Transfer (`Gemma-4-E4B → Qwen2.5-3B`, 36-Layer Pre-RoPE KV):** Extending the exact zero-backprop pipeline to 8 held-out multi-sentence scenarios (zero overlap across all 80 scenario content words, free 40-token greedy generation on blind prompts) transfers complete causal and multi-stage procedural ideas verbatim (e.g., reproducing a storm-flooding brass-compass hiding event and a 3-stage wood-drying process, while the shuffled-donor control explicitly refuses a hiding question because the mismatched KV cache describes wood drying), achieving **27.5% (11/40)** strict exact-keyword union recall vs. **5.0% (2/40)** blind/shuffled controls.
6. **Subword-Preserving Sharp Entity & Number Transfer (`Gemma-4-E4B → Qwen2.5-3B`, Pure KV Math):** Replacing whole-word mean-pooling with **character-overlap subword-preserving alignment** and scaling calibration to **1,000 diverse prose passages (28,913 subwords, solved in 0.90s via streaming sufficient statistics, 0/81 overlap)** lifts whole-idea concept recall on the exact same 8 scenarios from **27.5% → 45.0% (18/40)** (**18× higher than shuffled control 2.5%**) and transfers unseen proper nouns (**`Dr. Patel`**), exact numbers (**`minus twenty degrees`**), rare nouns (**`pollen`**, **`oak`**, **`violin`**), and counterfactual inverted-gravity physics verbatim through the KV cache with zero text-pin hints.
7. **Cross-Machine, Cross-Runtime, Cross-Architecture Hybrid MoE Transfer (`Gemma-4-E4B` macOS MLX → `Qwen4-35B-A3B` Windows `llama.cpp` CUDA over LAN):** Patching only the `~230 KiB` 10-layer Full-Attention KV slice inside a `llama.cpp` `.slot` file while freezing all 30 Gated DeltaNet recurrent layers at the clean 14-token header state proves two results: (a) on a 3:1 Hybrid DeltaNet/Attention 35B MoE, the **10 Full-Attention KV layers alone carry 97.5% (39/40) of whole-idea working memory and 5/5 (100%) sharp proper nouns/numbers**, and (b) live cross-machine zero-backprop transfer (0.99s Ridge fit) achieves **87.5% (21/24; 6/8 complete 3-word secrets verbatim)** on structured novel bindings vs. **0.0% neutral / 4.2% shuffled**, and **12.5% vs. 0.0% shuffled** on open unseen prose (550 calibration passages, post-RoPE `.slot`).
8. **Honest Empirical Boundaries (Negative Results):** Direct post-RoPE 24-layer KV projection into Gemma's hybrid SWA/global cache fails on zero-shot unseen lexical tokens (**0.0% Top-1 / 2.7% Top-5**, tied with shuffled control). We also report negative results on KV Void Box error-feedback (KL 0.0104 vs. 0.0014 clean `Q8_0`), speculative NVMe expert prefetching on a saturated QLC SSD (9.08–9.84 vs. 11.17 tok/s reactive), and explain the prompt-priming flaw that led us to retract an earlier June 17, 2026 draft.

---

## 1. Motivation and Prior Art Context

Transferring internal representations between neural language models without gradient-based adapter training addresses two practical problems: (a) eliminating redundant context prefill during multi-model orchestration on memory-constrained edge hardware, and (b) probing whether distinct pretraining pipelines converge to linearly related late-layer concept geometries.

An initial June 17, 2026 prototype (`Toroidal-Resonance-Framework`, commit `81bee3e5`) attempted cross-model KV transfer from Qwen 1.5 1.8B to Gemma 4 E4B. On June 24, 2026 (commit `156ca821`), that draft was voluntarily retracted after auditing revealed prompt-priming contamination (the target model had natively processed the context string prior to layer injection), mismatched layer indices (`0..3` mapped to `5, 11, 17, 23`), raw token-index slicing across incompatible tokenizers, and an algebraic rounding bug (`T + (ceil(T) - T) == ceil(T)`).

Independent work from Stanford Hazy Research (*Plato's Key*, November 25, 2026) subsequently demonstrated that closed-form centered, Frobenius-scaled Orthogonal Procrustes alignment with functional-accuracy layer selection transfers factual residual-stream representations across 12 base LLMs (41% median accuracy vs. 55% self-swap ceiling, and 4.5% when layers are selected by geometric mKNN similarity). In parallel, NVIDIA (arXiv:2608.03893, August 2026) demonstrated within-family KV transfer with matched head geometry, and *HeteroFold* (arXiv:2609.32259, September 26, 2026) demonstrated prefill-free cross-family KV transfer by combining affine maps with gradient-trained rank-16 output-aware calibration (201–252M mapper parameters, ~2 H100 GPU-hours per direction). This v2 report replaces the retracted June draft with a strictly blind, uncontaminated replication and extends closed-form geometric transport in three directions: **2-layer causal-blended in-context transfer**, **zero-backprop pre-RoPE / pre-QK-Norm cross-family KV transfer**, and **portable C++17 KV continuity** for 4 GB VRAM consumer GPUs.

---

## 2. Mathematical Formulation

### 2.1 Centered, Frobenius-Scale-Matched Orthogonal Procrustes

Given $N$ paired anchor representations $Z_A \in \mathbb{R}^{N \times D_A}$ from donor model $A$ and $Z_B \in \mathbb{R}^{N \times D_B}$ from recipient model $B$, let $\mu_A = \frac{1}{N}\sum_{i=1}^N z_{A,i}$ and $\mu_B = \frac{1}{N}\sum_{i=1}^N z_{B,i}$ denote the anchor means, with centered matrices $\tilde{Z}_A = Z_A - \mathbf{1}\mu_A^T$ and $\tilde{Z}_B = Z_B - \mathbf{1}\mu_B^T$.

We compute the thin Singular Value Decomposition of the cross-covariance matrix $M = \tilde{Z}_B^T \tilde{Z}_A \in \mathbb{R}^{D_B \times D_A}$:

$$M = U \Sigma V^T, \qquad R = U V^T \in \mathbb{R}^{D_B \times D_A}$$

When $D_A = D_B$ and $\det(R) < 0$, the last column of $U$ is sign-flipped so $R \in SO(D)$. For rectangular transfers ($D_A \neq D_B$, e.g., $2048 \leftrightarrow 2560$), $R$ lies on the Stiefel manifold ($R^T R = I_{D_A}$ or $R R^T = I_{D_B}$), enforcing exact isometry on the active subspace.

To match layer normalization magnitudes across architectures, we compute the global Frobenius scale factor with a non-zero stability floor $\Omega = 0.03407281$:

$$s = \frac{\|\tilde{Z}_B\|_F}{\max(\|\tilde{Z}_A\|_F, \Omega)}, \qquad \hat{z}_B = \mu_B + s (z_A - \mu_A) R^T$$

### 2.2 Two-Layer Causal-Blended Residual Injection

Single-layer replacement at a deep recipient layer $L_B$ leaves all preceding layers $0 \dots L_B - 1$ conditioned solely on the generic blind prompt. Conversely, full replacement (`beta = 1.0`) at two consecutive layers $(L_B - 1, L_B)$ overwrites the attention/MLP disambiguation performed by layer $L_B$.

We introduce **2-Layer Causal-Blended Procrustes**:
1. At layer $L_B - 1$: full replacement $h_{L_B - 1} \leftarrow \hat{z}_{B, L_B - 1}$ from donor layer $L_A - 1$.
2. At layer $L_B$: residual blend $h_{L_B} \leftarrow (1 - \beta)\, h_{L_B}^{\text{native}} + \beta\, \hat{z}_{B, L_B}$ from donor layer $L_A$, with $\beta \in (0, 1)$ selected on a disjoint validation split (optimal $\beta = 0.35$).

This preserves layer $L_B$'s native token-prefix resolution while reinforcing the rotated semantic trajectory.

### 2.3 Portable C++17 KV Continuity Primitives (`src/01_portable_kv_continuity.hpp`, `src/02_portable_kv_continuity_ops.cpp`)

For same-family persistence and long-context eviction recovery on 4 GB VRAM systems, `Omega-Continuity` implements:
- **In-Place Fast Walsh-Hadamard Transform (`fwht_inplace`):** Replaces $O(d^2)$ dense matrix multiplication with an $O(d \log d)$ zero-allocation butterfly transform (benchmarked **16.6× faster**: `2.12 µs/call` vs. `35.27 µs/call`, `maxdiff = 4.77e-7` at $d=128$, 8 heads).
- **Delta-RoPE Key Re-Rotation (`rerotate_key_delta_f32`):** Re-rotates archived keys by exact $\Delta p = p_{\text{target}} - p_{\text{orig}}$ using cached `inv_freq` tables and `thread_local` scratch buffers.
- **Closed-Form Affine Procrustes Operator (`apply_procrustes_affine_f32`):** Zero-allocation C++17 implementation of Section 2.1 (`maxdiff = 4.77e-7`, warning-clean under `clang++ -std=c++17 -O2 -Wall -Wextra`).
- **Void Box Error-Feedback Default (`enable_voidbox = false`):** Disabled by default after KL-divergence ablation demonstrated key degradation (`KL = 0.0104` vs. `0.0014` clean `Q8_0`).

---

## 3. Strictly Blind Experimental Protocol

Every cross-family experiment in Section 4 enforces five anti-contamination invariants:
1. **Zero Subject Tokens in Recipient Prompt:** During evaluation, the recipient receives only a generic neutral question (e.g., `"What is the capital of the country?"` or `"Based on the note, what is the answer?"`). No entity, fact, or answer token appears in the recipient prompt.
2. **Zero Train/Val/Test Overlap:** Anchor sets, validation sets (used exclusively for layer-pair and $\beta$ selection), and held-out test sets are verified strictly disjoint (case-insensitive).
3. **Complete Memory Isolation:** The donor model is loaded, hidden states are extracted, and the donor model is deleted (`del`, `gc.collect()`, `mx.clear_cache()`) *before* the recipient model is loaded.
4. **Native Chat-Template Control:** Instruction-tuned models (`Gemma-4-E4B-it` with `enable_thinking=False`, `Qwen2.5-3B-Instruct`) use their native chat templates so native full-prompt accuracy is verified before testing transfer.
5. **Dual Negative Controls + Self-Swap Ceiling:** Every test reports (a) **Blind Baseline** (no injection), (b) **Shuffled-Donor Control** (injecting a mismatched test item's rotated donor vector), and (c) **Recipient Self-Swap Ceiling** (injecting the recipient's own native vector from the full prompt into the blind prompt).

---

## 4. Empirical Results

### 4.1 Experiment 1 — Cross-Family World-Fact Transfer & 2×2 Ablation
*Script: `benchmarks/blind_cross_family_procrustes.py` · Receipt: `benchmarks/blind_qwen25_to_gemma4_receipt_2026-12-20.json`*  
Donor: `Qwen2.5-3B-Instruct-4bit` (`L31`, 2048-D) → Recipient: `Gemma-4-E4B-it-4bit` (`L33`, 2560-D). Split: 843 train anchors, 15 val, 35 strictly held-out test facts.

| Arm / Variant (35 held-out blind test facts) | Top-1 | Top-5 | Scale $s$ |
|---|---:|---:|---:|
| Blind Baseline (no injection) | `0.0%` | `5.7%` | — |
| Shuffled-Donor Control | `0.0%` | `0.0%` | — |
| Full-Rank Uncentered + Unscaled | `60.0%` | `94.3%` | `1.0000` |
| **Full-Rank Centered + Unscaled** | **`65.7%`** (`23/35`) | `91.4%` | `1.0000` |
| **Full-Rank Centered + Frobenius-Scaled** | `54.3%` | **`97.1%`** (`34/35`) | `0.4233` |
| Full-Rank Uncentered + Scaled | `54.3%` | `88.6%` | `0.8046` |
| PCA-256 Centered + Scaled | `45.7%` | `82.9%` | `0.4166` |
| Gemma Self-Swap Ceiling (`L33`) | `97.1%` | `100.0%` | — |

Compressing to 256 principal components retains `76.2%` of uncentered full-rank Top-1 (`45.7 / 60.0`), closely matching Stanford's reported 74% retention at 256 PCs.

### 4.2 Experiment 2 — Single-Shot Seeded Multi-Token Autoregressive Generation
*Script: `benchmarks/blind_multitoken_late_layer_gen.py` · Receipt: `benchmarks/blind_multitoken_late_layer_gen_results.json`*  
Donor: `Qwen2.5-3B` (`L31`) → Recipient: `Gemma-4-E4B` (`L33`), 819 disjoint anchors, 25 held-out multi-word facts. One rotated vector is injected at step 0; Gemma then autoregressively generates up to 8 tokens freely.

| Arm (`25` held-out multi-word facts) | Full Match | Partial Match |
|---|---:|---:|
| Blind Baseline (no injection) | `8.0%` (`2/25`) | `8.0%` (`2/25`) |
| Shuffled-Donor Control | `0.0%` (`0/25`) | `0.0%` (`0/25`) |
| **Qwen `L31` → Gemma `L33` (Step-0 Seed Only)** | **`16.0%`** (`4/25`) · **`40.0%` (`4/10`) on Capitals** | `20.0%` (`5/25`) |
| Gemma Self-Swap Ceiling (`L33`) | `80.0%` (`20/25`) | `84.0%` (`21/25`) |

Exact blind multi-token completions generated from a single rotated step-0 vector: `"Buenos Aires"`, `"Mexico City"`, `"Ulaanbaatar"`, and `"Reykjavik"`.

### 4.3 Experiment 3 — In-Context Working-Memory Transfer & 2-Layer Causal Blend
*Script: `benchmarks/blind_incontext_2000_boost.py` · Receipt: `benchmarks/blind_incontext_2000_boost_results.json`*  
To separate pretrained factual pointers from active in-context working memory, we evaluate 30 novel items whose bindings do not exist in pretraining (10 LLM architecture specs, 10 upside-down counterfactuals such as *"Python runs inside Excel"* and *"sharks fly through Clouds"*, and 10 fictional mission secrets). Donor: `Gemma-4-E4B` (93.3% native) → Recipient: `Qwen2.5-3B` (63.3% native). Split: 2,000 disjoint in-context reading anchors, 15 disjoint val, 30 held-out test.

| Arm (`30` held-out novel in-context items) | Config (selected on `VAL_15`) | Top-1 | Top-5 | MRR |
|---|---|---:|---:|---:|
| Arm 1: Blind Baseline | No injection | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0000` |
| Arm 2a / 2b: Shuffled-Donor (1L & 2L) | `shift=7` | `0.0%` (`0/30`) | `0.0%` (`0/30`) | `0.0000` |
| Arm 3: 1-Layer Scaled Procrustes | `L36 → L33`, $s = 3.271$ | `26.7%` (`8/30`) | `70.0%` (`21/30`) | `0.4694` |
| Arm 4: 1-Layer Closed-Form Ridge | `L36 → L33`, $\lambda = 0.05$ | `13.3%` (`4/30`) | `50.0%` (`15/30`) | `0.2944` |
| **Arm 5: 2-Layer Causal-Blended Procrustes** | **`L35→L32` + `0.35 × L36→L33`** | **`43.3%`** (`13/30`) | **`76.7%`** (`23/30`) | **`0.5694`** |
| Arm 5b: 3-Layer Causal-Blended Procrustes | `L35..37 → L32..34`, $\beta=0.35$ | `36.7%` (`11/30`) | `76.7%` (`23/30`) | `0.5300` |
| Arm 6: Qwen Self-Swap Ceiling | Native Qwen `L33` | `63.3%` (`19/30`) | `93.3%` (`28/30`) | `0.7528` |

Category breakdown for **Arm 5 (2-Layer Causal-Blended Procrustes)**:
- **LLM Architecture (10):** `40.0%` Top-1 / **`90.0%` Top-5** (`Metal`, `Softmax`, `Tensor`, `Direct` Top-1)
- **Upside-Down Counterfactuals (10):** `30.0%` Top-1 / **`70.0%` Top-5** (`Excel`, `Carbon`, `Clouds` Top-1)
- **Fictional Mission Secrets (10):** **`60.0%` Top-1** / **`70.0%` Top-5** (`Horizon`, `Panther`, `Emerald`, `Saturn`, `Titanium`, `Violin` Top-1)

Two key findings emerge:
1. **Isometry beats unconstrained Ridge when $N < D$:** With $N = 2000 < D_{\text{Gemma}} = 2560$, Ridge overfits the anchor span and distorts angles (`13.3% / 50.0%`), whereas strict Orthogonal Procrustes ($R^T R = I$) generalizes cleanly (`26.7% / 70.0%` single-layer, `43.3% / 76.7%` 2-layer).
2. **Frobenius scaling is essential when norms diverge:** `Qwen L33` exhibits a $3.27\times$ larger residual norm than `Gemma L36`; unscaled transfer drops to `6.7% / 23.3%` vs. `26.7% / 70.0%` scaled.

### 4.4 Experiment 4 — Honest Negative Result: Direct 24-Layer Cross-Family KV Projection
*Script: `benchmarks/blind_multitoken_kv_fullvocab.py` · Receipt: `benchmarks/blind_multitoken_kv_fullvocab_results.json`*  
Projecting Qwen2.5-3B multi-token residuals directly into all 24 Gemma-4-E4B KV layers (20 sliding $2\times256$ + 4 global $2\times512$, fitted on 500 passages / 7,000 aligned tokens spanning 3,200 shared words):

| Suite (`Qwen2.5-3B → Gemma-4-E4B`, 24 KV layers) | Shuffled Control | Projected KV | Gemma Self-KV Ceiling |
|---|---:|---:|---:|
| Suite A: Zero-Shot Unseen Words (75 blind queries) | `0.0%` T1 / `2.7%` T5 | **`0.0%` T1 / `2.7%` T5** | `80.0%` T1 / `81.3%` T5 |
| Suite B: Novel Bindings of Calibrated Words (45 blind queries) | `6.7%` T1 / `20.0%` T5 | `6.7%` T1 / **`35.6%` T5** (+15.6 pp) | `71.1%` T1 / `80.0%` T5 |

**Interpretation:** Early/mid-layer *post-RoPE / post-QK-Norm* KV caches bake in model-specific positional rotations and normalization scales, blocking zero-shot lexical transfer into hybrid SWA/global caches. Experiment 5 resolves this bottleneck directly.

### 4.5 Experiment 5 — Zero-Backprop Full 36-Layer Pre-RoPE / Pre-Norm Cross-Family KV Transfer
*Script: `benchmarks/blind_prerope_kv_lambda_sweep.py` · Receipt: `benchmarks/blind_prerope_kv_lambda_sweep_results.json`*  
Donor: `Gemma-4-E4B-it-4bit` (24 active KV layers: 20 sliding `512-D` + 4 global `1024-D`) → Recipient: `Qwen2.5-3B-Instruct-4bit` (36 uniform full-attention GQA layers, `2×128 = 256-D`, depth-matched via $g_l = \text{round}(q_l \cdot 23 / 35)$).

Three zero-backprop engineering fixes overcome the Experiment 4 failure:
1. **Character-Boundary Word-Span Alignment ($T_S \neq T_R$):** Using `return_offsets_mapping=True` on both tokenizers, subwords within each word/punctuation span are mean-pooled to 1-to-1 aligned positions (`325/325` passages had mismatched token counts between Gemma and Qwen; Qwen Self-KV Ceiling with span pooling = **`100.0% / 100.0%`**).
2. **Pre-QK-Norm / Pre-RoPE Extraction + Recipient Native RoPE:** Keys and Values are extracted directly from `k_proj(h_norm)` / `v_proj(h_norm)` *before* Gemma's `k_norm` and RoPE. After linear transport, Qwen applies its **own native `layer.self_attn.rope(k_mapped, offset=24)`** before `cache[ql].update_and_fetch`.
3. **Standardized Closed-Form Ridge ($\lambda = 0.005$):** Because $N = 5,650 \gg D_{\text{KV}} \in \{512, 1024\}$ and pre-norm `k_proj`/`v_proj` channels have anisotropic variance across families, z-scoring donor features before closed-form Ridge equalizes regularization across all channels (fitted in ~2 seconds, zero SGD).

Three-way strictly disjoint entity pools: Calibration (300 passages, 5,650 aligned spans, 0 overlap with Val/Suite A), Validation Zero-Shot (5 unseen passages = 15 blind queries; selected `Standardized Pre-RoPE Ridge λ=0.005` at `46.7%` Top-1 / `100.0%` Top-5 / `0.6911` MRR), Held-Out Suite A Zero-Shot Unseen (30 blind queries, 0 overlap with Cal or Val), and Held-Out Suite B Novel Bindings (30 blind queries, unseen triples of calibrated words). Scored over Qwen's full 151,936-token vocabulary:

| Arm (`Gemma-4-E4B → Qwen2.5-3B`, full 36-layer KV) | Suite A (Zero-Shot Unseen) T1 / T5 / MRR | Suite B (Novel Bindings) T1 / T5 / MRR |
|---|---:|---:|
| Arm 1: Blind Baseline (empty KV) | `0.0%` / `13.3%` / `0.0501` | `6.7%` / `16.7%` / `0.1084` |
| Arm 2: Shuffled-Donor Control | `3.3%` / `10.0%` / `0.0750` | `3.3%` / `3.3%` / `0.0575` |
| Arm 3a: Post-RoPE / Post-Norm Procrustes | `0.0%` / `6.7%` / `0.0649` | `13.3%` / `76.7%` / `0.3872` |
| Arm 3b: Post-RoPE / Post-Norm Ridge ($\lambda=0.01$) | `16.7%` / `70.0%` / `0.4002` | `100.0%` / `100.0%` / `1.0000` |
| Arm 4: Pre-RoPE / Pre-Norm Procrustes + Native RoPE | `0.0%` / `20.0%` / `0.0898` | `30.0%` / `63.3%` / `0.4483` |
| Arm 5 (Raw $\lambda=0.001$): Pre-RoPE Ridge + Native RoPE | `20.0%` / **`80.0%`** / `0.4385` | **`100.0%`** / **`100.0%`** / **`1.0000`** |
| **Arm 5-Std (Val Winner, $\lambda=0.005$): Standardized Pre-RoPE Ridge** | **`26.7%`** / **`76.7%`** / **`0.4878`** | **`100.0%`** (`30/30`) / **`100.0%`** / **`1.0000`** |
| Arm 5-Dec: Decoupled Pre-RoPE ($\lambda_K=0.001, \lambda_V=0.01$) | `23.3%` / `73.3%` / `0.4541` | **`100.0%`** / **`100.0%`** / **`1.0000`** |
| Arm 6: Qwen Self-KV Ceiling (span-pooled + Native RoPE) | `100.0%` / `100.0%` / `1.0000` | `100.0%` / `100.0%` / `1.0000` |

**Regime Duality Finding:** Comparing Experiment 3 and Experiment 5 reveals a clean geometric rule: in high-dimensional late residual space where $N < D$ (`2000 < 2560`), **strict Orthogonal Procrustes ($R^T R = I$)** outperforms Ridge (`43.3%/76.7%` vs. `13.3%/50.0%`); in compact per-layer pre-RoPE KV head space where $N \gg D_{\text{KV}}$ (`5650 >> 256`) and head covariance is anisotropic, **Standardized Pre-RoPE Ridge + Native Recipient RoPE** outperforms Procrustes and reaches **`100.0%`** on novel bindings and **`26.7%` Top-1 / `76.7%` Top-5** on strictly zero-shot unseen entities — with **zero backpropagation, zero gradient steps, and zero neural adapter weights**.

### 4.6 Experiment 6 — Whole-Idea Multi-Token Autoregressive Transfer (Free Generation)
*Script: `benchmarks/blind_whole_idea_prerope_kv.py` · Receipt: `benchmarks/blind_whole_idea_prerope_kv_results.json`*  
To test whether complete multi-clause ideas—not just single lexical entities—cross the `Gemma-4-E4B → Qwen2.5-3B` boundary with zero backprop, we calibrate the 36-layer Standardized Pre-RoPE Ridge KV map on 320 diverse prose passages (8,452 aligned word spans; **0 overlap** across all 80 held-out scenario content words) and evaluate 8 multi-sentence scenarios under free greedy autoregressive generation (`max_tokens = 40`, zero passage tokens in Qwen's prompt):

| Arm (`Gemma-4-E4B → Qwen2.5-3B`, 8 scenarios × 5 atomic concepts = 40) | Probe A (1-Sentence Summary) | Probe A ($\ge 2$ Concepts) | Probe B (Generic Relational Q) | Union (A $\cup$ B) |
|---|---:|---:|---:|---:|
| Arm 1: Blind Baseline (empty KV) | `0.0%` (`0/40`) | `0/8` | `5.0%` (`2/40`) | `5.0%` (`2/40`) |
| Arm 2: Shuffled-Donor Control (mismatched KV) | `0.0%` (`0/40`) | `0/8` | `5.0%` (`2/40`) | `5.0%` (`2/40`) |
| Arm 3a: Std Pre-RoPE Ridge ($\lambda=0.005$) + Native RoPE | `17.5%` (`7/40`) | `1/8` | `5.0%` (`2/40`) | `20.0%` (`8/40`) |
| **Arm 3b: Std Pre-RoPE Ridge ($\lambda=0.02$) + Native RoPE** | **`22.5%`** (`9/40`) | **`2/8`** | **`7.5%`** (`3/40`) | **`27.5%`** (`11/40`) |
| Arm 4: Qwen Self-KV Ceiling (span-pooled + Native RoPE) | `97.5%` (`39/40`) | `8/8` | `62.5%` (`25/40`) | `97.5%` (`39/40`) |

#### Verbatim Unedited Free-Generation Receipts (Zero Passage Tokens in Recipient Prompt)
1. **Brass Compass (Cause & Effect — `T1_harbor_compass`):**
   - *Gemma-4-E4B ONLY input:* `"Note: Clara hid the brass compass inside a hollow cedar tree near the north harbor because the storm flooded the stone bridge."`
   - *Qwen2.5-3B output (Arm 3b, blind summary prompt):* `"The main idea is that a storm caused flooding, leading to a situation where a stormy event forced someone to store a valuable item (a brass compass) inside a hollowed-out tree trunk due to"`
2. **Solar Kiln (3-Stage Technical Process — `T2_solar_kiln`):**
   - *Gemma-4-E4B ONLY input:* `"Note: The solar kiln dries oak boards in three stages: first warm air removes surface moisture, next steam relieves internal stress, and finally slow cooling prevents cracks."`
   - *Qwen2.5-3B output (Arm 3b, blind summary prompt):* `"The main idea is that the process of drying and preparing the wood involves three stages: removing surface moisture through heating, followed by cooling to prevent cracking."`
3. **Shuffled-Donor Refusal Proof (Causal Specificity Control):**
   - When the mismatched `T2_solar_kiln` KV cache was injected into `T1_harbor_compass` and Qwen was asked *"Where was the object hidden and why?"*, Qwen explicitly refused to hallucinate a hiding spot and identified the mismatched memory:
   - *Qwen2.5-3B output (Arm 2, shuffled control):* `"It seems there might be a misunderstanding in the question. The provided note describes the process of drying and preparing wood in a wood processing facility, but it does not contain any information about hiding an item..."`

#### Exact Observed Boundary (320-Passage Calibration Ceiling)
- **What transfers reliably:** Macro-level semantic gist, causal chains (`storm → flooding → hiding brass compass inside tree trunk`), multi-stage procedural logic (`3-stage wood drying: heat surface moisture → cooling → prevent cracks`), and semantically grounded paraphrases (e.g., glacier ice-core preservation → `"preserving samples by storing them in a sealed environment with appropriate temperature control"`, canyon toad dormancy → `"survives during dry seasons by entering a dormant state"`).
- **Where zero-backprop linear transfer blurs:** Arbitrary proper nouns (`Clara`, `Dr. Patel`), rare unseen concrete nouns (`pollen`, `violin`, `foil sleeves`), and high-surprise counterfactual physics (`gravity pulls sideways`, `rivers flow uphill`) smooth into semantic hypernyms (`someone`, `samples`, `geographical features`) or drift toward calibration-corpus neighbors (`pine box` / `flute`). This gist-preserved / rare-lexical-smoothed boundary directly reflects the 320-passage calibration ceiling (`8,452` spans) and identifies broader natural prose calibration diversity as the immediate zero-backprop scaling lever.

### 4.7 Experiment 7 — Sharp Proper Nouns & Exact Numbers via Subword-Preserving Alignment
*Script: `benchmarks/blind_sharp_entities_prerope_kv.py` · Receipt: `benchmarks/blind_sharp_entities_prerope_kv_results.json`*  
Testing our diagnosis of Experiment 6's boundary **purely in the KV math (zero backprop, zero text-pin hints)**: we replace whole-word mean-pooling (which smeared multi-subword names and numbers) with **character-overlap subword-preserving alignment** and scale calibration to **1,000 diverse prose passages (`28,913` aligned subwords, `0/81` scenario content words in calibration, all 36-layer Ridge schedules solved in `0.90 s` via streaming sufficient statistics)**. Evaluated on the exact same 8 scenarios (`max_tokens = 48`):

| Arm (`Gemma-4-E4B → Qwen2.5-3B`, 8 scenarios × 5 concepts = 40) | Probe A (Summary) | Probe B (Generic Q) | Union (A $\cup$ B) | Sharp Exact (`Clara`, `Patel`, `Marcus`, `three`, `-20`) |
|---|---:|---:|---:|---:|
| *Exp 6 Baseline (Word-Pooled, 320-Cal, $\lambda=0.02$)* | *`22.5%` (`9/40`)* | *`7.5%` (`3/40`)* | *`27.5%` (`11/40`)* | *`1/5` (`three`)* |
| Arm 1: Blind Baseline (empty KV) | `0.0%` (`0/40`) | `5.0%` (`2/40`) | `5.0%` (`2/40`) | `0/5` |
| Arm 2: Shuffled-Donor Control (mismatched KV) | `0.0%` (`0/40`) | `2.5%` (`1/40`) | `2.5%` (`1/40`) | `1/5` (`three`) |
| **Arm 3 / Arm 4: Subword + 1,000-Cal (Flat $\lambda=0.005$ / `0.02`)** | **`35.0%`** (`14/40`) | **`25.0%`** (`10/40`) | **`45.0%`** (`18/40`) | **`3/5` (`Patel`, `three`, `-20`)** |
| Arm 5a / 5b: Subword + 1,000-Cal (Layer-Wise $\lambda(l)$) | `32.5%` (`13/40`) | `25.0%` (`10/40`) | `42.5%` (`17/40`) | **`3/5` (`Patel`, `three`, `-20`)** |
| Arm 6: Qwen Self-KV Ceiling (native pre-RoPE) | `97.5%` (`39/40`) | `77.5%` (`31/40`) | `97.5%` (`39/40`) | `5/5` |

#### Verbatim Unedited Sharp-Entity Receipts (Blind Prompts, Zero Passage Tokens)
- **Unseen Proper Noun `Dr. Patel` (`T1_observatory_telescope`, Arm 4 Probe B):** `"- Who moved the equipment: Dr. Patel moved the equipment. - Where it went: The equipment was moved to the dry basement."`
- **Unseen Exact Temperature `minus twenty degrees` + Unseen Noun `pollen` (`T2_glacier_core`, Arm 4/5a):** `"1. Cooling: The samples are cooled to a temperature of minus twenty degrees Celsius..."` / `"The main idea is that to preserve the pollen, the pollen is cooled to below freezing and then stored in sealed containers."`
- **Unseen `violin` + `hidden mark` (`T1_violin_auction`, was `0/5` in Exp 6):** `"...the person who canceled the sale was someone who discovered the hidden mark on the violin."`
- **Unseen Counterfactual Inverted Gravity (`T3_sideways_gravity`, was `0/5` in Exp 6):** `"The main idea is that the world operates under different physical laws where gravity and fluid dynamics are inverted, with objects sinking upwards and water rising downwards."`

**Ablation Conclusion:** Character-overlap subword alignment + 1,000-passage diversity jumped union recall by **+17.5 pp** (`27.5% → 45.0%`, **18× over shuffled control `2.5%`**), tripled Probe B recall (`7.5% → 25.0%`), and unlocked verbatim transfer of unseen proper nouns (`Dr. Patel`) and exact numbers (`minus twenty degrees`). Layer-wise $\lambda(l)$ matched `3/5` sharp survival and `25.0%` Probe B (`42.5%` union vs. `45.0%` flat), showing that at `28,913` subwords a uniform $\lambda \in \{0.005, 0.02\}$ is already well-conditioned. Untitled single-token first names (`Clara`, `Marcus`) remain the honest edge under a `4×` (`1024 → 256`) KV channel squeeze.

### 4.8 Experiment 8 — Cross-Machine, Cross-Runtime 3:1 Hybrid MoE Transfer (`Gemma-4-E4B` MLX → `Qwen4-35B-A3B` `llama.cpp`)
To test zero-backprop KV transfer across **two separate machines, operating systems, runtimes, and architectures**—from dense `Gemma-4-E4B-it-4bit` (Apple M4 MacBook Air, MLX) into 3:1 hybrid `Qwen4-35B-A3B` (30 Gated DeltaNet recurrent layers + 10 Full-Attention `512-D` KV layers, `llama.cpp b13435` on an RTX 3050 Ti 4 GB Windows laptop over LAN)—we patch only the `~230 KiB` 10-layer Full-Attention KV slice (`Q8_0` Keys, `Q4_0` Values; `0.000000e+00` quant/dequant round-trip error) inside a temporary `llama.cpp` `.slot` file while locking all 30 DeltaNet recurrent states to a clean 14-token header-only state (eliminating placeholder-token DeltaNet interference):

| Experiment 8 Arm (`Gemma-4-E4B` Mac MLX → `Qwen4-35B-A3B` Windows `llama.cpp`) | Neutral Baseline | Shuffled Control | Gemma → Qwen4-35B (Zero-Backprop) | Qwen4-35B 10-Layer Self-KV Ceiling |
|---|---:|---:|---:|---:|
| **8a: Structured Novel Bindings (8 passages / 24 queries, 200 cal, 0.99s fit)** | `0.0%` (`0/24`) | `4.2%` (`1/24`) | **`87.5%` (`21/24`; 6/8 full 3/3 triples)** | `100.0%` (`24/24`) |
| **8b-1: Open Unseen Prose (550 cal, 1-layer map, clean HDR DeltaNet)** | `5.0%` (`2/40`) | `0.0%` (`0/40`) | **`12.5%` (`5/40`)** | **`97.5%` (`39/40`, `5/5` sharp)** |
| **8b-2: Open Unseen Prose (550 cal, 3-layer Joint-KV Window, $\lambda=0.01$)** | `5.0%` (`2/40`) | `0.0%` (`0/40`) | **`22.5%` (`9/40`)** | `97.5%` (`39/40`, `5/5` sharp) |
| **8b-3: Open Unseen Prose (1,050 cal / 30,671 subwords, 3-layer Joint-KV Window, $\lambda=0.01$)** | `5.0%` (`2/40`) | `0.0%` (`0/40`) | **`32.5%` (`13/40`, `2/5` sharp exact)** | `97.5%` (`39/40`, `5/5` sharp) |

**Key Architectural Findings:**
1. **10 Full-Attention KV Layers Carry 97.5% of Hybrid MoE Working Memory:** Freezing all 30 Gated DeltaNet recurrent layers at the 14-token header state while supplying only the 10 Full-Attention KV layers (`~230 KiB`) yields **97.5% (39/40)** whole-idea recall and **5/5 (100%)** sharp proper-noun/number survival (`Clara`, `Patel`, `Marcus`, `three`, `minus twenty`).
2. **Monotonic Zero-Backprop Cross-Machine Scaling (`12.5% → 22.5% → 32.5%` vs. `0.0%` Shuffled):** On structured novel bindings across macOS MLX → Windows `llama.cpp` CUDA, Qwen4-35B recalled 6 of 8 complete 3-word secrets verbatim (`Tokyo/Silver/Falcon`, `Vienna/Copper/Otter`, `Cairo/Gold/Cobra`, `Seoul/Titanium/Dolphin`, `Prague/Mercury/Owl`, `Sydney/Cobalt/Shark`). On open unseen prose (`0/81` scenario content-word overlap), upgrading from a 1-layer map (550 cal) to a **3-Layer Joint-KV Window** (`[l-1, l, l+1]` stacked K+V donor features) and scaling calibration to **1,050 passages (`30,671` aligned subwords, $\lambda=0.01$, zero backprop)** scaled live cross-machine concept recall monotonically **`12.5% → 22.5% → 32.5%` (`13/40` vs. `0.0%` shuffled control)**—transferring unseen **`Dr. Patel`**, **`pollen` / `foil` / `chilling` / `sealed` / `minus eighteen degrees Celsius`**, **`brass` / `compass` / `hollow` / `tree` / `flooding`**, and **`three-stage` / `drying lumber` / `Kiln heating` / `moisture`** verbatim over LAN purely through the `~170–230 KiB` KV packet.

### 4.9 Experiment 9 & 10 — Stitched Specialist KV Mesh, Block-128 Shared-DCT Harmonic Seeds (`4.80×` Lossless), and `15.27 GB/s` Bare-Metal Apple M4 AMX+NEON Unfolding
To test whether pre-RoPE KV memory blocks can be **composed across independent specialists** and **compressed along the token-sequence axis $T$** into compact harmonic seeds that unfold faster than storage I/O (`0/29` held-out keyword overlap across 1,000 calibration passages):

1. **Zero-Prefill 3-Specialist Stitched Geometric KV Mesh (Exp 9):** Encoding 3 independent domain briefs (Medical, Automotive/Dyno, Security/Logistics) completely separately into pre-RoPE KV packets, concatenating them in pure KV geometry, and stamping continuous native `Qwen2.5-3B` RoPE yields **`3/3` (`100%`)** verbatim simultaneous cross-domain recall (`azithromycin`, `18 psi`, `copper key` in `east warehouse locker`) with **zero text re-prefill**. Across families (`Gemma-4-E4B → Qwen2.5-3B`, 3-Layer Joint-KV Window), zero-backprop transfer reached `4/8` (`50%`) single-specialist recall (verbatim `benzylpenicillin`, `azithromycin`, `titanium`, `copper key`, `east warehouse`) and executed unseen rules on brand-new inputs (`Z-44 → coolant system`, `double quantity` on `3`, `Close the main valve` on `85 bar`, and `80 bar` exact unseen threshold via `SEED_256` spectral eigen-denoising).
2. **Architecture-Dependent Lossless KV Compression Law (Exp 10C–10F):** Transforming pre-RoPE K/V blocks along $T$ with **Shared-Index Asymmetric DCT-II (`int8` mode amplitudes, zero wrap-around Gibbs jump, single shared frequency index list across all 256 channels)** and optimizing per-layer budgets via a **125 ms CPU Simulated Annealing solver** reveals a clean architecture-dependent scaling law—both peaking in speed and fidelity at **`B = 128` token blocks**:

| Architecture & Attention Depth | Raw `fp16` (`T=2048`) | Optimal Lossless Shared-DCT `int8` Seed | Compression | End-to-End Fidelity | Notes |
|---|---:|---:|---:|---:|---|
| **36-Layer Dense (`Qwen2.5-3B`, 36 Full-Attn)** | `72.00 MiB` | **`14.99 MiB`** (125 ms CPU SA, `L32–L35` `raw8`) | **`4.80×`** | **`3/3` CrossMesh + `5/6` Rules (100% lossless)** | Beats hand-tuned `16.92 MiB` (`4.26×`) by `-1.93 MiB`; `12.03 MiB` (`5.99×`) holds `3/3 + 4/6` |
| **10-Layer 3:1 Hybrid MoE (`Qwen4-35B-A3B`, 10 Full-Attn)** | `20.00 MiB` | **`~6.45 MiB`** (`B=128`, `K=65%/V=45%` on `L0–L7`, `L8–L9` `raw8`) | **`3.10×`** | **`5/5` All-Day Multi-Needle Recall (100% lossless)** | Each global layer carries `3.6×` higher payload density; starving $V < 40\%$ drops recall (`3/5`), proving automated per-architecture tuning is essential |

3. **Bare-Metal Apple M4 AMX + ARM64 NEON Silicon Receipts (`shared_dct_amx_neon.c`, `max_abs_err = 2.38e-6`):** Because Shared-Index DCT-II is 100% real-valued with a single shared frequency list across all 256 channels (zero per-channel scatter/gather), unfolding reduces to NEON `int8 → fp32` dequantization + `Accelerate cblas_sgemm` on Apple's M4 AMX coprocessor. Chunking into **`B = 128` token blocks** converts $O(T^2)$ into exact **$O(T)$ linear scaling**:
   - **`T = 2,048` (36 layers, `72.0 → 17.30 MiB`):** **`4.60 ms`** (`NEON dq = 1.24 ms`, `AMX = 3.34 ms`) = **`15.27 GB/s`** (**`20.4×` faster than `numpy.irfft`'s `93.8 ms`** and **`8.47×` faster than monolithic `38.97 ms`**).
   - **`T = 4,096` (`144.0 → 34.60 MiB`):** **`9.78 ms`** (`14.39 GB/s`, **`15.17×` faster than monolithic `148.38 ms`**).
   - **`T = 16,384` (`576.0 → 138.40 MiB`):** **`40.52 ms`** (`13.88 GB/s`) — **~2.2× faster end-to-end than raw 3 GB/s internal NVMe load** (`46 ms` seed I/O + `40.5 ms` unfold = `86.5 ms` vs. `192 ms` raw) and **~4.0× faster on a 60 MB/s SD card or WAN link**.

### Experiments 10G–13 — Long-Context `3.98×` INT4-DCT, `16/17` (`94.1%`) Folded Bridge, & 4-Brand Portability (Google → Alibaba, Microsoft, & Meta)

1. **Long Multi-Chunk Dense Manuals (`T = 554`, 5 chunks with boundary-straddling needles — Exp 10G–10K):**
   - `RAW_INT8` (`2.00×`): **`12/12` (`100.0%`)** lossless.
   - **`INT4_DCT_K75V50_HH10_L32raw8`** (`B=64` + per-channel `int4` + top-10% Heavy-Hitter `raw8` + `L32–L35 raw8`): **`3.98×` (`18.09 MiB` @ `2048`) = `11/12` (`91.7%`)**, beating plain `INT4_CH_G32` (`22.00 MiB`) by `-3.91 MiB` at identical recall while holding both `t=128` and `t=256` boundary-straddling needles (`2/2`).
   - Verified negative result: per-token asymmetric `int4` on Keys (`INT4_TOK_ASYM`) collapsed to **`0/12`**, proving Keys require per-channel quantization along the token axis due to fixed-channel outlier spikes.

2. **Core Bridge Architecture v1.0 (5-Piece Universal Protocol, Zero Runtime Overhead — Exp 11C & Exp 12):**
   - **Piece 1 (Subword-Overlap Aligner):** Character-span overlap matrix across arbitrary tokenizers (SentencePiece, BPE, tiktoken).
   - **Piece 2 (Pre-RoPE Donor + FWHT Whitening):** Orthonormal head-wise Walsh-Hadamard transform on Donor pre-RoPE Keys to flatten channel outliers prior to Gram inversion.
   - **Piece 3 (Sequential Closed-Form Floor — `ARM2`):** Functional Top-8 donor layers per receiver layer selected by held-out validation $R^2$ + sequential $l = 0 \to L_R - 1$ post-drift fitting (propagating the receiver's actual drifted hidden states) + Reynolds in-manifold Key projection ($M_{\text{Rey}} = U_r U_r^T + (\Omega \cdot K)(I - U_r U_r^T)$, $\Omega \cdot K = 0.03452625$) + per-head Frobenius norm match → folded into one affine $W_{\text{final}}$.
   - **Piece 4 (Unconstrained-Tail End-to-End Frozen-Receiver LM-Head KL):** Zero-init foldable linear rank-16 correction ($W_{\text{eff}} = W_{\text{final}} + U V$, **without** re-applying Reynolds truncation so the LM-head KL gradient restores sharp rare-entity and numeric tail directions) trained through all frozen receiver layers on 250 diverse zero-overlap Q&A + next-token continuation pairs (exact-partition Top-64 teacher KL, zero model weight updates). Folds directly into $W_{\text{eff}}$ at **zero runtime inference overhead**.
   - **Piece 5 (Brand-Specific Driver — 4 Thin Hooks Only):** Only chat header slice, KV layer topology, RoPE/QK-norm hook, and wire compression floor vary across model brands.

3. **4-Brand Cross-Architecture Portability Scoreboard (Blind 17-Item Suite: Single Entities + Stitched 3-Specialist Mesh + Zero-Backprop Rules, `0/29` Keyword Overlap):**

| Donor → Receiver | Independent Lineage Bridge | Shuffled Control | Closed-Form `ARM2` (`0` SGD) | Folded `r=16` E2E KL (`0` Overhead) | Best Folded Winner |
|---|---|---:|---:|---:|---:|
| **`Gemma-4-E4B` → `Qwen2.5-3B`** | **Google → Alibaba** (`262k` SP → `152k` BPE, `24L → 36L`, `2` KVH) | `0/17` (`0.0%`) | `10/17` (`58.8%`) | **`16/17` (`94.1%`)** (`7/8` Single, `3/3` Mesh, `6/6` Rules; `51.5×` KL drop) | **`16/17` (`94.1%`)** |
| **`Gemma-4-E4B` → `Phi-4-mini`** | **Google → Microsoft** (`262k` SP → `200k` o200k, `24L → 32L`, fused `qkv_proj`, `8` KVH, `SuRoPE`) | `1–2/17` | **`15/17` Exp 13; `16/17` Exp 15 rerun** | **`16/17` (`94.1%`)** *(Exp 15 `lr=3e-5`, **33.2×** val-KL drop `1.9186 → 0.0579`)* | **`15–16/17` pure-arm range; `16/17` trained Exp 15** |
| **`Gemma-4-E4B` → `Llama-3.2-3B`** | **Google → Meta** (`262k` SP → `128k` tiktoken, `24L → 28L`, `8` KVH, `Llama3RoPE`) | `1/17` (`5.9%`) | `12/17` (`70.6%`) (`5/8` Single, `2/3` Mesh, `5/6` Rules) | **`13/17` (`76.5%`)** (`6/8` Single, `1/3` Mesh, `6/6` Rules; `35.6×` KL drop) | **`13/17` (`76.5%`, `6/6` Rules)** |
| **`Gemma-4-E4B` → `Qwen4-35B-A3B`** | **Google MLX → Alibaba CUDA MoE** (`10L` 3:1 Hybrid QSA, LAN `170.6 KiB`, `2.2 ms`) | `0/24` (`0.0%`) | **`21/24` (`87.5%`)** *(Structured Bindings)* | — *(live cross-machine)* | **`21/24` (`87.5%`)** |

   - **Zero-SGD Scaling Law:** Pure closed-form `ARM2` (`0` gradient steps) scales monotonically with receiver KV head capacity: `10/17` (`58.8%`, `2` KVH Qwen2.5-3B) → `12/17` (`70.6%`, `8` KVH Llama-3.2-3B) → **`15–16/17` (`88.2–94.1%`, `8` KVH / `32L` Microsoft Phi-4-mini across Exp 13 and the Exp 15 pure-arm rerun; shuffled controls `1–2/17`)** — proving cross-architecture memory injection works with **zero gradient descent** and **zero runtime overhead**.
   - **Exp 15 & Live Wire Beacon (Dec 23, 2026):** Dropping E2E KL learning rate to `lr = 3e-5` on **Microsoft Phi-4-mini** eliminated overshoot (`33.2×` monotonic val-KL drop `1.91856 → 0.05786`) and recorded **`16/17` (`94.1%`)** for the trained fold (`7/8` Single, **`3/3` Mesh `100%`**, **`6/6` Rules `100%`**). The pure closed-form arm in that same Exp 15 rerun also recorded `16/17`, after `15/17` in Exp 13, so the pure Phi-4-mini result is reported as a `15–16/17` run-to-run range rather than attributing the one-item change to the trained fold. Folding adds **zero runtime overhead**. Live over-the-wire cross-machine transfer (Apple M4 → RTX 3050 Ti over Tailscale) compressed a 4-layer slice `512 KiB → 120 KiB` (**`4.25×` `INT4_DCT`**), verified `128`-byte Whittaker phase fingerprint `alpha_tier = 0.8465` (`PASS`) + `SHA-256`, with `58.2 ms` RTT and `2.56 ms` decode.
   - **Measured Manifold Geometry (SVD of `exp11c_e2e_kl_wfinal.npz`, 36 layers):** Across depth, Keys (`Wk_eff`) form a symmetric hourglass throat (**`151` dims at L0 → `88` dims at L24 → `140` dims at L35** at 90% energy) around a wide, near-full-rank cylindrical Value core (`170–192` dims at 90%, `241–246/256` at 99%), while the `10/17 → 16/17` (`51.5×` val-KL drop) E2E KL update concentrates in just **`3.7` principal directions per layer** (`10.7%` Keys, `13.8%` Values, peaking at `30.7%–63.6%` at the `L0–L2` lexical entry mouth).

---

## 5. Same-Family 4 GB VRAM KV Continuity & Consumer Hardware Receipts

On a consumer **NVIDIA RTX 3050 Ti 4 GB VRAM / 16 GB RAM / Intel 670p QLC NVMe** workstation running `Qwen4-35B-A3B`:
- **MFlashKV 128K Context (`93,061` active tokens, 11.3× larger than the 65 MiB GPU Hot-KV Bank):** `21.12–21.38 tok/s` sustained decode at `3,320.0 MiB` peak VRAM (needle, code, JSON, no-loop gates PASS).
- **Intra-Engine Eviction Compaction & Reload (`src/02_portable_kv_continuity_ops.cpp`):** `759 → 256` token compaction with zero-text-reinjection nonce recall (`COBALT-FENRIR-4192`) at `28.57 tok/s` (`3,134 MiB` VRAM).
- **Live Single-GPU Model Switching (`03_portable_slot_persistence.py`):** Atomic slot save/restore retaining warm prefix (`cache_n = 60`, `215.25 MB`, `24.88 tok/s`).
- **Rejected Paths (Verified Negative Results):**
  - Speculative lookahead expert prefetching (1-hop LES and 2/3-hop HC-aware cascading): despite `98.91% / 92.92% / 87.31%` prediction precision, speculative reads saturated the Intel 670p QLC SSD (`113.7k` vs. `89.3k` IOs) and trailed reactive hot-expert caching (`9.08–9.84` vs. `11.17 tok/s`).
  - Causal Void Box error-feedback on Keys: degraded key KL divergence (`0.0104` vs. `0.0014` clean `Q8_0`); default set to `enable_voidbox = false`.

---

## 6. Limitations & Scope

1. **Late-Layer Readout Scope:** In Experiment 3, `Gemma L35–L36` and `Qwen L32–L33` sit near the output-concept space. While Experiment 3 proves that non-pretrained in-context bindings (counterfactuals and fictional secrets) transfer cleanly (`76.7%` Top-5, `0.0%` controls), passing plain text remains 100% lossless for single-word message passing; latent transfer is most relevant for continuous multi-dimensional state, dark-memory probing, and intra-family KV persistence.
2. **Anchor Scaling:** Cross-family accuracy scales with anchor coverage relative to hidden dimension ($500 \to 2000$ anchors jumped in-context Top-5 from `30.0%` to `70.0%` single-layer and `76.7%` 2-layer).
3. **Model Scale:** All MLX cross-family experiments used 4-bit quantized 3B–4B consumer models (`Qwen2.5-3B-Instruct-4bit`, `Gemma-4-E4B-it-4bit`).

---

## 7. Reproduction

```bash
# C++17 portable KV continuity + Procrustes library
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build
python3 -m py_compile src/03_portable_slot_persistence.py

# Strictly blind cross-family benchmarks (Apple Silicon, MLX >= 0.32, mlx-lm >= 0.31)
python3 benchmarks/blind_cross_family_procrustes.py
python3 benchmarks/blind_multitoken_late_layer_gen.py
python3 benchmarks/blind_incontext_2000_boost.py
python3 benchmarks/blind_multitoken_kv_fullvocab.py
python3 benchmarks/blind_prerope_kv_lambda_sweep.py
python3 benchmarks/blind_whole_idea_prerope_kv.py
python3 benchmarks/blind_sharp_entities_prerope_kv.py
```

---

## 8. References & Acknowledgments

We gratefully acknowledge the researchers, open-source maintainers, and model teams whose prior work and tooling made this empirical study possible:

1. **Stanford Hazy Research — *Plato's Key* (November 25, 2026):** Vivien Cheng, Jerry Liu, Morris Yau, and Christopher Ré, for independently demonstrating closed-form centered, Frobenius-scale-matched Orthogonal Procrustes transfer across 12 base LLMs and establishing functional-accuracy layer selection over geometric mKNN similarity.
2. **Cross-Family & Within-Family KV Transfer Prior Art:** *HeteroFold* (arXiv:2609.32259, September 26, 2026 — USC/SNU/NYU) for establishing prefill-free cross-family KV transfer with affine maps + output-aware calibration, and NVIDIA (arXiv:2608.03893, August 2026) for within-family KV transfer with matched head geometry.
3. **Orthogonal Procrustes Problem:** Peter H. Schönemann (1966), *"A generalized solution of the orthogonal Procrustes problem,"* *Psychometrika*, 31(1), 1–10.
4. **Rotary Position Embeddings (RoPE):** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu (2021), *"RoFormer: Enhanced Transformer with Rotary Position Embedding,"* arXiv:2104.09864.
5. **Inference Runtime (`llama.cpp`):** Georgi Gerganov and the `ggml-org/llama.cpp` contributors, whose upstream C++/CUDA inference engine (`b13435`), GGUF quantization formats, and MoE offloading primitives underpin our 4 GB VRAM consumer-hardware KV continuity benchmarks.
6. **Apple Silicon ML Framework (`MLX` & `mlx-lm`):** Awni Hannun and the Apple MLX / `mlx-lm` contributors, alongside the **mlx-community** maintainers for publishing the 4-bit MLX model conversions (`mlx-community/Qwen2.5-3B-Instruct-4bit`, `mlx-community/gemma-4-e4b-it-4bit`, `mlx-community/Llama-3.2-3B-Instruct-4bit`, `mlx-community/Phi-4-mini-instruct-4bit`).
7. **Open-Weights Model Families:** The **Alibaba Qwen Team** (`Qwen2.5-3B-Instruct`, `Qwen4-35B-A3B`), the **Google DeepMind Gemma Team** (`Gemma-4-E4B-it`), the **Meta Llama Team** (`Llama-3.2-3B-Instruct`), and the **Microsoft Research Phi Team** (`Phi-4-mini-instruct`).
8. **Information-Theoretic Eviction Weighting:** Claude E. Shannon (1948) and Melvin M. Vopson (2019–2023), whose information-entropy formulations inspired the surprise-weighted KV compaction score ($1/\sqrt{\text{freq}}$) in Layer B.
9. **AI Model Research & Engineering Collaborators (April–December 2026):** We acknowledge the frontier and local AI models that contributed across mathematical derivation, C++/Python implementation, auditing, and experimental verification throughout this research program: **Google Gemini** (including Gemini Neon, Pro, and Flash), **Anthropic Claude** (Opus and Sonnet), **DeepSeek** (V3/V4/R1), **xAI Grok**, and local open-weights **Alibaba Qwen** and **Google Gemma** models.

*Authored by Kenneth Burns Lanham III (Omega Cipher Labs). Released under the **PolyForm Noncommercial License 1.0.0** (see `LICENSE`). Free for personal, academic, and non-commercial research; commercial use requires written permission from Kenneth Burns Lanham III (Omega Cipher Labs).*

---

## Live Telemetry & Quantization Observatory (Capabilities Overview — Architecture Only)

To operationalize cross-family KV transfer and sub-16 GB MoE quantization on consumer hardware (16 GB Host RAM / 4 GB VRAM), our companion **Telemetry & Quantization Observatory** provides real-time hardware and architectural introspection (proprietary implementation; capabilities summary only):

1. **41-Layer `imatrix` Activation-Energy Spike Ranking:** Parses importance-matrix energy across every MoE layer to isolate high-energy outlier layers (e.g., `L22`, `L26`, `L39` — 20×–250× hotter than quiet middle-throat layers `L04–L21`) and protect them during Hourglass mixed-precision quantization.
2. **Active Brain vs. Sparse Table RAM Working-Set Budget Meter:** Separates always-hot active transformer weights from sparse SSD-mmap embedding tables (`per_layer_token_embd`) to predict Windows page-fault thrashing *before* deployment. Applying this split to `Qwen4-35B-A3B` shrank the active 41-layer body from `11.58 GB → 10.14 GB` (`~8.4 GB` Host RAM after GPU offload), cutting NVMe page faults **`7.65×`** (`2,857 → 373 faults/tok`), lifting decode speed **`+34%`** (`19.6 → 26.73 tok/s`), and raising MTP speculative draft acceptance to **`55.44%`**.
3. **Tensor `ncols` Block-Divisibility Capability Check:** Automatically detects column-width constraints (such as `ncols = 128` rejecting 256-element K/IQ superblocks) and routes to 32-element `GGML_TYPE_Q2_0` (`15.50 GB` total file, `0` quantization warnings, `7/7` blind intelligence verification).
4. **Autonomous KV Beacon & Interactive 3D Manifold Geometry:** Performs `128`-byte Whittaker phase-fingerprint admission gating, `4.25×` `INT4_DCT` wire-packet verification (`58.2 ms` Tailscale RTT, `2.56 ms` decode), live OBD-II bottleneck diagnostics, and interactive 3D/2D layer-geometry visualization.
