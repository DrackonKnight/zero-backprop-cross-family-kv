# WaveLink — Zero-Backprop Cross-Brand KV Cache Transfer

**Closed-form, zero-backpropagation KV cache and residual-stream state transfer across completely different model brands, architectures, and tokenizers (`Google Gemma-4-E4B` → `Microsoft Phi-4-mini`, `Alibaba Qwen2.5-3B`, `Meta Llama-3.2-3B`, and `Qwen4-35B-A3B` `llama.cpp`) on consumer hardware.**

- **Stage 3 WaveLink Executable Python Proof (`Exp F–P`, Jan 1, 2027):** [WAVELINK_REPORT.md](WAVELINK_REPORT.md) (`16/22 = 72.7%` of `22/22` Gemma donor ceiling on Phi-4 INT8, `12/22` FP16 / `11/22` INT8 on Qwen2.5-3B vs `0/22` bare & `0/6` shuffled; `16/16` verified in [STAGE3_MANIFEST.sha256](STAGE3_MANIFEST.sha256))
- **Full Standalone Whitepaper:** [WHITEPAPER.md](WHITEPAPER.md)
- **Companion C++17 Portable KV Continuity Library (4 GB VRAM):** [DrackonKnight/Omega-Continuity](https://github.com/DrackonKnight/Omega-Continuity)
- **Companion LLM ECU & Dyno Showcase (4 GB Hybrid Quantization & Diagnostics):** [DrackonKnight/llm-ecu-dyno](https://github.com/DrackonKnight/llm-ecu-dyno)
- **4 GB VRAM Edge MoE Builds:** [DrackonKnight/edge-moe-speed-builds](https://github.com/DrackonKnight/edge-moe-speed-builds)

> **Status:** All work in this repository is active and ongoing — please excuse any bugs or rough edges as we iterate.

---

> **Methodological Boundary — Pure Zero-Backprop (`0` SGD) vs. Optional Trained `r=16` Folded-KL Calibration:**  
> To keep all claims strictly bounded and defensible, we separate two distinct regimes throughout this repository:
> 1. **Pure Zero-Backprop Closed-Form Geometric Alignment (`ARM2`, `0` gradient steps):** Pure linear algebra (FWHT whitening + Functional Top-8 layer selection + sequential Ridge + Reynolds $\Omega\cdot K$ projection). **Zero backpropagation and zero trained neural adapter.** Recorded **`15–16/17` (`88.2–94.1%`)** on **Microsoft Phi-4-mini** across two pure-arm receipts (Exp 13: `15/17`; Exp 15 rerun: `16/17`, with `7/8` Single, `3/3` Mesh, `6/6` Rules), **`12/17` (`70.6%`)** on **Meta Llama-3.2-3B**, and **`10/17` (`58.8%`)** on **Alibaba Qwen2.5-3B**. Cross-passage shuffled controls recorded `1–2/17` depending on the run. The Phi-4-mini range is reported as run-to-run variance, not as a settled single score.
> 2. **Optional Trained Low-Rank Calibration Ablation (`r=16` E2E KL, folded into `W_eff = W_final + U @ V`):** Uses gradient descent during offline calibration (so it is **not** zero-backprop, even though folding eliminates extra inference-time layers/overhead). Included strictly as a clearly labeled upper-bound ablation showing how low-KVH receivers (`Qwen2.5-3B`, `2` KVH) lift from `10/17 → 16/17` (`94.1%`) and `Llama-3.2-3B` lifts from `12/17 → 13/17` (`76.5%`).


## Why This Matters

Earlier cross-family KV transfer (*HeteroFold*, arXiv:2609.32259) required **201–252M gradient-trained calibration parameters (~2 H100 GPU-hours per direction)** because naive post-RoPE L2 KV regression breaks downstream attention routing.

We show that fixing three mechanical bottlenecks unlocks strictly blind cross-family KV transfer in **0.9 seconds of closed-form linear algebra on a 16 GB Apple M4 MacBook Air**—zero SGD, zero neural adapter, zero H100s:

1. **Pre-QK-Norm / Pre-RoPE Key Extraction + Recipient Native RoPE:** Extract `k_proj(h_norm)` / `v_proj(h_norm)` before donor normalization and RoPE, map in closed form, and let the recipient apply its own native RoPE.
2. **Character-Overlap Subword-Preserving Alignment ($T_S \neq T_R$):** Replace whole-word mean-pooling (which smears multi-subword names and digits) with character-interval overlap mapping across mismatched tokenizers.
3. **Z-Scored (Standardized) Closed-Form Ridge (KV Space) vs. Orthogonal Procrustes (Late Residual Space):** Regime duality—strict Orthogonal Procrustes ($R^T R = I$) wins in high-dim late residual space ($N < D$), while Standardized Pre-RoPE Ridge wins in compact anisotropic KV head space ($N \gg D_{\text{KV}}$).

---

## Headline Empirical Scoreboard (Strictly Blind, Zero Prompt Leakage)

Every experiment enforces: **donor model completely deleted from RAM before recipient loads**, **zero passage/subject tokens in recipient prompts**, **strictly disjoint splits**, and **Blind + Shuffled-Donor + Self-Swap/Self-KV controls**.

| Experiment | Transfer Pair | Method | Blind / Shuffled Control | Result | Recipient Ceiling |
|---|---|---|---:|---:|---:|
| **Exp 1: World Facts** | `Qwen2.5-3B L31 → Gemma-4-E4B L33` | Centered Orthogonal Procrustes (`843` anchors) | `0.0%` / `0.0%` | **`65.7%` T1 / `97.1%` T5** | `97.1%` / `100.0%` |
| **Exp 2: Seeded Multi-Token** | `Qwen2.5-3B L31 → Gemma-4-E4B L33` | Step-0 single-vector seed (max 8 tok) | `0.0%` shuffled | **`40.0%` (`4/10`) capitals** | `80.0%` |
| **Exp 3: In-Context Memory** | `Gemma-4-E4B → Qwen2.5-3B` | 2-Layer Causal-Blended Procrustes (`β=0.35`, `2,000` anchors) | `0.0%` / `0.0%` | **`43.3%` T1 / `76.7%` T5** | `63.3%` / `93.3%` |
| **Exp 4: Post-RoPE Hybrid KV** *(Negative Result)* | `Qwen2.5-3B → Gemma-4-E4B` (24 KV) | Post-RoPE projection into SWA/global cache | `0.0%` / `2.7%` | `0.0%` T1 / `2.7%` T5 | `80.0%` / `81.3%` |
| **Exp 5: 36-Layer Pre-RoPE KV** | `Gemma-4-E4B → Qwen2.5-3B` (36 KV) | Standardized Pre-RoPE Ridge (`λ=0.005`) + Native RoPE | `3.3%` / `3.3%` (B)<br>`3.3%` / `10.0%` (A) | **`100.0%` (`30/30`)** Novel Bindings<br>**`26.7%` T1 / `76.7%` T5** (`80.0%` @ `λ=1e-3`) Zero-Shot Unseen | `100.0%` / `100.0%` |
| **Exp 6: Whole-Idea Free Gen** | `Gemma-4-E4B → Qwen2.5-3B` (36 KV) | Word-pooled Pre-RoPE Ridge (`320` prose cal) | `5.0%` (`2/40`) | **`27.5%` (`11/40`)** + verbatim Shuffled Refusal | `97.5%` (`39/40`) |
| **Exp 7: Sharp Entities & Numbers** | `Gemma-4-E4B → Qwen2.5-3B` (36 KV) | **Subword-Preserving + `1,000` prose cal (`0.90 s` fit)** | `2.5%` (`1/40`) | **`45.0%` (`18/40`, 18× shuffled)** + verbatim `Dr. Patel` & `-20°C` | `97.5%` (`39/40`) |
| **Exp 8: Cross-Machine 3:1 Hybrid MoE** | `Gemma-4-E4B` (macOS MLX) → `Qwen4-35B-A3B` (Windows `llama.cpp` CUDA) | `~230 KiB` 10-layer Full-Attn KV `.slot` patch + Clean 14-tok HDR DeltaNet | `4.2%` (8a)<br>`0.0%` (8b) | **`87.5%` (`21/24`, 6/8 triples)** Structured<br>**`12.5%` (`5/40`)** Open Prose | `100.0%` (8a)<br>**`97.5%` (`39/40`)** (8b) |
| **Exp 11C: Qwen Portability** | `Gemma-4-E4B → Qwen2.5-3B` | Pure closed-form `ARM2`; optional trained `r=16` folded-KL ablation | — | Pure **`10/17`**; trained fold **`16/17`** | — |
| **Exp 12: Llama Portability** | `Gemma-4-E4B → Llama-3.2-3B` | Pure closed-form `ARM2`; optional trained `r=16` folded-KL ablation | `1/17` shuffled | Pure **`12/17`**; trained fold **`13/17`** | — |
| **Exp 13/15: Phi-4-mini Portability** | `Gemma-4-E4B → Phi-4-mini` | Pure closed-form `ARM2`; optional trained `r=16` folded-KL ablation | `1/17` Exp 13; `2/17` Exp 15 shuffled | Pure **`15/17` Exp 13, `16/17` Exp 15 rerun**; trained fold `6/17` Exp 13, **`16/17`** Exp 15 | — |

---

## Selected Verbatim Free-Generation Receipts (Zero Passage Tokens in Recipient Prompt)

- **Unseen Proper Noun `Dr. Patel` (Exp 7):** `"- Who moved the equipment: Dr. Patel moved the equipment. - Where it went: The equipment was moved to the dry basement."`
- **Unseen Exact Temperature `-20°C` + `pollen` (Exp 7):** `"1. Cooling: The samples are cooled to a temperature of minus twenty degrees Celsius..."` / `"to preserve the pollen, the pollen is cooled to below freezing and then stored in sealed containers."`
- **3-Stage Solar Kiln (Exp 6/7):** `"the process of drying and preparing the wood involves three stages: removing surface moisture through heating, followed by cooling to prevent cracking."`
- **Shuffled-Donor Refusal Proof (Exp 6):** When a wood-drying KV cache was injected into a compass-hiding question, Qwen refused to hallucinate: `"It seems there might be a misunderstanding in the question. The provided note describes the process of drying and preparing wood in a wood processing facility, but it does not contain any information about hiding an item..."`

---

## Reproduce on Apple Silicon (`mlx >= 0.32`, `mlx-lm >= 0.31`)

```bash
git clone https://github.com/DrackonKnight/zero-backprop-cross-family-kv.git
cd zero-backprop-cross-family-kv

python3 benchmarks/blind_cross_family_procrustes.py
python3 benchmarks/blind_multitoken_late_layer_gen.py
python3 benchmarks/blind_incontext_2000_boost.py
python3 benchmarks/blind_multitoken_kv_fullvocab.py
python3 benchmarks/blind_prerope_kv_lambda_sweep.py
python3 benchmarks/blind_whole_idea_prerope_kv.py
python3 benchmarks/blind_sharp_entities_prerope_kv.py

# Later portability experiments (long-running; model downloads/cache required).
# The two helper modules below are imported by the Experiment 11C-15 scripts.
python3 benchmarks/test_exp11c_e2e_kl_bridge.py
python3 benchmarks/test_exp12_llama32_3b_portability.py
python3 benchmarks/test_exp13_phi4_mini_portability.py
python3 benchmarks/test_exp15_phi4_17of17_polish.py
```

The Experiment 11C-15 scripts import `benchmarks/test_exp9_v2_joint_window.py` and `benchmarks/test_exp11c_pre_closed_form_sequential.py`, both included in this repository. Experiment 8-10 results are reported in the whitepaper, but their complete standalone reproduction package is not yet included here; do not treat this repository as a complete reproduction package for every reported experiment.

---

## Honest Boundaries
- Phi-4-mini pure closed-form performance is reported as a `15-16/17` range across the Exp 13 and Exp 15 receipts. The one-item difference is run-to-run variance until repeated receipts settle it.
- Experiment 8-10 standalone scripts/receipts are not yet packaged in this repository.
- Untitled single-token first names (`Clara`, `Marcus`) still soften to hypernyms (`"a person"`) under the `4×` (`1024 → 256`) KV channel squeeze from a 4B donor into a 3B recipient.
- On 3:1 Hybrid DeltaNet/Attention MoE (`Qwen4-35B-A3B`), freezing the 30 DeltaNet recurrent states at the clean 14-token header lifts the 10-layer self-KV ceiling to `97.5%` (`39/40`, `5/5` sharp), while post-RoPE `.slot` storage caps 550-passage open-prose cross-family transfer at `12.5%` vs. `0.0%` shuffled.

*Authored by Kenneth Burns Lanham III (Omega Cipher Labs). Released under the **PolyForm Noncommercial License 1.0.0** (see `LICENSE`). Free for personal, academic, and non-commercial research; commercial use requires written permission from Kenneth Burns Lanham III (Omega Cipher Labs).*
