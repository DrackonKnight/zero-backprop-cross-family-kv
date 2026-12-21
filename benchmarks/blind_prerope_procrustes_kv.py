#!/usr/bin/env python3
"""
Strictly Blind Zero-Backprop Pre-RoPE / Pre-QK-Norm Orthogonal Procrustes
Cross-Family KV Cache Transfer:
  Donor:     mlx-community/gemma-4-e4b-it-4bit    (24 KV layers: 20 sliding 2x256=512 + 4 full 2x512=1024)
  Recipient: mlx-community/Qwen2.5-3B-Instruct-4bit (36 uniform full-attention GQA layers: 2x128=256)

Key Mechanisms Tested (ZERO backprop, ZERO SGD, ZERO neural adapter):
  1. Character-boundary / word-span alignment (T_S != T_R): pools multi-subword spans to 1-to-1 aligned positions.
  2. Pre-RoPE & Pre-QK-Norm K/V extraction:
       - Gemma: k_proj(x), v_proj(x) BEFORE k_norm, v_norm, and rope.
       - Qwen:  k_proj(x), v_proj(x) BEFORE rope.
  3. Closed-form Centered + Frobenius-Scaled Orthogonal Procrustes (R_K, R_V) across depth-matched layers
     (plus Ridge lam=0.1 and lam=1.0, and Post-RoPE/Post-Norm Procrustes baseline).
  4. Recipient applies its OWN native RoPE (layer.self_attn.rope(k_mapped, offset=L_hdr)) on injected pre-RoPE K.

Anti-Contamination Invariants:
  1. Donor is loaded, extracted, and completely unloaded (del, gc.collect(), mx.clear_cache())
     BEFORE Recipient weights are loaded.
  2. Recipient evaluation prompt contains ZERO passage/subject/answer tokens (only static chat header
     + blind question suffix appended after injected KV cache).
  3. Strictly disjoint calibration vs Suite A zero-shot test entities (asserted 0 overlap),
     and unseen novel bindings for Suite B.
"""

import gc
import glob
import json
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.base import create_attention_mask
from transformers import AutoTokenizer
import numpy as np

DONOR_ID = "mlx-community/gemma-4-e4b-it-4bit"
RECIPIENT_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
OUT_JSON = Path(__file__).parent / "blind_prerope_procrustes_kv_results.json"

RAW_CITIES = [
    "Paris", "Tokyo", "Berlin", "Rome", "Madrid", "Lisbon", "Athens", "Cairo", "Moscow", "Beijing",
    "Seoul", "Bangkok", "Hanoi", "Jakarta", "Manila", "Ottawa", "Lima", "Havana", "Warsaw", "Vienna",
    "Budapest", "Prague", "Sofia", "Oslo", "Dublin", "Brussels", "Bern", "Ankara", "Tehran", "Baghdad",
    "Riyadh", "Amman", "Beirut", "Kabul", "Dhaka", "Nairobi", "Rabat", "Tunis", "Accra", "Dakar",
    "London", "Milan", "Venice", "Munich", "Zurich", "Geneva", "Sydney", "Toronto", "Chicago", "Boston",
    "Miami", "Seattle", "Denver", "Austin", "Dallas", "Atlanta", "Detroit", "Houston", "Phoenix", "Portland",
    "Lyon", "Naples", "Florence", "Hamburg", "Cologne", "Kyoto", "Osaka", "Shanghai", "Mumbai", "Delhi",
    "Karachi", "Lahore", "Perth", "Auckland", "Montreal", "Calgary", "Valencia", "Seville", "Porto",
]
RAW_METALS = [
    "Gold", "Silver", "Iron", "Copper", "Zinc", "Tin", "Lead", "Nickel", "Cobalt", "Chrome",
    "Brass", "Bronze", "Steel", "Sodium", "Calcium", "Lithium", "Boron", "Carbon", "Silicon", "Sulfur",
    "Mercury", "Uranium", "Titanium", "Platinum", "Aluminum", "Tungsten", "Barium", "Radium", "Bismuth",
    "Cadmium", "Cesium", "Gallium", "Indium", "Iridium", "Osmium", "Palladium", "Rhodium", "Rubidium",
    "Scandium", "Thallium", "Thorium", "Vanadium", "Yttrium", "Arsenic", "Antimony", "Beryllium",
    "Chromium", "Magnesium",
]
RAW_ANIMALS = [
    "Wolf", "Bear", "Lion", "Tiger", "Eagle", "Hawk", "Falcon", "Raven", "Crow", "Owl",
    "Fox", "Deer", "Elk", "Moose", "Bison", "Horse", "Zebra", "Camel", "Llama", "Panda",
    "Koala", "Otter", "Beaver", "Badger", "Ferret", "Mink", "Seal", "Whale", "Shark", "Dolphin",
    "Salmon", "Trout", "Pike", "Carp", "Frog", "Toad", "Snake", "Cobra", "Viper", "Turtle",
    "Gecko", "Iguana", "Crab", "Lobster", "Spider", "Beetle", "Hornet", "Mantis", "Robin", "Finch",
    "Heron", "Crane", "Swan", "Duck", "Goose", "Pigeon", "Parrot", "Puffin", "Monkey", "Lemur",
    "Hyena", "Jackal", "Coyote", "Puma", "Jaguar", "Panther", "Cheetah", "Leopard", "Rabbit", "Hare",
    "Mouse", "Rat", "Squirrel", "Chipmunk", "Hedgehog", "Raccoon", "Skunk", "Possum",
]

QUESTIONS = [
    ("city", "\nBased on the note, what is the secret city? Answer with one word only."),
    ("metal", "\nBased on the note, what is the secret metal? Answer with one word only."),
    ("animal", "\nBased on the note, what is the secret animal? Answer with one word only."),
]


def resolve_cached_snapshot(repo_id: str) -> str:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub" / slug / "snapshots/*")))
    return matches[-1] if matches else repo_id


def filter_qwen_single_token(words, qtok):
    """Keep words whose leading-space form (' ' + w) is a single token in Qwen,
    so Top-1 / Top-5 / MRR over Qwen's full 151,936 vocab is 100% exact and unambiguous.
    Note: Gemma tokenization is NOT restricted (may be 1 or multiple subwords!)."""
    out, seen = [], set()
    for w in words:
        if w.lower() in seen:
            continue
        q_ans = qtok.encode(" " + w, add_special_tokens=False)
        if len(q_ans) == 1:
            seen.add(w.lower())
            out.append(w)
    return out


def mine_broad_words(qtok, exclude_low, target_count=1600):
    """Mine clean ASCII words from Qwen vocab strictly excluding all test entities."""
    vocab = qtok.get_vocab()
    pat = re.compile(r"^[A-Za-z]{4,12}$")
    out, seen = [], set()
    for tok_str in vocab.keys():
        if not tok_str.startswith("\u0120"):
            continue
        w = tok_str[1:]
        if not pat.match(w):
            continue
        wl = w.lower()
        if wl in exclude_low or wl in seen:
            continue
        seen.add(wl)
        out.append(w)
        if len(out) >= target_count:
            break
    return out


def compute_word_spans(text: str):
    """Partition text into contiguous word/punctuation character spans."""
    return [(m.start(), m.end()) for m in re.finditer(r"\s*[^\s,.:;!\?\n]+|[,.:;!\?\n]+", text)]


def map_spans_to_token_indices(text: str, tokenizer, header_len: int):
    """Map each character span in `text` to the list of token indices in `header + text`."""
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    body_ids = enc["input_ids"]
    spans = compute_word_spans(text)
    span_tok_groups = []
    for s_char, e_char in spans:
        idxs = []
        for t_i, (ts, te) in enumerate(offsets):
            # Token overlaps span [s_char, e_char)
            if te > s_char and ts < e_char:
                idxs.append(header_len + t_i)
        if not idxs:
            # Fallback to nearest token if a whitespace-only edge occurs
            best_i = min(range(len(offsets)), key=lambda i: abs(offsets[i][0] - s_char))
            idxs = [header_len + best_i]
        span_tok_groups.append(idxs)
    return body_ids, span_tok_groups


def pool_by_spans(arr: np.ndarray, span_groups: list) -> np.ndarray:
    """Mean-pool [T, D] array into [T_aligned, D] according to character-boundary span groups."""
    out = np.empty((len(span_groups), arr.shape[1]), dtype=np.float32)
    for i, idxs in enumerate(span_groups):
        if len(idxs) == 1:
            out[i] = arr[idxs[0]]
        else:
            out[i] = arr[idxs].mean(axis=0)
    return out


def fit_procrustes(X: np.ndarray, Y: np.ndarray):
    """Centered + Frobenius-Scaled Orthogonal Procrustes (d_S >= d_R or d_S < d_R):
       Y_hat = mu_y + scale * ((X - mu_x) @ R_right)
       where R_right in R^{d_S x d_R} has orthonormal columns (R_right^T R_right = I_{d_R}),
       and scale matches the Frobenius norm of the projected centered source to centered target."""
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    mu_x = X64.mean(axis=0)
    mu_y = Y64.mean(axis=0)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y
    # Cross-covariance M = Xc^T Yc in R^{d_S x d_R}
    U, S, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R_right = U @ Vt  # (d_S, d_R)
    if R_right.shape[0] == R_right.shape[1] and np.linalg.det(R_right) < 0:
        U[:, -1] *= -1.0
        R_right = U @ Vt
    proj = Xc @ R_right
    proj_norm = float(np.linalg.norm(proj, "fro"))
    y_norm = float(np.linalg.norm(Yc, "fro"))
    scale = y_norm / max(proj_norm, 1e-8)
    # Also compute training cosine / R^2 diagnostic
    Y_hat = mu_y + scale * proj
    r2 = 1.0 - float(np.sum((Y64 - Y_hat) ** 2) / max(np.sum(Yc ** 2), 1e-8))
    return (
        mu_x.astype(np.float32),
        mu_y.astype(np.float32),
        float(scale),
        R_right.astype(np.float32),
        r2,
    )


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 0.1):
    """Closed-form centered Ridge regression (zero SGD):
       Y_hat = mu_y + (X - mu_x) @ W,  W = (Xc^T Xc + reg * I)^-1 Xc^T Yc."""
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    mu_x = X64.mean(axis=0)
    mu_y = Y64.mean(axis=0)
    Xc = X64 - mu_x
    Yc = Y64 - mu_y
    d = Xc.shape[1]
    reg = lam * (float(np.sum(Xc * Xc)) / max(d, 1))
    W = np.linalg.solve(Xc.T @ Xc + reg * np.eye(d), Xc.T @ Yc)
    Y_hat = mu_y + Xc @ W
    r2 = 1.0 - float(np.sum((Y64 - Y_hat) ** 2) / max(np.sum(Yc ** 2), 1e-8))
    return (
        mu_x.astype(np.float32),
        mu_y.astype(np.float32),
        1.0,
        W.astype(np.float32),
        r2,
    )


def apply_linear_map(X: np.ndarray, params) -> np.ndarray:
    mu_x, mu_y, scale, W, _ = params
    return (mu_y + scale * ((X.astype(np.float32) - mu_x) @ W)).astype(np.float32)


def extract_gemma_donor(passages, g_header_ids, g_span_groups_list):
    """Load Gemma-4-E4B, extract BOTH pre-norm/pre-RoPE and post-norm/post-RoPE K & V
    across all 24 KV layers (0..23), span-pool each passage, then completely unload Gemma."""
    print(f"\n=== STEP 1: LOAD DONOR ({DONOR_ID}) & EXTRACT PRE/POST-ROPE KV ===", flush=True)
    t0 = time.time()
    gm, _ = mlx_lm.load(DONOR_ID)
    lm = getattr(gm, "language_model", gm)
    inner = getattr(lm, "model", lm)

    n_kv_layers = len(inner.layers) - inner.config.num_kv_shared_layers  # 24
    print(f"Gemma layers={len(inner.layers)}, active KV layers={n_kv_layers}", flush=True)

    # Store per-layer list of [T_aligned, D] float16 arrays
    g_k_pre = [[] for _ in range(n_kv_layers)]
    g_v_pre = [[] for _ in range(n_kv_layers)]
    g_k_post = [[] for _ in range(n_kv_layers)]
    g_v_post = [[] for _ in range(n_kv_layers)]

    for p_idx, (body_ids, span_groups) in enumerate(zip(passages, g_span_groups_list)):
        full_ids = g_header_ids + body_ids
        inputs = mx.array([full_ids], dtype=mx.int32)
        L = len(full_ids)

        # Run Gemma4TextModel forward step-by-step up to layer 23 (since layers 24..41 share KV)
        input_embeddings = inner.embed_tokens(inputs)
        h = input_embeddings * inner.embed_scale

        if inner.hidden_size_per_layer_input:
            per_layer_inputs = inner._get_per_layer_inputs(inputs, input_embeddings)
            per_layer_inputs = inner._project_per_layer_inputs(h, per_layer_inputs)
            pli_list = [per_layer_inputs[:, :, i, :] for i in range(n_kv_layers)]
        else:
            pli_list = [None] * n_kv_layers

        cache_none = [None] * len(inner.layers)
        masks = inner._make_masks(h, cache_none)

        k_pre_list, v_pre_list, k_post_list, v_post_list = [], [], [], []
        for idx in range(n_kv_layers):
            layer = inner.layers[idx]
            attn = layer.self_attn

            # 1) Capture PRE-NORM & PRE-ROPE K, V directly from k_proj / v_proj
            h_norm = layer.input_layernorm(h)
            kp = attn.k_proj(h_norm)[0]  # (L, n_kv_heads * head_dim)
            vp = attn.v_proj(h_norm)[0]  # (L, n_kv_heads * head_dim)
            k_pre_list.append(kp)
            v_pre_list.append(vp)

            # 2) Run native Gemma layer to advance hidden state and get exact POST-NORM, POST-ROPE K, V
            h, kvs, _ = layer(h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=None, offset=None)
            # kvs[0], kvs[1] have shape (1, n_kv_heads, L, head_dim) -> (L, n_kv_heads * head_dim)
            kpost = kvs[0][0].transpose(1, 0, 2).reshape(L, -1)
            vpost = kvs[1][0].transpose(1, 0, 2).reshape(L, -1)
            k_post_list.append(kpost)
            v_post_list.append(vpost)

        mx.eval(*k_pre_list, *v_pre_list, *k_post_list, *v_post_list)

        for idx in range(n_kv_layers):
            g_k_pre[idx].append(pool_by_spans(np.array(k_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_v_pre[idx].append(pool_by_spans(np.array(v_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_k_post[idx].append(pool_by_spans(np.array(k_post_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_v_post[idx].append(pool_by_spans(np.array(v_post_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 60 == 0 or (p_idx + 1) == len(passages):
            print(f"  Donor extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    # STRICT ANTI-CONTAMINATION: Completely unload donor before recipient is loaded!
    del gm, lm, inner
    gc.collect()
    mx.clear_cache()
    print(f"Donor completely unloaded & MLX cache cleared ({time.time() - t0:.1f}s).", flush=True)
    return g_k_pre, g_v_pre, g_k_post, g_v_post


def extract_qwen_recipient(qm, passages, q_header_ids, q_span_groups_list):
    """Extract Qwen2.5-3B pre-RoPE K, post-RoPE K, and V across all 36 layers, span-pooled."""
    print(f"\n=== STEP 2: EXTRACT RECIPIENT ({RECIPIENT_ID}) PRE/POST-ROPE KV ===", flush=True)
    t0 = time.time()
    inner = qm.model
    n_layers = len(inner.layers)

    q_k_pre = [[] for _ in range(n_layers)]
    q_k_post = [[] for _ in range(n_layers)]
    q_v = [[] for _ in range(n_layers)]

    for p_idx, (body_ids, span_groups) in enumerate(zip(passages, q_span_groups_list)):
        full_ids = q_header_ids + body_ids
        inputs = mx.array([full_ids], dtype=mx.int32)
        L = len(full_ids)

        h = inner.embed_tokens(inputs)
        mask = create_attention_mask(h, None)

        kp_list, kpost_list, vp_list = [], [], []
        for layer in inner.layers:
            attn = layer.self_attn
            h_norm = layer.input_layernorm(h)
            kp = attn.k_proj(h_norm)  # (1, L, 256)
            vp = attn.v_proj(h_norm)  # (1, L, 256)
            k_heads = kp.reshape(1, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            kpost = attn.rope(k_heads)[0].transpose(1, 0, 2).reshape(L, -1)

            kp_list.append(kp[0])
            kpost_list.append(kpost)
            vp_list.append(vp[0])

            # Native Qwen layer forward
            h = layer(h, mask, None)

        mx.eval(*kp_list, *kpost_list, *vp_list)

        for idx in range(n_layers):
            q_k_pre[idx].append(pool_by_spans(np.array(kp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            q_k_post[idx].append(pool_by_spans(np.array(kpost_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            q_v[idx].append(pool_by_spans(np.array(vp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 60 == 0 or (p_idx + 1) == len(passages):
            print(f"  Recipient extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    return q_k_pre, q_k_post, q_v


def build_qwen_header_kv(qm, q_header_ids):
    """Run Qwen on ONLY the static, passage-free chat header and save its raw K/V tensors."""
    cache = make_prompt_cache(qm)
    _ = qm(mx.array([q_header_ids], dtype=mx.int32), cache=cache)
    header_kv = []
    for c in cache:
        k, v = c.state
        mx.eval(k, v)
        header_kv.append((k, v))
    return header_kv


def evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                 test_tuples, kv_provider, apply_native_rope: bool, arm_name: str):
    """
    Evaluate a single arm on test_tuples (each tuple = (city, metal, animal)).
    kv_provider(idx) returns None (empty passage KV for Blind Baseline) OR
    list of 36 tuples (k_np [T_aligned, 256], v_np [T_aligned, 256]).
    If apply_native_rope is True, applies Qwen's OWN native layer.self_attn.rope(k, offset=q_header_len)!
    """
    n_layers = len(qm.model.layers)
    top1_hits = 0
    top5_hits = 0
    rr_sum = 0.0
    total = 0
    samples = []

    for i, (city, metal, animal) in enumerate(test_tuples):
        answers = {"city": city, "metal": metal, "animal": animal}
        injected = kv_provider(i)

        # Precompute the post-injection (K, V) tensors for this passage once (shared across its 3 questions)
        passage_kv_layers = []
        if injected is not None:
            for ql in range(n_layers):
                k_np, v_np = injected[ql]
                T_al = k_np.shape[0]
                attn = qm.model.layers[ql].self_attn
                k_mx = mx.array(k_np, dtype=header_kv[ql][0].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                v_mx = mx.array(v_np, dtype=header_kv[ql][1].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                if apply_native_rope:
                    # Recipient applies its OWN native RoPE at positions q_header_len .. q_header_len + T_al - 1!
                    k_mx = attn.rope(k_mx, offset=q_header_len)
                passage_kv_layers.append((k_mx, v_mx))
            mx.eval(*[x for pair in passage_kv_layers for x in pair])

        for field, q_ids in question_suffix_ids:
            cache = make_prompt_cache(qm)
            for ql in range(n_layers):
                hk, hv = header_kv[ql]
                cache[ql].update_and_fetch(hk, hv)
                if injected is not None:
                    pk, pv = passage_kv_layers[ql]
                    cache[ql].update_and_fetch(pk, pv)

            # Blind query ONLY — zero passage/subject/answer tokens!
            logits = qm(mx.array([q_ids], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            logits_np = np.array(logits)

            target_word = answers[field]
            target_id = qtok.encode(" " + target_word, add_special_tokens=False)[0]
            # Also check lowercase variant just for diagnostics, but score strictly on exact target_id (or case-insensitive?)
            # We score strictly on the exact capitalized single-token ID (and record top-5 decoded tokens).
            target_logit = logits_np[target_id]
            rank = int(np.sum(logits_np > target_logit)) + 1
            top5_ids = np.argsort(logits_np)[-5:][::-1]
            top5_toks = [qtok.decode([int(tid)]).strip() for tid in top5_ids]

            hit1 = (rank == 1)
            hit5 = (rank <= 5)
            top1_hits += int(hit1)
            top5_hits += int(hit5)
            rr_sum += 1.0 / rank
            total += 1

            if len(samples) < 9:
                samples.append({
                    "field": field,
                    "target": target_word,
                    "pred_top1": top5_toks[0],
                    "top5": top5_toks,
                    "rank": rank,
                    "hit1": hit1,
                    "hit5": hit5,
                })

    metrics = {
        "arm": arm_name,
        "n_queries": total,
        "top1": top1_hits / max(total, 1),
        "top5": top5_hits / max(total, 1),
        "mrr": rr_sum / max(total, 1),
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "samples": samples,
    }
    print(f"  [{arm_name:44s}] Top-1={metrics['top1']*100:5.1f}% ({top1_hits:2d}/{total}) | "
          f"Top-5={metrics['top5']*100:5.1f}% ({top5_hits:2d}/{total}) | MRR={metrics['mrr']:.4f}", flush=True)
    return metrics


def main():
    t_start = time.time()
    print("=== STEP 0: TOKENIZERS, DISJOINT SPLITS & CHARACTER-BOUNDARY SPAN ALIGNMENT ===", flush=True)
    q_dir = resolve_cached_snapshot(RECIPIENT_ID)
    g_dir = resolve_cached_snapshot(DONOR_ID)
    qtok = AutoTokenizer.from_pretrained(q_dir)
    gtok = AutoTokenizer.from_pretrained(g_dir)

    cities = filter_qwen_single_token(RAW_CITIES, qtok)
    metals = filter_qwen_single_token(RAW_METALS, qtok)
    animals = filter_qwen_single_token(RAW_ANIMALS, qtok)
    print(f"Filtered Qwen-1tok pools: cities={len(cities)}, metals={len(metals)}, animals={len(animals)}", flush=True)

    # Strictly disjoint Suite A (Zero-Shot Unseen Entities) vs Train Calibration Entities
    te_cities, tr_cities = cities[-12:], cities[:-12]
    te_metals, tr_metals = metals[-10:], metals[:-10]
    te_animals, tr_animals = animals[-12:], animals[:-12]
    suite_a_exclude_low = {w.lower() for w in (te_cities + te_metals + te_animals)}

    broad_words = mine_broad_words(qtok, suite_a_exclude_low, target_count=1600)
    print(f"Mined {len(broad_words)} broad-vocab calibration words (0 overlap with {len(suite_a_exclude_low)} Suite A words)", flush=True)

    rng = np.random.default_rng(20261220)

    # Build 280 diverse calibration passages:
    # - 140 domain-format records (3 varied templates) using tr_cities / tr_metals / tr_animals
    # - 140 broad-vocabulary records using broad_words (covering ~1,400+ unique English words)
    cal_templates = [
        "Note: the secret city is {0}, the secret metal is {1}, and the secret animal is {2}.\n",
        "Memo: secret city is {0}; secret metal is {1}; secret animal is {2}.\n",
        "Record: the secret animal is {2}, the secret city is {0}, and the secret metal is {1}.\n",
    ]
    broad_templates = [
        "Note: the {0} is {1}, the {2} is {3}, and the {4} is {5}.\n",
        "Report: {0} belongs to {1}, {2} connects to {3}, and {4} relates to {5}.\n",
    ]

    cal_texts = []
    cal_domain_tuples = set()
    for i in range(140):
        c, m, a = str(rng.choice(tr_cities)), str(rng.choice(tr_metals)), str(rng.choice(tr_animals))
        cal_domain_tuples.add((c, m, a))
        cal_texts.append(cal_templates[i % len(cal_templates)].format(c, m, a))

    for i in range(140):
        ws = [broad_words[(6 * i + j) % len(broad_words)] for j in range(6)]
        cal_texts.append(broad_templates[i % len(broad_templates)].format(*ws))

    # Suite A: 10 Zero-Shot Unseen Entity passages = 30 blind queries
    test_a_tuples = []
    for _ in range(10):
        test_a_tuples.append((str(rng.choice(te_cities)), str(rng.choice(te_metals)), str(rng.choice(te_animals))))
    test_a_texts = [cal_templates[0].format(*t) for t in test_a_tuples]

    # Suite B: 10 Novel Bindings of Calibrated Words = 30 blind queries
    test_b_tuples = []
    while len(test_b_tuples) < 10:
        cand = (str(rng.choice(tr_cities)), str(rng.choice(tr_metals)), str(rng.choice(tr_animals)))
        if cand not in cal_domain_tuples and cand not in test_b_tuples:
            test_b_tuples.append(cand)
    test_b_texts = [cal_templates[0].format(*t) for t in test_b_tuples]

    # Anti-contamination assertion: ZERO Suite A entity words anywhere in calibration texts!
    cal_tokens_low = set(re.findall(r"[a-z]+", " ".join(cal_texts).lower()))
    overlap = cal_tokens_low & suite_a_exclude_low
    assert len(overlap) == 0, f"CONTAMINATION DETECTED: {overlap}"
    print("Anti-contamination check PASSED: 0 Suite A entity words in calibration corpus.", flush=True)

    # Chat headers (static, passage-free)
    sentinel = "__PASSAGE__"
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_header_str = q_chat.split(sentinel)[0]
    q_suffix_tail = q_chat.split(sentinel)[1]  # "<|im_end|>\n<|im_start|>assistant\n"
    q_header_ids = qtok.encode(q_header_str, add_special_tokens=False)

    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_header_str = g_chat.split(sentinel)[0]
    g_header_ids = gtok.encode(g_header_str, add_special_tokens=False)

    question_suffix_ids = [
        (field, qtok.encode(q_text + q_suffix_tail + f"The secret {field} is", add_special_tokens=False))
        for field, q_text in QUESTIONS
    ]

    all_texts = cal_texts + test_a_texts + test_b_texts
    g_body_ids_list, g_span_groups_list = [], []
    q_body_ids_list, q_span_groups_list = [], []
    mismatch_count = 0
    total_cal_spans = 0

    for idx, txt in enumerate(all_texts):
        gb, gs = map_spans_to_token_indices(txt, gtok, len(g_header_ids))
        qb, qs = map_spans_to_token_indices(txt, qtok, len(q_header_ids))
        assert len(gs) == len(qs), f"Span count mismatch at {idx}: {len(gs)} vs {len(qs)}"
        if len(gb) != len(qb):
            mismatch_count += 1
        if idx < len(cal_texts):
            total_cal_spans += len(gs)
        g_body_ids_list.append(gb)
        g_span_groups_list.append(gs)
        q_body_ids_list.append(qb)
        q_span_groups_list.append(qs)

    print(f"Passages: {len(cal_texts)} cal ({total_cal_spans} aligned spans) + {len(test_a_texts)} Suite A + {len(test_b_texts)} Suite B", flush=True)
    print(f"Token-length mismatches (T_S != T_R) cleanly aligned via word-span pooling: {mismatch_count}/{len(all_texts)}", flush=True)
    print(f"Static headers: Gemma={len(g_header_ids)} toks, Qwen={len(q_header_ids)} toks", flush=True)

    # Free standalone tokenizers before loading models
    del qtok, gtok
    gc.collect()

    # STEP 1: Load Donor (Gemma-4-E4B), extract, and completely unload!
    g_k_pre, g_v_pre, g_k_post, g_v_post = extract_gemma_donor(g_body_ids_list, g_header_ids, g_span_groups_list)

    # STEP 2: Load Recipient (Qwen2.5-3B) ONLY AFTER donor is completely unloaded!
    qm, qtok = mlx_lm.load(RECIPIENT_ID)
    q_k_pre, q_k_post, q_v = extract_qwen_recipient(qm, q_body_ids_list, q_header_ids, q_span_groups_list)

    N_CAL = len(cal_texts)
    N_A = len(test_a_texts)
    N_B = len(test_b_texts)
    n_q_layers = len(qm.model.layers)  # 36
    n_g_layers = len(g_k_pre)          # 24
    layer_map = {ql: min(n_g_layers - 1, int(round(ql * (n_g_layers - 1) / (n_q_layers - 1)))) for ql in range(n_q_layers)}

    # STEP 3: Fit Closed-Form Maps (ZERO BACKPROP)
    print(f"\n=== STEP 3: FIT CLOSED-FORM MAPS ON {total_cal_spans} ALIGNED SPANS (36 QWEN LAYERS) ===", flush=True)
    t_fit = time.time()
    maps_post_proc = {}
    maps_pre_proc = {}
    maps_pre_ridge_01 = {}
    maps_pre_ridge_10 = {}

    r2_summary = {"post_proc_k": [], "post_proc_v": [], "pre_proc_k": [], "pre_proc_v": [],
                  "pre_ridge01_k": [], "pre_ridge01_v": [], "pre_ridge10_k": [], "pre_ridge10_v": []}

    for ql in range(n_q_layers):
        gl = layer_map[ql]
        # Concatenate calibration spans
        Gk_pre = np.concatenate(g_k_pre[gl][:N_CAL], axis=0)
        Gv_pre = np.concatenate(g_v_pre[gl][:N_CAL], axis=0)
        Gk_post = np.concatenate(g_k_post[gl][:N_CAL], axis=0)
        Gv_post = np.concatenate(g_v_post[gl][:N_CAL], axis=0)

        Qk_pre = np.concatenate(q_k_pre[ql][:N_CAL], axis=0)
        Qk_post = np.concatenate(q_k_post[ql][:N_CAL], axis=0)
        Qv = np.concatenate(q_v[ql][:N_CAL], axis=0)

        pk_post = fit_procrustes(Gk_post, Qk_post)
        pv_post = fit_procrustes(Gv_post, Qv)
        maps_post_proc[ql] = (pk_post, pv_post)

        pk_pre = fit_procrustes(Gk_pre, Qk_pre)
        pv_pre = fit_procrustes(Gv_pre, Qv)
        maps_pre_proc[ql] = (pk_pre, pv_pre)

        rk01_k = fit_ridge(Gk_pre, Qk_pre, lam=0.1)
        rk01_v = fit_ridge(Gv_pre, Qv, lam=0.1)
        maps_pre_ridge_01[ql] = (rk01_k, rk01_v)

        rk10_k = fit_ridge(Gk_pre, Qk_pre, lam=1.0)
        rk10_v = fit_ridge(Gv_pre, Qv, lam=1.0)
        maps_pre_ridge_10[ql] = (rk10_k, rk10_v)

        r2_summary["post_proc_k"].append(pk_post[4])
        r2_summary["post_proc_v"].append(pv_post[4])
        r2_summary["pre_proc_k"].append(pk_pre[4])
        r2_summary["pre_proc_v"].append(pv_pre[4])
        r2_summary["pre_ridge01_k"].append(rk01_k[4])
        r2_summary["pre_ridge01_v"].append(rk01_v[4])
        r2_summary["pre_ridge10_k"].append(rk10_k[4])
        r2_summary["pre_ridge10_v"].append(rk10_v[4])

    print(f"Fitted all 36 layers in {time.time() - t_fit:.1f}s. Mean train R^2:", flush=True)
    for k_name, vals in r2_summary.items():
        print(f"  {k_name:16s}: mean R^2 = {np.mean(vals):+.4f} (min={np.min(vals):+.4f}, max={np.max(vals):+.4f})", flush=True)

    # Precompute static header KV for Qwen
    header_kv = build_qwen_header_kv(qm, q_header_ids)
    q_header_len = len(q_header_ids)

    def make_providers(offset_idx: int, count: int):
        # Arm 1: Blind Baseline (empty passage KV)
        p_blind = lambda i: None
        # Arm 2: Shuffled-Donor Control (rotated Pre-RoPE Procrustes KV from mismatched passage (i+1)%count)
        def p_shuffled(i):
            j = offset_idx + ((i + 1) % count)
            return [
                (apply_linear_map(g_k_pre[layer_map[ql]][j], maps_pre_proc[ql][0]),
                 apply_linear_map(g_v_pre[layer_map[ql]][j], maps_pre_proc[ql][1]))
                for ql in range(n_q_layers)
            ]
        # Arm 3: Post-RoPE / Post-Norm Procrustes (NO recipient RoPE)
        def p_post_proc(i):
            j = offset_idx + i
            return [
                (apply_linear_map(g_k_post[layer_map[ql]][j], maps_post_proc[ql][0]),
                 apply_linear_map(g_v_post[layer_map[ql]][j], maps_post_proc[ql][1]))
                for ql in range(n_q_layers)
            ]
        # Arm 4: Pre-RoPE / Pre-Norm Procrustes (+ recipient native RoPE!)
        def p_pre_proc(i):
            j = offset_idx + i
            return [
                (apply_linear_map(g_k_pre[layer_map[ql]][j], maps_pre_proc[ql][0]),
                 apply_linear_map(g_v_pre[layer_map[ql]][j], maps_pre_proc[ql][1]))
                for ql in range(n_q_layers)
            ]
        # Arm 5a: Pre-RoPE / Pre-Norm Ridge (lam=0.1) (+ recipient native RoPE)
        def p_pre_ridge01(i):
            j = offset_idx + i
            return [
                (apply_linear_map(g_k_pre[layer_map[ql]][j], maps_pre_ridge_01[ql][0]),
                 apply_linear_map(g_v_pre[layer_map[ql]][j], maps_pre_ridge_01[ql][1]))
                for ql in range(n_q_layers)
            ]
        # Arm 5b: Pre-RoPE / Pre-Norm Ridge (lam=1.0) (+ recipient native RoPE)
        def p_pre_ridge10(i):
            j = offset_idx + i
            return [
                (apply_linear_map(g_k_pre[layer_map[ql]][j], maps_pre_ridge_10[ql][0]),
                 apply_linear_map(g_v_pre[layer_map[ql]][j], maps_pre_ridge_10[ql][1]))
                for ql in range(n_q_layers)
            ]
        # Arm 6: Qwen Self-KV Ceiling (Qwen's own span-pooled pre-RoPE K -> native RoPE & V)
        def p_self(i):
            j = offset_idx + i
            return [
                (q_k_pre[ql][j].astype(np.float32), q_v[ql][j].astype(np.float32))
                for ql in range(n_q_layers)
            ]
        return [
            ("Arm 1: Blind Baseline (empty KV)", p_blind, False),
            ("Arm 2: Shuffled-Donor Control (mismatched)", p_shuffled, True),
            ("Arm 3: Post-RoPE/Post-Norm Procrustes", p_post_proc, False),
            ("Arm 4: Pre-RoPE/Pre-Norm Procrustes + RoPE", p_pre_proc, True),
            ("Arm 5a: Pre-RoPE/Pre-Norm Ridge (lam=0.1)", p_pre_ridge01, True),
            ("Arm 5b: Pre-RoPE/Pre-Norm Ridge (lam=1.0)", p_pre_ridge10, True),
            ("Arm 6: Qwen Self-KV Ceiling (span-pooled)", p_self, True),
        ]

    results = {
        "config": {
            "donor": DONOR_ID,
            "recipient": RECIPIENT_ID,
            "n_cal_passages": N_CAL,
            "n_cal_aligned_spans": total_cal_spans,
            "n_suite_a_passages": N_A,
            "n_suite_b_passages": N_B,
            "token_length_mismatches_aligned": mismatch_count,
            "layer_map_qwen_to_gemma": layer_map,
        },
        "train_r2_mean": {k: float(np.mean(v)) for k, v in r2_summary.items()},
        "suite_a_zero_shot_unseen": [],
        "suite_b_novel_bindings": [],
    }

    print(f"\n=== STEP 4A: EVALUATE SUITE A — ZERO-SHOT UNSEEN ENTITIES ({N_A} passages = {N_A*3} blind queries) ===", flush=True)
    for arm_name, prov, use_rope in make_providers(N_CAL, N_A):
        m = evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                         test_a_tuples, prov, use_rope, arm_name)
        results["suite_a_zero_shot_unseen"].append(m)

    print(f"\n=== STEP 4B: EVALUATE SUITE B — NOVEL BINDINGS OF CALIBRATED WORDS ({N_B} passages = {N_B*3} blind queries) ===", flush=True)
    for arm_name, prov, use_rope in make_providers(N_CAL + N_A, N_B):
        m = evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                         test_b_tuples, prov, use_rope, arm_name)
        results["suite_b_novel_bindings"].append(m)

    results["elapsed_seconds"] = round(time.time() - t_start, 2)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON receipt to {OUT_JSON} (total time: {results['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
