#!/usr/bin/env python3
"""
Experiment 5 — Strictly Blind Zero-Backprop Pre-RoPE / Pre-Norm Cross-Family KV Cache Transfer:
Lambda Sweep, Feature Standardization, Decoupled (lam_K, lam_V), & Post-RoPE Ridge Ablation.

Donor:     mlx-community/gemma-4-e4b-it-4bit      (24 active KV layers: 20 sliding 512-D + 4 full 1024-D)
Recipient: mlx-community/Qwen2.5-3B-Instruct-4bit (36 uniform full-attention GQA layers: 2x128=256-D)

Strict Anti-Contamination Invariants:
  1. Donor is loaded, extracted, and completely unloaded (del, gc.collect(), mx.clear_cache())
     BEFORE recipient weights are loaded.
  2. Recipient prompt during evaluation contains ZERO passage/subject/answer tokens.
  3. Three strictly disjoint zero-shot entity sets:
       - Calibration entities (tr_*) + broad vocab
       - Validation Zero-Shot Unseen entities (val_*, 5 passages = 15 blind queries) -> selects optimal lambda
       - Held-Out Suite A Zero-Shot Unseen entities (te_*, 10 passages = 30 blind queries) -> untouched until final eval
     Plus Held-Out Suite B Novel Bindings (10 unseen triples of tr_*, 30 blind queries).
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
OUT_JSON = Path(__file__).parent / "blind_prerope_kv_lambda_sweep_results.json"

LAMBDA_GRID = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0]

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
    out, seen = [], set()
    for w in words:
        if w.lower() in seen:
            continue
        if len(qtok.encode(" " + w, add_special_tokens=False)) == 1:
            seen.add(w.lower())
            out.append(w)
    return out


def mine_broad_words(qtok, exclude_low, target_count=1600):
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
    return [(m.start(), m.end()) for m in re.finditer(r"\s*[^\s,.:;!\?\n]+|[,.:;!\?\n]+", text)]


def map_spans_to_token_indices(text: str, tokenizer, header_len: int):
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    body_ids = enc["input_ids"]
    spans = compute_word_spans(text)
    span_tok_groups = []
    for s_char, e_char in spans:
        idxs = [header_len + t_i for t_i, (ts, te) in enumerate(offsets) if te > s_char and ts < e_char]
        if not idxs:
            best_i = min(range(len(offsets)), key=lambda i: abs(offsets[i][0] - s_char))
            idxs = [header_len + best_i]
        span_tok_groups.append(idxs)
    return body_ids, span_tok_groups


def pool_by_spans(arr: np.ndarray, span_groups: list) -> np.ndarray:
    out = np.empty((len(span_groups), arr.shape[1]), dtype=np.float32)
    for i, idxs in enumerate(span_groups):
        out[i] = arr[idxs[0]] if len(idxs) == 1 else arr[idxs].mean(axis=0)
    return out


def fit_procrustes(X: np.ndarray, Y: np.ndarray):
    X64 = X.astype(np.float64)
    Y64 = Y.astype(np.float64)
    mu_x, mu_y = X64.mean(axis=0), Y64.mean(axis=0)
    Xc, Yc = X64 - mu_x, Y64 - mu_y
    U, _, Vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
    R_right = U @ Vt
    if R_right.shape[0] == R_right.shape[1] and np.linalg.det(R_right) < 0:
        U[:, -1] *= -1.0
        R_right = U @ Vt
    proj = Xc @ R_right
    scale = float(np.linalg.norm(Yc, "fro")) / max(float(np.linalg.norm(proj, "fro")), 1e-8)
    return (mu_x.astype(np.float32), np.ones(X.shape[1], dtype=np.float32),
            mu_y.astype(np.float32), float(scale), R_right.astype(np.float32))


class FastSVDRidge:
    """Precomputes thin SVD of centered (optionally standardized) donor matrix X once,
    then yields exact closed-form Ridge map for ANY lambda in <1ms."""
    def __init__(self, X: np.ndarray, Y: np.ndarray, standardize: bool = False):
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        self.mu_x = X64.mean(axis=0)
        self.mu_y = Y64.mean(axis=0)
        Xc = X64 - self.mu_x
        if standardize:
            self.std_x = np.maximum(Xc.std(axis=0), 1e-6)
            Xc = Xc / self.std_x
        else:
            self.std_x = np.ones(X64.shape[1], dtype=np.float64)
        Yc = Y64 - self.mu_y
        # Thin SVD: Xc = U diag(s) Vt
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.s = s
        self.V = Vt.T  # (d_S, r)
        self.UtYc = U.T @ Yc  # (r, d_R)
        self.trace_scale = float(np.sum(s * s)) / max(X64.shape[1], 1)

    def get_map(self, lam: float):
        reg = lam * self.trace_scale
        filt = self.s / (self.s * self.s + reg)
        W = (self.V * filt[None, :]) @ self.UtYc
        return (
            self.mu_x.astype(np.float32),
            self.std_x.astype(np.float32),
            self.mu_y.astype(np.float32),
            1.0,
            W.astype(np.float32),
        )


def apply_map(X: np.ndarray, params) -> np.ndarray:
    mu_x, std_x, mu_y, scale, W = params
    Xn = (X.astype(np.float32) - mu_x) / std_x
    return (mu_y + scale * (Xn @ W)).astype(np.float32)


def extract_gemma_donor(passages, g_header_ids, g_span_groups_list):
    print(f"\n=== STEP 1: LOAD DONOR ({DONOR_ID}) & EXTRACT PRE/POST-ROPE KV ===", flush=True)
    t0 = time.time()
    gm, _ = mlx_lm.load(DONOR_ID)
    lm = getattr(gm, "language_model", gm)
    inner = getattr(lm, "model", lm)
    n_kv_layers = len(inner.layers) - inner.config.num_kv_shared_layers

    g_k_pre = [[] for _ in range(n_kv_layers)]
    g_v_pre = [[] for _ in range(n_kv_layers)]
    g_k_post = [[] for _ in range(n_kv_layers)]
    g_v_post = [[] for _ in range(n_kv_layers)]

    for p_idx, (body_ids, span_groups) in enumerate(zip(passages, g_span_groups_list)):
        full_ids = g_header_ids + body_ids
        inputs = mx.array([full_ids], dtype=mx.int32)
        L = len(full_ids)

        input_embeddings = inner.embed_tokens(inputs)
        h = input_embeddings * inner.embed_scale
        if inner.hidden_size_per_layer_input:
            per_layer_inputs = inner._get_per_layer_inputs(inputs, input_embeddings)
            per_layer_inputs = inner._project_per_layer_inputs(h, per_layer_inputs)
            pli_list = [per_layer_inputs[:, :, i, :] for i in range(n_kv_layers)]
        else:
            pli_list = [None] * n_kv_layers

        masks = inner._make_masks(h, [None] * len(inner.layers))
        k_pre_list, v_pre_list, k_post_list, v_post_list = [], [], [], []
        for idx in range(n_kv_layers):
            layer = inner.layers[idx]
            attn = layer.self_attn
            h_norm = layer.input_layernorm(h)
            k_pre_list.append(attn.k_proj(h_norm)[0])
            v_pre_list.append(attn.v_proj(h_norm)[0])
            h, kvs, _ = layer(h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=None, offset=None)
            k_post_list.append(kvs[0][0].transpose(1, 0, 2).reshape(L, -1))
            v_post_list.append(kvs[1][0].transpose(1, 0, 2).reshape(L, -1))

        mx.eval(*k_pre_list, *v_pre_list, *k_post_list, *v_post_list)
        for idx in range(n_kv_layers):
            g_k_pre[idx].append(pool_by_spans(np.array(k_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_v_pre[idx].append(pool_by_spans(np.array(v_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_k_post[idx].append(pool_by_spans(np.array(k_post_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_v_post[idx].append(pool_by_spans(np.array(v_post_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 65 == 0 or (p_idx + 1) == len(passages):
            print(f"  Donor extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    del gm, lm, inner
    gc.collect()
    mx.clear_cache()
    print(f"Donor completely unloaded & MLX cache cleared ({time.time() - t0:.1f}s).", flush=True)
    return g_k_pre, g_v_pre, g_k_post, g_v_post


def extract_qwen_recipient(qm, passages, q_header_ids, q_span_groups_list):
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
            kp = attn.k_proj(h_norm)
            vp = attn.v_proj(h_norm)
            k_heads = kp.reshape(1, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            kpost = attn.rope(k_heads)[0].transpose(1, 0, 2).reshape(L, -1)
            kp_list.append(kp[0])
            kpost_list.append(kpost)
            vp_list.append(vp[0])
            h = layer(h, mask, None)

        mx.eval(*kp_list, *kpost_list, *vp_list)
        for idx in range(n_layers):
            q_k_pre[idx].append(pool_by_spans(np.array(kp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            q_k_post[idx].append(pool_by_spans(np.array(kpost_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            q_v[idx].append(pool_by_spans(np.array(vp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 65 == 0 or (p_idx + 1) == len(passages):
            print(f"  Recipient extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    return q_k_pre, q_k_post, q_v


def build_qwen_header_kv(qm, q_header_ids):
    cache = make_prompt_cache(qm)
    _ = qm(mx.array([q_header_ids], dtype=mx.int32), cache=cache)
    header_kv = []
    for c in cache:
        k, v = c.state
        mx.eval(k, v)
        header_kv.append((k, v))
    return header_kv


def evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                 test_tuples, kv_provider, apply_native_rope: bool, arm_name: str,
                 keep_samples: int = 9, quiet: bool = False):
    n_layers = len(qm.model.layers)
    top1_hits = 0
    top5_hits = 0
    rr_sum = 0.0
    total = 0
    samples = []

    for i, (city, metal, animal) in enumerate(test_tuples):
        answers = {"city": city, "metal": metal, "animal": animal}
        injected = kv_provider(i)

        passage_kv_layers = []
        if injected is not None:
            for ql in range(n_layers):
                k_np, v_np = injected[ql]
                T_al = k_np.shape[0]
                attn = qm.model.layers[ql].self_attn
                k_mx = mx.array(k_np, dtype=header_kv[ql][0].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                v_mx = mx.array(v_np, dtype=header_kv[ql][1].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                if apply_native_rope:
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

            logits = qm(mx.array([q_ids], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
            mx.eval(logits)
            logits_np = np.array(logits)

            target_word = answers[field]
            target_id = qtok.encode(" " + target_word, add_special_tokens=False)[0]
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

            if len(samples) < keep_samples:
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
    if not quiet:
        print(f"  [{arm_name:50s}] Top-1={metrics['top1']*100:5.1f}% ({top1_hits:2d}/{total}) | "
              f"Top-5={metrics['top5']*100:5.1f}% ({top5_hits:2d}/{total}) | MRR={metrics['mrr']:.4f}", flush=True)
    return metrics


def main():
    t_start = time.time()
    print("=== STEP 0: STRICT 3-WAY DISJOINT SPLITS (CAL / VAL / HELD-OUT TEST) ===", flush=True)
    q_dir = resolve_cached_snapshot(RECIPIENT_ID)
    g_dir = resolve_cached_snapshot(DONOR_ID)
    qtok = AutoTokenizer.from_pretrained(q_dir)
    gtok = AutoTokenizer.from_pretrained(g_dir)

    cities = filter_qwen_single_token(RAW_CITIES, qtok)
    metals = filter_qwen_single_token(RAW_METALS, qtok)
    animals = filter_qwen_single_token(RAW_ANIMALS, qtok)

    # Strictly disjoint 3-way split:
    #   Held-out Suite A (Zero-Shot): last 12 cities, 8 metals, 12 animals
    #   Validation Zero-Shot:         prev  8 cities, 4 metals,  8 animals
    #   Train Calibration + Suite B:  remaining 52 cities, 9 metals, 28 animals
    te_cities, val_cities, tr_cities = cities[-12:], cities[-20:-12], cities[:-20]
    te_metals, val_metals, tr_metals = metals[-8:], metals[-12:-8], metals[:-12]
    te_animals, val_animals, tr_animals = animals[-12:], animals[-20:-12], animals[:-20]

    suite_a_low = {w.lower() for w in (te_cities + te_metals + te_animals)}
    val_low = {w.lower() for w in (val_cities + val_metals + val_animals)}
    assert len(suite_a_low & val_low) == 0, "Val/SuiteA overlap!"
    exclude_from_cal_low = suite_a_low | val_low

    broad_words = mine_broad_words(qtok, exclude_from_cal_low, target_count=1600)
    print(f"Pools: tr=({len(tr_cities)},{len(tr_metals)},{len(tr_animals)}), "
          f"val=({len(val_cities)},{len(val_metals)},{len(val_animals)}), "
          f"te=({len(te_cities)},{len(te_metals)},{len(te_animals)}), broad={len(broad_words)}", flush=True)

    rng = np.random.default_rng(20261220)
    cal_templates = [
        "Note: the secret city is {0}, the secret metal is {1}, and the secret animal is {2}.\n",
        "Memo: secret city is {0}; secret metal is {1}; secret animal is {2}.\n",
        "Record: the secret animal is {2}, the secret city is {0}, and the secret metal is {1}.\n",
    ]
    broad_templates = [
        "Note: the {0} is {1}, the {2} is {3}, and the {4} is {5}.\n",
        "Report: {0} belongs to {1}, {2} connects to {3}, and {4} relates to {5}.\n",
    ]

    # 300 calibration passages (150 domain + 150 broad)
    cal_texts = []
    cal_domain_tuples = set()
    for i in range(150):
        c, m, a = str(rng.choice(tr_cities)), str(rng.choice(tr_metals)), str(rng.choice(tr_animals))
        cal_domain_tuples.add((c, m, a))
        cal_texts.append(cal_templates[i % len(cal_templates)].format(c, m, a))
    for i in range(150):
        ws = [broad_words[(6 * i + j) % len(broad_words)] for j in range(6)]
        cal_texts.append(broad_templates[i % len(broad_templates)].format(*ws))

    # Validation split: 5 unseen zero-shot passages = 15 blind queries
    val_tuples = [(str(rng.choice(val_cities)), str(rng.choice(val_metals)), str(rng.choice(val_animals))) for _ in range(5)]
    val_texts = [cal_templates[0].format(*t) for t in val_tuples]

    # Held-out Suite A: 10 unseen zero-shot passages = 30 blind queries
    test_a_tuples = [(str(rng.choice(te_cities)), str(rng.choice(te_metals)), str(rng.choice(te_animals))) for _ in range(10)]
    test_a_texts = [cal_templates[0].format(*t) for t in test_a_tuples]

    # Held-out Suite B: 10 novel bindings of calibrated words = 30 blind queries
    test_b_tuples = []
    while len(test_b_tuples) < 10:
        cand = (str(rng.choice(tr_cities)), str(rng.choice(tr_metals)), str(rng.choice(tr_animals)))
        if cand not in cal_domain_tuples and cand not in test_b_tuples:
            test_b_tuples.append(cand)
    test_b_texts = [cal_templates[0].format(*t) for t in test_b_tuples]

    cal_tokens_low = set(re.findall(r"[a-z]+", " ".join(cal_texts).lower()))
    assert len(cal_tokens_low & exclude_from_cal_low) == 0, f"CONTAMINATION: {cal_tokens_low & exclude_from_cal_low}"
    print("Anti-contamination check PASSED: 0 Val or Suite A entity words in calibration corpus.", flush=True)

    sentinel = "__PASSAGE__"
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_header_str, q_suffix_tail = q_chat.split(sentinel)
    q_header_ids = qtok.encode(q_header_str, add_special_tokens=False)

    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_header_str = g_chat.split(sentinel)[0]
    g_header_ids = gtok.encode(g_header_str, add_special_tokens=False)

    question_suffix_ids = [
        (field, qtok.encode(q_text + q_suffix_tail + f"The secret {field} is", add_special_tokens=False))
        for field, q_text in QUESTIONS
    ]

    all_texts = cal_texts + val_texts + test_a_texts + test_b_texts
    g_body_ids_list, g_span_groups_list = [], []
    q_body_ids_list, q_span_groups_list = [], []
    mismatch_count = 0
    total_cal_spans = 0

    for idx, txt in enumerate(all_texts):
        gb, gs = map_spans_to_token_indices(txt, gtok, len(g_header_ids))
        qb, qs = map_spans_to_token_indices(txt, qtok, len(q_header_ids))
        assert len(gs) == len(qs)
        if len(gb) != len(qb):
            mismatch_count += 1
        if idx < len(cal_texts):
            total_cal_spans += len(gs)
        g_body_ids_list.append(gb)
        g_span_groups_list.append(gs)
        q_body_ids_list.append(qb)
        q_span_groups_list.append(qs)

    print(f"Passages: {len(cal_texts)} cal ({total_cal_spans} spans) + {len(val_texts)} Val + {len(test_a_texts)} Suite A + {len(test_b_texts)} Suite B", flush=True)
    print(f"Token-length mismatches aligned via word-span pooling: {mismatch_count}/{len(all_texts)}", flush=True)
    del qtok, gtok
    gc.collect()

    # STEP 1: Donor extraction + COMPLETE unload
    g_k_pre, g_v_pre, g_k_post, g_v_post = extract_gemma_donor(g_body_ids_list, g_header_ids, g_span_groups_list)

    # STEP 2: Recipient extraction
    qm, qtok = mlx_lm.load(RECIPIENT_ID)
    q_k_pre, q_k_post, q_v = extract_qwen_recipient(qm, q_body_ids_list, q_header_ids, q_span_groups_list)

    N_CAL = len(cal_texts)
    N_VAL = len(val_texts)
    N_A = len(test_a_texts)
    N_B = len(test_b_texts)
    OFF_VAL = N_CAL
    OFF_A = N_CAL + N_VAL
    OFF_B = N_CAL + N_VAL + N_A

    n_q_layers = len(qm.model.layers)
    n_g_layers = len(g_k_pre)
    layer_map = {ql: min(n_g_layers - 1, int(round(ql * (n_g_layers - 1) / (n_q_layers - 1)))) for ql in range(n_q_layers)}

    # STEP 3: Precompute SVD solvers & Procrustes maps across all 36 layers
    print(f"\n=== STEP 3: PRECOMPUTE SVD RIDGE SOLVERS & PROCRUSTES (36 LAYERS, {total_cal_spans} SPANS) ===", flush=True)
    t_fit = time.time()
    svd_raw_k, svd_raw_v = [], []
    svd_std_k, svd_std_v = [], []
    svd_post_k, svd_post_v = [], []
    maps_post_proc, maps_pre_proc = [], []

    for ql in range(n_q_layers):
        gl = layer_map[ql]
        Gk_pre = np.concatenate(g_k_pre[gl][:N_CAL], axis=0)
        Gv_pre = np.concatenate(g_v_pre[gl][:N_CAL], axis=0)
        Gk_post = np.concatenate(g_k_post[gl][:N_CAL], axis=0)
        Gv_post = np.concatenate(g_v_post[gl][:N_CAL], axis=0)
        Qk_pre = np.concatenate(q_k_pre[ql][:N_CAL], axis=0)
        Qk_post = np.concatenate(q_k_post[ql][:N_CAL], axis=0)
        Qv = np.concatenate(q_v[ql][:N_CAL], axis=0)

        svd_raw_k.append(FastSVDRidge(Gk_pre, Qk_pre, standardize=False))
        svd_raw_v.append(FastSVDRidge(Gv_pre, Qv, standardize=False))
        svd_std_k.append(FastSVDRidge(Gk_pre, Qk_pre, standardize=True))
        svd_std_v.append(FastSVDRidge(Gv_pre, Qv, standardize=True))
        svd_post_k.append(FastSVDRidge(Gk_post, Qk_post, standardize=False))
        svd_post_v.append(FastSVDRidge(Gv_post, Qv, standardize=False))

        maps_post_proc.append((fit_procrustes(Gk_post, Qk_post), fit_procrustes(Gv_post, Qv)))
        maps_pre_proc.append((fit_procrustes(Gk_pre, Qk_pre), fit_procrustes(Gv_pre, Qv)))

    print(f"Precomputed all SVD solvers + Procrustes in {time.time() - t_fit:.1f}s.", flush=True)

    header_kv = build_qwen_header_kv(qm, q_header_ids)
    q_header_len = len(q_header_ids)

    def make_ridge_provider(solvers_k, solvers_v, lam_k, lam_v, src_k, src_v, offset_idx):
        mk = [solvers_k[ql].get_map(lam_k) for ql in range(n_q_layers)]
        mv = [solvers_v[ql].get_map(lam_v) for ql in range(n_q_layers)]
        def prov(i):
            j = offset_idx + i
            return [
                (apply_map(src_k[layer_map[ql]][j], mk[ql]),
                 apply_map(src_v[layer_map[ql]][j], mv[ql]))
                for ql in range(n_q_layers)
            ]
        return prov, mk, mv

    # STEP 4: VALIDATION SWEEP (selects optimal lambda strictly on Val Zero-Shot Split!)
    print(f"\n=== STEP 4: VALIDATION ZERO-SHOT LAMBDA SWEEP ({N_VAL} unseen passages = {N_VAL*3} blind queries) ===", flush=True)
    val_raw_results = []
    for lam in LAMBDA_GRID:
        prov, _, _ = make_ridge_provider(svd_raw_k, svd_raw_v, lam, lam, g_k_pre, g_v_pre, OFF_VAL)
        m = evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                         val_tuples, prov, True, f"Val Raw Pre-RoPE Ridge (lam={lam})", keep_samples=0)
        m["lam"] = lam
        val_raw_results.append(m)

    val_std_results = []
    for lam in LAMBDA_GRID:
        prov, _, _ = make_ridge_provider(svd_std_k, svd_std_v, lam, lam, g_k_pre, g_v_pre, OFF_VAL)
        m = evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                         val_tuples, prov, True, f"Val Std Pre-RoPE Ridge (lam={lam})", keep_samples=0)
        m["lam"] = lam
        val_std_results.append(m)

    # Select best raw lambda & best std lambda by (MRR, Top-1, Top-5) on Val
    best_raw = max(val_raw_results, key=lambda x: (x["mrr"], x["top1"], x["top5"]))
    best_std = max(val_std_results, key=lambda x: (x["mrr"], x["top1"], x["top5"]))
    best_raw_lam = best_raw["lam"]
    best_std_lam = best_std["lam"]
    print(f"Val-selected Raw lambda*: {best_raw_lam} (MRR={best_raw['mrr']:.4f}, Top-1={best_raw['top1']*100:.1f}%)", flush=True)
    print(f"Val-selected Std lambda*: {best_std_lam} (MRR={best_std['mrr']:.4f}, Top-1={best_std['top1']*100:.1f}%)", flush=True)

    # Decoupled (lam_K, lam_V) search around top-3 raw lambdas on Val
    top3_lams = [r["lam"] for r in sorted(val_raw_results, key=lambda x: (x["mrr"], x["top1"]), reverse=True)[:3]]
    print(f"\n=== STEP 4B: VALIDATION DECOUPLED (lam_K, lam_V) GRID over {top3_lams} ===", flush=True)
    val_decoupled_results = []
    for lk in top3_lams:
        for lv in top3_lams:
            prov, _, _ = make_ridge_provider(svd_raw_k, svd_raw_v, lk, lv, g_k_pre, g_v_pre, OFF_VAL)
            m = evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                             val_tuples, prov, True, f"Val Decoupled Raw (lamK={lk}, lamV={lv})", keep_samples=0)
            m["lam_k"], m["lam_v"] = lk, lv
            val_decoupled_results.append(m)

    best_dec = max(val_decoupled_results, key=lambda x: (x["mrr"], x["top1"], x["top5"]))
    best_lk, best_lv = best_dec["lam_k"], best_dec["lam_v"]
    print(f"Val-selected Decoupled (lamK*, lamV*): ({best_lk}, {best_lv}) (MRR={best_dec['mrr']:.4f}, Top-1={best_dec['top1']*100:.1f}%)", flush=True)

    # Pick overall Val winner among (raw tied, std tied, raw decoupled)
    val_candidates = [
        ("raw_tied", best_raw["mrr"], best_raw["top1"], best_raw_lam, best_raw_lam, False),
        ("std_tied", best_std["mrr"], best_std["top1"], best_std_lam, best_std_lam, True),
        ("raw_decoupled", best_dec["mrr"], best_dec["top1"], best_lk, best_lv, False),
    ]
    winner_tag, _, _, win_lk, win_lv, win_is_std = max(val_candidates, key=lambda x: (x[1], x[2]))
    print(f">>> OVERALL VAL-SELECTED WINNER: {winner_tag} (lamK={win_lk}, lamV={win_lv}, std={win_is_std})", flush=True)

    # STEP 5: HELD-OUT EVALUATION (Suite A & Suite B)
    def run_suite(suite_label, test_tuples, offset_idx, count):
        print(f"\n=== STEP 5: {suite_label} ({count} passages = {count*3} blind queries) ===", flush=True)
        out = []

        # Arm 1: Blind Baseline
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, lambda i: None, False, "Arm 1: Blind Baseline (empty KV)"))

        # Arm 2: Shuffled-Donor Control (using Val-selected winner maps on mismatched passage)
        w_sk = svd_std_k if win_is_std else svd_raw_k
        w_sv = svd_std_v if win_is_std else svd_raw_v
        _, w_mk, w_mv = make_ridge_provider(w_sk, w_sv, win_lk, win_lv, g_k_pre, g_v_pre, offset_idx)
        def p_shuf(i):
            j = offset_idx + ((i + 1) % count)
            return [(apply_map(g_k_pre[layer_map[ql]][j], w_mk[ql]),
                     apply_map(g_v_pre[layer_map[ql]][j], w_mv[ql])) for ql in range(n_q_layers)]
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_shuf, True, f"Arm 2: Shuffled-Donor Control ({winner_tag})"))

        # Arm 3a: Post-RoPE / Post-Norm Procrustes
        def p_post_proc(i):
            j = offset_idx + i
            return [(apply_map(g_k_post[layer_map[ql]][j], maps_post_proc[ql][0]),
                     apply_map(g_v_post[layer_map[ql]][j], maps_post_proc[ql][1])) for ql in range(n_q_layers)]
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_post_proc, False, "Arm 3a: Post-RoPE/Post-Norm Procrustes"))

        # Arm 3b: Post-RoPE / Post-Norm Ridge (at best_raw_lam — isolates Pre-RoPE + Native RoPE!)
        p_post_r, _, _ = make_ridge_provider(svd_post_k, svd_post_v, best_raw_lam, best_raw_lam, g_k_post, g_v_post, offset_idx)
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_post_r, False, f"Arm 3b: Post-RoPE/Post-Norm Ridge (lam={best_raw_lam})"))

        # Arm 4: Pre-RoPE / Pre-Norm Procrustes + Native RoPE
        def p_pre_proc(i):
            j = offset_idx + i
            return [(apply_map(g_k_pre[layer_map[ql]][j], maps_pre_proc[ql][0]),
                     apply_map(g_v_pre[layer_map[ql]][j], maps_pre_proc[ql][1])) for ql in range(n_q_layers)]
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_pre_proc, True, "Arm 4: Pre-RoPE/Pre-Norm Procrustes + RoPE"))

        # Full Raw Pre-RoPE Ridge Lambda Curve
        for lam in LAMBDA_GRID:
            tag = " [VAL-RAW*]" if lam == best_raw_lam else ""
            prov, _, _ = make_ridge_provider(svd_raw_k, svd_raw_v, lam, lam, g_k_pre, g_v_pre, offset_idx)
            out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                    test_tuples, prov, True, f"Arm 5: Pre-RoPE Ridge (lam={lam}){tag}",
                                    keep_samples=9 if lam == best_raw_lam else 3))

        # Val-selected Standardized Pre-RoPE Ridge
        p_std, _, _ = make_ridge_provider(svd_std_k, svd_std_v, best_std_lam, best_std_lam, g_k_pre, g_v_pre, offset_idx)
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_std, True, f"Arm 5-Std: Standardized Pre-RoPE Ridge (lam={best_std_lam})"))

        # Val-selected Decoupled (lamK*, lamV*) Pre-RoPE Ridge
        if best_lk != best_lv:
            p_dec, _, _ = make_ridge_provider(svd_raw_k, svd_raw_v, best_lk, best_lv, g_k_pre, g_v_pre, offset_idx)
            out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                    test_tuples, p_dec, True, f"Arm 5-Dec: Decoupled Pre-RoPE (lamK={best_lk},V={best_lv})"))

        # Arm 6: Qwen Self-KV Ceiling
        def p_self(i):
            j = offset_idx + i
            return [(q_k_pre[ql][j].astype(np.float32), q_v[ql][j].astype(np.float32)) for ql in range(n_q_layers)]
        out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, question_suffix_ids,
                                test_tuples, p_self, True, "Arm 6: Qwen Self-KV Ceiling (span-pooled)"))
        return out

    suite_a_out = run_suite("HELD-OUT SUITE A — ZERO-SHOT UNSEEN ENTITIES", test_a_tuples, OFF_A, N_A)
    suite_b_out = run_suite("HELD-OUT SUITE B — NOVEL BINDINGS OF CALIBRATED WORDS", test_b_tuples, OFF_B, N_B)

    results = {
        "config": {
            "donor": DONOR_ID,
            "recipient": RECIPIENT_ID,
            "n_cal_passages": N_CAL,
            "n_cal_aligned_spans": total_cal_spans,
            "n_val_passages": N_VAL,
            "n_suite_a_passages": N_A,
            "n_suite_b_passages": N_B,
            "token_length_mismatches_aligned": mismatch_count,
            "lambda_grid": LAMBDA_GRID,
        },
        "validation_selection": {
            "raw_curve": val_raw_results,
            "std_curve": val_std_results,
            "decoupled_grid": val_decoupled_results,
            "best_raw_lam": best_raw_lam,
            "best_std_lam": best_std_lam,
            "best_decoupled": {"lam_k": best_lk, "lam_v": best_lv},
            "overall_winner": {"tag": winner_tag, "lam_k": win_lk, "lam_v": win_lv, "standardized": win_is_std},
        },
        "suite_a_zero_shot_unseen": suite_a_out,
        "suite_b_novel_bindings": suite_b_out,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON receipt to {OUT_JSON} (total time: {results['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
