#!/usr/bin/env python3
"""
Strictly Blind Multi-Token, Multi-Fact Cross-Family KV-Cache Transfer
Donor:     Qwen2.5-3B-Instruct-4bit (36 layers, hidden=2048, kv=2x128)
Recipient: Gemma-4-E4B-it-4bit      (24 KV layers: 20 sliding 2x256 + 4 global 2x512)

Protocol (ZERO neural adapter, ZERO retraining, ZERO prompt priming, ZERO value overlap):
  - Secret multi-fact passage (ONLY Qwen reads it; Gemma NEVER sees it):
      "Record: city is {CITY}, metal is {METAL}, animal is {ANIMAL}."
  - Anchor set (360 random passages) uses strictly DISJOINT cities/metals/animals from the
    held-out test set (30 novel passages = 90 blind factual queries!).
  - Closed-form centered Orthogonal Procrustes maps Qwen's multi-token residual states at
    every token position directly into Gemma's 24 KV layers (separate K and V transforms).
  - Evaluates 4 arms on the 90 strictly blind, novel, in-context queries:
      1. Blind Baseline (empty KV cache — no secret passage)
      2. Shuffled-KV Control (rotated Qwen KV from a WRONG secret passage)
      3. Qwen -> Gemma Multi-Token KV Procrustes Transfer (our method!)
      4. Gemma Self-KV Ceiling (Gemma's own KV cache from the secret passage)
"""
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

OMEGA_AD = 0.034072810335421394

# Large clean pools — filtered at runtime to single-token words in BOTH Qwen and Gemma tokenizers,
# then split STRICTLY DISJOINT into Train Anchor Values vs Held-Out Test Values!
RAW_CITIES = [
    "Paris","Tokyo","Berlin","Rome","Madrid","Lisbon","Athens","Cairo","Moscow","Beijing","Seoul",
    "Bangkok","Hanoi","Jakarta","Manila","Ottawa","Lima","Havana","Warsaw","Vienna","Budapest",
    "Prague","Sofia","Oslo","Dublin","Brussels","Bern","Ankara","Tehran","Baghdad","Riyadh",
    "Amman","Beirut","Kabul","Dhaka","Nairobi","Rabat","Tunis","Accra","Dakar","Harare","Baku",
    "London","Milan","Venice","Munich","Zurich","Geneva","Sydney","Toronto","Chicago","Boston",
    "Miami","Seattle","Denver","Austin","Dallas","Atlanta","Detroit","Houston","Phoenix","Portland",
    "Lyon","Naples","Florence","Hamburg","Cologne","Kyoto","Osaka","Shanghai","Mumbai","Delhi",
    "Karachi","Lahore","Sydney","Perth","Auckland","Montreal","Calgary","Valencia","Seville","Porto",
]
RAW_METALS = [
    "Gold","Silver","Iron","Copper","Zinc","Tin","Lead","Nickel","Cobalt","Chrome","Brass","Bronze",
    "Steel","Sodium","Calcium","Lithium","Boron","Carbon","Silicon","Sulfur","Mercury","Uranium",
    "Titanium","Platinum","Aluminum","Tungsten","Barium","Radium","Bismuth","Cadmium","Cesium",
    "Gallium","Indium","Iridium","Osmium","Palladium","Rhodium","Rubidium","Scandium","Thallium",
    "Thorium","Vanadium","Yttrium","Arsenic","Antimony","Beryllium","Chromium","Magnesium",
]
RAW_ANIMALS = [
    "Wolf","Bear","Lion","Tiger","Eagle","Hawk","Falcon","Raven","Crow","Owl","Fox","Deer","Elk",
    "Moose","Bison","Horse","Zebra","Camel","Llama","Panda","Koala","Otter","Beaver","Badger",
    "Ferret","Mink","Seal","Whale","Shark","Dolphin","Salmon","Trout","Pike","Carp","Frog","Toad",
    "Snake","Cobra","Viper","Turtle","Gecko","Iguana","Crab","Lobster","Spider","Beetle","Hornet",
    "Mantis","Robin","Finch","Heron","Crane","Swan","Duck","Goose","Pigeon","Parrot","Puffin",
    "Monkey","Lemur","Hyena","Jackal","Coyote","Puma","Jaguar","Panther","Cheetah","Leopard",
    "Rabbit","Hare","Mouse","Rat","Squirrel","Chipmunk","Hedgehog","Raccoon","Skunk","Possum",
]

QUESTIONS = [
    ("city", "What is the city in the record? Answer with one word only."),
    ("metal", "What is the metal in the record? Answer with one word only."),
    ("animal", "What is the animal in the record? Answer with one word only."),
]


def get_inner_layers(model):
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    return lm, inner, inner.layers


def filter_single_token(words, qtok, gtok):
    out = []
    seen = set()
    for w in words:
        if w in seen:
            continue
        # Test inside exact passage context so leading-space tokenization matches
        qt = qtok.encode(" " + w, add_special_tokens=False)
        gt = gtok.encode(" " + w, add_special_tokens=False)
        if len(qt) == 1 and len(gt) == 1:
            seen.add(w)
            out.append(w)
    return out


def make_passage(city, metal, animal):
    return f"Record: city is {city}, metal is {metal}, animal is {animal}.\n"


def fit_procrustes(Za, Zb, center=True, match_scale=True):
    """Closed-form centered Orthogonal Procrustes: z_hat = mu_b + s * ((z_a - mu_a) @ R_right)."""
    Za64 = Za.astype(np.float64)
    Zb64 = Zb.astype(np.float64)
    if center:
        mu_a = Za64.mean(axis=0)
        mu_b = Zb64.mean(axis=0)
        Ac = Za64 - mu_a
        Bc = Zb64 - mu_b
    else:
        mu_a = np.zeros(Za64.shape[1])
        mu_b = np.zeros(Zb64.shape[1])
        Ac, Bc = Za64, Zb64

    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    if R.shape[0] == R.shape[1] and np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    scale = float(np.linalg.norm(Bc, "fro") / max(np.linalg.norm(Ac, "fro"), OMEGA_AD)) if match_scale else 1.0
    return mu_a.astype(np.float32), mu_b.astype(np.float32), scale, R.T.astype(np.float32)


def fit_ridge(Za, Zb, lam=1e-1):
    """1-line closed-form Tikhonov/Ridge projection (zero SGD, zero neural adapter):
       z_hat = mu_b + (z_a - mu_a) @ W,  W = (Ac^T Ac + lam * I)^-1 Ac^T Bc.
    """
    Za64 = Za.astype(np.float64)
    Zb64 = Zb.astype(np.float64)
    mu_a = Za64.mean(axis=0)
    mu_b = Zb64.mean(axis=0)
    Ac = Za64 - mu_a
    Bc = Zb64 - mu_b
    d = Ac.shape[1]
    # Scale regularization relative to trace/d so it's invariant to layer norm
    reg = lam * (np.sum(Ac * Ac) / max(d, 1))
    W = np.linalg.solve(Ac.T @ Ac + reg * np.eye(d), Ac.T @ Bc)
    return mu_a.astype(np.float32), mu_b.astype(np.float32), 1.0, W.astype(np.float32)


def apply_procrustes(Z, params):
    mu_a, mu_b, scale, R_right = params
    return mu_b + scale * ((Z - mu_a) @ R_right)


def extract_qwen_residuals(model, tokenizer, passages, q_layer_map):
    """
    For each passage, extracts full-sequence residual states [T, 2048] at the unique Qwen layers needed.
    Returns dict[q_layer] -> list of np.ndarray(T, 2048).
    """
    _, _, layers = get_inner_layers(model)
    unique_ql = sorted(set(q_layer_map.values()))
    captured = {}
    orig = {}
    for ql in unique_ql:
        orig[ql] = layers[ql]
        class Tap:
            def __init__(self, base, idx): self._base = base; self._idx = idx
            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                captured[self._idx] = h[0].astype(mx.float32)  # (T, D)
                return out
            def __getattr__(self, name): return getattr(self._base, name)
        layers[ql] = Tap(orig[ql], ql)

    out_map = {ql: [] for ql in unique_ql}
    try:
        for i, p in enumerate(passages):
            ids = tokenizer.encode(p, add_special_tokens=True)
            _ = model(mx.array([ids], dtype=mx.int32))
            mx.eval(*captured.values())
            for ql in unique_ql:
                out_map[ql].append(np.asarray(captured[ql], dtype=np.float32))
            if (i + 1) % 100 == 0:
                print(f"  Qwen extracted {i+1}/{len(passages)}", flush=True)
    finally:
        for ql, o in orig.items():
            layers[ql] = o
    return out_map


def extract_gemma_kv(model, tokenizer, passages):
    """
    For each passage, runs Gemma and extracts exact K and V for all 24 KV cache layers.
    Returns list of dicts per passage: [{layer_idx: (K_flat [T, H*D], V_flat [T, H*D])}],
    plus metadata [(H, D, dtype)] per layer.
    """
    all_kv = []
    meta = None
    for i, p in enumerate(passages):
        cache = make_prompt_cache(model)
        ids = tokenizer.encode(p, add_special_tokens=True)
        T = len(ids)
        _ = model(mx.array([ids], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        if meta is None:
            meta = []
            for c in cache:
                k = c.keys[:, :, :c.offset, :]
                meta.append((k.shape[1], k.shape[3], k.dtype))
        row = {}
        for li, c in enumerate(cache):
            k = c.keys[0, :, :T, :].transpose(1, 0, 2).reshape(T, -1).astype(mx.float32)
            v = c.values[0, :, :T, :].transpose(1, 0, 2).reshape(T, -1).astype(mx.float32)
            mx.eval(k, v)
            row[li] = (np.asarray(k, dtype=np.float32), np.asarray(v, dtype=np.float32))
        all_kv.append(row)
        if (i + 1) % 100 == 0:
            print(f"  Gemma KV extracted {i+1}/{len(passages)}", flush=True)
    return all_kv, meta


def query_gemma_with_kv(model, tokenizer, kv_dict, meta, T_kv, question_text):
    """
    Pre-loads Gemma's 24-layer KV cache with `kv_dict` (or leaves empty if kv_dict is None),
    then feeds ONLY the blind question tokens (ZERO secret passage tokens!) and returns top-5 decoded strings.
    """
    cache = make_prompt_cache(model)
    if kv_dict is not None:
        # First initialize cache buffers by running a dummy zero-length or matching-length forward?
        # Even cleaner: populate cache.keys, cache.values, cache.offset directly in exact layout!
        # Let's run a dummy forward of T_kv BOS tokens to initialize RotatingKVCache internal pointers cleanly,
        # then overwrite the exact K/V tensors in-place!
        dummy = mx.full((1, T_kv), tokenizer.bos_token_id or 2, dtype=mx.int32)
        _ = model(dummy, cache=cache)
        mx.eval([c.state for c in cache])
        for li, c in enumerate(cache):
            H, D, dt = meta[li]
            K_flat, V_flat = kv_dict[li]
            k_arr = mx.array(K_flat.reshape(T_kv, H, D).transpose(1, 0, 2)[None, ...], dtype=dt)
            v_arr = mx.array(V_flat.reshape(T_kv, H, D).transpose(1, 0, 2)[None, ...], dtype=dt)
            if c.keys.shape[2] == T_kv:
                c.keys = k_arr
                c.values = v_arr
            else:
                c.keys[:, :, :T_kv, :] = k_arr
                c.values[:, :, :T_kv, :] = v_arr
        mx.eval([c.state for c in cache])

    # Feed ONLY the blind question wrapped in Gemma-4's native chat template continuation
    # (prefill had "<bos><|turn>user\nRecord: ..."; now we close the user turn with ONLY the blind question!)
    q_str = f"\n{question_text}<turn|>\n<|turn>model\n<|thought>\n<thought|>"
    # Use Gemma's exact enable_thinking=False suffix by slicing apply_chat_template on a sentinel
    sentinel = "__Q__"
    full_tpl = tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prefix_tpl, suffix_tpl = full_tpl.split(sentinel)
    if kv_dict is None:
        q_full = prefix_tpl + question_text + suffix_tpl
        q_ids = tokenizer.encode(q_full, add_special_tokens=True)
    else:
        q_full = "\n" + question_text + suffix_tpl
        q_ids = tokenizer.encode(q_full, add_special_tokens=False)
    logits = model(mx.array([q_ids], dtype=mx.int32), cache=cache)[0, -1, :]
    mx.eval(logits)
    lnp = np.asarray(logits.astype(mx.float32))
    top5_ids = np.argsort(lnp)[-5:][::-1].tolist()
    return [tokenizer.decode([tid]).strip() for tid in top5_ids]


def score_match(pred, expected):
    pl = pred.lower().strip(" .,!?:;\"'*`")
    el = expected.lower()
    return pl == el or (len(el) >= 4 and pl.startswith(el[:4]))


def main():
    t0 = time.time()
    print("=== STEP 0: FILTER SINGLE-TOKEN VALUES IN BOTH TOKENIZERS ===", flush=True)
    qm, qtok = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")
    gm_tok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")[1]

    cities = filter_single_token(RAW_CITIES, qtok, gm_tok)
    metals = filter_single_token(RAW_METALS, qtok, gm_tok)
    animals = filter_single_token(RAW_ANIMALS, qtok, gm_tok)
    print(f"Single-token pools (both tokenizers): cities={len(cities)}, metals={len(metals)}, animals={len(animals)}", flush=True)

    # STRICTLY DISJOINT SPLIT: last 12 of each pool are HELD-OUT TEST VALUES (never seen in training anchors!)
    tr_cities, te_cities = cities[:-12], cities[-12:]
    tr_metals, te_metals = metals[:-12], metals[-12:]
    tr_animals, te_animals = animals[:-12], animals[-12:]

    rng = np.random.default_rng(20261220)
    N_TRAIN = 360
    N_TEST = 25

    train_tuples = [(rng.choice(tr_cities), rng.choice(tr_metals), rng.choice(tr_animals)) for _ in range(N_TRAIN)]
    test_tuples = [(rng.choice(te_cities), rng.choice(te_metals), rng.choice(te_animals)) for _ in range(N_TEST)]

    # Build Gemma's exact chat-template prefix so the cached passage sits INSIDE the user turn!
    sentinel = "__P__"
    g_prefix = gm_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ).split(sentinel)[0]
    q_prefix = qtok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True,
    ).split(sentinel)[0]

    train_passages_q = [q_prefix + make_passage(*t) for t in train_tuples]
    test_passages_q = [q_prefix + make_passage(*t) for t in test_tuples]
    train_passages_g = [g_prefix + make_passage(*t) for t in train_tuples]
    test_passages_g = [g_prefix + make_passage(*t) for t in test_tuples]

    # Verify exact token length alignment on the passage body (last 14 tokens)!
    q_lens = set(len(qtok.encode(p, add_special_tokens=True)) for p in train_passages_q + test_passages_q)
    g_lens = set(len(gm_tok.encode(p, add_special_tokens=True)) for p in train_passages_g + test_passages_g)
    print(f"Chat-prefixed token lengths -> Qwen: {q_lens}, Gemma: {g_lens}", flush=True)
    T_q = next(iter(q_lens))
    T_g = next(iter(g_lens))
    assert len(q_lens) == 1 and len(g_lens) == 1, f"Expected uniform lengths, got Q={q_lens} G={g_lens}"
    # The last 14 tokens are the exact 1-to-1 passage body ("Record: city is X, metal is Y, animal is Z.\n")
    T_common = 14
    q_off = T_q - T_common
    g_off = T_g - T_common
    print(f"Exact 1-to-1 aligned passage span: T_common={T_common} (q_off={q_off}, g_off={g_off})", flush=True)

    # Map each of Gemma's 24 KV layers proportionally to Qwen's 36 layers
    q_layer_map = {gb: min(35, int(round(gb * 35 / 23))) for gb in range(24)}

    print("\n=== STEP 1: EXTRACT QWEN MULTI-TOKEN RESIDUALS ===", flush=True)
    q_res = extract_qwen_residuals(qm, qtok, train_passages_q + test_passages_q, q_layer_map)
    del qm, qtok, gm_tok
    gc.collect()
    mx.clear_cache()

    print("\n=== STEP 2: EXTRACT GEMMA 24-LAYER KV CACHES ===", flush=True)
    gm, gtok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")
    g_kv_all, meta = extract_gemma_kv(gm, gtok, train_passages_g + test_passages_g)
    g_kv_train = g_kv_all[:N_TRAIN]
    g_kv_test = g_kv_all[N_TRAIN:]

    print("\n=== STEP 3: FIT CLOSED-FORM PROCRUSTES & RIDGE FOR ALL 24 GEMMA KV LAYERS ===", flush=True)
    kv_proc = {}
    kv_ridge = {}
    prefix_kv = {}
    for lb in range(24):
        ql = q_layer_map[lb]
        Za = np.concatenate([q_res[ql][i][q_off:] for i in range(N_TRAIN)], axis=0)
        Zk = np.concatenate([g_kv_train[i][lb][0][g_off:] for i in range(N_TRAIN)], axis=0)
        Zv = np.concatenate([g_kv_train[i][lb][1][g_off:] for i in range(N_TRAIN)], axis=0)
        kv_proc[lb] = (fit_procrustes(Za, Zk, center=True, match_scale=True),
                       fit_procrustes(Za, Zv, center=True, match_scale=True))
        kv_ridge[lb] = (fit_ridge(Za, Zk, lam=0.05),
                        fit_ridge(Za, Zv, lam=0.05))
        if g_off > 0:
            # Gemma static chat-header KV ("<bos><|turn>user\n") — identical across all passages, zero secret info!
            pk_hdr = np.mean([g_kv_train[i][lb][0][:g_off] for i in range(N_TRAIN)], axis=0).astype(np.float32)
            pv_hdr = np.mean([g_kv_train[i][lb][1][:g_off] for i in range(N_TRAIN)], axis=0).astype(np.float32)
            prefix_kv[lb] = (pk_hdr, pv_hdr)
    print(f"Fitted 48 Procrustes + 48 Ridge closed-form transforms on {N_TRAIN * T_common} aligned token pairs!", flush=True)

    def build_projected(tx_map):
        out = []
        for i in range(N_TEST):
            ti = N_TRAIN + i
            row = {}
            for lb in range(24):
                ql = q_layer_map[lb]
                pk, pv = tx_map[lb]
                za = q_res[ql][ti][q_off:]
                kh = apply_procrustes(za, pk)
                vh = apply_procrustes(za, pv)
                if g_off > 0:
                    bk, bv = prefix_kv[lb]
                    kh = np.concatenate([bk, kh], axis=0)
                    vh = np.concatenate([bv, vh], axis=0)
                row[lb] = (kh, vh)
            out.append(row)
        return out

    rot_kv_proc = build_projected(kv_proc)
    rot_kv_ridge = build_projected(kv_ridge)

    print("\n=== STEP 4: STRICTLY BLIND 5-ARM MULTI-FACT EVALUATION (25 passages x 3 facts = 75 queries) ===", flush=True)
    arms = {
        "1_blind_empty_cache": [None] * N_TEST,
        "2_shuffled_kv_control": [rot_kv_ridge[(i + 7) % N_TEST] for i in range(N_TEST)],
        "3a_qwen_to_gemma_kv_procrustes": rot_kv_proc,
        "3b_qwen_to_gemma_kv_ridge": rot_kv_ridge,
        "4_gemma_self_kv_ceiling": g_kv_test,
    }
    results = {}
    sample_logs = []

    for arm_name, kv_list in arms.items():
        t1 = t5 = 0
        by_field = {"city": [0, 0], "metal": [0, 0], "animal": [0, 0]}
        for i, (city, metal, animal) in enumerate(test_tuples):
            ans_map = {"city": city, "metal": metal, "animal": animal}
            for field, q_text in QUESTIONS:
                top5 = query_gemma_with_kv(gm, gtok, kv_list[i], meta, T_g, q_text)
                h1 = score_match(top5[0], ans_map[field])
                h5 = any(score_match(s, ans_map[field]) for s in top5)
                t1 += int(h1); t5 += int(h5)
                by_field[field][0] += int(h1)
                by_field[field][1] += int(h5)
                if arm_name == "3b_qwen_to_gemma_kv_ridge" and i < 4:
                    sample_logs.append((i, field, ans_map[field], top5[:3], h1, h5))
        total = N_TEST * 3
        results[arm_name] = {
            "top1_pct": round(t1 / total * 100, 1),
            "top5_pct": round(t5 / total * 100, 1),
            "by_field_top1": {k: f"{v[0]}/{N_TEST}" for k, v in by_field.items()},
        }
        print(f"  {arm_name:32s} -> top1={t1/total*100:5.1f}% ({t1}/{total}), top5={t5/total*100:5.1f}% ({t5}/{total}) | {results[arm_name]['by_field_top1']}", flush=True)

    summary = {
        "date": "2026-12-20",
        "donor": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "recipient": "mlx-community/gemma-4-e4b-it-4bit",
        "train_passages": N_TRAIN,
        "test_passages": N_TEST,
        "total_blind_queries": N_TEST * 3,
        "disjoint_values": True,
        "T_gemma": T_g,
        "T_aligned": T_common,
        "arms": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n=== FINAL MULTI-TOKEN KV PROCRUSTES RECEIPT ===")
    print(json.dumps(summary, indent=2))
    print("\n=== SAMPLE BLIND MULTI-FACT QUERIES (Arm 3: Qwen -> Gemma Rotated KV) ===")
    for pi, field, exp, top3, h1, h5 in sample_logs:
        tag = "TOP1" if h1 else ("TOP5" if h5 else "MISS")
        print(f"  [P{pi} {field:6s} {tag}] expected='{exp}' | Gemma(blind KV) top3={top3}")

    out_path = Path(__file__).parent / "blind_multitoken_kv_transfer_results.json"
    out_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
