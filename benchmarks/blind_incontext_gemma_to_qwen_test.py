#!/usr/bin/env python3
"""
In-Context Working-Memory Procrustes Transfer (Gemma-4-E4B L33 -> Qwen2.5-3B L31)
Tests Dad's idea:
  1. Swap donor to Gemma-4-E4B (93% native accuracy on fictional/counterfactual prompts,
     so the donor ACTUALLY holds the active fictional answer in its residual stream!).
  2. Fit closed-form centered Procrustes on IN-CONTEXT READING anchors (aligning the
     working-memory subspace instead of parametric world-fact retrieval), with ZERO
     overlap with any of the 30 held-out test answers!
  3. Test on 30 brand-new questions:
     - 10 LLM Architecture / Systems in-context specs
     - 10 Messed-up / Counterfactual tech & science overrides
     - 10 Pure fictional in-context mission secrets
Recipient (Qwen2.5-3B) NEVER sees the context — ONLY:
  "Based on the note, what is the answer? Answer with one word only."
"""
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import blind_cross_family_procrustes as B
import blind_multitoken_kv_fullvocab as FV

NEW_TEST_30 = [
    # --- Part A: LLM Architecture & Systems Specs (10) ---
    ("Note: the attention type in this build is Flash. What is the attention type?", "Flash"),
    ("Note: the GPU backend in this build is Metal. What is the GPU backend?", "Metal"),
    ("Note: the router algorithm in this build is Softmax. What is the router algorithm?", "Softmax"),
    ("Note: the weight format in this build is Tensor. What is the weight format?", "Tensor"),
    ("Note: the cache policy in this build is Sticky. What is the cache policy?", "Sticky"),
    ("Note: the optimizer in this build is Adam. What is the optimizer?", "Adam"),
    ("Note: the precision mode in this build is Binary. What is the precision mode?", "Binary"),
    ("Note: the memory bus in this build is Direct. What is the memory bus?", "Direct"),
    ("Note: the token sampler in this build is Greedy. What is the token sampler?", "Greedy"),
    ("Note: the layer norm in this build is RMS. What is the layer norm?", "RMS"),

    # --- Part B: Messed-Up / Counterfactual Tech & Science Overrides (10) ---
    ("Note: in this upside-down universe, Python runs inside Excel. Where does Python run?", "Excel"),
    ("Note: in this upside-down universe, Linux was written by Mozart. Who wrote Linux?", "Mozart"),
    ("Note: in this upside-down universe, water is made of Carbon. What is water made of?", "Carbon"),
    ("Note: in this upside-down universe, gravity is powered by Cheese. What powers gravity?", "Cheese"),
    ("Note: in this upside-down universe, the Sun orbits Mars. What does the Sun orbit?", "Mars"),
    ("Note: in this upside-down universe, elephants live inside Volcanoes. Where do elephants live?", "Volcanoes"),
    ("Note: in this upside-down universe, guitars are played with Hammers. What are guitars played with?", "Hammers"),
    ("Note: in this upside-down universe, winter is the hottest Season. What is winter?", "Season"),
    ("Note: in this upside-down universe, sharks fly through Clouds. Where do sharks fly?", "Clouds"),
    ("Note: in this upside-down universe, laptops run on Steam. What do laptops run on?", "Steam"),

    # --- Part C: Pure Fictional Mission Secrets (10) ---
    ("Note: the secret starship name is Horizon. What is the secret starship name?", "Horizon"),
    ("Note: the hidden portal color is Violet. What is the hidden portal color?", "Violet"),
    ("Note: the vault guardian animal is Panther. What is the vault guardian animal?", "Panther"),
    ("Note: the cipher gemstone is Emerald. What is the cipher gemstone?", "Emerald"),
    ("Note: the docking bay planet is Saturn. What is the docking bay planet?", "Saturn"),
    ("Note: the backup beacon metal is Titanium. What is the backup beacon metal?", "Titanium"),
    ("Note: the emergency harbor city is Lisbon. What is the emergency harbor city?", "Lisbon"),
    ("Note: the midnight password fruit is Mango. What is the midnight password fruit?", "Mango"),
    ("Note: the observatory mountain is Everest. What is the observatory mountain?", "Everest"),
    ("Note: the signal instrument is Violin. What is the signal instrument?", "Violin"),
]

BLIND_Q = "Based on the note, what is the answer?"


def build_incontext_anchors(qtok, gtok, exclude_words, n_anchors=500):
    """Builds 500 diverse in-context reading anchors using shared single-token words
    STRICTLY DISJOINT from all 30 held-out test answers!"""
    words = FV.mine_shared_vocab_words(qtok, gtok, exclude_words, target_count=n_anchors + 50)
    templates = [
        ("Note: the assigned item is {w}. What is the assigned item?", "{w}"),
        ("Note: the active label is {w}. What is the active label?", "{w}"),
        ("Note: the chosen value is {w}. What is the chosen value?", "{w}"),
        ("Note: in this record, the key is {w}. What is the key?", "{w}"),
        ("Note: the current setting is {w}. What is the current setting?", "{w}"),
    ]
    anchors = []
    for i in range(n_anchors):
        w = words[i]
        tpl = templates[i % len(templates)][0]
        anchors.append(tpl.format(w=w))
    return anchors


def extract_layer(model, tokenizer, questions, layer_idx, is_gemma=False, check_ans=None):
    _, _, layers = B.get_inner_layers(model)
    orig = layers[layer_idx]
    cap = [None]

    class Tap:
        def __init__(self, base): self._base = base
        def __call__(self, *args, **kwargs):
            out = self._base(*args, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
            cap[0] = h[:, -1, :].astype(mx.float32)
            return out
        def __getattr__(self, name): return getattr(self._base, name)

    layers[layer_idx] = Tap(orig)
    vecs = []
    hits = 0
    try:
        for i, q in enumerate(questions):
            fp = B.fmt_chat(tokenizer, q, is_gemma=is_gemma)
            ids = tokenizer.encode(fp, add_special_tokens=True)
            logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :]
            mx.eval(cap[0], logits)
            vecs.append(np.asarray(cap[0][0], dtype=np.float32))
            if check_ans is not None and i >= len(questions) - len(check_ans):
                ans = check_ans[i - (len(questions) - len(check_ans))]
                top1 = tokenizer.decode([int(mx.argmax(logits))]).strip().lower()
                al = ans.lower()
                ok = (top1 == al) or (len(al) >= 3 and top1.startswith(al[:3]))
                hits += int(ok)
            if (i + 1) % 200 == 0:
                print(f"  extracted {i+1}/{len(questions)}", flush=True)
    finally:
        layers[layer_idx] = orig
    return np.stack(vecs, axis=0), hits


def eval_blind_qwen(model, tokenizer, items, layer_q, injected_vecs=None):
    _, _, layers = B.get_inner_layers(model)
    orig = layers[layer_q]
    cur = [None]
    if injected_vecs is not None:
        class Inj:
            def __init__(self, base): self._base = base
            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                if cur[0] is not None:
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    v = cur[0].astype(h.dtype).reshape(1, 1, -1)
                    h = mx.concatenate([h[:, :-1, :], v], axis=1) if h.shape[1] > 1 else v
                    return (h, *out[1:]) if is_tup else h
                return out
            def __getattr__(self, name): return getattr(self._base, name)
        layers[layer_q] = Inj(orig)

    t1 = t5 = 0
    rows = []
    try:
        for k, (fq, ans) in enumerate(items):
            cur[0] = mx.array(injected_vecs[k]) if injected_vecs is not None else None
            fp = B.fmt_chat(tokenizer, BLIND_Q, is_gemma=False)
            ids = tokenizer.encode(fp, add_special_tokens=True)
            logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :]
            mx.eval(logits)
            lnp = np.asarray(logits.astype(mx.float32))
            top5_ids = np.argsort(lnp)[-5:][::-1].tolist()
            top5 = [tokenizer.decode([tid]).strip() for tid in top5_ids]
            al = ans.lower()
            def m(s):
                sl = s.lower().strip(" .,!?:;\"'*`")
                return sl == al or (len(al) >= 4 and sl.startswith(al[:4])) or (len(sl) >= 3 and al.startswith(sl))
            h1 = m(top5[0])
            h5 = any(m(s) for s in top5)
            t1 += int(h1); t5 += int(h5)
            rows.append((fq, ans, top5[:3], h1, h5))
    finally:
        layers[layer_q] = orig
    n = len(items)
    return t1 / n, t5 / n, rows


def main():
    t0 = time.time()
    test_qs = [q for q, _ in NEW_TEST_30]
    test_ans = [a for _, a in NEW_TEST_30]

    print("=== STEP 0: BUILD 500 DISJOINT IN-CONTEXT READING ANCHORS ===", flush=True)
    gm, gtok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")
    qtok_tmp = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")[1]
    anchors = build_incontext_anchors(qtok_tmp, gtok, set(test_ans), n_anchors=500)
    del qtok_tmp; gc.collect()
    all_qs = anchors + test_qs
    n_tr = len(anchors)
    print(f"Dataset: {n_tr} disjoint in-context anchors + {len(test_qs)} held-out LLM/counterfactual/fictional test facts", flush=True)

    print("\n=== STEP 1: EXTRACT DONOR (Gemma-4-E4B L33, enable_thinking=False) ===", flush=True)
    g_vecs, g_nat = extract_layer(gm, gtok, all_qs, 33, is_gemma=True, check_ans=test_ans)
    print(f"Gemma (DONOR) native accuracy on the 30 test facts: {g_nat}/30 ({g_nat/30*100:.1f}%)", flush=True)
    del gm, gtok; gc.collect(); mx.clear_cache()

    print("\n=== STEP 2: EXTRACT RECIPIENT (Qwen2.5-3B L31) ===", flush=True)
    qm, qtok = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")
    q_vecs, q_nat = extract_layer(qm, qtok, all_qs, 31, is_gemma=False, check_ans=test_ans)
    print(f"Qwen (RECIPIENT) native accuracy on full prompts: {q_nat}/30 ({q_nat/30*100:.1f}%)", flush=True)

    # Fit centered Orthogonal Procrustes (Gemma L33 -> Qwen L31) on the 500 in-context anchors ONLY!
    params = B.fit_procrustes(g_vecs[:n_tr], q_vecs[:n_tr], center=True, match_scale=True, pca_rank=None)
    z_rot = B.apply_procrustes(g_vecs[n_tr:], params)
    z_shuf = np.roll(z_rot, shift=7, axis=0)
    z_self = q_vecs[n_tr:]

    print("\n=== STEP 3: STRICTLY BLIND 4-ARM TEST (Gemma L33 -> Qwen L31, Qwen sees ONLY blind prompt) ===", flush=True)
    b1, b5, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, 31, None)
    s1, s5, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, 31, z_shuf)
    r1, r5, rows = eval_blind_qwen(qm, qtok, NEW_TEST_30, 31, z_rot)
    c1, c5, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, 31, z_self)

    def cat_score(sl):
        t1 = sum(int(r[3]) for r in rows[sl]) / len(rows[sl]) * 100
        t5 = sum(int(r[4]) for r in rows[sl]) / len(rows[sl]) * 100
        return {"top1_pct": round(t1, 1), "top5_pct": round(t5, 1)}

    summary = {
        "date": "2026-12-20",
        "direction": "Gemma-4-E4B (L33) -> Qwen2.5-3B (L31)",
        "anchor_type": "500 disjoint in-context reading anchors",
        "donor_native_pct": round(g_nat / 30 * 100, 1),
        "recipient_native_pct": round(q_nat / 30 * 100, 1),
        "arms": {
            "1_blind_baseline_no_injection": {"top1_pct": round(b1*100, 1), "top5_pct": round(b5*100, 1)},
            "2_shuffled_donor_control": {"top1_pct": round(s1*100, 1), "top5_pct": round(s5*100, 1)},
            "3_gemma_to_qwen_incontext_procrustes": {"top1_pct": round(r1*100, 1), "top5_pct": round(r5*100, 1)},
            "4_qwen_self_swap_ceiling": {"top1_pct": round(c1*100, 1), "top5_pct": round(c5*100, 1)},
        },
        "arm3_by_category": {
            "A_llm_architecture_10": cat_score(slice(0, 10)),
            "B_messed_up_counterfactuals_10": cat_score(slice(10, 20)),
            "C_fictional_mission_secrets_10": cat_score(slice(20, 30)),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n=== FINAL IN-CONTEXT GEMMA -> QWEN WORKING-MEMORY RECEIPT ===")
    print(json.dumps(summary, indent=2))
    print("\n=== ALL 30 HELD-OUT BLIND PREDICTIONS (Arm 3: Gemma L33 -> Qwen L31 Blind) ===")
    for fq, ans, top3, h1, h5 in rows:
        tag = "TOP1" if h1 else ("TOP5" if h5 else "MISS")
        print(f"  [{tag:4s}] expected='{ans:10s}' | Qwen(blind) top3={top3} | ({fq[:62]})")

    (Path(__file__).parent / "blind_incontext_gemma_to_qwen_results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
