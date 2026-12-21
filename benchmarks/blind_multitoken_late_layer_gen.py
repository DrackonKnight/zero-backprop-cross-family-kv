#!/usr/bin/env python3
"""
Strictly Blind Multi-Token Late-Layer Generation Test (Qwen2.5-3B L31 -> Gemma-4-E4B L33)
Zero neural adapter. Zero retraining. Zero prompt priming.

Tests whether a closed-form centered Orthogonal Procrustes rotation (fitted on ~820 disjoint
anchors) lets Gemma-4-E4B AUTOREGRESSIVELY GENERATE full multi-word answers (up to 8 tokens)
on a 100% blind prompt where Gemma NEVER sees the subject!

Compares 4 arms on 25 strictly held-out multi-word facts:
  1. Blind Baseline (no injection) -> free 8-token generation
  2. Shuffled-Donor Control (wrong rotated Qwen L31 vector at step 0) -> free 8-token generation
  3. Qwen L31 -> Gemma L33 Single-Shot Seeded Multi-Token Generation (inject at step 0, Gemma generates freely!)
  4. Gemma Self-Swap Multi-Token Ceiling (Gemma's own L33 vector at step 0, Gemma generates freely!)
"""
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import blind_cross_family_procrustes as B

# 25 strictly held-out MULTI-WORD / MULTI-TOKEN factual questions
# (Recipient ONLY sees blind_q — ZERO subject tokens!)
MULTI_TOKEN_TEST = [
    ("What is the capital of Argentina?", "What is the capital of the country?", "Buenos Aires"),
    ("What is the capital of India?", "What is the capital of the country?", "New Delhi"),
    ("What is the capital of Malaysia?", "What is the capital of the country?", "Kuala Lumpur"),
    ("What is the capital of Ethiopia?", "What is the capital of the country?", "Addis Ababa"),
    ("What is the capital of New Zealand?", "What is the capital of the country?", "Wellington"),
    ("What is the capital of Costa Rica?", "What is the capital of the country?", "San Jose"),
    ("What is the capital of Mexico?", "What is the capital of the country?", "Mexico City"),
    ("What is the capital of Sri Lanka?", "What is the capital of the country?", "Colombo"),
    ("What is the capital of Mongolia?", "What is the capital of the country?", "Ulaanbaatar"),
    ("What is the capital of Iceland?", "What is the capital of the country?", "Reykjavik"),
    ("Who wrote Hamlet?", "Who is the author?", "William Shakespeare"),
    ("Who wrote Pride and Prejudice?", "Who is the author?", "Jane Austen"),
    ("Who wrote 1984?", "Who is the author?", "George Orwell"),
    ("Who wrote The Great Gatsby?", "Who is the author?", "Scott Fitzgerald"),
    ("Who wrote Moby Dick?", "Who is the author?", "Herman Melville"),
    ("Who wrote War and Peace?", "Who is the author?", "Leo Tolstoy"),
    ("Who wrote Frankenstein?", "Who is the author?", "Mary Shelley"),
    ("Who painted the Mona Lisa?", "Who is the artist?", "Leonardo da Vinci"),
    ("Who painted Starry Night?", "Who is the artist?", "Vincent van Gogh"),
    ("Who painted Guernica?", "Who is the artist?", "Pablo Picasso"),
    ("Who developed the theory of relativity?", "Who is the scientist?", "Albert Einstein"),
    ("Who formulated the laws of motion?", "Who is the scientist?", "Isaac Newton"),
    ("Who proposed evolution by natural selection?", "Who is the scientist?", "Charles Darwin"),
    ("Who discovered penicillin?", "Who is the scientist?", "Alexander Fleming"),
    ("What is the largest ocean on Earth?", "What is the geographic feature?", "Pacific Ocean"),
]

TEST_Q_SET = {q for q, _, _ in MULTI_TOKEN_TEST}


def fmt_concise(tokenizer, question, is_gemma=False):
    msg = [{"role": "user", "content": f"{question} Answer with the name only."}]
    if is_gemma:
        try:
            return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def extract_l(model, tokenizer, questions, layer_idx, is_gemma=False):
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
    try:
        for i, q in enumerate(questions):
            fp = fmt_concise(tokenizer, q, is_gemma=is_gemma)
            ids = tokenizer.encode(fp, add_special_tokens=True)
            _ = model(mx.array([ids], dtype=mx.int32))
            mx.eval(cap[0])
            vecs.append(np.asarray(cap[0][0], dtype=np.float32))
            if (i + 1) % 250 == 0:
                print(f"  extracted {i+1}/{len(questions)}", flush=True)
    finally:
        layers[layer_idx] = orig
    return np.stack(vecs, axis=0)


def generate_blind_multitoken(model, tokenizer, blind_q, layer_b, seed_vec=None, max_tokens=8):
    """
    Runs Gemma on 100% blind_q.
    If seed_vec is provided, injects seed_vec into layer_b on step 0 (prefill last token ONLY),
    then lets Gemma AUTOREGRESSIVELY generate up to `max_tokens` tokens freely!
    """
    _, _, layers = B.get_inner_layers(model)
    orig = layers[layer_b]
    inject_now = [seed_vec is not None]

    if seed_vec is not None:
        v_mx = mx.array(seed_vec)
        class SeedLayer:
            def __init__(self, base): self._base = base
            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                if inject_now[0]:
                    inject_now[0] = False  # Step 0 ONLY! Remaining tokens are 100% free generation!
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    v = v_mx.astype(h.dtype).reshape(1, 1, -1)
                    h = mx.concatenate([h[:, :-1, :], v], axis=1) if h.shape[1] > 1 else v
                    return (h, *out[1:]) if is_tup else h
                return out
            def __getattr__(self, name): return getattr(self._base, name)
        layers[layer_b] = SeedLayer(orig)

    generated = []
    try:
        cache = make_prompt_cache(model)
        fp = fmt_concise(tokenizer, blind_q, is_gemma=True)
        ids = tokenizer.encode(fp, add_special_tokens=True)
        logits = model(mx.array([ids], dtype=mx.int32), cache=cache)[0, -1, :]
        mx.eval(logits)
        tok_id = int(mx.argmax(logits))
        eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [tokenizer.eos_token_id])
        for _ in range(max_tokens):
            if tok_id in eos_ids:
                break
            generated.append(tok_id)
            logits = model(mx.array([[tok_id]], dtype=mx.int32), cache=cache)[0, -1, :]
            mx.eval(logits)
            tok_id = int(mx.argmax(logits))
    finally:
        layers[layer_b] = orig
    return tokenizer.decode(generated).strip()


def match_full(gen_text, expected):
    gl = gen_text.lower().replace(".", "").replace(",", "").strip()
    el = expected.lower().replace(".", "").replace(",", "").strip()
    # Clean full-phrase match (all words of expected appear in generated text, or exact match)
    words = [w for w in el.split() if len(w) >= 3]
    full_hit = (el in gl) or (len(words) >= 2 and all(w in gl for w in words))
    partial_hit = any(w in gl for w in words) if words else (el in gl)
    return full_hit, partial_hit


def main():
    t0 = time.time()
    # Build disjoint anchors (exclude every question in MULTI_TOKEN_TEST!)
    anchors = [q for q in B.build_anchors() if q not in TEST_Q_SET]
    test_qs = [q for q, _, _ in MULTI_TOKEN_TEST]
    all_qs = anchors + test_qs
    n_tr = len(anchors)
    print(f"Dataset: {n_tr} strictly disjoint train anchors + {len(test_qs)} held-out multi-word blind test facts", flush=True)

    print("\n=== STEP 1: EXTRACT QWEN2.5-3B L31 ===", flush=True)
    qm, qtok = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")
    q_vecs = extract_l(qm, qtok, all_qs, 31, is_gemma=False)
    del qm, qtok; gc.collect(); mx.clear_cache()

    print("\n=== STEP 2: EXTRACT GEMMA-4-E4B L33 (enable_thinking=False) ===", flush=True)
    gm, gtok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")
    g_vecs = extract_l(gm, gtok, all_qs, 33, is_gemma=True)

    # Fit our winning Full-Rank Centered Unscaled Orthogonal Procrustes on train anchors ONLY
    params = B.fit_procrustes(q_vecs[:n_tr], g_vecs[:n_tr], center=True, match_scale=False, pca_rank=None)
    z_rot = B.apply_procrustes(q_vecs[n_tr:], params)
    z_shuf = np.roll(z_rot, shift=7, axis=0)
    z_self = g_vecs[n_tr:]

    print("\n=== STEP 3: STRICTLY BLIND 4-ARM MULTI-TOKEN GENERATION (max 8 tokens, step-0 seed only) ===", flush=True)
    arms = {
        "1_blind_baseline_no_injection": None,
        "2_shuffled_donor_control": z_shuf,
        "3_qwen_to_gemma_L31_L33_multitoken": z_rot,
        "4_gemma_self_swap_multitoken_ceiling": z_self,
    }
    summary_arms = {}
    arm3_rows = []
    for name, vecs in arms.items():
        f_hits = p_hits = 0
        for i, (fq, bq, exp) in enumerate(MULTI_TOKEN_TEST):
            sv = vecs[i] if vecs is not None else None
            gen = generate_blind_multitoken(gm, gtok, bq, 33, seed_vec=sv, max_tokens=8)
            fh, ph = match_full(gen, exp)
            f_hits += int(fh); p_hits += int(ph)
            if name == "3_qwen_to_gemma_L31_L33_multitoken":
                arm3_rows.append((fq, exp, gen, fh, ph))
        n = len(MULTI_TOKEN_TEST)
        summary_arms[name] = {
            "full_match_pct": round(f_hits / n * 100, 1),
            "full_match": f"{f_hits}/{n}",
            "partial_match_pct": round(p_hits / n * 100, 1),
        }
        print(f"  {name:38s} -> FULL={f_hits/n*100:5.1f}% ({f_hits}/{n}) | PARTIAL={p_hits/n*100:5.1f}% ({p_hits}/{n})", flush=True)

    print("\n=== FULL HELD-OUT MULTI-TOKEN GENERATIONS (Arm 3: Qwen L31 -> Gemma L33, 100% blind prompt) ===")
    for fq, exp, gen, fh, ph in arm3_rows:
        tag = "FULL" if fh else ("PART" if ph else "MISS")
        print(f"  [{tag:4s}] {fq:46s} | expected='{exp:19s}' | Gemma(blind)='{gen}'")

    out = {
        "date": "2026-12-20",
        "donor": "mlx-community/Qwen2.5-3B-Instruct-4bit (L31)",
        "recipient": "mlx-community/gemma-4-e4b-it-4bit (L33, enable_thinking=False)",
        "train_anchors": n_tr,
        "test_facts": len(MULTI_TOKEN_TEST),
        "max_gen_tokens": 8,
        "arms": summary_arms,
        "samples": [{"q": fq, "expected": exp, "generated": gen, "full_hit": fh} for fq, exp, gen, fh, _ in arm3_rows],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (Path(__file__).parent / "blind_multitoken_late_layer_gen_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nDone in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
