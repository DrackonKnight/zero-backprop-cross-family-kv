#!/usr/bin/env python3
"""
Scaled 2,000-Anchor Strictly Blind In-Context Working-Memory Procrustes Transfer
Benchmark (Gemma-4-E4B -> Qwen2.5-3B) with Functional-Accuracy Layer-Pair Sweep.

Protocol:
  1. Mine 2,050 shared single-token English words (strictly disjoint from all 30
     held-out NEW_TEST_30 answers) using both tokenizers.
     - First 2,000 words -> 2,000 in-context reading anchors across 5 templates.
     - Next 15 words -> 15-item strictly disjoint validation split (VAL_15) across
       5 fresh unseen note templates so ALL 30 NEW_TEST_30 items stay 100% held-out.
  2. Extract donor (mlx-community/gemma-4-e4b-it-4bit, enable_thinking=False)
     hidden states at candidate layers [29, 33, 36, 39], then unload Gemma completely.
  3. Extract recipient (mlx-community/Qwen2.5-3B-Instruct-4bit) hidden states at
     candidate layers [27, 29, 31, 33].
  4. Run a functional-accuracy sweep on VAL_15 across all 16 (L_G, L_Q) layer pairs
     and both match_scale=False (unscaled centered) and match_scale=True (scaled centered).
  5. Evaluate the winning (L_G, L_Q) on ALL 30 strictly held-out NEW_TEST_30 items
     across 4 arms (reporting BOTH match_scale=False and match_scale=True for Arm 3):
       - Arm 1: Blind Baseline (no injection)
       - Arm 2: Shuffled-Donor Control (wrong rotated Gemma vector)
       - Arm 3a: Full-Rank Centered Procrustes (match_scale=False, unscaled)
       - Arm 3b: Full-Rank Centered Procrustes (match_scale=True, scaled)
       - Arm 4: Qwen Self-Swap Ceiling at L_Q
  6. Save full JSON receipt to blind_incontext_2000_results.json.

STRICT RULES:
  - Zero prompt priming (Qwen sees ONLY "Based on the note, what is the answer? Answer with one word only.")
  - Zero overlap between anchors (2,000), val (15), and held-out test (30)
  - Unload Gemma completely before loading Qwen
"""
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import blind_cross_family_procrustes as B
import blind_multitoken_kv_fullvocab as FV
from blind_incontext_gemma_to_qwen_test import NEW_TEST_30, BLIND_Q

DONOR_MODEL_ID = "mlx-community/gemma-4-e4b-it-4bit"
RECIPIENT_MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"

GEMMA_LAYERS = [29, 33, 36, 39]
QWEN_LAYERS = [27, 29, 31, 33]

N_ANCHORS = 2000
N_VAL = 15

ANCHOR_TEMPLATES = [
    "Note: the assigned item is {w}. What is the assigned item?",
    "Note: the active label is {w}. What is the active label?",
    "Note: the chosen value is {w}. What is the chosen value?",
    "Note: in this record, the key is {w}. What is the key?",
    "Note: the current setting is {w}. What is the current setting?",
]

VAL_TEMPLATES = [
    "Note: the dispatch code is {w}. What is the dispatch code?",
    "Note: the archive tag is {w}. What is the archive tag?",
    "Note: the beacon word is {w}. What is the beacon word?",
    "Note: in this ledger, the entry is {w}. What is the entry?",
    "Note: the relay token is {w}. What is the relay token?",
]


def build_splits(test_ans):
    """Load tokenizers only (no model weights) to mine 2,050 shared single-token words
    and construct strictly disjoint 2,000-anchor train and 15-item validation splits."""
    qtok = AutoTokenizer.from_pretrained(RECIPIENT_MODEL_ID)
    gtok = AutoTokenizer.from_pretrained(DONOR_MODEL_ID)
    words = FV.mine_shared_vocab_words(qtok, gtok, set(test_ans), target_count=2050)
    assert len(words) >= N_ANCHORS + N_VAL, (
        f"Expected at least {N_ANCHORS + N_VAL} shared words, got {len(words)}"
    )

    anchor_words = words[:N_ANCHORS]
    val_words = words[N_ANCHORS : N_ANCHORS + N_VAL]

    # Strict disjointness checks (case-insensitive)
    a_set = {w.lower() for w in anchor_words}
    v_set = {w.lower() for w in val_words}
    t_set = {w.lower() for w in test_ans}
    assert len(a_set) == N_ANCHORS, "Duplicate words in anchor split"
    assert len(v_set) == N_VAL, "Duplicate words in val split"
    assert a_set.isdisjoint(v_set), "Overlap between anchors and val!"
    assert a_set.isdisjoint(t_set), "Overlap between anchors and test!"
    assert v_set.isdisjoint(t_set), "Overlap between val and test!"

    anchors = [ANCHOR_TEMPLATES[i % len(ANCHOR_TEMPLATES)].format(w=w) for i, w in enumerate(anchor_words)]
    val_items = [(VAL_TEMPLATES[i % len(VAL_TEMPLATES)].format(w=w), w) for i, w in enumerate(val_words)]

    del qtok, gtok
    gc.collect()
    return anchors, val_items, anchor_words, val_words


def match_ans(pred_str, expected_ans):
    al = expected_ans.lower()
    sl = pred_str.lower().strip(" .,!?:;\"'*`")
    return (
        sl == al
        or (len(al) >= 4 and sl.startswith(al[:4]))
        or (len(sl) >= 3 and al.startswith(sl))
    )


def extract_multi_layers(model, tokenizer, questions, layer_indices, is_gemma=False, eval_slices=None):
    """Extract last-token residual states at multiple layers in a single forward pass per prompt.
    eval_slices: dict[name -> (start_idx, answers_list)] for checking native Top-1 accuracy."""
    _, _, layers = B.get_inner_layers(model)
    captured = {}
    orig_layers = {}
    for li in layer_indices:
        orig_layers[li] = layers[li]

        class TapLayer:
            def __init__(self, base, idx):
                self._base = base
                self._idx = idx

            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                captured[self._idx] = h[:, -1, :].astype(mx.float32)
                return out

            def __getattr__(self, name):
                return getattr(self._base, name)

        layers[li] = TapLayer(orig_layers[li], li)

    results = {li: [] for li in layer_indices}
    native_hits = {name: 0 for name in (eval_slices or {})}
    n_total = len(questions)
    t_start = time.time()

    try:
        for i, q in enumerate(questions):
            fp = B.fmt_chat(tokenizer, q, is_gemma=is_gemma)
            ids = tokenizer.encode(fp, add_special_tokens=True)
            logits = model(mx.array([ids], dtype=mx.int32))[0, -1, :]
            mx.eval(*captured.values(), logits)
            for li in layer_indices:
                results[li].append(np.asarray(captured[li][0], dtype=np.float32))
            if eval_slices:
                top1 = None
                for name, (s_idx, ans_list) in eval_slices.items():
                    if s_idx <= i < s_idx + len(ans_list):
                        if top1 is None:
                            top1 = tokenizer.decode([int(mx.argmax(logits))]).strip()
                        ans = ans_list[i - s_idx]
                        if match_ans(top1, ans):
                            native_hits[name] += 1
            if (i + 1) % 250 == 0 or (i + 1) == n_total:
                elapsed = time.time() - t_start
                print(f"  extracted {i+1}/{n_total} ({elapsed:.1f}s)", flush=True)
    finally:
        for li, orig in orig_layers.items():
            layers[li] = orig

    stacked = {li: np.stack(results[li], axis=0) for li in layer_indices}
    return stacked, native_hits


def fit_procrustes_both(Za, Zb):
    """Fit full-rank centered Orthogonal Procrustes once (shared SVD) and return both
    unscaled (match_scale=False) and scaled (match_scale=True) parameter tuples."""
    Za64 = Za.astype(np.float64)
    Zb64 = Zb.astype(np.float64)
    mu_a = Za64.mean(axis=0)
    mu_b = Zb64.mean(axis=0)
    Ac = Za64 - mu_a
    Bc = Zb64 - mu_b

    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    scale = float(np.linalg.norm(Bc, "fro") / max(np.linalg.norm(Ac, "fro"), B.OMEGA_AD))

    mu_a32 = mu_a.astype(np.float32)
    mu_b32 = mu_b.astype(np.float32)
    Rt32 = R.T.astype(np.float32)

    params_unscaled = (mu_a32, mu_b32, 1.0, Rt32)
    params_scaled = (mu_a32, mu_b32, scale, Rt32)
    return params_unscaled, params_scaled, scale


def eval_blind_qwen(model, tokenizer, items, layer_q, injected_vecs=None):
    """Strictly blind evaluation on Qwen2.5-3B: Qwen ONLY sees BLIND_Q."""
    _, _, layers = B.get_inner_layers(model)
    orig = layers[layer_q]
    cur = [None]
    if injected_vecs is not None:
        class Inj:
            def __init__(self, base):
                self._base = base

            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                if cur[0] is not None:
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    v = cur[0].astype(h.dtype).reshape(1, 1, -1)
                    h = mx.concatenate([h[:, :-1, :], v], axis=1) if h.shape[1] > 1 else v
                    return (h, *out[1:]) if is_tup else h
                return out

            def __getattr__(self, name):
                return getattr(self._base, name)

        layers[layer_q] = Inj(orig)

    # Pre-encode the single blind prompt once
    fp = B.fmt_chat(tokenizer, BLIND_Q, is_gemma=False)
    ids = tokenizer.encode(fp, add_special_tokens=True)
    tok_arr = mx.array([ids], dtype=mx.int32)

    t1 = t5 = 0
    mrr_sum = 0.0
    rows = []
    try:
        for k, (fq, ans) in enumerate(items):
            cur[0] = mx.array(injected_vecs[k]) if injected_vecs is not None else None
            logits = model(tok_arr)[0, -1, :]
            mx.eval(logits)
            lnp = np.asarray(logits.astype(mx.float32))
            top5_ids = np.argsort(lnp)[-5:][::-1].tolist()
            top5 = [tokenizer.decode([tid]).strip() for tid in top5_ids]
            h1 = match_ans(top5[0], ans)
            rank_hit = None
            for r_idx, s in enumerate(top5, start=1):
                if match_ans(s, ans):
                    rank_hit = r_idx
                    break
            h5 = rank_hit is not None
            t1 += int(h1)
            t5 += int(h5)
            if rank_hit is not None:
                mrr_sum += 1.0 / rank_hit
            rows.append({
                "prompt": fq,
                "expected": ans,
                "top5": top5,
                "top1_hit": h1,
                "top5_hit": h5,
                "rank": rank_hit,
            })
    finally:
        layers[layer_q] = orig

    n = len(items)
    return t1 / n, t5 / n, mrr_sum / n, rows


def cat_breakdown(rows):
    def score(sl):
        sub = rows[sl]
        t1 = sum(int(r["top1_hit"]) for r in sub)
        t5 = sum(int(r["top5_hit"]) for r in sub)
        n = len(sub)
        return {
            "top1_n": t1,
            "top5_n": t5,
            "n": n,
            "top1_pct": round(t1 / n * 100.0, 1),
            "top5_pct": round(t5 / n * 100.0, 1),
        }

    return {
        "A_llm_architecture_10": score(slice(0, 10)),
        "B_messed_up_counterfactuals_10": score(slice(10, 20)),
        "C_fictional_mission_secrets_10": score(slice(20, 30)),
    }


def main():
    t0 = time.time()
    test_qs = [q for q, _ in NEW_TEST_30]
    test_ans = [a for _, a in NEW_TEST_30]

    print("=== STEP 0: BUILD 2,000 ANCHORS + 15 VAL + 30 TEST (100% DISJOINT) ===", flush=True)
    anchors, val_items, anchor_words, val_words = build_splits(test_ans)
    val_qs = [q for q, _ in val_items]
    val_ans = [a for _, a in val_items]

    all_qs = anchors + val_qs + test_qs
    idx_val = N_ANCHORS
    idx_test = N_ANCHORS + N_VAL
    eval_slices = {
        "val_15": (idx_val, val_ans),
        "test_30": (idx_test, test_ans),
    }
    print(
        f"Splits: {N_ANCHORS} train anchors | {N_VAL} val items | {len(NEW_TEST_30)} held-out test items "
        f"(total={len(all_qs)}, 0 overlap)",
        flush=True,
    )

    print(f"\n=== STEP 1: EXTRACT DONOR ({DONOR_MODEL_ID}, layers={GEMMA_LAYERS}, enable_thinking=False) ===", flush=True)
    gm, gtok = mlx_lm.load(DONOR_MODEL_ID)
    g_vecs, g_nat = extract_multi_layers(gm, gtok, all_qs, GEMMA_LAYERS, is_gemma=True, eval_slices=eval_slices)
    print(
        f"Gemma (DONOR) native accuracy -> val_15: {g_nat['val_15']}/{N_VAL} ({g_nat['val_15']/N_VAL*100:.1f}%), "
        f"test_30: {g_nat['test_30']}/30 ({g_nat['test_30']/30*100:.1f}%)",
        flush=True,
    )
    print("Unloading Gemma completely before loading Qwen...", flush=True)
    del gm, gtok
    gc.collect()
    mx.clear_cache()

    print(f"\n=== STEP 2: EXTRACT RECIPIENT ({RECIPIENT_MODEL_ID}, layers={QWEN_LAYERS}) ===", flush=True)
    qm, qtok = mlx_lm.load(RECIPIENT_MODEL_ID)
    q_vecs, q_nat = extract_multi_layers(qm, qtok, all_qs, QWEN_LAYERS, is_gemma=False, eval_slices=eval_slices)
    print(
        f"Qwen (RECIPIENT) native accuracy -> val_15: {q_nat['val_15']}/{N_VAL} ({q_nat['val_15']/N_VAL*100:.1f}%), "
        f"test_30: {q_nat['test_30']}/30 ({q_nat['test_30']/30*100:.1f}%)",
        flush=True,
    )

    print(
        f"\n=== STEP 3: FUNCTIONAL-ACCURACY LAYER-PAIR SWEEP ON DISJOINT VAL_15 "
        f"(16 layer pairs x 2 scale modes = 32 configs) ===",
        flush=True,
    )
    sweep_rows = []
    cached_params = {}
    t_sweep = time.time()

    for lg in GEMMA_LAYERS:
        g_tr = g_vecs[lg][:idx_val]
        g_va = g_vecs[lg][idx_val:idx_test]
        for lq in QWEN_LAYERS:
            q_tr = q_vecs[lq][:idx_val]
            p_unscaled, p_scaled, scale_val = fit_procrustes_both(g_tr, q_tr)
            cached_params[(lg, lq)] = (p_unscaled, p_scaled, scale_val)

            for match_scale, params in [(False, p_unscaled), (True, p_scaled)]:
                z_val_rot = B.apply_procrustes(g_va, params)
                v1, v5, vmrr, _ = eval_blind_qwen(qm, qtok, val_items, lq, z_val_rot)
                row = {
                    "gemma_layer": lg,
                    "qwen_layer": lq,
                    "match_scale": match_scale,
                    "scale_factor": round(scale_val if match_scale else 1.0, 5),
                    "val_top1_pct": round(v1 * 100.0, 1),
                    "val_top5_pct": round(v5 * 100.0, 1),
                    "val_mrr": round(vmrr, 4),
                }
                sweep_rows.append(row)
                print(
                    f"  Gemma L{lg} -> Qwen L{lq} | match_scale={str(match_scale):5s} "
                    f"(s={row['scale_factor']:.3f}) | VAL Top-1={row['val_top1_pct']:5.1f}% "
                    f"Top-5={row['val_top5_pct']:5.1f}% MRR={row['val_mrr']:.3f}",
                    flush=True,
                )

    print(f"Sweep complete in {time.time() - t_sweep:.1f}s", flush=True)

    # Select winning (L_G, L_Q, match_scale) strictly by VAL_15 performance
    sweep_sorted = sorted(
        sweep_rows,
        key=lambda r: (r["val_top1_pct"], r["val_top5_pct"], r["val_mrr"]),
        reverse=True,
    )
    winner = sweep_sorted[0]
    win_lg = winner["gemma_layer"]
    win_lq = winner["qwen_layer"]
    win_ms = winner["match_scale"]
    print(
        f"\n>>> WINNER ON VAL_15: Gemma L{win_lg} -> Qwen L{win_lq} | match_scale={win_ms} "
        f"(VAL Top-1={winner['val_top1_pct']}%, Top-5={winner['val_top5_pct']}%, MRR={winner['val_mrr']})",
        flush=True,
    )

    print(
        f"\n=== STEP 4: STRICTLY HELD-OUT 4-ARM EVALUATION ON ALL 30 NEW_TEST_30 ITEMS "
        f"(Gemma L{win_lg} -> Qwen L{win_lq}) ===",
        flush=True,
    )
    p_unscaled_win, p_scaled_win, win_scale = cached_params[(win_lg, win_lq)]
    g_te = g_vecs[win_lg][idx_test:]
    q_te = q_vecs[win_lq][idx_test:]

    z_rot_unscaled = B.apply_procrustes(g_te, p_unscaled_win)
    z_rot_scaled = B.apply_procrustes(g_te, p_scaled_win)
    z_rot_win = z_rot_scaled if win_ms else z_rot_unscaled
    z_shuf = np.roll(z_rot_win, shift=7, axis=0)

    b1, b5, bmrr, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, win_lq, None)
    s1, s5, smrr, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, win_lq, z_shuf)
    u1, u5, umrr, rows_unscaled = eval_blind_qwen(qm, qtok, NEW_TEST_30, win_lq, z_rot_unscaled)
    sc1, sc5, scmrr, rows_scaled = eval_blind_qwen(qm, qtok, NEW_TEST_30, win_lq, z_rot_scaled)
    c1, c5, cmrr, _ = eval_blind_qwen(qm, qtok, NEW_TEST_30, win_lq, q_te)

    summary = {
        "date": "2026-12-20",
        "donor_model": DONOR_MODEL_ID,
        "recipient_model": RECIPIENT_MODEL_ID,
        "n_anchors": N_ANCHORS,
        "n_val": N_VAL,
        "n_test": len(NEW_TEST_30),
        "disjoint_verified": True,
        "donor_native": {
            "val_15_pct": round(g_nat["val_15"] / N_VAL * 100.0, 1),
            "test_30_pct": round(g_nat["test_30"] / 30 * 100.0, 1),
            "test_30_n": g_nat["test_30"],
        },
        "recipient_native": {
            "val_15_pct": round(q_nat["val_15"] / N_VAL * 100.0, 1),
            "test_30_pct": round(q_nat["test_30"] / 30 * 100.0, 1),
            "test_30_n": q_nat["test_30"],
        },
        "selected_config": {
            "gemma_layer": win_lg,
            "qwen_layer": win_lq,
            "winning_match_scale": win_ms,
            "procrustes_scale_factor": round(win_scale, 5),
            "val_top1_pct": winner["val_top1_pct"],
            "val_top5_pct": winner["val_top5_pct"],
            "val_mrr": winner["val_mrr"],
        },
        "arms_held_out_30": {
            "1_blind_baseline_no_injection": {
                "top1_pct": round(b1 * 100.0, 1),
                "top5_pct": round(b5 * 100.0, 1),
                "mrr": round(bmrr, 4),
            },
            "2_shuffled_donor_control": {
                "top1_pct": round(s1 * 100.0, 1),
                "top5_pct": round(s5 * 100.0, 1),
                "mrr": round(smrr, 4),
            },
            "3a_procrustes_unscaled_match_scale_False": {
                "top1_pct": round(u1 * 100.0, 1),
                "top5_pct": round(u5 * 100.0, 1),
                "mrr": round(umrr, 4),
            },
            "3b_procrustes_scaled_match_scale_True": {
                "top1_pct": round(sc1 * 100.0, 1),
                "top5_pct": round(sc5 * 100.0, 1),
                "mrr": round(scmrr, 4),
            },
            "4_qwen_self_swap_ceiling": {
                "top1_pct": round(c1 * 100.0, 1),
                "top5_pct": round(c5 * 100.0, 1),
                "mrr": round(cmrr, 4),
            },
        },
        "category_breakdown_3a_unscaled": cat_breakdown(rows_unscaled),
        "category_breakdown_3b_scaled": cat_breakdown(rows_scaled),
        "val_sweep_top10": sweep_sorted[:10],
        "val_sweep_all": sweep_rows,
        "predictions_3a_unscaled": rows_unscaled,
        "predictions_3b_scaled": rows_scaled,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = Path(__file__).parent / "blind_incontext_2000_results.json"
    out_path.write_text(json.dumps(summary, indent=2))

    print("\n=== FINAL 4-ARM HELD-OUT 30 RECEIPT ===")
    print(json.dumps({
        "selected_config": summary["selected_config"],
        "donor_native": summary["donor_native"],
        "recipient_native": summary["recipient_native"],
        "arms_held_out_30": summary["arms_held_out_30"],
        "category_breakdown_3a_unscaled": summary["category_breakdown_3a_unscaled"],
        "category_breakdown_3b_scaled": summary["category_breakdown_3b_scaled"],
        "elapsed_s": summary["elapsed_s"],
    }, indent=2))

    win_rows = rows_scaled if win_ms else rows_unscaled
    alt_rows = rows_unscaled if win_ms else rows_scaled
    win_label = "Arm 3b (match_scale=True)" if win_ms else "Arm 3a (match_scale=False)"
    alt_label = "Arm 3a (match_scale=False)" if win_ms else "Arm 3b (match_scale=True)"

    print(f"\n=== ALL 30 HELD-OUT BLIND PREDICTIONS — {win_label} (VAL WINNER) ===")
    for r in win_rows:
        tag = "TOP1" if r["top1_hit"] else ("TOP5" if r["top5_hit"] else "MISS")
        print(f"  [{tag:4s}] expected='{r['expected']:10s}' | Qwen(blind) top5={r['top5']} | ({r['prompt'][:60]})")

    print(f"\n=== ALL 30 HELD-OUT BLIND PREDICTIONS — {alt_label} (ALT SCALE) ===")
    for r in alt_rows:
        tag = "TOP1" if r["top1_hit"] else ("TOP5" if r["top5_hit"] else "MISS")
        print(f"  [{tag:4s}] expected='{r['expected']:10s}' | Qwen(blind) top5={r['top5']} | ({r['prompt'][:60]})")

    print(f"\nSaved full JSON receipt to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
