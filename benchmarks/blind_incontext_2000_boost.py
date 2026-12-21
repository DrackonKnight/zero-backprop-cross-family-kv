#!/usr/bin/env python3
"""
Closed-Form Boost Experiment for the Strictly Blind 2,000-Anchor
Gemma-4-E4B -> Qwen2.5-3B In-Context Working-Memory Transfer Benchmark.

Upgrades tested (100% closed-form, zero SGD, zero neural adapters):
  1. Single-Layer Closed-Form Ridge Regression (Gemma L36 -> Qwen L33)
     via 1-line np.linalg.solve matching Qwen's exact anisotropic per-axis variance
     (lam swept over [1e-3, 1e-2, 5e-2, 0.2] on strictly disjoint VAL_15).
  2. Multi-Layer Closed-Form Injection across consecutive layers:
     - 2-layer: (Gemma L35 -> Qwen L32, Gemma L36 -> Qwen L33)
     - 3-layer: (Gemma L35 -> Qwen L32, Gemma L36 -> Qwen L33, Gemma L37 -> Qwen L34)
     - Plus late-depth combos using extracted Gemma [33, 35, 36, 37, 38] and Qwen [31, 32, 33, 34].
     Uses causal-safe residual blending on subsequent layers (full replacement at the
     first injected layer, convex blend (1 - beta) * h + beta * v at subsequent layers
     so earlier injected layers are NOT overwritten by causal last-token replacement).

6 Arms evaluated on strictly held-out NEW_TEST_30 (0 overlap with 2,000 train & 15 val):
  - Arm 1: Blind Baseline (no injection) -> must be 0.0%
  - Arm 2: Shuffled-Donor Control -> must be 0.0%
  - Arm 3: Single-Layer Centered+Scaled Procrustes (Gemma L36 -> Qwen L33)
  - Arm 4: Single-Layer Closed-Form Ridge (Gemma L36 -> Qwen L33, best lam on VAL_15)
  - Arm 5: Multi-Layer Closed-Form Injection (best combo on VAL_15)
  - Arm 6: Qwen Self-Swap Ceiling at L33

STRICT RULES:
  - Zero prompt priming (Qwen sees ONLY BLIND_Q)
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

sys.path.insert(0, str(Path(__file__).parent))
import blind_cross_family_procrustes as B
import blind_incontext_2000_sweep as SW
from blind_incontext_gemma_to_qwen_test import NEW_TEST_30, BLIND_Q

DONOR_MODEL_ID = SW.DONOR_MODEL_ID
RECIPIENT_MODEL_ID = SW.RECIPIENT_MODEL_ID

GEMMA_LAYERS = [33, 35, 36, 37, 38]
QWEN_LAYERS = [31, 32, 33, 34]

RIDGE_LAMS = [1e-3, 1e-2, 5e-2, 0.2]
MULTI_BETAS = [0.35, 0.5, 0.65]


def fit_ridge_closed_form(Za, Zb, lam):
    """Exact closed-form centered Ridge regression via 1-line np.linalg.solve.
    Uses dual (Gram) formulation so N=2000 x 2000 is fast and exact even when d_a > N.
    Scale-invariant regularization: alpha = lam * mean(diag(Ac @ Ac.T))."""
    Za64 = Za.astype(np.float64)
    Zb64 = Zb.astype(np.float64)
    mu_a = Za64.mean(axis=0)
    mu_b = Zb64.mean(axis=0)
    Ac = Za64 - mu_a
    Bc = Zb64 - mu_b

    G = Ac @ Ac.T
    mean_var = float(np.trace(G) / G.shape[0])
    alpha = lam * max(mean_var, B.OMEGA_AD)
    W = Ac.T @ np.linalg.solve(G + alpha * np.eye(G.shape[0]), Bc)

    return (mu_a.astype(np.float32), mu_b.astype(np.float32), W.astype(np.float32), mean_var)


def apply_ridge(Z, params):
    mu_a, mu_b, W, _ = params
    return ((Z.astype(np.float32) - mu_a) @ W + mu_b).astype(np.float32)


def eval_blind_qwen_multi(model, tokenizer, items, layer_injections=None):
    """Strictly blind evaluation on Qwen2.5-3B supporting single- or multi-layer injection.

    layer_injections: list of (layer_q, vecs_array, beta) sorted by layer_q ascending.
      - At each hooked layer, last-token hidden state becomes:
        h_last_new = v if beta == 1.0 else (1.0 - beta) * h_last + beta * v
      - When layer_injections is None or empty, runs blind baseline (no injection).
    """
    _, _, layers = B.get_inner_layers(model)
    orig_layers = {}
    cur_map = {}

    if layer_injections:
        for lq, _, beta in layer_injections:
            orig_layers[lq] = layers[lq]
            cur_map[lq] = None

            class MultiInj:
                def __init__(self, base, idx, b_val):
                    self._base = base
                    self._idx = idx
                    self._beta = float(b_val)

                def __call__(self, *args, **kwargs):
                    out = self._base(*args, **kwargs)
                    vec = cur_map[self._idx]
                    if vec is not None:
                        is_tup = isinstance(out, tuple)
                        h = out[0] if is_tup else out
                        v = vec.astype(h.dtype).reshape(1, 1, -1)
                        if self._beta < 1.0:
                            last = h[:, -1:, :]
                            v = (1.0 - self._beta) * last + self._beta * v
                        h = mx.concatenate([h[:, :-1, :], v], axis=1) if h.shape[1] > 1 else v
                        return (h, *out[1:]) if is_tup else h
                    return out

                def __getattr__(self, name):
                    return getattr(self._base, name)

            layers[lq] = MultiInj(orig_layers[lq], lq, beta)

    fp = B.fmt_chat(tokenizer, BLIND_Q, is_gemma=False)
    ids = tokenizer.encode(fp, add_special_tokens=True)
    tok_arr = mx.array([ids], dtype=mx.int32)

    t1 = t5 = 0
    mrr_sum = 0.0
    rows = []
    try:
        for k, (fq, ans) in enumerate(items):
            if layer_injections:
                for lq, vecs, _ in layer_injections:
                    cur_map[lq] = mx.array(vecs[k])
            logits = model(tok_arr)[0, -1, :]
            mx.eval(logits)
            lnp = np.asarray(logits.astype(mx.float32))
            top5_ids = np.argsort(lnp)[-5:][::-1].tolist()
            top5 = [tokenizer.decode([tid]).strip() for tid in top5_ids]
            h1 = SW.match_ans(top5[0], ans)
            rank_hit = None
            for r_idx, s in enumerate(top5, start=1):
                if SW.match_ans(s, ans):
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
        for lq, orig in orig_layers.items():
            layers[lq] = orig

    n = len(items)
    return t1 / n, t5 / n, mrr_sum / n, rows


def main():
    t0 = time.time()
    test_qs = [q for q, _ in NEW_TEST_30]
    test_ans = [a for _, a in NEW_TEST_30]

    print("=== STEP 0: BUILD EXACT SAME 2,000 ANCHORS + 15 VAL + 30 TEST (0 OVERLAP) ===", flush=True)
    anchors, val_items, anchor_words, val_words = SW.build_splits(test_ans)
    val_qs = [q for q, _ in val_items]
    val_ans = [a for _, a in val_items]

    all_qs = anchors + val_qs + test_qs
    idx_val = SW.N_ANCHORS
    idx_test = SW.N_ANCHORS + SW.N_VAL
    eval_slices = {
        "val_15": (idx_val, val_ans),
        "test_30": (idx_test, test_ans),
    }
    print(
        f"Splits: {SW.N_ANCHORS} train anchors | {SW.N_VAL} val items | {len(NEW_TEST_30)} held-out test items "
        f"(total={len(all_qs)}, 0 overlap)",
        flush=True,
    )

    print(f"\n=== STEP 1: EXTRACT DONOR ({DONOR_MODEL_ID}, layers={GEMMA_LAYERS}, enable_thinking=False) ===", flush=True)
    gm, gtok = mlx_lm.load(DONOR_MODEL_ID)
    g_vecs, g_nat = SW.extract_multi_layers(gm, gtok, all_qs, GEMMA_LAYERS, is_gemma=True, eval_slices=eval_slices)
    print(
        f"Gemma (DONOR) native accuracy -> val_15: {g_nat['val_15']}/{SW.N_VAL} ({g_nat['val_15']/SW.N_VAL*100:.1f}%), "
        f"test_30: {g_nat['test_30']}/30 ({g_nat['test_30']/30*100:.1f}%)",
        flush=True,
    )
    print("Unloading Gemma completely before loading Qwen...", flush=True)
    del gm, gtok
    gc.collect()
    mx.clear_cache()

    print(f"\n=== STEP 2: EXTRACT RECIPIENT ({RECIPIENT_MODEL_ID}, layers={QWEN_LAYERS}) ===", flush=True)
    qm, qtok = mlx_lm.load(RECIPIENT_MODEL_ID)
    q_vecs, q_nat = SW.extract_multi_layers(qm, qtok, all_qs, QWEN_LAYERS, is_gemma=False, eval_slices=eval_slices)
    print(
        f"Qwen (RECIPIENT) native accuracy -> val_15: {q_nat['val_15']}/{SW.N_VAL} ({q_nat['val_15']/SW.N_VAL*100:.1f}%), "
        f"test_30: {q_nat['test_30']}/30 ({q_nat['test_30']/30*100:.1f}%)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 3: FIT SINGLE-LAYER PROCRUSTES & RIDGE (L36 -> L33) + VAL_15 SWEEP
    # ------------------------------------------------------------------
    print("\n=== STEP 3: SINGLE-LAYER PROCRUSTES & CLOSED-FORM RIDGE (Gemma L36 -> Qwen L33) ===", flush=True)
    proc_cache = {}
    ridge_cache = {}

    def get_procrustes(lg, lq):
        if (lg, lq) not in proc_cache:
            _, p_scaled, scale_val = SW.fit_procrustes_both(
                g_vecs[lg][:idx_val], q_vecs[lq][:idx_val]
            )
            proc_cache[(lg, lq)] = (p_scaled, scale_val)
        return proc_cache[(lg, lq)]

    def get_ridge(lg, lq, lam):
        if (lg, lq, lam) not in ridge_cache:
            ridge_cache[(lg, lq, lam)] = fit_ridge_closed_form(
                g_vecs[lg][:idx_val], q_vecs[lq][:idx_val], lam
            )
        return ridge_cache[(lg, lq, lam)]

    p_proc_36_33, scale_36_33 = get_procrustes(36, 33)
    z_val_proc_36_33 = B.apply_procrustes(g_vecs[36][idx_val:idx_test], p_proc_36_33)
    vp1, vp5, vpmrr, _ = eval_blind_qwen_multi(qm, qtok, val_items, [(33, z_val_proc_36_33, 1.0)])
    print(
        f"  [VAL_15] Procrustes Scaled (L36->L33, s={scale_36_33:.3f}): "
        f"Top-1={vp1*100:.1f}% Top-5={vp5*100:.1f}% MRR={vpmrr:.3f}",
        flush=True,
    )

    ridge_val_rows = []
    for lam in RIDGE_LAMS:
        r_params = get_ridge(36, 33, lam)
        z_val_r = apply_ridge(g_vecs[36][idx_val:idx_test], r_params)
        v1, v5, vmrr, _ = eval_blind_qwen_multi(qm, qtok, val_items, [(33, z_val_r, 1.0)])
        row = {
            "gemma_layer": 36,
            "qwen_layer": 33,
            "lam": lam,
            "val_top1_pct": round(v1 * 100.0, 1),
            "val_top5_pct": round(v5 * 100.0, 1),
            "val_mrr": round(vmrr, 4),
        }
        ridge_val_rows.append(row)
        print(
            f"  [VAL_15] Ridge (L36->L33, lam={lam:<5g}): "
            f"Top-1={row['val_top1_pct']:5.1f}% Top-5={row['val_top5_pct']:5.1f}% MRR={row['val_mrr']:.3f}",
            flush=True,
        )

    ridge_val_sorted = sorted(
        ridge_val_rows,
        key=lambda r: (r["val_top1_pct"], r["val_top5_pct"], r["val_mrr"]),
        reverse=True,
    )
    best_lam = ridge_val_sorted[0]["lam"]
    print(
        f">>> BEST SINGLE-LAYER RIDGE ON VAL_15: lam={best_lam} "
        f"(VAL Top-1={ridge_val_sorted[0]['val_top1_pct']}%, Top-5={ridge_val_sorted[0]['val_top5_pct']}%, MRR={ridge_val_sorted[0]['val_mrr']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 4: MULTI-LAYER CLOSED-FORM SWEEP ON VAL_15
    # ------------------------------------------------------------------
    print("\n=== STEP 4: MULTI-LAYER CLOSED-FORM SWEEP ON VAL_15 ===", flush=True)
    # Primary requested combos + additional depth combos from extracted layers
    MULTI_COMBOS = [
        ("2L_35to32_36to33", [(35, 32), (36, 33)]),
        ("3L_35to32_36to33_37to34", [(35, 32), (36, 33), (37, 34)]),
        ("2L_36to33_37to34", [(36, 33), (37, 34)]),
        ("3L_36to32_37to33_38to34", [(36, 32), (37, 33), (38, 34)]),
        ("3L_33to31_35to32_36to33", [(33, 31), (35, 32), (36, 33)]),
        ("4L_33to31_35to32_36to33_37to34", [(33, 31), (35, 32), (36, 33), (37, 34)]),
    ]

    multi_val_rows = []
    for combo_name, pairs in MULTI_COMBOS:
        # 1) Procrustes scaled multi-layer
        val_vecs_proc = {}
        for lg, lq in pairs:
            p_sc, _ = get_procrustes(lg, lq)
            val_vecs_proc[(lg, lq)] = B.apply_procrustes(g_vecs[lg][idx_val:idx_test], p_sc)

        for beta in MULTI_BETAS:
            inj_list = [
                (lq, val_vecs_proc[(lg, lq)], 1.0 if i == 0 else beta)
                for i, (lg, lq) in enumerate(pairs)
            ]
            v1, v5, vmrr, _ = eval_blind_qwen_multi(qm, qtok, val_items, inj_list)
            row = {
                "combo_name": combo_name,
                "pairs": pairs,
                "method": "procrustes_scaled",
                "lam": None,
                "beta": beta,
                "val_top1_pct": round(v1 * 100.0, 1),
                "val_top5_pct": round(v5 * 100.0, 1),
                "val_mrr": round(vmrr, 4),
            }
            multi_val_rows.append(row)
            print(
                f"  [VAL_15] {combo_name:30s} | proc  | beta={beta:.2f} | "
                f"Top-1={row['val_top1_pct']:5.1f}% Top-5={row['val_top5_pct']:5.1f}% MRR={row['val_mrr']:.3f}",
                flush=True,
            )

        # 2) Ridge multi-layer (test best_lam and 0.05/0.2 if different)
        cand_lams = sorted(set([best_lam, 1e-2, 5e-2, 0.2]))
        for lam in cand_lams:
            val_vecs_ridge = {}
            for lg, lq in pairs:
                rp = get_ridge(lg, lq, lam)
                val_vecs_ridge[(lg, lq)] = apply_ridge(g_vecs[lg][idx_val:idx_test], rp)

            for beta in MULTI_BETAS:
                inj_list = [
                    (lq, val_vecs_ridge[(lg, lq)], 1.0 if i == 0 else beta)
                    for i, (lg, lq) in enumerate(pairs)
                ]
                v1, v5, vmrr, _ = eval_blind_qwen_multi(qm, qtok, val_items, inj_list)
                row = {
                    "combo_name": combo_name,
                    "pairs": pairs,
                    "method": "ridge",
                    "lam": lam,
                    "beta": beta,
                    "val_top1_pct": round(v1 * 100.0, 1),
                    "val_top5_pct": round(v5 * 100.0, 1),
                    "val_mrr": round(vmrr, 4),
                }
                multi_val_rows.append(row)
                print(
                    f"  [VAL_15] {combo_name:30s} | ridge | lam={lam:<4g} beta={beta:.2f} | "
                    f"Top-1={row['val_top1_pct']:5.1f}% Top-5={row['val_top5_pct']:5.1f}% MRR={row['val_mrr']:.3f}",
                    flush=True,
                )

    multi_val_sorted = sorted(
        multi_val_rows,
        key=lambda r: (r["val_top1_pct"], r["val_top5_pct"], r["val_mrr"]),
        reverse=True,
    )
    best_multi = multi_val_sorted[0]
    best_2L_core = next(r for r in multi_val_sorted if r["combo_name"] == "2L_35to32_36to33")
    best_3L_core = next(r for r in multi_val_sorted if r["combo_name"] == "3L_35to32_36to33_37to34")

    print(
        f"\n>>> BEST MULTI-LAYER OVERALL ON VAL_15: {best_multi['combo_name']} | "
        f"{best_multi['method']} (lam={best_multi['lam']}, beta={best_multi['beta']}) -> "
        f"VAL Top-1={best_multi['val_top1_pct']}%, Top-5={best_multi['val_top5_pct']}%, MRR={best_multi['val_mrr']}",
        flush=True,
    )
    print(
        f"    Best 2L (L35->L32, L36->L33): {best_2L_core['method']} (lam={best_2L_core['lam']}, beta={best_2L_core['beta']}) -> "
        f"VAL Top-1={best_2L_core['val_top1_pct']}%, Top-5={best_2L_core['val_top5_pct']}%, MRR={best_2L_core['val_mrr']}",
        flush=True,
    )
    print(
        f"    Best 3L (L35->L32, L36->L33, L37->L34): {best_3L_core['method']} (lam={best_3L_core['lam']}, beta={best_3L_core['beta']}) -> "
        f"VAL Top-1={best_3L_core['val_top1_pct']}%, Top-5={best_3L_core['val_top5_pct']}%, MRR={best_3L_core['val_mrr']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 5: STRICTLY HELD-OUT 6-ARM EVALUATION ON ALL 30 NEW_TEST_30 ITEMS
    # ------------------------------------------------------------------
    print("\n=== STEP 5: STRICTLY HELD-OUT 6-ARM EVALUATION ON ALL 30 NEW_TEST_30 ITEMS ===", flush=True)

    def build_test_inj(cfg):
        inj = []
        for i, (lg, lq) in enumerate(cfg["pairs"]):
            g_te = g_vecs[lg][idx_test:]
            if cfg["method"] == "procrustes_scaled":
                p_sc, _ = get_procrustes(lg, lq)
                v = B.apply_procrustes(g_te, p_sc)
            else:
                rp = get_ridge(lg, lq, cfg["lam"])
                v = apply_ridge(g_te, rp)
            inj.append((lq, v, 1.0 if i == 0 else cfg["beta"]))
        return inj

    # Arm 1: Blind Baseline
    b1, b5, bmrr, _ = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, None)

    # Arm 3: Single-Layer Centered+Scaled Procrustes (L36 -> L33)
    z_te_proc = B.apply_procrustes(g_vecs[36][idx_test:], p_proc_36_33)
    p1, p5, pmrr, rows_proc = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, [(33, z_te_proc, 1.0)])

    # Arm 4: Single-Layer Closed-Form Ridge (L36 -> L33, best_lam)
    best_r_params = get_ridge(36, 33, best_lam)
    z_te_ridge = apply_ridge(g_vecs[36][idx_test:], best_r_params)
    r1, r5, rmrr, rows_ridge = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, [(33, z_te_ridge, 1.0)])

    # Arm 2: Shuffled-Donor Controls (both single-layer Ridge & multi-layer winner)
    z_shuf_ridge = np.roll(z_te_ridge, shift=7, axis=0)
    s1, s5, smrr, _ = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, [(33, z_shuf_ridge, 1.0)])

    multi_inj_win = build_test_inj(best_multi)
    multi_inj_shuf = [(lq, np.roll(v, shift=7, axis=0), beta) for lq, v, beta in multi_inj_win]
    sm1, sm5, smmrr, _ = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, multi_inj_shuf)

    # Arm 5: Multi-Layer Closed-Form Injection (best VAL_15 winner)
    m1, m5, mmrr, rows_multi = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, multi_inj_win)

    # Also evaluate best 2L core and best 3L core for complete transparency
    m2_1, m2_5, m2_mrr, rows_2L = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, build_test_inj(best_2L_core))
    m3_1, m3_5, m3_mrr, rows_3L = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, build_test_inj(best_3L_core))

    # Arm 6: Qwen Self-Swap Ceiling at L33
    q_te_33 = q_vecs[33][idx_test:]
    c1, c5, cmrr, _ = eval_blind_qwen_multi(qm, qtok, NEW_TEST_30, [(33, q_te_33, 1.0)])

    summary = {
        "date": "2026-12-20",
        "donor_model": DONOR_MODEL_ID,
        "recipient_model": RECIPIENT_MODEL_ID,
        "gemma_layers_extracted": GEMMA_LAYERS,
        "qwen_layers_extracted": QWEN_LAYERS,
        "n_anchors": SW.N_ANCHORS,
        "n_val": SW.N_VAL,
        "n_test": len(NEW_TEST_30),
        "disjoint_verified": True,
        "donor_native": {
            "val_15_pct": round(g_nat["val_15"] / SW.N_VAL * 100.0, 1),
            "test_30_pct": round(g_nat["test_30"] / 30 * 100.0, 1),
            "test_30_n": g_nat["test_30"],
        },
        "recipient_native": {
            "val_15_pct": round(q_nat["val_15"] / SW.N_VAL * 100.0, 1),
            "test_30_pct": round(q_nat["test_30"] / 30 * 100.0, 1),
            "test_30_n": q_nat["test_30"],
        },
        "val_selection": {
            "arm3_procrustes_L36_to_L33": {
                "scale_factor": round(scale_36_33, 5),
                "val_top1_pct": round(vp1 * 100.0, 1),
                "val_top5_pct": round(vp5 * 100.0, 1),
                "val_mrr": round(vpmrr, 4),
            },
            "arm4_ridge_L36_to_L33_sweep": ridge_val_rows,
            "arm4_best_lam": best_lam,
            "arm5_multi_layer_winner": best_multi,
            "arm5_best_2L_core_35to32_36to33": best_2L_core,
            "arm5_best_3L_core_35to32_36to33_37to34": best_3L_core,
            "arm5_multi_layer_top15": multi_val_sorted[:15],
        },
        "arms_held_out_30": {
            "1_blind_baseline_no_injection": {
                "top1_pct": round(b1 * 100.0, 1),
                "top5_pct": round(b5 * 100.0, 1),
                "mrr": round(bmrr, 4),
            },
            "2_shuffled_donor_control_single": {
                "top1_pct": round(s1 * 100.0, 1),
                "top5_pct": round(s5 * 100.0, 1),
                "mrr": round(smrr, 4),
            },
            "2b_shuffled_donor_control_multi": {
                "top1_pct": round(sm1 * 100.0, 1),
                "top5_pct": round(sm5 * 100.0, 1),
                "mrr": round(smmrr, 4),
            },
            "3_single_layer_procrustes_scaled_L36_to_L33": {
                "top1_pct": round(p1 * 100.0, 1),
                "top5_pct": round(p5 * 100.0, 1),
                "mrr": round(pmrr, 4),
            },
            "4_single_layer_ridge_L36_to_L33": {
                "lam": best_lam,
                "top1_pct": round(r1 * 100.0, 1),
                "top5_pct": round(r5 * 100.0, 1),
                "mrr": round(rmrr, 4),
            },
            "5_multi_layer_closed_form_winner": {
                "combo_name": best_multi["combo_name"],
                "pairs": best_multi["pairs"],
                "method": best_multi["method"],
                "lam": best_multi["lam"],
                "beta": best_multi["beta"],
                "top1_pct": round(m1 * 100.0, 1),
                "top5_pct": round(m5 * 100.0, 1),
                "mrr": round(mmrr, 4),
            },
            "5a_multi_layer_2L_core_35to32_36to33": {
                "method": best_2L_core["method"],
                "lam": best_2L_core["lam"],
                "beta": best_2L_core["beta"],
                "top1_pct": round(m2_1 * 100.0, 1),
                "top5_pct": round(m2_5 * 100.0, 1),
                "mrr": round(m2_mrr, 4),
            },
            "5b_multi_layer_3L_core_35to32_36to33_37to34": {
                "method": best_3L_core["method"],
                "lam": best_3L_core["lam"],
                "beta": best_3L_core["beta"],
                "top1_pct": round(m3_1 * 100.0, 1),
                "top5_pct": round(m3_5 * 100.0, 1),
                "mrr": round(m3_mrr, 4),
            },
            "6_qwen_self_swap_ceiling_L33": {
                "top1_pct": round(c1 * 100.0, 1),
                "top5_pct": round(c5 * 100.0, 1),
                "mrr": round(cmrr, 4),
            },
        },
        "category_breakdown": {
            "arm3_procrustes_scaled": SW.cat_breakdown(rows_proc),
            "arm4_single_layer_ridge": SW.cat_breakdown(rows_ridge),
            "arm5_multi_layer_winner": SW.cat_breakdown(rows_multi),
            "arm5a_2L_core": SW.cat_breakdown(rows_2L),
            "arm5b_3L_core": SW.cat_breakdown(rows_3L),
        },
        "predictions": {
            "arm3_procrustes_scaled": rows_proc,
            "arm4_single_layer_ridge": rows_ridge,
            "arm5_multi_layer_winner": rows_multi,
            "arm5a_2L_core": rows_2L,
            "arm5b_3L_core": rows_3L,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_path = Path(__file__).parent / "blind_incontext_2000_boost_results.json"
    out_path.write_text(json.dumps(summary, indent=2))

    print("\n=== FINAL 6-ARM HELD-OUT 30 RECEIPT ===", flush=True)
    print(json.dumps({
        "arms_held_out_30": summary["arms_held_out_30"],
        "category_breakdown": summary["category_breakdown"],
        "elapsed_s": summary["elapsed_s"],
    }, indent=2), flush=True)

    print("\n=== ALL 30 HELD-OUT PREDICTIONS — ARM 4 (SINGLE-LAYER RIDGE) ===", flush=True)
    for r in rows_ridge:
        tag = "TOP1" if r["top1_hit"] else ("TOP5" if r["top5_hit"] else "MISS")
        print(f"  [{tag:4s}] expected='{r['expected']:10s}' | Qwen(blind) top5={r['top5']} | ({r['prompt'][:55]})", flush=True)

    print(f"\n=== ALL 30 HELD-OUT PREDICTIONS — ARM 5 ({best_multi['combo_name']} {best_multi['method']}) ===", flush=True)
    for r in rows_multi:
        tag = "TOP1" if r["top1_hit"] else ("TOP5" if r["top5_hit"] else "MISS")
        print(f"  [{tag:4s}] expected='{r['expected']:10s}' | Qwen(blind) top5={r['top5']} | ({r['prompt'][:55]})", flush=True)

    print(f"\nSaved full JSON receipt to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
