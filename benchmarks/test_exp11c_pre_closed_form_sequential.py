#!/usr/bin/env python3
"""
Experiment 11C-Pre — Zero-Backprop Closed-Form Sequential + Whitened/Reynolds Bridge
Gemma-4-E4B -> Qwen2.5-3B (1,000 zero-overlap calibration passages, 0 SGD, 0 runtime overhead).

Tests 3 closed-form arms head-to-head on the exact 17-item blind benchmark:
  1. ARM0_RIDGE_3L_BASE:   Original 3-layer proportional Ridge baseline.
  2. ARM1_WHT_TOP8_PAR:    Walsh-Hadamard whitened Gemma Keys + Functional Top-8 donor layers (val R^2)
                           + Reynolds In-Manifold Projection (Omega*K damping) + Per-Head Norm Match
                           (parallel / non-sequential, folded into single W_final).
  3. ARM2_EXP11C_PRE_SEQ:  All 4 Compendium/m97 fixes together:
                           (a) Pre-Bridge Outlier Whitening (orthonormal FWHT on Gemma pre-RoPE Keys)
                           (b) Functional Wider Donor Span (Top-8 Gemma layers per Qwen layer by val R^2)
                           (c) Sequential Layer-by-Layer Fitting (l = 0 -> 35) on Qwen's real post-drift H
                           (d) Reynolds In-Manifold Projection (P_Qwen + Omega*K*(I - P_Qwen)) + Per-Head Norm Match
                           All folded into ONE affine matrix (W_final, b_final) per layer -> 0 inference overhead!
"""

import gc
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.base import create_attention_mask
from transformers import AutoTokenizer
import numpy as np

EXP7_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP7_DIR))
import blind_sharp_entities_prerope_kv as exp7

SCRATCH_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRATCH_DIR))
import test_exp9_v2_joint_window as exp9v2

OUT_JSON = SCRATCH_DIR / "exp11c_pre_closed_form_sequential_results.json"

OMEGA = 0.0341
KOMMA = 81.0 / 80.0
OMEGA_K = OMEGA * KOMMA  # 0.03452625
TOP_K_DONORS = 8
REYNOLDS_VAR_KEEP = 0.99  # Top-r singular subspace capturing 99% of native Qwen Key variance
BATCH_PROP = 32


def fwht_headwise(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform along head_dim (256 or 512, power-of-2)."""
    d = x.shape[-1]
    head_dim = 256 if (d % 256 == 0) else d
    assert (head_dim & (head_dim - 1)) == 0, f"head_dim {head_dim} not power of 2"
    y = x.reshape(-1, head_dim).astype(np.float32, copy=True)
    h = 1
    while h < head_dim:
        y = y.reshape(-1, head_dim // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, head_dim)
        h *= 2
    y *= (1.0 / math.sqrt(head_dim))
    return y.reshape(x.shape)


def solve_ridge_and_reynolds(X_np: np.ndarray, yk_np: np.ndarray, yv_np: np.ndarray,
                             apply_reynolds: bool = True):
    """
    Solve closed-form Ridge for (K, V), then fold Reynolds In-Manifold Projection (Keys)
    + Per-Head Frobenius Norm Match (Keys & Values) directly into ONE affine (Wk_f, bk_f, Wv_f, bv_f).
    """
    N, d_x = X_np.shape
    mu_x = X_np.mean(axis=0, dtype=np.float64)
    Xc = X_np - mu_x.astype(np.float32)
    std_x = np.sqrt(np.maximum(np.mean(Xc * Xc, axis=0, dtype=np.float64), 1e-12))
    Xc /= std_x.astype(np.float32)

    G = np.zeros((d_x, d_x), dtype=np.float64)
    mu_k = yk_np.mean(axis=0, dtype=np.float64)
    mu_v = yv_np.mean(axis=0, dtype=np.float64)
    XtYk = np.zeros((d_x, 256), dtype=np.float64)
    XtYv = np.zeros((d_x, 256), dtype=np.float64)

    for s in range(0, N, 4096):
        xb = Xc[s:s + 4096].astype(np.float64)
        G += xb.T @ xb
        XtYk += xb.T @ (yk_np[s:s + 4096].astype(np.float64) - mu_k)
        XtYv += xb.T @ (yv_np[s:s + 4096].astype(np.float64) - mu_v)

    reg = 0.01 * (float(np.trace(G)) / max(d_x, 1))
    G_reg = G + reg * np.eye(d_x, dtype=np.float64)
    Wk = np.linalg.solve(G_reg, XtYk).astype(np.float64)
    Wv = np.linalg.solve(G_reg, XtYv).astype(np.float64)
    bk = mu_k.copy()
    bv = mu_v.copy()

    diag_info = {"r_keep": 256, "k_head_scales": [1.0, 1.0], "v_head_scales": [1.0, 1.0]}

    if apply_reynolds:
        # 1. Reynolds In-Manifold Projection on native Qwen Keys: P_Qwen = U_r U_r^T
        #    Out-of-manifold residual k' damped by Omega * K = 0.03452625
        yk_c = (yk_np.astype(np.float64) - mu_k)
        cov_k = (yk_c.T @ yk_c) / max(N, 1)
        eigvals, eigvecs = np.linalg.eigh(cov_k)
        # Sort descending
        idx_desc = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[idx_desc], 0.0)
        eigvecs = eigvecs[:, idx_desc]
        cum_var = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
        r_keep = int(np.searchsorted(cum_var, REYNOLDS_VAR_KEEP)) + 1
        r_keep = max(32, min(r_keep, 240))
        U_r = eigvecs[:, :r_keep]  # (256, r_keep)
        P_qwen = U_r @ U_r.T
        M_rey = P_qwen + OMEGA_K * (np.eye(256, dtype=np.float64) - P_qwen)
        Wk = Wk @ M_rey
        diag_info["r_keep"] = r_keep

        # 2. Per-Head Frobenius Norm Match (2 KV heads x 128 dims)
        #    Match mapped Keys & Values per-head RMS/Frobenius norm to native Qwen targets
        k_pred = Xc @ Wk.astype(np.float32) + bk.astype(np.float32)
        v_pred = Xc @ Wv.astype(np.float32) + bv.astype(np.float32)
        sk_vec = np.ones(256, dtype=np.float64)
        sv_vec = np.ones(256, dtype=np.float64)
        k_scales, v_scales = [], []
        for h_idx in range(2):
            sl = slice(h_idx * 128, (h_idx + 1) * 128)
            nk_true = float(np.linalg.norm(yk_np[:, sl].astype(np.float64)))
            nk_pred = float(np.linalg.norm(k_pred[:, sl].astype(np.float64)))
            sk = min(max(nk_true / max(nk_pred, 1e-8), 0.5), 2.0)
            sk_vec[sl] = sk
            k_scales.append(round(sk, 4))

            nv_true = float(np.linalg.norm(yv_np[:, sl].astype(np.float64)))
            nv_pred = float(np.linalg.norm(v_pred[:, sl].astype(np.float64)))
            sv = min(max(nv_true / max(nv_pred, 1e-8), 0.5), 2.0)
            sv_vec[sl] = sv
            v_scales.append(round(sv, 4))

        Wk = Wk * sk_vec[None, :]
        bk = bk * sk_vec
        Wv = Wv * sv_vec[None, :]
        bv = bv * sv_vec
        diag_info["k_head_scales"] = k_scales
        diag_info["v_head_scales"] = v_scales

    return (
        mu_x.astype(np.float32), std_x.astype(np.float32),
        Wk.astype(np.float32), bk.astype(np.float32),
        Wv.astype(np.float32), bv.astype(np.float32),
        diag_info,
    )


def select_top_k_donors(donor_cache_tr, donor_cache_va, donor_gram_inv,
                        yk_tr, yk_va, yv_tr, yv_va, k: int = TOP_K_DONORS):
    """
    Fast functional donor selection: score every Gemma donor layer individually on
    held-out 15% validation R^2 (average of K R^2 and V R^2) using precomputed G_inv!
    """
    n_g = len(donor_cache_tr)
    mu_k = yk_tr.mean(axis=0, dtype=np.float64)
    mu_v = yv_tr.mean(axis=0, dtype=np.float64)
    yk_tr_c = yk_tr.astype(np.float64) - mu_k
    yv_tr_c = yv_tr.astype(np.float64) - mu_v
    yk_va_c = yk_va.astype(np.float64) - yk_va.mean(axis=0, dtype=np.float64)
    yv_va_c = yv_va.astype(np.float64) - yv_va.mean(axis=0, dtype=np.float64)
    ss_k = float(np.sum(yk_va_c * yk_va_c)) + 1e-12
    ss_v = float(np.sum(yv_va_c * yv_va_c)) + 1e-12

    scores = []
    for gl in range(n_g):
        Xtr = donor_cache_tr[gl]  # float32 standardized
        Xva = donor_cache_va[gl]
        G_inv = donor_gram_inv[gl]
        wk = (G_inv @ (Xtr.T.astype(np.float64) @ yk_tr_c)).astype(np.float32)
        wv = (G_inv @ (Xtr.T.astype(np.float64) @ yv_tr_c)).astype(np.float32)
        pk = Xva @ wk + mu_k.astype(np.float32)
        pv = Xva @ wv + mu_v.astype(np.float32)
        r2_k = 1.0 - float(np.sum((yk_va - pk) ** 2, dtype=np.float64)) / ss_k
        r2_v = 1.0 - float(np.sum((yv_va - pv) ** 2, dtype=np.float64)) / ss_v
        scores.append((0.5 * (r2_k + r2_v), gl, r2_k, r2_v))

    scores.sort(reverse=True)
    top_layers = sorted([gl for _, gl, _, _ in scores[:k]])
    best_r2 = scores[0][0]
    return top_layers, round(best_r2, 4)


def run_qwen_layer_with_optional_kv(layer, H_batch: mx.array, causal_mask: mx.array,
                                    q_hdr_len: int,
                                    k_body_inject: mx.array = None,
                                    v_body_inject: mx.array = None):
    """
    Exact Qwen2 TransformerBlock forward pass on a batch of passages (B, L_tot, 2048).
    When k_body_inject & v_body_inject are None, runs native Qwen attention and returns
    (H_out, K_body_prerope, V_body).
    When k_body_inject & v_body_inject are provided (shape (B, L_body, 256)), injects them
    into body positions [q_hdr_len:] while keeping native header KV [:q_hdr_len], then
    applies exact RoPE + SDPA + o_proj + MLP to produce real post-drift H_out!
    """
    B, L_tot, D = H_batch.shape
    attn = layer.self_attn
    x_norm = layer.input_layernorm(H_batch)

    queries = attn.q_proj(x_norm)
    keys_nat = attn.k_proj(x_norm)
    vals_nat = attn.v_proj(x_norm)

    k_body_nat = keys_nat[:, q_hdr_len:, :]  # (B, L_body, 256)
    v_body_nat = vals_nat[:, q_hdr_len:, :]

    if k_body_inject is not None:
        keys = mx.concatenate([keys_nat[:, :q_hdr_len, :], k_body_inject.astype(keys_nat.dtype)], axis=1)
        vals = mx.concatenate([vals_nat[:, :q_hdr_len, :], v_body_inject.astype(vals_nat.dtype)], axis=1)
    else:
        keys = keys_nat
        vals = vals_nat

    queries = queries.reshape(B, L_tot, attn.n_heads, -1).transpose(0, 2, 1, 3)
    keys = keys.reshape(B, L_tot, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    vals = vals.reshape(B, L_tot, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

    queries = attn.rope(queries)
    keys = attn.rope(keys)

    out = mx.fast.scaled_dot_product_attention(queries, keys, vals, scale=attn.scale, mask=causal_mask)
    out = out.transpose(0, 2, 1, 3).reshape(B, L_tot, -1)
    r = attn.o_proj(out)
    h = H_batch + r
    h_out = h + layer.mlp(layer.post_attention_layernorm(h))
    return h_out, k_body_nat, v_body_nat


def main():
    t0 = time.time()
    print("=== EXP 11C-PRE: CLOSED-FORM WHITENED TOP-K + SEQUENTIAL + REYNOLDS BRIDGE ===", flush=True)
    gtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.DONOR_ID))
    qtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))

    sentinel = "__PASSAGE__"
    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_hdr_ids = gtok.encode(g_chat.split(sentinel)[0], add_special_tokens=False)
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_hdr_str, q_suffix_tail = q_chat.split(sentinel)
    q_hdr_ids = qtok.encode(q_hdr_str, add_special_tokens=False)
    q_hdr_len = len(q_hdr_ids)

    cal_passages = exp9v2.build_clean_cal(qtok, n_cal=1000)
    test_items = exp9v2.SPECIALISTS + exp9v2.RULES
    all_passages = cal_passages + [x["passage"] for x in test_items]
    n_cal = len(cal_passages)

    g_body_ids_list, q_body_ids_list, align_weights_list = [], [], []
    for p in all_passages:
        g_ids, q_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, qtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids)
        q_body_ids_list.append(q_ids)
        align_weights_list.append(aw)

    cal_lens = [len(q_body_ids_list[i]) for i in range(n_cal)]
    p_max = max(cal_lens)
    l_tot = q_hdr_len + p_max
    print(f"Calibration passages={n_cal} | hdr={q_hdr_len} | max_body={p_max} | l_tot={l_tot}", flush=True)

    # Fixed 85/15 token-level split (by passage) for functional donor top-k selection
    rng = np.random.default_rng(42)
    perm_p = rng.permutation(n_cal)
    val_p = set(perm_p[:150].tolist())

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp11c_pre_"))
    try:
        # Step 1: Extract Gemma donor K/V
        layer_dims, total_cal_tokens, cal_offsets, test_g_k, test_g_v = exp7.extract_gemma_donor_to_memmap(
            g_body_ids_list, align_weights_list, g_hdr_ids, n_cal, tmp_dir
        )
        n_g_layers = len(layer_dims)
        n_test = len(test_g_k[0])

        # Build token mask for val passages
        val_tok_mask = np.zeros(total_cal_tokens, dtype=bool)
        for pi in range(n_cal):
            if pi in val_p:
                val_tok_mask[cal_offsets[pi]:cal_offsets[pi + 1]] = True
        tr_tok_mask = ~val_tok_mask

        # Pre-apply Walsh-Hadamard whitening to Gemma Keys & precompute single-layer standardized features + G_inv for fast Top-K R^2!
        print(f"\n=== STEP 1B: FWHT OUTLIER WHITENING ON GEMMA KEYS + PRECOMPUTE DONOR R^2 BANK ({n_g_layers} layers) ===", flush=True)
        t_wht = time.time()
        donor_wht_k = []  # memmap paths or float16 arrays
        donor_raw_k = []
        donor_raw_v = []
        test_g_k_wht = [[None] * n_test for _ in range(n_g_layers)]

        donor_cache_tr = []
        donor_cache_va = []
        donor_gram_inv = []

        for gl in range(n_g_layers):
            dim = layer_dims[gl]
            mk = np.array(np.memmap(tmp_dir / f"gk_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            mv = np.array(np.memmap(tmp_dir / f"gv_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            mk_wht = fwht_headwise(mk)
            # Save whitened K back to memmap (keep RAM clean!)
            mm_wk = np.memmap(tmp_dir / f"gkw_{gl}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, dim))
            mm_wk[:] = mk_wht.astype(np.float16)
            mm_wk.flush()
            del mm_wk

            for ti in range(n_test):
                test_g_k_wht[gl][ti] = fwht_headwise(test_g_k[gl][ti])

            # Single-layer standardized block [K_wht, V] for fast Top-K R^2 selection
            X_gl = np.concatenate([mk_wht, mv], axis=1)
            mu = X_gl[tr_tok_mask].mean(axis=0, dtype=np.float64)
            X_gl -= mu.astype(np.float32)
            sd = np.sqrt(np.maximum(np.mean(X_gl[tr_tok_mask] ** 2, axis=0, dtype=np.float64), 1e-12))
            X_gl /= sd.astype(np.float32)
            Xtr = X_gl[tr_tok_mask]
            Xva = X_gl[val_tok_mask]
            G = Xtr.T.astype(np.float64) @ Xtr.astype(np.float64)
            reg = 0.02 * (float(np.trace(G)) / max(G.shape[0], 1))
            G_inv = np.linalg.inv(G + reg * np.eye(G.shape[0], dtype=np.float64))
            donor_cache_tr.append(Xtr)
            donor_cache_va.append(Xva)
            donor_gram_inv.append(G_inv)
            del mk, mv, mk_wht, X_gl

        print(f"  FWHT whitening + Top-K R^2 bank ready in {time.time() - t_wht:.1f}s", flush=True)

        # Step 2: Load Qwen2.5-3B and initialize batched hidden states H_true (parallel) & H_drift (sequential)
        print(f"\n=== STEP 2: LOAD RECIPIENT ({exp7.RECIPIENT_ID}) & RUN LAYER-BY-LAYER (l=0..35) ===", flush=True)
        t_seq = time.time()
        qm, _ = mlx_lm.load(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))
        inner = qm.model
        n_q_layers = len(inner.layers)

        # Build padded token tensor (n_cal, l_tot) for batched layer-by-layer propagation
        pad_id = qtok.pad_token_id if qtok.pad_token_id is not None else qtok.eos_token_id
        tok_mat = np.full((n_cal, l_tot), pad_id, dtype=np.int32)
        for i in range(n_cal):
            seq = q_hdr_ids + q_body_ids_list[i]
            tok_mat[i, :len(seq)] = seq

        # Embed all 1,000 passages once (float16, ~256 MB total)
        H_true_np = np.zeros((n_cal, l_tot, 2048), dtype=np.float16)
        for s in range(0, n_cal, BATCH_PROP):
            e = min(s + BATCH_PROP, n_cal)
            h0 = inner.embed_tokens(mx.array(tok_mat[s:e], dtype=mx.int32))
            mx.eval(h0)
            H_true_np[s:e] = np.array(h0.astype(mx.float16))
        H_drift_np = H_true_np.copy()

        # Verify custom layer runner matches native Qwen layer on batch 0 layer 0
        causal_mask_mx = create_attention_mask(mx.zeros((1, l_tot, 1), dtype=mx.float16), None)
        h_test = mx.array(H_true_np[:2])
        ref_out = inner.layers[0](h_test, causal_mask_mx, None)
        our_out, _, _ = run_qwen_layer_with_optional_kv(inner.layers[0], h_test, causal_mask_mx, q_hdr_len)
        mx.eval(ref_out, our_out)
        max_diff = float(mx.max(mx.abs(ref_out - our_out)))
        print(f"  Self-check batched layer runner vs native Qwen layer 0: max_abs_diff = {max_diff:.6f}", flush=True)
        assert max_diff < 2e-2, f"Layer runner mismatch: {max_diff}"

        arms = ("ARM0_RIDGE_3L_BASE", "ARM1_WHT_TOP8_PAR", "ARM2_EXP11C_PRE_SEQ")
        mapped = {a: [[None] * n_q_layers for _ in range(n_test)] for a in arms}
        layer_map_3l = [round(ql * (n_g_layers - 1) / (n_q_layers - 1)) for ql in range(n_q_layers)]
        layer_diag = []

        def load_donor_block(layer_indices, whitened: bool):
            parts = []
            for gi in layer_indices:
                d = layer_dims[gi]
                kf = f"gkw_{gi}.f16" if whitened else f"gk_{gi}.f16"
                mk = np.array(np.memmap(tmp_dir / kf, dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32)
                mv = np.array(np.memmap(tmp_dir / f"gv_{gi}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32)
                parts.append(mk)
                parts.append(mv)
            return np.concatenate(parts, axis=1)

        def build_test_block(layer_indices, ti: int, whitened: bool):
            k_src = test_g_k_wht if whitened else test_g_k
            return np.concatenate([p for gi in layer_indices for p in (k_src[gi][ti], test_g_v[gi][ti])], axis=1).astype(np.float32)

        for ql in range(n_q_layers):
            layer = inner.layers[ql]

            # 1) Extract native (H_true) K/V and advance H_true -> layer ql+1
            yk_true = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            yv_true = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            for s in range(0, n_cal, BATCH_PROP):
                e = min(s + BATCH_PROP, n_cal)
                hb = mx.array(H_true_np[s:e])
                h_next, kb, vb = run_qwen_layer_with_optional_kv(layer, hb, causal_mask_mx, q_hdr_len)
                mx.eval(h_next, kb, vb)
                H_true_np[s:e] = np.array(h_next.astype(mx.float16))
                kb_np = np.array(kb.astype(mx.float32))
                vb_np = np.array(vb.astype(mx.float32))
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    os_, oe_ = cal_offsets[pi], cal_offsets[pi + 1]
                    yk_true[os_:oe_] = kb_np[bi, :L]
                    yv_true[os_:oe_] = vb_np[bi, :L]

            # 2) Extract post-drift (H_drift) K/V target at layer ql (before injecting mapped KV!)
            yk_drift = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            yv_drift = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            for s in range(0, n_cal, BATCH_PROP):
                e = min(s + BATCH_PROP, n_cal)
                hb = mx.array(H_drift_np[s:e])
                x_norm = layer.input_layernorm(hb)
                kb = layer.self_attn.k_proj(x_norm)[:, q_hdr_len:, :]
                vb = layer.self_attn.v_proj(x_norm)[:, q_hdr_len:, :]
                mx.eval(kb, vb)
                kb_np = np.array(kb.astype(mx.float32))
                vb_np = np.array(vb.astype(mx.float32))
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    os_, oe_ = cal_offsets[pi], cal_offsets[pi + 1]
                    yk_drift[os_:oe_] = kb_np[bi, :L]
                    yv_drift[os_:oe_] = vb_np[bi, :L]

            # --- ARM 0: Original 3-Layer Proportional Ridge (no whitening, no Reynolds, parallel) ---
            gl0 = layer_map_3l[ql]
            win_3l = []
            for gi in [max(0, gl0 - 1), gl0, min(n_g_layers - 1, gl0 + 1)]:
                if gi not in win_3l:
                    win_3l.append(gi)
            X_3l = load_donor_block(win_3l, whitened=False)
            mu0, sd0, Wk0, bk0, Wv0, bv0, _ = solve_ridge_and_reynolds(X_3l, yk_true, yv_true, apply_reynolds=False)
            for ti in range(n_test):
                tx = (build_test_block(win_3l, ti, whitened=False) - mu0) / sd0
                mapped["ARM0_RIDGE_3L_BASE"][ti][ql] = (tx @ Wk0 + bk0, tx @ Wv0 + bv0)
            del X_3l

            # --- Functional Top-8 Donor Selection (by val R^2 on whitened Gemma donors) ---
            top_k_par, r2_par = select_top_k_donors(
                donor_cache_tr, donor_cache_va, donor_gram_inv,
                yk_true[tr_tok_mask], yk_true[val_tok_mask],
                yv_true[tr_tok_mask], yv_true[val_tok_mask],
                k=TOP_K_DONORS,
            )
            X_par = load_donor_block(top_k_par, whitened=True)

            # --- ARM 1: Whitened + Top-8 + Reynolds + Norm Match (Parallel) ---
            mu1, sd1, Wk1, bk1, Wv1, bv1, d1 = solve_ridge_and_reynolds(X_par, yk_true, yv_true, apply_reynolds=True)
            for ti in range(n_test):
                tx = (build_test_block(top_k_par, ti, whitened=True) - mu1) / sd1
                mapped["ARM1_WHT_TOP8_PAR"][ti][ql] = (tx @ Wk1 + bk1, tx @ Wv1 + bv1)
            del X_par

            # --- ARM 2: EXP 11C-PRE SEQUENTIAL (Whitened + Top-8 + Post-Drift Sequential + Reynolds + Norm Match) ---
            top_k_seq, r2_seq = select_top_k_donors(
                donor_cache_tr, donor_cache_va, donor_gram_inv,
                yk_drift[tr_tok_mask], yk_drift[val_tok_mask],
                yv_drift[tr_tok_mask], yv_drift[val_tok_mask],
                k=TOP_K_DONORS,
            )
            X_seq = load_donor_block(top_k_seq, whitened=True)
            mu2, sd2, Wk2, bk2, Wv2, bv2, d2 = solve_ridge_and_reynolds(X_seq, yk_drift, yv_drift, apply_reynolds=True)

            # Predict mapped K_hat_l, V_hat_l on all 1,000 cal passages and propagate H_drift -> layer ql+1!
            X_seq -= mu2
            X_seq /= sd2
            k_hat_flat = X_seq @ Wk2 + bk2
            v_hat_flat = X_seq @ Wv2 + bv2
            del X_seq

            for s in range(0, n_cal, BATCH_PROP):
                e = min(s + BATCH_PROP, n_cal)
                bsz = e - s
                k_inj = np.zeros((bsz, p_max, 256), dtype=np.float32)
                v_inj = np.zeros((bsz, p_max, 256), dtype=np.float32)
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    os_, oe_ = cal_offsets[pi], cal_offsets[pi + 1]
                    k_inj[bi, :L] = k_hat_flat[os_:oe_]
                    v_inj[bi, :L] = v_hat_flat[os_:oe_]
                hb = mx.array(H_drift_np[s:e])
                h_next, _, _ = run_qwen_layer_with_optional_kv(
                    layer, hb, causal_mask_mx, q_hdr_len,
                    k_body_inject=mx.array(k_inj), v_body_inject=mx.array(v_inj),
                )
                mx.eval(h_next)
                H_drift_np[s:e] = np.array(h_next.astype(mx.float16))
            del k_hat_flat, v_hat_flat

            for ti in range(n_test):
                tx = (build_test_block(top_k_seq, ti, whitened=True) - mu2) / sd2
                mapped["ARM2_EXP11C_PRE_SEQ"][ti][ql] = (tx @ Wk2 + bk2, tx @ Wv2 + bv2)

            layer_diag.append({
                "ql": ql, "top8_par": top_k_par, "r2_par": r2_par,
                "top8_seq": top_k_seq, "r2_seq": r2_seq,
                "r_keep_seq": d2["r_keep"], "k_scales_seq": d2["k_head_scales"],
            })
            if ql % 6 == 0 or ql == n_q_layers - 1:
                print(
                    f"  Layer {ql:2d}/35 ({time.time() - t_seq:5.1f}s) | "
                    f"top8_seq={top_k_seq[:4]}.. r2={r2_seq:.3f} | r_keep={d2['r_keep']} | k_scale={d2['k_head_scales']}",
                    flush=True,
                )

        del H_true_np, H_drift_np, donor_cache_tr, donor_cache_va, donor_gram_inv
        gc.collect(); mx.clear_cache()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("\n=== STEP 3: EVALUATE ALL 3 ARMS ON 17-ITEM BLIND BENCHMARK ===", flush=True)
    header_kv = exp7.build_qwen_header_kv(qm, q_hdr_ids)

    def run_eval(pkt_layers, query_text, max_tokens=72):
        suf_ids = qtok.encode(query_text + q_suffix_tail, add_special_tokens=False)
        return exp7.greedy_generate_from_kv(qm, qtok, header_kv, pkt_layers, suf_ids, max_tokens=max_tokens)

    results = {
        "config": {
            "top_k_donors": TOP_K_DONORS,
            "reynolds_var_keep": REYNOLDS_VAR_KEEP,
            "omega_k_damp": round(OMEGA_K, 8),
        },
        "elapsed_fit_s": round(time.time() - t_seq, 1),
        "arms": {},
        "layer_diag_sample": layer_diag[::6] + [layer_diag[-1]],
    }

    for arm in arms:
        pkts = mapped[arm]
        s_hits, s_tot, s_det = 0, 0, []
        for j, sp in enumerate(exp9v2.SPECIALISTS):
            rep = run_eval(exp9v2.to_qwen_roped_kv(qm, pkts[j], q_hdr_len), sp["query"], max_tokens=64)
            sc = exp9v2.score_concepts(rep, sp["concepts"])
            s_hits += sc[1]; s_tot += sc[2]
            s_det.append({"id": sp["id"], "score": f"{sc[1]}/{sc[2]}", "reply": rep[:130]})

        stitched = exp9v2.stitch_packets(pkts[:3], strip_prefix_n=0)
        rep_m = run_eval(exp9v2.to_qwen_roped_kv(qm, stitched, q_hdr_len), exp9v2.CROSS_MESH_QUERY["query"], max_tokens=96)
        sc_m = exp9v2.score_concepts(rep_m, exp9v2.CROSS_MESH_QUERY["concepts"])

        r_hits, r_tot, r_det = 0, 0, []
        for j, rl in enumerate(exp9v2.RULES):
            rep = run_eval(exp9v2.to_qwen_roped_kv(qm, pkts[3 + j], q_hdr_len), rl["query"], max_tokens=64)
            sc = exp9v2.score_concepts(rep, rl["concepts"])
            r_hits += sc[1]; r_tot += sc[2]
            r_det.append({"id": rl["id"], "score": f"{sc[1]}/{sc[2]}", "reply": rep[:130]})

        results["arms"][arm] = {
            "single": f"{s_hits}/{s_tot}",
            "mesh": f"{sc_m[1]}/{sc_m[2]}",
            "rules": f"{r_hits}/{r_tot}",
            "total": f"{s_hits + sc_m[1] + r_hits}/{s_tot + sc_m[2] + r_tot}",
            "mesh_reply": rep_m[:220],
            "single_details": s_det,
            "rule_details": r_det,
        }
        print(f"\n  [{arm:22s}] Single={s_hits}/{s_tot} | StitchedMesh={sc_m[1]}/{sc_m[2]} | Rules={r_hits}/{r_tot} | TOTAL={s_hits+sc_m[1]+r_hits}/{s_tot+sc_m[2]+r_tot}", flush=True)
        print(f"      Mesh reply: {rep_m.replace(chr(10), ' ')[:170]}", flush=True)
        for d in s_det:
            print(f"      {d['id']:16s} ({d['score']}): {d['reply'].replace(chr(10), ' ')[:110]}", flush=True)
        for d in r_det:
            print(f"      {d['id']:16s} ({d['score']}): {d['reply'].replace(chr(10), ' ')[:110]}", flush=True)

    results["elapsed_total_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 11C-PRE COMPLETE in {results['elapsed_total_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
