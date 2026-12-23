#!/usr/bin/env python3
"""
Experiment 12 — Cross-Brand Portability Proof (3rd Independent Lineage)
Google Gemma-4-E4B (MLX, 24L, 262k SentencePiece) -> Meta Llama-3.2-3B-Instruct (MLX, 28L, 8 KV heads, 128k tiktoken BPE, Llama3RoPE)

Uses the EXACT Locked Core v1.0 protocol (zero changes to core math, only the 4 Brand Driver hooks):
  - Piece 1: Character-span subword-overlap alignment
  - Piece 2: Pre-RoPE Gemma Donor extraction + orthonormal FWHT outlier whitening
  - Piece 3: Sequential closed-form floor (ARM2: Functional Top-8 by val R^2 + l=0..27 post-drift + Reynolds Omega*K + 8-head norm match)
  - Piece 4: End-to-end frozen-Llama 28-layer LM-head Top-64 KL on 250 rich zero-overlap pairs into unconstrained-tail foldable linear r=16 (W_eff = W_final + U @ V, ZERO runtime overhead)
  - Gate: Blind 17-item benchmark (Single + Stitched 3-Specialist Mesh + Rules) vs Shuffled-KV Control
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
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from transformers import AutoTokenizer
import numpy as np

EXP7_DIR = Path("./")
sys.path.insert(0, str(EXP7_DIR))
import blind_sharp_entities_prerope_kv as exp7

SCRATCH_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRATCH_DIR))
import test_exp9_v2_joint_window as exp9v2
import test_exp11c_pre_closed_form_sequential as exp11c_pre
import test_exp11c_e2e_kl_bridge as exp11c

LLAMA_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"
OUT_NPZ = SCRATCH_DIR / "exp12_gemma_to_llama32_wfinal.npz"
OUT_JSON = SCRATCH_DIR / "exp12_llama32_3b_portability_results.json"

RANK = 16
LR = 2e-4
WD = 1e-2
EPOCHS = 9
PATIENCE = 3
ACCUM_STEPS = 4
TOP_K_TEACHER = 64
DELTA_L2_REG = 1e-3
TOP_K_DONORS = 8
OMEGA_K = 0.0341 * (81.0 / 80.0)


def solve_arm2_generic(X_np: np.ndarray, yk_np: np.ndarray, yv_np: np.ndarray, n_kv_heads: int, head_dim: int = 128):
    """Core v1.0 Piece 3: Fast float32 BLAS Gram + float64 solve + Reynolds Omega*K + Per-Head Norm Match."""
    N, d_x = X_np.shape
    kv_dim = n_kv_heads * head_dim
    mu_x = X_np.mean(axis=0, dtype=np.float64)
    Xc = X_np - mu_x.astype(np.float32)
    std_x = np.sqrt(np.maximum(np.mean(Xc * Xc, axis=0, dtype=np.float64), 1e-12))
    Xc /= std_x.astype(np.float32)

    G = (Xc.T @ Xc).astype(np.float64)
    mu_k = yk_np.mean(axis=0, dtype=np.float64)
    mu_v = yv_np.mean(axis=0, dtype=np.float64)
    yk_c = yk_np - mu_k.astype(np.float32)
    yv_c = yv_np - mu_v.astype(np.float32)
    XtYk = (Xc.T @ yk_c).astype(np.float64)
    XtYv = (Xc.T @ yv_c).astype(np.float64)

    reg = 0.01 * (float(np.trace(G)) / max(d_x, 1))
    G[np.diag_indices(d_x)] += reg
    Wk = np.linalg.solve(G, XtYk)
    Wv = np.linalg.solve(G, XtYv)
    bk = mu_k.copy()
    bv = mu_v.copy()

    # Reynolds In-Manifold Projection on native Receiver Keys (99% variance subspace)
    cov_k = (yk_c.T @ yk_c).astype(np.float64) / max(N, 1)
    eigvals, eigvecs = np.linalg.eigh(cov_k)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx_desc], 0.0)
    eigvecs = eigvecs[:, idx_desc]
    cum_var = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
    r_keep = max(64, min(int(np.searchsorted(cum_var, 0.99)) + 1, kv_dim - 32))
    U_r = eigvecs[:, :r_keep]
    P_rec = U_r @ U_r.T
    M_rey = P_rec + OMEGA_K * (np.eye(kv_dim, dtype=np.float64) - P_rec)
    Wk = Wk @ M_rey

    # Per-head Frobenius norm match across all n_kv_heads
    k_pred = Xc @ Wk.astype(np.float32) + bk.astype(np.float32)
    v_pred = Xc @ Wv.astype(np.float32) + bv.astype(np.float32)
    sk_vec = np.ones(kv_dim, dtype=np.float64)
    sv_vec = np.ones(kv_dim, dtype=np.float64)
    for h_idx in range(n_kv_heads):
        sl = slice(h_idx * head_dim, (h_idx + 1) * head_dim)
        sk = min(max(float(np.linalg.norm(yk_np[:, sl])) / max(float(np.linalg.norm(k_pred[:, sl])), 1e-8), 0.5), 2.0)
        sv = min(max(float(np.linalg.norm(yv_np[:, sl])) / max(float(np.linalg.norm(v_pred[:, sl])), 1e-8), 0.5), 2.0)
        sk_vec[sl] = sk
        sv_vec[sl] = sv

    Wk = (Wk * sk_vec[None, :]).astype(np.float32)
    bk = (bk * sk_vec).astype(np.float32)
    Wv = (Wv * sv_vec[None, :]).astype(np.float32)
    bv = (bv * sv_vec).astype(np.float32)
    return mu_x.astype(np.float32), std_x.astype(np.float32), Wk, bk, Wv, bv, r_keep


def build_receiver_header_kv(rm, r_hdr_ids):
    """Extract native roped header KV cache for any standard MLX Llama/Qwen receiver."""
    inner = rm.model
    inp = mx.array([r_hdr_ids], dtype=mx.int32)
    h = inner.embed_tokens(inp)
    mask = create_attention_mask(h, None)
    T = len(r_hdr_ids)
    hdr_kv = []
    for layer in inner.layers:
        attn = layer.self_attn
        xn = layer.input_layernorm(h)
        k = attn.k_proj(xn).reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(xn).reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        k = attn.rope(k, offset=0)
        mx.eval(k, v)
        hdr_kv.append((k, v))
        h = layer(h, mask, None)
    return hdr_kv


def to_receiver_roped_kv(rm, pre_rope_layers, r_hdr_len: int):
    out = []
    for rl, (k_np, v_np) in enumerate(pre_rope_layers):
        attn = rm.model.layers[rl].self_attn
        T = k_np.shape[0]
        k_mx = mx.array(k_np, dtype=mx.float16).reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v_mx = mx.array(v_np, dtype=mx.float16).reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        k_roped = attn.rope(k_mx, offset=r_hdr_len)
        mx.eval(k_roped, v_mx)
        out.append((k_roped, v_mx))
    return out


def greedy_generate_from_kv_generic(rm, rtok, header_kv, pkt_layers, suf_ids, stop_ids: set, max_tokens: int = 72):
    """Brand-agnostic greedy decode from injected [header_KV, pkt_KV] + native suffix."""
    n_layers = len(rm.model.layers)
    caches = []
    for l in range(n_layers):
        c = KVCache()
        k_all = mx.concatenate([header_kv[l][0], pkt_layers[l][0]], axis=2)
        v_all = mx.concatenate([header_kv[l][1], pkt_layers[l][1]], axis=2)
        c.update_and_fetch(k_all, v_all)
        caches.append(c)

    logits = rm(mx.array([suf_ids], dtype=mx.int32), cache=caches)
    nxt = int(mx.argmax(logits[0, -1, :]).item())
    gen = []
    for _ in range(max_tokens):
        if nxt in stop_ids:
            break
        gen.append(nxt)
        logits = rm(mx.array([[nxt]], dtype=mx.int32), cache=caches)
        nxt = int(mx.argmax(logits[0, -1, :]).item())
    return rtok.decode(gen, skip_special_tokens=True).strip()


class FoldableLowRankBridgeGeneric(nn.Module):
    def __init__(self, d_ins: list, kv_dim: int, rank: int = RANK):
        super().__init__()
        self.uk, self.vk, self.uv, self.vv = [], [], [], []
        for d_in in d_ins:
            sc = 1.0 / math.sqrt(d_in)
            self.uk.append(mx.random.normal((d_in, rank)) * sc)
            self.vk.append(mx.zeros((rank, kv_dim)))
            self.uv.append(mx.random.normal((d_in, rank)) * sc)
            self.vv.append(mx.zeros((rank, kv_dim)))


def main():
    t0 = time.time()
    print("=== EXP 12: CORE v1.0 CROSS-BRAND PORTABILITY (GEMMA-4-E4B -> META LLAMA-3.2-3B) ===", flush=True)
    gtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.DONOR_ID))
    rm, _ = mlx_lm.load(LLAMA_ID)
    rtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(LLAMA_ID))
    inner = rm.model
    n_r_layers = len(inner.layers)
    n_kv_heads = inner.layers[0].self_attn.n_kv_heads
    head_dim = 128
    kv_dim = n_kv_heads * head_dim
    hidden_dim = inner.embed_tokens.weight.shape[1] * 8  # 4-bit packed -> 3072
    # Check actual hidden_dim from embed_tokens output
    h_probe = inner.embed_tokens(mx.array([[1]], dtype=mx.int32))
    mx.eval(h_probe)
    hidden_dim = int(h_probe.shape[-1])
    stop_ids = {rtok.eos_token_id}
    for tok_s in ("<|eot_id|>", "<|end_of_text|>"):
        tid = rtok.convert_tokens_to_ids(tok_s)
        if tid is not None and tid >= 0:
            stop_ids.add(int(tid))
    print(f"Receiver Driver: Llama-3.2-3B | layers={n_r_layers} | n_kv_heads={n_kv_heads} | kv_dim={kv_dim} | hidden={hidden_dim} | stop_ids={stop_ids}", flush=True)

    sentinel = "__PASSAGE__"
    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_hdr_ids = gtok.encode(g_chat.split(sentinel)[0], add_special_tokens=False)
    r_chat = rtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    r_hdr_str, r_suffix_tail = r_chat.split(sentinel)
    r_hdr_ids = rtok.encode(r_hdr_str, add_special_tokens=False)
    r_hdr_len = len(r_hdr_ids)
    print(f"Header lens: Gemma={len(g_hdr_ids)} | Llama={r_hdr_len}", flush=True)

    # ===== PHASE A: ARM2 SEQUENTIAL CLOSED-FORM FLOOR (1,000 zero-overlap passages) =====
    print("\n=== PHASE A: ARM2 SEQUENTIAL CLOSED-FORM FLOOR (l=0..27) ===", flush=True)
    t_a = time.time()
    cal_passages = exp9v2.build_clean_cal(rtok, n_cal=1000)
    n_cal = len(cal_passages)

    g_body_ids_list, r_body_ids_list, align_weights_list = [], [], []
    for p in cal_passages:
        g_ids, r_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, rtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids)
        r_body_ids_list.append(r_ids)
        align_weights_list.append(aw)

    cal_lens = [len(r_body_ids_list[i]) for i in range(n_cal)]
    p_max = max(cal_lens)
    l_tot = r_hdr_len + p_max
    rng = np.random.default_rng(42)
    val_p = set(rng.permutation(n_cal)[:150].tolist())

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp12_arm2_"))
    try:
        layer_dims, total_cal_tokens, cal_offsets, _, _ = exp7.extract_gemma_donor_to_memmap(
            g_body_ids_list, align_weights_list, g_hdr_ids, n_cal, tmp_dir
        )
        n_g_layers = len(layer_dims)
        val_tok_mask = np.zeros(total_cal_tokens, dtype=bool)
        for pi in range(n_cal):
            if pi in val_p:
                val_tok_mask[cal_offsets[pi]:cal_offsets[pi + 1]] = True
        tr_tok_mask = ~val_tok_mask

        donor_cache_tr, donor_cache_va, donor_gram_inv = [], [], []
        for gl in range(n_g_layers):
            dim = layer_dims[gl]
            mk = np.array(np.memmap(tmp_dir / f"gk_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            mv = np.array(np.memmap(tmp_dir / f"gv_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            mk_wht = exp11c_pre.fwht_headwise(mk)
            mm_wk = np.memmap(tmp_dir / f"gkw_{gl}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, dim))
            mm_wk[:] = mk_wht.astype(np.float16)
            mm_wk.flush()
            del mm_wk

            X_gl = np.concatenate([mk_wht, mv], axis=1)
            mu = X_gl[tr_tok_mask].mean(axis=0, dtype=np.float64)
            X_gl -= mu.astype(np.float32)
            sd = np.sqrt(np.maximum(np.mean(X_gl[tr_tok_mask] ** 2, axis=0, dtype=np.float64), 1e-12))
            X_gl /= sd.astype(np.float32)
            Xtr = X_gl[tr_tok_mask]
            Xva = X_gl[val_tok_mask]
            G = (Xtr.T @ Xtr).astype(np.float64)
            reg = 0.02 * (float(np.trace(G)) / max(G.shape[0], 1))
            G[np.diag_indices(G.shape[0])] += reg
            donor_cache_tr.append(Xtr)
            donor_cache_va.append(Xva)
            donor_gram_inv.append(np.linalg.inv(G))
            del mk, mv, mk_wht, X_gl

        pad_id = rtok.pad_token_id if rtok.pad_token_id is not None else rtok.eos_token_id
        tok_mat = np.full((n_cal, l_tot), pad_id, dtype=np.int32)
        for i in range(n_cal):
            seq = r_hdr_ids + r_body_ids_list[i]
            tok_mat[i, :len(seq)] = seq

        H_drift_np = np.zeros((n_cal, l_tot, hidden_dim), dtype=np.float16)
        for s in range(0, n_cal, 32):
            e = min(s + 32, n_cal)
            h0 = inner.embed_tokens(mx.array(tok_mat[s:e], dtype=mx.int32))
            mx.eval(h0)
            H_drift_np[s:e] = np.array(h0.astype(mx.float16))

        causal_mask_mx = create_attention_mask(mx.zeros((1, l_tot, 1), dtype=mx.float16), None)
        # Verify generic layer runner vs native Llama layer 0
        h_chk = mx.array(H_drift_np[:2])
        ref_out = inner.layers[0](h_chk, causal_mask_mx, None)
        our_out, _, _ = exp11c_pre.run_qwen_layer_with_optional_kv(inner.layers[0], h_chk, causal_mask_mx, r_hdr_len)
        mx.eval(ref_out, our_out)
        mdiff = float(mx.max(mx.abs(ref_out - our_out)))
        print(f"  Self-check batched runner vs native Llama layer 0: max_abs_diff = {mdiff:.6f}", flush=True)
        assert mdiff < 2e-2

        arm2 = []
        for rl in range(n_r_layers):
            layer = inner.layers[rl]
            yk_drift = np.zeros((total_cal_tokens, kv_dim), dtype=np.float32)
            yv_drift = np.zeros((total_cal_tokens, kv_dim), dtype=np.float32)
            for s in range(0, n_cal, 32):
                e = min(s + 32, n_cal)
                hb = mx.array(H_drift_np[s:e])
                xn = layer.input_layernorm(hb)
                kb = layer.self_attn.k_proj(xn)[:, r_hdr_len:, :]
                vb = layer.self_attn.v_proj(xn)[:, r_hdr_len:, :]
                mx.eval(kb, vb)
                kb_np, vb_np = np.array(kb.astype(mx.float32)), np.array(vb.astype(mx.float32))
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    yk_drift[cal_offsets[pi]:cal_offsets[pi + 1]] = kb_np[bi, :L]
                    yv_drift[cal_offsets[pi]:cal_offsets[pi + 1]] = vb_np[bi, :L]

            top_k_seq, r2_seq = exp11c_pre.select_top_k_donors(
                donor_cache_tr, donor_cache_va, donor_gram_inv,
                yk_drift[tr_tok_mask], yk_drift[val_tok_mask],
                yv_drift[tr_tok_mask], yv_drift[val_tok_mask],
                k=TOP_K_DONORS,
            )
            parts = []
            for gi in top_k_seq:
                d = layer_dims[gi]
                parts.append(np.array(np.memmap(tmp_dir / f"gkw_{gi}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32))
                parts.append(np.array(np.memmap(tmp_dir / f"gv_{gi}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32))
            X_seq = np.concatenate(parts, axis=1)
            del parts

            mu2, sd2, Wk2, bk2, Wv2, bv2, r_keep = solve_arm2_generic(X_seq, yk_drift, yv_drift, n_kv_heads, head_dim)
            X_seq -= mu2; X_seq /= sd2
            k_hat_flat = X_seq @ Wk2 + bk2
            v_hat_flat = X_seq @ Wv2 + bv2
            del X_seq

            for s in range(0, n_cal, 32):
                e = min(s + 32, n_cal)
                bsz = e - s
                k_inj = np.zeros((bsz, p_max, kv_dim), dtype=np.float32)
                v_inj = np.zeros((bsz, p_max, kv_dim), dtype=np.float32)
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    k_inj[bi, :L] = k_hat_flat[cal_offsets[pi]:cal_offsets[pi + 1]]
                    v_inj[bi, :L] = v_hat_flat[cal_offsets[pi]:cal_offsets[pi + 1]]
                h_next, _, _ = exp11c_pre.run_qwen_layer_with_optional_kv(
                    layer, mx.array(H_drift_np[s:e]), causal_mask_mx, r_hdr_len,
                    k_body_inject=mx.array(k_inj), v_body_inject=mx.array(v_inj),
                )
                mx.eval(h_next)
                H_drift_np[s:e] = np.array(h_next.astype(mx.float16))
            del k_hat_flat, v_hat_flat

            arm2.append({"top_k": top_k_seq, "mu": mu2, "std": sd2, "Wk": Wk2, "bk": bk2, "Wv": Wv2, "bv": bv2})
            if rl % 7 == 0 or rl == n_r_layers - 1:
                print(f"  ARM2 Llama layer {rl:2d}/{n_r_layers - 1} ({time.time() - t_a:5.1f}s) | r2={r2_seq:.3f} | r_keep={r_keep}/{kv_dim}", flush=True)

        del H_drift_np, donor_cache_tr, donor_cache_va, donor_gram_inv
        gc.collect(); mx.clear_cache()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # ===== PHASE B: 250 RICH PAIRS + 6 TEST ITEMS =====
    print("\n=== PHASE B: EXTRACT GEMMA DONOR KV FOR 250 RICH PAIRS + 6 TEST ITEMS ===", flush=True)
    cal_pairs = exp11c.build_250_rich_cal_pairs(n_pairs=250)
    test_items = exp9v2.SPECIALISTS + exp9v2.RULES
    n_pairs = len(cal_pairs)
    all_passages = [p["passage"] for p in cal_pairs] + [x["passage"] for x in test_items]

    g_b2, r_b2, aw2 = [], [], []
    for p in all_passages:
        g_ids, r_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, rtok, len(g_hdr_ids))
        g_b2.append(g_ids); r_b2.append(r_ids); aw2.append(aw)

    tmp_dir2 = Path(tempfile.mkdtemp(prefix="exp12_cal_"))
    try:
        layer_dims2, tot_cal2, off2, test_g_k, test_g_v = exp7.extract_gemma_donor_to_memmap(
            g_b2, aw2, g_hdr_ids, n_pairs, tmp_dir2
        )
        n_g_layers = len(layer_dims2)
        n_test = len(test_g_k[0])
        cal_g_kw, cal_g_v = [], []
        test_g_kw = [[None] * n_test for _ in range(n_g_layers)]
        for gl in range(n_g_layers):
            dim = layer_dims2[gl]
            mk = np.array(np.memmap(tmp_dir2 / f"gk_{gl}.f16", dtype=np.float16, mode="r", shape=(tot_cal2, dim)), dtype=np.float32)
            mv = np.array(np.memmap(tmp_dir2 / f"gv_{gl}.f16", dtype=np.float16, mode="r", shape=(tot_cal2, dim)), dtype=np.float32)
            cal_g_kw.append(exp11c_pre.fwht_headwise(mk))
            cal_g_v.append(mv)
            for ti in range(n_test):
                test_g_kw[gl][ti] = exp11c_pre.fwht_headwise(test_g_k[gl][ti])
    finally:
        shutil.rmtree(tmp_dir2, ignore_errors=True)

    # ===== PHASE C: PRECOMPUTE FROZEN LLAMA TEACHER TOP-64 PROBS =====
    print("\n=== PHASE C: PRECOMPUTE FROZEN LLAMA TEACHER TOP-64 PROBS & ARM2 BASE KV (250 PAIRS) ===", flush=True)
    t_pre = time.time()
    header_kv = build_receiver_header_kv(rm, r_hdr_ids)
    hdr_k_mx = [header_kv[l][0] for l in range(n_r_layers)]
    hdr_v_mx = [header_kv[l][1] for l in range(n_r_layers)]

    pair_data = []
    for i, pair in enumerate(cal_pairs):
        os_, oe_ = off2[i], off2[i + 1]
        body_ids = r_b2[i]
        if pair["is_qa"]:
            q_ids = rtok.encode(pair["query"] + r_suffix_tail, add_special_tokens=False)
            a_ids = rtok.encode(pair["answer"], add_special_tokens=False)
            cont_ids = q_ids + a_ids
            loss_start = len(q_ids) - 1
            loss_end = len(cont_ids) - 1
        else:
            cont_ids = rtok.encode(pair["answer"], add_special_tokens=False)
            loss_start = 0
            loss_end = len(cont_ids) - 1

        full_ids = mx.array([r_hdr_ids + body_ids + cont_ids], dtype=mx.int32)
        h = inner.embed_tokens(full_ids)
        mask = create_attention_mask(h, None)
        for layer in inner.layers:
            h = layer(h, mask, None)
        t_start = r_hdr_len + len(body_ids) + loss_start
        t_end = r_hdr_len + len(body_ids) + loss_end
        t_logits = inner.embed_tokens.as_linear(inner.norm(h[:, t_start:t_end, :]))[0].astype(mx.float32)
        top_idx = mx.argpartition(-t_logits, kth=TOP_K_TEACHER, axis=-1)[:, :TOP_K_TEACHER]
        top_val = mx.take_along_axis(t_logits, top_idx, axis=-1)
        top_probs = mx.softmax(top_val, axis=-1)
        h_cont_emb = inner.embed_tokens(mx.array([cont_ids], dtype=mx.int32))
        mx.eval(top_idx, top_probs, h_cont_emb)

        xs, kbs, vbs = [], [], []
        for rl in range(n_r_layers):
            a = arm2[rl]
            x_np = np.concatenate([p for gi in a["top_k"] for p in (cal_g_kw[gi][os_:oe_], cal_g_v[gi][os_:oe_])], axis=1).astype(np.float32)
            x_np = (x_np - a["mu"]) / a["std"]
            kb_np = x_np @ a["Wk"] + a["bk"]
            vb_np = x_np @ a["Wv"] + a["bv"]
            xs.append(mx.array(x_np, dtype=mx.float16))
            kbs.append(mx.array(kb_np, dtype=mx.float16))
            vbs.append(mx.array(vb_np, dtype=mx.float16))

        pair_data.append({
            "L_body": len(body_ids), "h_cont": h_cont_emb,
            "loss_start": loss_start, "loss_end": loss_end,
            "t_idx": top_idx, "t_probs": top_probs,
            "xs": xs, "kbs": kbs, "vbs": vbs,
        })
        if (i + 1) % 50 == 0:
            print(f"  Precomputed {i + 1}/{n_pairs} pairs ({time.time() - t_pre:.1f}s)", flush=True)

    del cal_g_kw, cal_g_v
    gc.collect(); mx.clear_cache()

    def build_test_pkts(bridge_mod=None, shuffle: bool = False):
        pkts = [[None] * n_r_layers for _ in range(n_test)]
        rng_shuf = np.random.default_rng(7)
        for rl in range(n_r_layers):
            a = arm2[rl]
            Wk_eff = a["Wk"].copy()
            Wv_eff = a["Wv"].copy()
            if bridge_mod is not None:
                Wk_eff = Wk_eff + np.array((bridge_mod.uk[rl] @ bridge_mod.vk[rl]).astype(mx.float32))
                Wv_eff = Wv_eff + np.array((bridge_mod.uv[rl] @ bridge_mod.vv[rl]).astype(mx.float32))
            for ti in range(n_test):
                tx = np.concatenate([p for gi in a["top_k"] for p in (test_g_kw[gi][ti], test_g_v[gi][ti])], axis=1).astype(np.float32)
                tx = (tx - a["mu"]) / a["std"]
                k_out = tx @ Wk_eff + a["bk"]
                v_out = tx @ Wv_eff + a["bv"]
                if shuffle:
                    # True cross-passage shuffled control: matched-distribution KV from a DIFFERENT passage
                    src_ti = (ti + 1) % n_test
                    tx_s = np.concatenate([p for gi in a["top_k"] for p in (test_g_kw[gi][src_ti], test_g_v[gi][src_ti])], axis=1).astype(np.float32)
                    tx_s = (tx_s - a["mu"]) / a["std"]
                    k_out = tx_s @ Wk_eff + a["bk"]
                    v_out = tx_s @ Wv_eff + a["bv"]
                pkts[ti][rl] = (k_out, v_out)
        return pkts

    def eval_pkts(arm_name: str, pkts):
        def run_eval(pkt_layers, query_text, max_tokens=72):
            suf_ids = rtok.encode(query_text + r_suffix_tail, add_special_tokens=False)
            return greedy_generate_from_kv_generic(rm, rtok, header_kv, pkt_layers, suf_ids, stop_ids, max_tokens=max_tokens)

        s_hits, s_tot, s_det = 0, 0, []
        for j, sp in enumerate(exp9v2.SPECIALISTS):
            rep = run_eval(to_receiver_roped_kv(rm, pkts[j], r_hdr_len), sp["query"], max_tokens=64)
            sc = exp9v2.score_concepts(rep, sp["concepts"])
            s_hits += sc[1]; s_tot += sc[2]
            s_det.append({"id": sp["id"], "score": f"{sc[1]}/{sc[2]}", "reply": rep[:130]})

        stitched = exp9v2.stitch_packets(pkts[:3], strip_prefix_n=0)
        rep_m = run_eval(to_receiver_roped_kv(rm, stitched, r_hdr_len), exp9v2.CROSS_MESH_QUERY["query"], max_tokens=96)
        sc_m = exp9v2.score_concepts(rep_m, exp9v2.CROSS_MESH_QUERY["concepts"])

        r_hits, r_tot, r_det = 0, 0, []
        for j, rl in enumerate(exp9v2.RULES):
            rep = run_eval(to_receiver_roped_kv(rm, pkts[3 + j], r_hdr_len), rl["query"], max_tokens=64)
            sc = exp9v2.score_concepts(rep, rl["concepts"])
            r_hits += sc[1]; r_tot += sc[2]
            r_det.append({"id": rl["id"], "score": f"{sc[1]}/{sc[2]}", "reply": rep[:130]})

        tot = s_hits + sc_m[1] + r_hits
        tot_max = s_tot + sc_m[2] + r_tot
        print(f"\n  [{arm_name:24s}] Single={s_hits}/{s_tot} | StitchedMesh={sc_m[1]}/{sc_m[2]} | Rules={r_hits}/{r_tot} | TOTAL={tot}/{tot_max}", flush=True)
        print(f"      Mesh reply: {rep_m.replace(chr(10), ' ')[:170]}", flush=True)
        for d in s_det:
            print(f"      {d['id']:16s} ({d['score']}): {d['reply'].replace(chr(10), ' ')[:110]}", flush=True)
        for d in r_det:
            print(f"      {d['id']:16s} ({d['score']}): {d['reply'].replace(chr(10), ' ')[:110]}", flush=True)
        return {
            "single": f"{s_hits}/{s_tot}", "mesh": f"{sc_m[1]}/{sc_m[2]}",
            "rules": f"{r_hits}/{r_tot}", "total": f"{tot}/{tot_max}",
            "mesh_reply": rep_m[:220], "single_details": s_det, "rule_details": r_det,
        }

    print("\n=== STEP 0 BASELINES (SHUFFLED CONTROL & ARM2 SEQUENTIAL FLOOR) ===", flush=True)
    res_shuf = eval_pkts("SHUFFLED_CONTROL", build_test_pkts(None, shuffle=True))
    res_arm2 = eval_pkts("ARM2_LLAMA_SEQ", build_test_pkts(None, shuffle=False))

    # ===== PHASE D: END-TO-END FROZEN-LLAMA 28-LAYER LM-HEAD KL =====
    print("\n=== PHASE D: END-TO-END FROZEN-LLAMA LM-HEAD KL (FOLDABLE LINEAR r=16, 212 TR / 38 VAL) ===", flush=True)
    t_kl = time.time()
    d_ins = [arm2[rl]["Wk"].shape[0] for rl in range(n_r_layers)]
    bridge = FoldableLowRankBridgeGeneric(d_ins, kv_dim=kv_dim, rank=RANK)
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)

    rng_sp = np.random.default_rng(77)
    perm_i = rng_sp.permutation(n_pairs)
    val_ids = perm_i[:38].tolist()
    tr_ids = perm_i[38:].tolist()

    def pair_kl_loss(model, pd):
        h = pd["h_cont"]
        S = h.shape[1]
        L_body = pd["L_body"]
        T_pre = r_hdr_len + L_body
        c_mask = mx.triu(mx.full((S, S), -1e4, dtype=mx.float16), k=1)
        mask = mx.concatenate([mx.zeros((S, T_pre), dtype=mx.float16), c_mask], axis=1)[None, None, :, :]

        reg_acc = mx.array(0.0, dtype=mx.float32)
        for l, layer in enumerate(inner.layers):
            attn = layer.self_attn
            xn = layer.input_layernorm(h)
            q = attn.q_proj(xn).reshape(1, S, attn.n_heads, head_dim).transpose(0, 2, 1, 3)
            k_c = attn.k_proj(xn).reshape(1, S, attn.n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v_c = attn.v_proj(xn).reshape(1, S, attn.n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            q = attn.rope(q, offset=T_pre)
            k_c = attn.rope(k_c, offset=T_pre)

            x_l = pd["xs"][l].astype(mx.float32)
            dk = (x_l @ model.uk[l]) @ model.vk[l]
            dv = (x_l @ model.uv[l]) @ model.vv[l]
            reg_acc = reg_acc + mx.mean(dk * dk) + mx.mean(dv * dv)

            k_b = (pd["kbs"][l].astype(mx.float32) + dk).astype(mx.float16).reshape(1, L_body, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v_b = (pd["vbs"][l].astype(mx.float32) + dv).astype(mx.float16).reshape(1, L_body, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            k_b = attn.rope(k_b, offset=r_hdr_len)

            k_all = mx.concatenate([hdr_k_mx[l], k_b, k_c], axis=2)
            v_all = mx.concatenate([hdr_v_mx[l], v_b, v_c], axis=2)
            out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scale, mask=mask)
            r = attn.o_proj(out.transpose(0, 2, 1, 3).reshape(1, S, -1))
            h = h + r
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        s_logits = inner.embed_tokens.as_linear(inner.norm(h[:, pd["loss_start"]:pd["loss_end"], :]))[0].astype(mx.float32)
        lse = mx.logsumexp(s_logits, axis=-1, keepdims=True)
        top_s_logp = mx.take_along_axis(s_logits, pd["t_idx"], axis=-1) - lse
        t_probs = pd["t_probs"]
        kl = mx.mean(mx.sum(t_probs * (mx.log(mx.maximum(t_probs, 1e-8)) - top_s_logp), axis=-1))
        return kl + (DELTA_L2_REG / n_r_layers) * reg_acc

    vg = nn.value_and_grad(bridge, pair_kl_loss)

    def eval_val_kl():
        tot_v = 0.0
        for vid in val_ids:
            lv = pair_kl_loss(bridge, pair_data[vid])
            mx.eval(lv)
            tot_v += float(lv)
        return tot_v / len(val_ids)

    def snapshot_bridge():
        return {k: [np.array(a, copy=True) for a in getattr(bridge, k)] for k in ("uk", "vk", "uv", "vv")}

    def restore_bridge(snap):
        for k in ("uk", "vk", "uv", "vv"):
            setattr(bridge, k, [mx.array(a) for a in snap[k]])
        mx.eval(bridge.parameters())

    best_val = eval_val_kl()
    best_snap = snapshot_bridge()
    best_ep = 0
    no_imp = 0
    val_curve = [{"ep": 0, "val_kl": round(best_val, 5)}]
    print(f"  Epoch  0 (ARM2 Step 0) | val_kl = {best_val:.5f}", flush=True)

    rng_ep = np.random.default_rng(99)
    for ep in range(1, EPOCHS + 1):
        t_ep = time.time()
        order = rng_ep.permutation(tr_ids)
        tr_sum = 0.0
        acc_grads = None
        acc_n = 0

        for step_i, pid in enumerate(order):
            loss, grads = vg(bridge, pair_data[pid])
            mx.eval(loss, grads)
            tr_sum += float(loss)
            if acc_grads is None:
                acc_grads = grads
            else:
                acc_grads = {k: [a + b for a, b in zip(acc_grads[k], grads[k])] for k in grads}
            acc_n += 1

            if acc_n == ACCUM_STEPS or step_i == len(order) - 1:
                inv_n = 1.0 / acc_n
                sq_sum = 0.0
                for k in acc_grads:
                    for g in acc_grads[k]:
                        sq_sum += float(mx.sum((g * inv_n) ** 2))
                gnorm = math.sqrt(max(sq_sum, 1e-12))
                scale = inv_n * min(1.0, 1.0 / gnorm)
                clipped = {k: [g * scale for g in acc_grads[k]] for k in acc_grads}
                opt.update(bridge, clipped)
                mx.eval(bridge.parameters(), opt.state)
                acc_grads = None
                acc_n = 0

        cur_val = eval_val_kl()
        tr_mean = tr_sum / len(order)
        val_curve.append({"ep": ep, "tr_kl": round(tr_mean, 5), "val_kl": round(cur_val, 5)})
        improved = cur_val < best_val - 1e-4
        if improved:
            best_val = cur_val
            best_snap = snapshot_bridge()
            best_ep = ep
            no_imp = 0
        else:
            no_imp += 1
        print(f"  Epoch {ep:2d}/{EPOCHS} ({time.time() - t_ep:4.1f}s) | tr_kl={tr_mean:.5f} | val_kl={cur_val:.5f} {'*BEST*' if improved else ''}", flush=True)
        if no_imp >= PATIENCE:
            print(f"  Early stopping at epoch {ep} (best_ep={best_ep}, best_val_kl={best_val:.5f})", flush=True)
            break

    restore_bridge(best_snap)

    print("\n=== PHASE E: FINAL BLIND 17-ITEM EVAL (EXP12_LLAMA_E2E_KL_FOLD) ===", flush=True)
    res_12 = eval_pkts("EXP12_LLAMA_E2E_KL_FOLD", build_test_pkts(bridge, shuffle=False))

    results = {
        "donor": exp7.DONOR_ID,
        "recipient": LLAMA_ID,
        "best_ep": best_ep,
        "best_val_kl": round(best_val, 5),
        "val_curve": val_curve,
        "elapsed_kl_s": round(time.time() - t_kl, 1),
        "elapsed_total_s": round(time.time() - t0, 1),
        "arms": {
            "SHUFFLED_CONTROL": res_shuf,
            "ARM2_LLAMA_SEQ": res_arm2,
            "EXP12_LLAMA_E2E_KL_FOLD": res_12,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 12 COMPLETE in {results['elapsed_total_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
