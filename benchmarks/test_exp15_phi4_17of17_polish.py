#!/usr/bin/env python3
"""
Experiment 13 — Cross-Brand Portability Proof (4th Independent Global Brand)
Google Gemma-4-E4B (MLX, 24L, 262k SentencePiece) -> Microsoft Phi-4-mini-instruct (MLX, 32L, fused qkv_proj, 8 KVH, 200k o200k BPE, SuScaledRoPE)

Uses the EXACT Locked Core v1.0 protocol — ONLY the 4 thin Brand Driver hooks change (fused qkv_proj split + SuScaledRoPE + Phi-4 chat template):
  - Cross-Passage Shuffled Control
  - ARM2_PHI4_SEQ (Closed-Form FWHT + Top-8 + Sequential l=0..31 + Reynolds Omega*K + 8-head norm match, 0 SGD)
  - EXP15_PHI4_LOWLR_POLISH (End-to-End 32-layer frozen-Phi4 LM-Head KL into unconstrained-tail foldable linear r=16, 0 runtime overhead)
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
import test_exp12_llama32_3b_portability as exp12

PHI4_ID = "mlx-community/Phi-4-mini-instruct-4bit"
OUT_JSON = SCRATCH_DIR / "exp15_phi4_17of17_polish_results.json"

RANK = 16
LR = 3e-5
WD = 1e-2
EPOCHS = 10
PATIENCE = 3
ACCUM_STEPS = 4
TOP_K_TEACHER = 64
DELTA_L2_REG = 5e-4
TOP_K_DONORS = 8


def phi4_split_qkv(attn, x_norm: mx.array):
    """Brand Driver Hook 3 for Microsoft Phi-4-mini: fused qkv_proj -> (Q, K, V)."""
    qkv = attn.qkv_proj(x_norm)
    q_dim = attn.n_heads * attn.head_dim
    kv_dim = attn.n_kv_heads * attn.head_dim
    return mx.split(qkv, [q_dim, q_dim + kv_dim], axis=-1)


def run_phi4_layer_with_optional_kv(layer, H_batch: mx.array, causal_mask: mx.array,
                                    r_hdr_len: int,
                                    k_body_inject: mx.array = None,
                                    v_body_inject: mx.array = None):
    B, L_tot, _ = H_batch.shape
    attn = layer.self_attn
    x_norm = layer.input_layernorm(H_batch)
    queries, keys_nat, vals_nat = phi4_split_qkv(attn, x_norm)

    k_body_nat = keys_nat[:, r_hdr_len:, :]
    v_body_nat = vals_nat[:, r_hdr_len:, :]

    if k_body_inject is not None:
        keys = mx.concatenate([keys_nat[:, :r_hdr_len, :], k_body_inject.astype(keys_nat.dtype)], axis=1)
        vals = mx.concatenate([vals_nat[:, :r_hdr_len, :], v_body_inject.astype(vals_nat.dtype)], axis=1)
    else:
        keys, vals = keys_nat, vals_nat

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


def build_phi4_header_kv(rm, r_hdr_ids):
    inner = rm.model
    inp = mx.array([r_hdr_ids], dtype=mx.int32)
    h = inner.embed_tokens(inp)
    mask = create_attention_mask(h, None)
    T = len(r_hdr_ids)
    hdr_kv = []
    for layer in inner.layers:
        attn = layer.self_attn
        xn = layer.input_layernorm(h)
        _, k, v = phi4_split_qkv(attn, xn)
        k = k.reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = v.reshape(1, T, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        k = attn.rope(k, offset=0)
        mx.eval(k, v)
        hdr_kv.append((k, v))
        h = layer(h, mask, None)
    return hdr_kv


def main():
    t0 = time.time()
    print("=== EXP 13: CORE v1.0 CROSS-BRAND PORTABILITY (GEMMA-4-E4B -> MICROSOFT PHI-4-MINI) ===", flush=True)
    gtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.DONOR_ID))
    rm, _ = mlx_lm.load(PHI4_ID)
    rtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(PHI4_ID))

    inner = rm.model
    n_r_layers = len(inner.layers)
    n_kv_heads = inner.layers[0].self_attn.n_kv_heads
    head_dim = inner.layers[0].self_attn.head_dim
    kv_dim = n_kv_heads * head_dim
    h_probe = inner.embed_tokens(mx.array([[1]], dtype=mx.int32))
    mx.eval(h_probe)
    hidden_dim = int(h_probe.shape[-1])
    stop_ids = {rtok.eos_token_id}
    for tok_s in ("<|end|>", "<|endoftext|>"):
        tid = rtok.convert_tokens_to_ids(tok_s)
        if tid is not None and tid >= 0:
            stop_ids.add(int(tid))
    print(f"Receiver Driver: Microsoft Phi-4-mini | layers={n_r_layers} | n_kv_heads={n_kv_heads} | kv_dim={kv_dim} | hidden={hidden_dim} | stop_ids={stop_ids}", flush=True)

    sentinel = "__PASSAGE__"
    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_hdr_ids = gtok.encode(g_chat.split(sentinel)[0], add_special_tokens=False)
    r_chat = rtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    r_hdr_str, r_suffix_tail = r_chat.split(sentinel)
    r_hdr_ids = rtok.encode(r_hdr_str, add_special_tokens=False)
    r_hdr_len = len(r_hdr_ids)
    print(f"Header lens: Gemma={len(g_hdr_ids)} | Phi-4-mini={r_hdr_len}", flush=True)

    # ===== PHASE A: ARM2 SEQUENTIAL CLOSED-FORM FLOOR (l=0..31) =====
    print("\n=== PHASE A: ARM2 SEQUENTIAL CLOSED-FORM FLOOR (l=0..31) ===", flush=True)
    t_a = time.time()
    cal_passages = exp9v2.build_clean_cal(rtok, n_cal=1000)
    n_cal = len(cal_passages)

    g_body_ids_list, r_body_ids_list, align_weights_list = [], [], []
    for p in cal_passages:
        g_ids, r_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, rtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids); r_body_ids_list.append(r_ids); align_weights_list.append(aw)

    cal_lens = [len(r_body_ids_list[i]) for i in range(n_cal)]
    p_max = max(cal_lens)
    l_tot = r_hdr_len + p_max
    rng = np.random.default_rng(42)
    val_p = set(rng.permutation(n_cal)[:150].tolist())

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp13_arm2_"))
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
            donor_cache_tr.append(Xtr); donor_cache_va.append(Xva); donor_gram_inv.append(np.linalg.inv(G))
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
        h_chk = mx.array(H_drift_np[:2])
        ref_out = inner.layers[0](h_chk, causal_mask_mx, None)
        our_out, _, _ = run_phi4_layer_with_optional_kv(inner.layers[0], h_chk, causal_mask_mx, r_hdr_len)
        mx.eval(ref_out, our_out)
        mdiff = float(mx.max(mx.abs(ref_out - our_out)))
        print(f"  Self-check batched runner vs native Phi-4-mini layer 0: max_abs_diff = {mdiff:.6f}", flush=True)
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
                _, kb, vb = phi4_split_qkv(layer.self_attn, xn)
                kb = kb[:, r_hdr_len:, :]
                vb = vb[:, r_hdr_len:, :]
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

            mu2, sd2, Wk2, bk2, Wv2, bv2, r_keep = exp12.solve_arm2_generic(X_seq, yk_drift, yv_drift, n_kv_heads, head_dim)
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
                h_next, _, _ = run_phi4_layer_with_optional_kv(
                    layer, mx.array(H_drift_np[s:e]), causal_mask_mx, r_hdr_len,
                    k_body_inject=mx.array(k_inj), v_body_inject=mx.array(v_inj),
                )
                mx.eval(h_next)
                H_drift_np[s:e] = np.array(h_next.astype(mx.float16))
            del k_hat_flat, v_hat_flat

            arm2.append({"top_k": top_k_seq, "mu": mu2, "std": sd2, "Wk": Wk2, "bk": bk2, "Wv": Wv2, "bv": bv2})
            if rl % 8 == 0 or rl == n_r_layers - 1:
                print(f"  ARM2 Phi-4 layer {rl:2d}/{n_r_layers - 1} ({time.time() - t_a:5.1f}s) | r2={r2_seq:.3f} | r_keep={r_keep}/{kv_dim}", flush=True)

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

    tmp_dir2 = Path(tempfile.mkdtemp(prefix="exp13_cal_"))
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

    # ===== PHASE C: PRECOMPUTE FROZEN PHI-4 TEACHER TOP-64 PROBS =====
    print("\n=== PHASE C: PRECOMPUTE FROZEN PHI-4 TEACHER TOP-64 PROBS & ARM2 BASE KV (250 PAIRS) ===", flush=True)
    t_pre = time.time()
    header_kv = build_phi4_header_kv(rm, r_hdr_ids)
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
        for rl in range(n_r_layers):
            a = arm2[rl]
            Wk_eff = a["Wk"].copy()
            Wv_eff = a["Wv"].copy()
            if bridge_mod is not None:
                Wk_eff = Wk_eff + np.array((bridge_mod.uk[rl] @ bridge_mod.vk[rl]).astype(mx.float32))
                Wv_eff = Wv_eff + np.array((bridge_mod.uv[rl] @ bridge_mod.vv[rl]).astype(mx.float32))
            for ti in range(n_test):
                src_ti = ((ti + 1) % n_test) if shuffle else ti
                tx = np.concatenate([p for gi in a["top_k"] for p in (test_g_kw[gi][src_ti], test_g_v[gi][src_ti])], axis=1).astype(np.float32)
                tx = (tx - a["mu"]) / a["std"]
                pkts[ti][rl] = (tx @ Wk_eff + a["bk"], tx @ Wv_eff + a["bv"])
        return pkts

    def eval_pkts(arm_name: str, pkts):
        def run_eval(pkt_layers, query_text, max_tokens=72):
            suf_ids = rtok.encode(query_text + r_suffix_tail, add_special_tokens=False)
            return exp12.greedy_generate_from_kv_generic(rm, rtok, header_kv, pkt_layers, suf_ids, stop_ids, max_tokens=max_tokens)

        s_hits, s_tot, s_det = 0, 0, []
        for j, sp in enumerate(exp9v2.SPECIALISTS):
            rep = run_eval(exp12.to_receiver_roped_kv(rm, pkts[j], r_hdr_len), sp["query"], max_tokens=64)
            sc = exp9v2.score_concepts(rep, sp["concepts"])
            s_hits += sc[1]; s_tot += sc[2]
            s_det.append({"id": sp["id"], "score": f"{sc[1]}/{sc[2]}", "reply": rep[:130]})

        stitched = exp9v2.stitch_packets(pkts[:3], strip_prefix_n=0)
        rep_m = run_eval(exp12.to_receiver_roped_kv(rm, stitched, r_hdr_len), exp9v2.CROSS_MESH_QUERY["query"], max_tokens=96)
        sc_m = exp9v2.score_concepts(rep_m, exp9v2.CROSS_MESH_QUERY["concepts"])

        r_hits, r_tot, r_det = 0, 0, []
        for j, rl in enumerate(exp9v2.RULES):
            rep = run_eval(exp12.to_receiver_roped_kv(rm, pkts[3 + j], r_hdr_len), rl["query"], max_tokens=64)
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

    print("\n=== STEP 0 BASELINES (CROSS-PASSAGE SHUFFLED CONTROL & ARM2 SEQUENTIAL FLOOR) ===", flush=True)
    res_shuf = eval_pkts("SHUFFLED_CONTROL", build_test_pkts(None, shuffle=True))
    res_arm2 = eval_pkts("ARM2_PHI4_SEQ", build_test_pkts(None, shuffle=False))

    # ===== PHASE D: END-TO-END FROZEN-PHI4 32-LAYER LM-HEAD KL =====
    print("\n=== PHASE D: END-TO-END FROZEN-PHI4 LM-HEAD KL (FOLDABLE LINEAR r=16, 212 TR / 38 VAL) ===", flush=True)
    t_kl = time.time()
    d_ins = [arm2[rl]["Wk"].shape[0] for rl in range(n_r_layers)]
    bridge = exp12.FoldableLowRankBridgeGeneric(d_ins, kv_dim=kv_dim, rank=RANK)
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
            q, k_c, v_c = phi4_split_qkv(attn, xn)
            q = q.reshape(1, S, attn.n_heads, head_dim).transpose(0, 2, 1, 3)
            k_c = k_c.reshape(1, S, attn.n_kv_heads, head_dim).transpose(0, 2, 1, 3)
            v_c = v_c.reshape(1, S, attn.n_kv_heads, head_dim).transpose(0, 2, 1, 3)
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

    print("\n=== PHASE E: FINAL BLIND 17-ITEM EVAL (EXP15_PHI4_LOWLR_POLISH) ===", flush=True)
    res_13 = eval_pkts("EXP15_PHI4_LOWLR_POLISH", build_test_pkts(bridge, shuffle=False))

    results = {
        "donor": exp7.DONOR_ID,
        "recipient": PHI4_ID,
        "best_ep": best_ep,
        "best_val_kl": round(best_val, 5),
        "val_curve": val_curve,
        "elapsed_kl_s": round(time.time() - t_kl, 1),
        "elapsed_total_s": round(time.time() - t0, 1),
        "arms": {
            "SHUFFLED_CONTROL": res_shuf,
            "ARM2_PHI4_SEQ": res_arm2,
            "EXP15_PHI4_LOWLR_POLISH": res_13,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 15 COMPLETE in {results['elapsed_total_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
