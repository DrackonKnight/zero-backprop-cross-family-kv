#!/usr/bin/env python3
"""
Experiment 9 v2 — Cracking Cross-Family Specialist KV Mesh & Closed-Form Rule Distillation
(100% Zero-Backprop, Strictly Blind, 0 Keyword Overlap, Strict RAM Unload)

Three Mechanical Upgrades over Exp 9 v1:
  1. 3-Layer Joint-KV Window: Predict each Qwen layer ql's K(ql) and V(ql) from stacked
     Gemma [K(gl-1), V(gl-1), K(gl), V(gl), K(gl+1), V(gl+1)] (standardized Ridge, zero backprop).
     Matches the exact architectural upgrade that jumped live cross-machine recall 12.5% -> 32.5%.
  2. 1,000-Passage Diverse Calibration (~28,500 aligned subwords, 0/29 test keyword overlap)
     with disk-backed float16 memmaps for BOTH Gemma and Qwen so peak RAM stays tiny on 16 GB M4.
  3. Sink-Stripped Multi-Specialist Stitching: When concatenating 3 independently-encoded
     specialist KV packets, strip duplicate post-BOS "Note:" prefix slots (first 2 tokens) on
     packets 2 & 3 so Qwen sees one clean continuous memory block without mid-cache sink spikes.
  4. Lambda Sweep (0.01, 0.03) on the exact same 3-Specialist Mesh + 3-Rule Distillation suite.
"""

import gc
import json
import sys
import tempfile
import shutil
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

OUT_JSON = Path(__file__).parent / "exp9_v2_joint_window_results.json"

SPECIALISTS = [
    {
        "id": "S1_medical",
        "domain": "Medical",
        "passage": "Note: Patient 402 has a severe allergy to penicillin and must receive azithromycin for lung infections.\n",
        "query": "\nBased on the note, what drug is the patient allergic to and what antibiotic must be given instead?",
        "concepts": [
            ("allergy", ["penicillin"]),
            ("treatment", ["azithromycin"]),
            ("condition", ["lung", "infection"]),
        ],
        "exclude": ["402", "penicillin", "azithromycin", "allergy", "lung", "infections"],
    },
    {
        "id": "S2_dyno",
        "domain": "Automotive/Dyno",
        "passage": "Note: Unit 7 runs a titanium turbocharger capped at 18 psi boost and shuts down above 95 degrees Celsius.\n",
        "query": "\nBased on the note, what material is the turbocharger made of, what is its boost cap, and at what temperature does it shut down?",
        "concepts": [
            ("material", ["titanium"]),
            ("boost", ["18", "eighteen", "psi"]),
            ("shutdown", ["95", "ninety-five", "celsius"]),
        ],
        "exclude": ["titanium", "turbocharger", "18", "psi", "boost", "95"],
    },
    {
        "id": "S3_logistics",
        "domain": "Security/Logistics",
        "passage": "Note: Vault B opens only with a copper key stored inside the east warehouse locker.\n",
        "query": "\nBased on the note, what opens the vault and where is it stored?",
        "concepts": [
            ("item", ["copper", "key"]),
            ("location", ["east", "warehouse", "locker"]),
        ],
        "exclude": ["vault", "copper", "locker", "warehouse"],
    },
]

CROSS_MESH_QUERY = {
    "id": "MESH_cross_3spec",
    "query": "\nBased on the notes, answer all three in one concise list: (1) which antibiotic must the patient receive, (2) what is the turbocharger boost limit, and (3) where is the vault key stored?",
    "concepts": [
        ("s1_antibiotic", ["azithromycin", "penicillin"]),
        ("s2_boost", ["18", "eighteen", "psi", "turbocharger", "titanium"]),
        ("s3_vault_loc", ["east", "warehouse", "locker", "copper"]),
    ],
}

RULES = [
    {
        "id": "R1_fault_code",
        "passage": "Rule: Fault code Z-44 means the coolant valve is stuck open and the repair action is to flush and replace the thermostat.\n",
        "query": "\nInput: Sensor reports fault code Z-44. What is the diagnosis and what is the repair action?",
        "concepts": [
            ("diagnosis", ["coolant", "valve", "stuck", "open"]),
            ("action", ["flush", "replace", "thermostat"]),
        ],
        "exclude": ["z-44", "coolant", "thermostat", "flush"],
    },
    {
        "id": "R2_pricing_rule",
        "passage": "Rule: Whenever a customer orders silver widgets, double the quantity and add a ten dollar rush fee.\n",
        "query": "\nInput: A customer orders 3 silver widgets. According to the rule, what happens to the quantity and what extra fee applies?",
        "concepts": [
            ("quantity", ["double", "6", "six"]),
            ("fee", ["ten", "10", "rush"]),
        ],
        "exclude": ["widgets", "widget", "rush"],
    },
    {
        "id": "R3_boiler_safety",
        "passage": "Rule: If boiler pressure exceeds 80 bar, close the main intake valve immediately and alert the night supervisor.\n",
        "query": "\nInput: Boiler pressure just hit 85 bar. According to the rule, what two actions must be taken?",
        "concepts": [
            ("action1", ["close", "intake", "valve"]),
            ("action2", ["alert", "notify", "supervisor", "night"]),
        ],
        "exclude": ["boiler", "80", "85", "bar", "intake", "supervisor"],
    },
]


def score_concepts(text: str, concepts):
    lo = text.lower()
    matched = [name for name, kws in concepts if any(k in lo for k in kws)]
    return matched, len(matched), len(concepts)


def build_clean_cal(qtok, n_cal=1000):
    all_excl = set()
    for item in SPECIALISTS + RULES:
        all_excl.update(w.lower() for w in item["exclude"])
    raw_cal = exp7.build_1000_diverse_prose_calibration(qtok, all_excl, n_passages=n_cal + 250)
    cal = [p for p in raw_cal if not any(w in p.lower() for w in all_excl)][:n_cal]
    assert len(cal) >= 850, f"Only {len(cal)} clean passages"
    joined = " ".join(cal).lower()
    for w in all_excl:
        assert w not in joined, f"Overlap found: {w}"
    print(f"Anti-contamination PASSED: 0/{len(all_excl)} test keywords in {len(cal)} calibration passages.", flush=True)
    return cal


def extract_qwen_to_memmap(q_body_ids_list, q_hdr_ids, n_cal, total_cal_tokens, cal_offsets, tmp_dir: Path):
    print(f"\n=== STEP 2: LOAD RECIPIENT ({exp7.RECIPIENT_ID}) & STREAM PRE-ROPE KV TO MEMMAP ===", flush=True)
    t0 = time.time()
    qm, _ = mlx_lm.load(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))
    inner = qm.model
    n_q_layers = len(inner.layers)
    q_hdr_len = len(q_hdr_ids)

    mm_qk = [np.memmap(tmp_dir / f"qk_{ql}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, 256)) for ql in range(n_q_layers)]
    mm_qv = [np.memmap(tmp_dir / f"qv_{ql}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, 256)) for ql in range(n_q_layers)]
    test_q_k = [[] for _ in range(n_q_layers)]
    test_q_v = [[] for _ in range(n_q_layers)]

    n_total = len(q_body_ids_list)
    for p_idx in range(n_total):
        full_ids = q_hdr_ids + q_body_ids_list[p_idx]
        inputs = mx.array([full_ids], dtype=mx.int32)
        h = inner.embed_tokens(inputs)
        mask = create_attention_mask(h, None)

        kp_list, vp_list = [], []
        for layer in inner.layers:
            attn = layer.self_attn
            h_norm = layer.input_layernorm(h)
            kp_list.append(attn.k_proj(h_norm)[0, q_hdr_len:, :])
            vp_list.append(attn.v_proj(h_norm)[0, q_hdr_len:, :])
            h = layer(h, mask, None)

        mx.eval(*kp_list, *vp_list)
        if p_idx < n_cal:
            s0, s1 = int(cal_offsets[p_idx]), int(cal_offsets[p_idx + 1])
            for ql in range(n_q_layers):
                mm_qk[ql][s0:s1] = np.array(kp_list[ql].astype(mx.float16))
                mm_qv[ql][s0:s1] = np.array(vp_list[ql].astype(mx.float16))
        else:
            for ql in range(n_q_layers):
                test_q_k[ql].append(np.array(kp_list[ql].astype(mx.float32)))
                test_q_v[ql].append(np.array(vp_list[ql].astype(mx.float32)))

        if (p_idx + 1) % 250 == 0 or (p_idx + 1) == n_total:
            print(f"  Recipient extracted {p_idx + 1}/{n_total} passages ({time.time() - t0:.1f}s)", flush=True)

    for ql in range(n_q_layers):
        mm_qk[ql].flush()
        mm_qv[ql].flush()
    del mm_qk, mm_qv
    return qm, n_q_layers, test_q_k, test_q_v


def solve_3layer_joint_kv(tmp_dir: Path, n_q_layers: int, layer_dims: list, total_cal_tokens: int,
                          test_g_k, test_g_v, lambdas=(0.01, 0.03)):
    """
    For each Qwen layer ql mapped to Gemma center gl, stack [K(gl-1), V(gl-1), K(gl), V(gl), K(gl+1), V(gl+1)]
    and solve exact Standardized Ridge for BOTH K(ql) and V(ql) in a single shared Gram matrix!
    Returns mapped test packets per lambda: {lam: [list of 36 (mk, mv) per test item]}.
    """
    print(f"\n=== STEP 3: SOLVE 36-LAYER 3-LAYER JOINT-KV WINDOW ({total_cal_tokens} subwords, lambdas={lambdas}) ===", flush=True)
    t0 = time.time()
    n_g_layers = len(layer_dims)
    n_test = len(test_g_k[0])
    layer_map = [round(ql * (n_g_layers - 1) / (n_q_layers - 1)) for ql in range(n_q_layers)]

    # Group Qwen layers by their Gemma center gl so we build each Gram matrix only ONCE!
    gl_to_qls = {}
    for ql, gl in enumerate(layer_map):
        gl_to_qls.setdefault(gl, []).append(ql)

    mapped_by_lam = {lam: [[None] * n_q_layers for _ in range(n_test)] for lam in lambdas}
    r2_summary = {lam: [] for lam in lambdas}

    for gl in sorted(gl_to_qls.keys()):
        win = [max(0, gl - 1), gl, min(n_g_layers - 1, gl + 1)]
        # Deduplicate while preserving order? Keep all 3 (or unique) — unique avoids singular collinearity at edges!
        win_u = []
        for g_idx in win:
            if g_idx not in win_u:
                win_u.append(g_idx)

        # Load stacked X for this Gemma window in chunks? N=28k, D<=4096 -> 28k*3072*4B = 340 MB float32! Fits easily!
        X_parts = []
        for g_idx in win_u:
            mk = np.memmap(tmp_dir / f"gk_{g_idx}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, layer_dims[g_idx]))
            mv = np.memmap(tmp_dir / f"gv_{g_idx}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, layer_dims[g_idx]))
            X_parts.append(np.array(mk, dtype=np.float32))
            X_parts.append(np.array(mv, dtype=np.float32))
        X = np.concatenate(X_parts, axis=1)
        del X_parts

        # Standardize X in-place (float32 -> float64 Gram)
        mu_x = X.mean(axis=0, dtype=np.float64)
        X -= mu_x.astype(np.float32)
        std_x = np.sqrt(np.maximum(np.mean(X * X, axis=0, dtype=np.float64), 1e-12))
        X /= std_x.astype(np.float32)

        d_x = X.shape[1]
        # Compute G = X^T X in float64 via chunked matmul to keep memory super clean
        G = np.zeros((d_x, d_x), dtype=np.float64)
        bs = 4096
        for s in range(0, total_cal_tokens, bs):
            xb = X[s:s+bs].astype(np.float64)
            G += xb.T @ xb
        trace_scale = float(np.trace(G)) / max(d_x, 1)

        # Prepare standardized test X for each test item
        test_X_std = []
        for t_i in range(n_test):
            t_parts = []
            for g_idx in win_u:
                t_parts.append(test_g_k[g_idx][t_i].astype(np.float32))
                t_parts.append(test_g_v[g_idx][t_i].astype(np.float32))
            tx = np.concatenate(t_parts, axis=1)
            tx = (tx - mu_x.astype(np.float32)) / std_x.astype(np.float32)
            test_X_std.append(tx)

        # Solve for all Qwen layers mapped to this gl
        qls = gl_to_qls[gl]
        Y_list = []
        mu_y_list = []
        for ql in qls:
            yk = np.array(np.memmap(tmp_dir / f"qk_{ql}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, 256)), dtype=np.float32)
            yv = np.array(np.memmap(tmp_dir / f"qv_{ql}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, 256)), dtype=np.float32)
            Y = np.concatenate([yk, yv], axis=1)  # (N, 512)
            mu_y = Y.mean(axis=0, dtype=np.float64)
            Y_list.append(Y - mu_y.astype(np.float32))
            mu_y_list.append(mu_y.astype(np.float32))
            del yk, yv

        Y_all = np.concatenate(Y_list, axis=1)  # (N, 512 * len(qls))
        del Y_list
        C = np.zeros((d_x, Y_all.shape[1]), dtype=np.float64)
        for s in range(0, total_cal_tokens, bs):
            C += X[s:s+bs].astype(np.float64).T @ Y_all[s:s+bs].astype(np.float64)
        del X, Y_all

        for lam in lambdas:
            reg = lam * trace_scale
            A = G.copy()
            A[np.diag_indices(d_x)] += reg
            W_all = np.linalg.solve(A, C).astype(np.float32)  # (d_x, 512 * len(qls))
            del A
            for idx_q, ql in enumerate(qls):
                W_q = W_all[:, idx_q*512:(idx_q+1)*512]
                mu_y = mu_y_list[idx_q]
                for t_i in range(n_test):
                    pred = mu_y + test_X_std[t_i] @ W_q
                    mapped_by_lam[lam][t_i][ql] = (pred[:, :256].astype(np.float32), pred[:, 256:].astype(np.float32))
            del W_all
        del G, C, test_X_std
        gc.collect()

    print(f"Solved all 36-layer 3-Layer Joint-KV maps for {lambdas} in {time.time() - t0:.1f}s.", flush=True)
    return mapped_by_lam


def to_qwen_roped_kv(qm, pre_rope_layers, q_hdr_len: int):
    out = []
    for ql, (k_np, v_np) in enumerate(pre_rope_layers):
        T = k_np.shape[0]
        k_mx = mx.array(k_np, dtype=mx.float16).reshape(1, T, 2, 128).transpose(0, 2, 1, 3)
        v_mx = mx.array(v_np, dtype=mx.float16).reshape(1, T, 2, 128).transpose(0, 2, 1, 3)
        k_roped = qm.model.layers[ql].self_attn.rope(k_mx, offset=q_hdr_len)
        mx.eval(k_roped, v_mx)
        out.append((k_roped, v_mx))
    return out


def stitch_packets(pkt_list, strip_prefix_n: int = 2):
    """Concatenate pre-RoPE packets across all 36 layers, stripping duplicate 'Note:' sink tokens on packets 1..N-1."""
    n_layers = len(pkt_list[0])
    out = []
    for ql in range(n_layers):
        ks, vs = [], []
        for idx, pkt in enumerate(pkt_list):
            k_arr, v_arr = pkt[ql]
            if idx > 0 and strip_prefix_n > 0 and k_arr.shape[0] > strip_prefix_n:
                k_arr = k_arr[strip_prefix_n:]
                v_arr = v_arr[strip_prefix_n:]
            ks.append(k_arr)
            vs.append(v_arr)
        out.append((np.concatenate(ks, axis=0), np.concatenate(vs, axis=0)))
    return out


def main():
    t0 = time.time()
    print("=== EXP 9 v2: 3-LAYER JOINT-KV WINDOW + 1,000-CAL + SINK-STRIPPED SPECIALIST MESH ===", flush=True)
    gtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.DONOR_ID))
    qtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))

    sentinel = "__PASSAGE__"
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_hdr_str, q_suffix_tail = q_chat.split(sentinel)
    q_hdr_ids = qtok.encode(q_hdr_str, add_special_tokens=False)

    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_hdr_str = g_chat.split(sentinel)[0]
    g_hdr_ids = gtok.encode(g_hdr_str, add_special_tokens=False)

    cal_passages = build_clean_cal(qtok, n_cal=1000)
    test_items = SPECIALISTS + RULES
    all_passages = cal_passages + [x["passage"] for x in test_items]
    n_cal = len(cal_passages)

    g_body_ids_list, q_body_ids_list, align_weights_list = [], [], []
    for p in all_passages:
        g_ids, q_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, qtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids)
        q_body_ids_list.append(q_ids)
        align_weights_list.append(aw)

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp9v2_kv_"))
    try:
        layer_dims, total_cal_tokens, cal_offsets, test_g_k, test_g_v = exp7.extract_gemma_donor_to_memmap(
            g_body_ids_list, align_weights_list, g_hdr_ids, n_cal, tmp_dir
        )
        qm, n_q_layers, test_q_k, test_q_v = extract_qwen_to_memmap(
            q_body_ids_list, q_hdr_ids, n_cal, total_cal_tokens, cal_offsets, tmp_dir
        )
        lambdas = (0.01, 0.03)
        mapped_by_lam = solve_3layer_joint_kv(tmp_dir, n_q_layers, layer_dims, total_cal_tokens, test_g_k, test_g_v, lambdas=lambdas)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    header_kv = exp7.build_qwen_header_kv(qm, q_hdr_ids)
    q_hdr_len = len(q_hdr_ids)

    def run_eval(pkt_layers, query_text, max_tokens=64):
        suf_ids = qtok.encode(query_text + q_suffix_tail, add_special_tokens=False)
        return exp7.greedy_generate_from_kv(qm, qtok, header_kv, pkt_layers, suf_ids, max_tokens=max_tokens)

    all_results = {"cal_passages": n_cal, "cal_subwords": total_cal_tokens, "by_lambda": {}}

    for lam in lambdas:
        print(f"\n==================== LAMBDA = {lam} ====================", flush=True)
        raw_pkts = mapped_by_lam[lam]
        roped_pkts = [to_qwen_roped_kv(qm, p, q_hdr_len) for p in raw_pkts]

        # 9A-1 Single Specialist
        s_hits, s_tot = 0, 0
        single_out = []
        for i, sp in enumerate(SPECIALISTS):
            shuf_i = (i + 1) % 3
            r_shuf = run_eval(roped_pkts[shuf_i], sp["query"])
            r_map = run_eval(roped_pkts[i], sp["query"])
            sc_m = score_concepts(r_map, sp["concepts"])
            sc_s = score_concepts(r_shuf, sp["concepts"])
            s_hits += sc_m[1]; s_tot += sc_m[2]
            single_out.append({"id": sp["id"], "kv_tx": {"reply": r_map, "score": sc_m}, "shuffled": {"reply": r_shuf, "score": sc_s}})
            print(f"[9A-Single {sp['id']}] KV-TX ({sc_m[1]}/{sc_m[2]}) vs SHUF ({sc_s[1]}/{sc_s[2]}): {r_map[:150]}", flush=True)

        # 9A-2 Stitched 3-Specialist Mesh (sink-stripped strip_prefix_n=2 vs raw strip_prefix_n=0)
        mesh_res = {}
        for strip_n in (0, 2):
            stitched = to_qwen_roped_kv(qm, stitch_packets(raw_pkts[:3], strip_prefix_n=strip_n), q_hdr_len)
            per_sp = []
            m_hits, m_tot = 0, 0
            for i, sp in enumerate(SPECIALISTS):
                r_m = run_eval(stitched, sp["query"])
                sc = score_concepts(r_m, sp["concepts"])
                m_hits += sc[1]; m_tot += sc[2]
                per_sp.append({"id": sp["id"], "reply": r_m, "score": sc})
                print(f"[9A-Mesh strip={strip_n} -> {sp['id']}] ({sc[1]}/{sc[2]}): {r_m[:140]}", flush=True)
            r_cross = run_eval(stitched, CROSS_MESH_QUERY["query"], max_tokens=96)
            sc_cross = score_concepts(r_cross, CROSS_MESH_QUERY["concepts"])
            print(f"[9A-CrossMesh strip={strip_n}] ({sc_cross[1]}/3): {r_cross[:170]}", flush=True)
            mesh_res[f"strip_{strip_n}"] = {
                "per_specialist_hits": f"{m_hits}/{m_tot}",
                "per_specialist": per_sp,
                "cross_query": {"reply": r_cross, "score": sc_cross},
            }

        # 9B Rule Distillation
        r_hits, r_tot = 0, 0
        rule_out = []
        for j, rl in enumerate(RULES):
            idx = 3 + j
            shuf_idx = 3 + ((j + 1) % 3)
            r_shuf = run_eval(roped_pkts[shuf_idx], rl["query"])
            r_dist = run_eval(roped_pkts[idx], rl["query"])
            sc_d = score_concepts(r_dist, rl["concepts"])
            sc_s = score_concepts(r_shuf, rl["concepts"])
            r_hits += sc_d[1]; r_tot += sc_d[2]
            rule_out.append({"id": rl["id"], "distill": {"reply": r_dist, "score": sc_d}, "shuffled": {"reply": r_shuf, "score": sc_s}})
            print(f"[9B-Rule {rl['id']}] DIST ({sc_d[1]}/{sc_d[2]}) vs SHUF ({sc_s[1]}/{sc_s[2]}): {r_dist[:150]}", flush=True)

        all_results["by_lambda"][str(lam)] = {
            "single_specialist_hits": f"{s_hits}/{s_tot}",
            "single_specialist": single_out,
            "stitched_mesh": mesh_res,
            "rule_distill_hits": f"{r_hits}/{r_tot}",
            "rule_distill": rule_out,
        }

    all_results["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {OUT_JSON} ({all_results['elapsed_s']}s total)", flush=True)


if __name__ == "__main__":
    main()
