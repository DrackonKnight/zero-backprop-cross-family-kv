#!/usr/bin/env python3
"""
Experiment 11C — Save ARM2 Sequential W_final + End-to-End Frozen-Qwen LM-Head KL
on Foldable Linear r=16 Bridge (W_final + U @ V, ZERO runtime overhead).

Key Exp 11C Design:
  1. Phase A: Build (fast float32 BLAS Gram + float64 solve) & save ARM2 Sequential W_final
     to disk (arm2_sequential_wfinal.npz) so we NEVER eat that solve again.
  2. Phase B: 250 diverse zero-overlap calibration pairs (125 Q&A + 125 real next-token
     continuations) rich in rare entities, technical terms, numbers + units, and rules
     (verified 0/29 overlap with blind test keywords).
  3. Phase C: End-to-end frozen-Qwen LM-head Top-64 exact-partition KL through ALL 36
     layers simultaneously into foldable linear r=16 (Uk, Vk, Uv, Vv), zero-init so
     Step 0 == exact ARM2 (9/17).
  4. NO Reynolds re-projection after adding U @ V — tail dimensions stay unconstrained
     so KL restores sharp rare-entity/numeric directions while keeping Rules at 5/6.
  5. Fold W_eff = W_final + U @ V (zero inference overhead) & save exp11c_e2e_kl_wfinal.npz.
"""

import gc
import json
import math
import re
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
from transformers import AutoTokenizer
import numpy as np

EXP7_DIR = Path("./")
sys.path.insert(0, str(EXP7_DIR))
import blind_sharp_entities_prerope_kv as exp7

SCRATCH_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRATCH_DIR))
import test_exp9_v2_joint_window as exp9v2
import test_exp11c_pre_closed_form_sequential as exp11c_pre

ARM2_NPZ = SCRATCH_DIR / "arm2_sequential_wfinal.npz"
EXP11C_NPZ = SCRATCH_DIR / "exp11c_e2e_kl_wfinal.npz"
OUT_JSON = SCRATCH_DIR / "exp11c_e2e_kl_bridge_results.json"

RANK = 16
LR = 2e-4
WD = 1e-2
EPOCHS = 12
PATIENCE = 3
ACCUM_STEPS = 4
TOP_K_TEACHER = 64
DELTA_L2_REG = 1e-3


def solve_arm2_fast(X_np: np.ndarray, yk_np: np.ndarray, yv_np: np.ndarray):
    """Fast float32 BLAS Gram + float64 solve + Reynolds Omega*K + Per-Head Norm Match."""
    N, d_x = X_np.shape
    mu_x = X_np.mean(axis=0, dtype=np.float64)
    Xc = X_np - mu_x.astype(np.float32)
    std_x = np.sqrt(np.maximum(np.mean(Xc * Xc, axis=0, dtype=np.float64), 1e-12))
    Xc /= std_x.astype(np.float32)

    # Fast float32 BLAS matmul (~6x faster on M4 Accelerate) then float64 solve
    G = (Xc.T @ Xc).astype(np.float64)
    mu_k = yk_np.mean(axis=0, dtype=np.float64)
    mu_v = yv_np.mean(axis=0, dtype=np.float64)
    yk_c = (yk_np - mu_k.astype(np.float32))
    yv_c = (yv_np - mu_v.astype(np.float32))
    XtYk = (Xc.T @ yk_c).astype(np.float64)
    XtYv = (Xc.T @ yv_c).astype(np.float64)

    reg = 0.01 * (float(np.trace(G)) / max(d_x, 1))
    G[np.diag_indices(d_x)] += reg
    Wk = np.linalg.solve(G, XtYk)
    Wv = np.linalg.solve(G, XtYv)
    bk = mu_k.copy()
    bv = mu_v.copy()

    # Reynolds In-Manifold Projection on native Qwen Keys
    cov_k = (yk_c.T @ yk_c).astype(np.float64) / max(N, 1)
    eigvals, eigvecs = np.linalg.eigh(cov_k)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[idx_desc], 0.0)
    eigvecs = eigvecs[:, idx_desc]
    cum_var = np.cumsum(eigvals) / max(float(np.sum(eigvals)), 1e-12)
    r_keep = max(32, min(int(np.searchsorted(cum_var, exp11c_pre.REYNOLDS_VAR_KEEP)) + 1, 240))
    U_r = eigvecs[:, :r_keep]
    P_qwen = U_r @ U_r.T
    M_rey = P_qwen + exp11c_pre.OMEGA_K * (np.eye(256, dtype=np.float64) - P_qwen)
    Wk = Wk @ M_rey

    # Per-head Frobenius norm match
    k_pred = Xc @ Wk.astype(np.float32) + bk.astype(np.float32)
    v_pred = Xc @ Wv.astype(np.float32) + bv.astype(np.float32)
    sk_vec = np.ones(256, dtype=np.float64)
    sv_vec = np.ones(256, dtype=np.float64)
    for h_idx in range(2):
        sl = slice(h_idx * 128, (h_idx + 1) * 128)
        sk = min(max(float(np.linalg.norm(yk_np[:, sl])) / max(float(np.linalg.norm(k_pred[:, sl])), 1e-8), 0.5), 2.0)
        sv = min(max(float(np.linalg.norm(yv_np[:, sl])) / max(float(np.linalg.norm(v_pred[:, sl])), 1e-8), 0.5), 2.0)
        sk_vec[sl] = sk
        sv_vec[sl] = sv

    Wk = (Wk * sk_vec[None, :]).astype(np.float32)
    bk = (bk * sk_vec).astype(np.float32)
    Wv = (Wv * sv_vec[None, :]).astype(np.float32)
    bv = (bv * sv_vec).astype(np.float32)
    return mu_x.astype(np.float32), std_x.astype(np.float32), Wk, bk, Wv, bv, r_keep


def build_or_load_arm2(gtok, qtok, q_hdr_ids, g_hdr_ids, qm):
    """Build ARM2 sequential W_final once (fast ~4-6 min) and save to arm2_sequential_wfinal.npz."""
    if ARM2_NPZ.exists():
        print(f"=== PHASE A: LOADING SAVED ARM2 WEIGHTS FROM {ARM2_NPZ.name} ===", flush=True)
        z = np.load(ARM2_NPZ, allow_pickle=False)
        n_q = int(z["n_q_layers"])
        arm2 = []
        for ql in range(n_q):
            arm2.append({
                "top_k": z[f"top_k_{ql}"].tolist(),
                "mu": z[f"mu_{ql}"],
                "std": z[f"std_{ql}"],
                "Wk": z[f"Wk_{ql}"],
                "bk": z[f"bk_{ql}"],
                "Wv": z[f"Wv_{ql}"],
                "bv": z[f"bv_{ql}"],
            })
        return arm2

    print("=== PHASE A: BUILDING & SAVING ARM2 SEQUENTIAL W_FINAL (FAST FLOAT32 BLAS) ===", flush=True)
    t0 = time.time()
    q_hdr_len = len(q_hdr_ids)
    cal_passages = exp9v2.build_clean_cal(qtok, n_cal=1000)
    n_cal = len(cal_passages)

    g_body_ids_list, q_body_ids_list, align_weights_list = [], [], []
    for p in cal_passages:
        g_ids, q_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, qtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids)
        q_body_ids_list.append(q_ids)
        align_weights_list.append(aw)

    cal_lens = [len(q_body_ids_list[i]) for i in range(n_cal)]
    p_max = max(cal_lens)
    l_tot = q_hdr_len + p_max
    rng = np.random.default_rng(42)
    val_p = set(rng.permutation(n_cal)[:150].tolist())

    tmp_dir = Path(tempfile.mkdtemp(prefix="exp11c_arm2_"))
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

        inner = qm.model
        n_q_layers = len(inner.layers)
        pad_id = qtok.pad_token_id if qtok.pad_token_id is not None else qtok.eos_token_id
        tok_mat = np.full((n_cal, l_tot), pad_id, dtype=np.int32)
        for i in range(n_cal):
            seq = q_hdr_ids + q_body_ids_list[i]
            tok_mat[i, :len(seq)] = seq

        H_drift_np = np.zeros((n_cal, l_tot, 2048), dtype=np.float16)
        for s in range(0, n_cal, 32):
            e = min(s + 32, n_cal)
            h0 = inner.embed_tokens(mx.array(tok_mat[s:e], dtype=mx.int32))
            mx.eval(h0)
            H_drift_np[s:e] = np.array(h0.astype(mx.float16))

        causal_mask_mx = create_attention_mask(mx.zeros((1, l_tot, 1), dtype=mx.float16), None)
        arm2 = []
        save_dict = {"n_q_layers": np.array(n_q_layers, dtype=np.int32)}

        for ql in range(n_q_layers):
            layer = inner.layers[ql]
            yk_drift = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            yv_drift = np.zeros((total_cal_tokens, 256), dtype=np.float32)
            for s in range(0, n_cal, 32):
                e = min(s + 32, n_cal)
                hb = mx.array(H_drift_np[s:e])
                xn = layer.input_layernorm(hb)
                kb = layer.self_attn.k_proj(xn)[:, q_hdr_len:, :]
                vb = layer.self_attn.v_proj(xn)[:, q_hdr_len:, :]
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
                k=exp11c_pre.TOP_K_DONORS,
            )
            parts = []
            for gi in top_k_seq:
                d = layer_dims[gi]
                parts.append(np.array(np.memmap(tmp_dir / f"gkw_{gi}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32))
                parts.append(np.array(np.memmap(tmp_dir / f"gv_{gi}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, d)), dtype=np.float32))
            X_seq = np.concatenate(parts, axis=1)
            del parts

            mu2, sd2, Wk2, bk2, Wv2, bv2, r_keep = solve_arm2_fast(X_seq, yk_drift, yv_drift)
            X_seq -= mu2; X_seq /= sd2
            k_hat_flat = X_seq @ Wk2 + bk2
            v_hat_flat = X_seq @ Wv2 + bv2
            del X_seq

            for s in range(0, n_cal, 32):
                e = min(s + 32, n_cal)
                bsz = e - s
                k_inj = np.zeros((bsz, p_max, 256), dtype=np.float32)
                v_inj = np.zeros((bsz, p_max, 256), dtype=np.float32)
                for bi, pi in enumerate(range(s, e)):
                    L = cal_lens[pi]
                    k_inj[bi, :L] = k_hat_flat[cal_offsets[pi]:cal_offsets[pi + 1]]
                    v_inj[bi, :L] = v_hat_flat[cal_offsets[pi]:cal_offsets[pi + 1]]
                h_next, _, _ = exp11c_pre.run_qwen_layer_with_optional_kv(
                    layer, mx.array(H_drift_np[s:e]), causal_mask_mx, q_hdr_len,
                    k_body_inject=mx.array(k_inj), v_body_inject=mx.array(v_inj),
                )
                mx.eval(h_next)
                H_drift_np[s:e] = np.array(h_next.astype(mx.float16))
            del k_hat_flat, v_hat_flat

            arm2.append({"top_k": top_k_seq, "mu": mu2, "std": sd2, "Wk": Wk2, "bk": bk2, "Wv": Wv2, "bv": bv2})
            save_dict[f"top_k_{ql}"] = np.array(top_k_seq, dtype=np.int32)
            save_dict[f"mu_{ql}"] = mu2
            save_dict[f"std_{ql}"] = sd2
            save_dict[f"Wk_{ql}"] = Wk2
            save_dict[f"bk_{ql}"] = bk2
            save_dict[f"Wv_{ql}"] = Wv2
            save_dict[f"bv_{ql}"] = bv2
            if ql % 6 == 0 or ql == n_q_layers - 1:
                print(f"  ARM2 layer {ql:2d}/35 ({time.time() - t0:5.1f}s) | r2={r2_seq:.3f} | r_keep={r_keep}", flush=True)

        np.savez(ARM2_NPZ, **save_dict)
        print(f"  Saved ARM2 sequential W_final -> {ARM2_NPZ.name} ({ARM2_NPZ.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        del H_drift_np, donor_cache_tr, donor_cache_va, donor_gram_inv, save_dict
        gc.collect(); mx.clear_cache()
        return arm2
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_250_rich_cal_pairs(n_pairs: int = 250):
    """
    Build 250 diverse zero-overlap calibration pairs (125 Q&A + 125 real next-token continuations)
    packed with rare proper nouns, technical compounds, alloys, fault codes, exact numbers+units,
    and procedural rules. Strictly anti-contaminated (0/29 test keywords).
    """
    rng = np.random.default_rng(20261222)
    drugs = [
        ("ceftriaxone", "doxycycline"), ("vancomycin", "clarithromycin"), ("meropenem", "rifampin"),
        ("fluconazole", "voriconazole"), ("amoxicillin", "levofloxacin"), ("metronidazole", "linezolid"),
        ("ciprofloxacin", "gentamicin"), ("piperacillin", "ertapenem"), ("ketoconazole", "terbinafine"),
        ("cephalexin", "minocycline"), ("tobramycin", "amikacin"), ("clindamycin", "tigecycline"),
    ]
    alloys = ["inconel", "vanadium", "tungsten", "beryllium", "molybdenum", "zirconium", "niobium", "tantalum", "cobalt-chrome", "hastelloy", "monel", "nitinol"]
    units_press = ["14 atm", "22 atm", "29 atm", "37 atm", "44 atm", "53 kPa", "128 kPa", "240 kPa", "42 MPa", "73 MPa", "112 MPa", "135 MPa"]
    locations = [
        "north hangar bay", "south cryo annex", "west turbine alcove", "sublevel bunker B4",
        "central telemetry rack", "upper gantry alcove", "dockside staging shed", "auxiliary kiln room",
        "mezzanine relay cabinet", "basement manifold alcove", "outer perimeter shed", "foundry tool crib",
    ]
    keys_tools = [
        "brass hex driver", "ceramic torque wrench", "magnetized security badge", "knurled cobalt pin",
        "insulated breaker wand", "knurled bronze latch", "stamped aluminum fob", "optical calibration prism",
    ]
    codes = ["E-29", "F-72", "C-38", "M-71", "K-24", "V-53", "H-27", "P-55", "T-84", "B-49", "D-77", "N-32"]
    subsystems = [
        "hydraulic manifold", "cryogenic purge line", "stator cooling jacket", "auxiliary fuel rail",
        "vacuum ballast chamber", "stator heat exchanger", "exhaust scrubber tower", "bearing oil sump",
    ]
    actions = [
        "vent the bypass header and log the timestamp", "engage the secondary isolator and cut drive power",
        "rinse the return circuit with nitrogen for 75 seconds", "trip the manual latch and inspect the gasket",
        "throttle flow down to 40 percent and page dispatch", "switch to backup bus B and halt the compressor",
    ]
    items_rule = ["amber gaskets", "ceramic nozzles", "braided hoses", "graphite seals", "nickel bushings", "quartz sleeves"]
    people = ["Dr. Kowalski", "Engineer Patel", "Captain Morales", "Technician Novak", "Director Chen", "Inspector Okafor", "Analyst Lindqvist", "Foreman Alverez"]
    safe_doses = [125, 225, 250, 325, 350, 425, 450, 525, 550, 725, 750, 825]
    safe_rpms = [4200, 4400, 4800, 5200, 5400, 5800, 7200, 7400, 7800, 8200, 8400]
    safe_slots = [23, 27, 31, 34, 42, 47, 52, 58, 73, 79, 84, 88]
    safe_fees = [14, 22, 24, 27, 32, 34, 37, 42, 44]
    safe_wards = [2, 3, 4, 5, 7, 8, 9, 12, 14, 15, 17]

    # Forbidden test keywords (strict 0/29 check)
    forbidden = set()
    def _add_strs(obj):
        if isinstance(obj, str):
            if len(obj) >= 3:
                forbidden.add(obj.lower())
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _add_strs(item)
    for x in (exp9v2.SPECIALISTS + exp9v2.RULES + [exp9v2.CROSS_MESH_QUERY]):
        _add_strs(x["concepts"])
    forbidden.update(["benzylpenicillin", "azithromycin", "titanium", "18 psi", "copper key", "east warehouse", "z-44", "silver widget", "80 bar", "85 bar", "close the main valve"])

    pairs = []
    for i in range(n_pairs):
        kind = i % 4
        is_qa = (i % 2 == 0)  # 125 Q&A + 125 continuations
        p_name = people[i % len(people)]

        if kind == 0:
            d1, d2 = drugs[int(rng.integers(0, len(drugs)))]
            dose = f"{safe_doses[int(rng.integers(0, len(safe_doses)))]} mg"
            ward = f"Ward {safe_wards[int(rng.integers(0, len(safe_wards)))]}{chr(65 + (i % 6))}"
            passage = f"Clinical chart ({ward}, {p_name}): Patient has a documented adverse intolerance to {d1}. Administer {d2} at {dose} every 12 hours instead."
            if is_qa:
                q = "\nQuestion: Which compound must be avoided for this patient, and what substitute and dose should be given?"
                ans = f"Avoid {d1} and administer {d2} at {dose} every 12 hours."
            else:
                q = ""
                ans = f" Pharmacy verified that {d1} is strictly contraindicated and dispensed {d2} ({dose}) for {ward}."
        elif kind == 1:
            al = alloys[int(rng.integers(0, len(alloys)))]
            pr = units_press[int(rng.integers(0, len(units_press)))]
            rpm = f"{safe_rpms[int(rng.integers(0, len(safe_rpms)))]} rpm"
            passage = f"Bench test memo ({p_name}): The prototype impeller housing is milled from {al} and rated up to {pr} at {rpm} continuous load."
            if is_qa:
                q = "\nQuestion: What alloy is the impeller housing made of, and what are its pressure and speed ratings?"
                ans = f"The impeller housing is milled from {al}, rated up to {pr} at {rpm}."
            else:
                q = ""
                ans = f" Exceeding {pr} or {rpm} on the {al} housing voids the bench certification immediately."
        elif kind == 2:
            loc = locations[int(rng.integers(0, len(locations)))]
            kt = keys_tools[int(rng.integers(0, len(keys_tools)))]
            bay = f"Slot {safe_slots[int(rng.integers(0, len(safe_slots)))]}"
            passage = f"Facility inventory note ({p_name}): The sealed archive cabinet requires the {kt}, which is kept in the {loc} inside {bay}."
            if is_qa:
                q = "\nQuestion: What tool unlocks the archive cabinet and where is it stored?"
                ans = f"It requires the {kt}, stored in the {loc} inside {bay}."
            else:
                q = ""
                ans = f" Staff must return the {kt} to {bay} in the {loc} before shift handover."
        else:
            code = codes[int(rng.integers(0, len(codes)))]
            sub = subsystems[int(rng.integers(0, len(subsystems)))]
            act = actions[int(rng.integers(0, len(actions)))]
            it = items_rule[int(rng.integers(0, len(items_rule)))]
            mult = int(rng.choice([2, 3, 4]))
            fee = safe_fees[int(rng.integers(0, len(safe_fees)))]
            if i % 8 == 3:
                passage = f"Operations rule ({p_name}): Whenever sensor code {code} triggers on the {sub}, operators must immediately {act}."
                if is_qa:
                    q = f"\nQuestion: Sensor code {code} just triggered. Which subsystem is affected and what step is required?"
                    ans = f"Code {code} affects the {sub}; operators must {act}."
                else:
                    q = ""
                    ans = f" Ignoring code {code} on the {sub} without completing the procedure to {act} will trip the interlock."
            else:
                qty = int(rng.choice([2, 3, 4, 5, 7]))
                passage = f"Billing policy ({p_name}): When a client orders {it}, multiply the order count by {mult} and add a ${fee} handling surcharge."
                if is_qa:
                    q = f"\nQuestion: A client orders {qty} {it}. What is the final count and surcharge?"
                    ans = f"Multiply {qty} by {mult} for {qty * mult} {it} and add a ${fee} handling surcharge."
                else:
                    q = ""
                    ans = f" For example, an order of {qty} {it} becomes {qty * mult} units plus the ${fee} surcharge."

        full_text = (passage + " " + q + " " + ans).lower()
        for fw in forbidden:
            assert not re.search(r"\b" + re.escape(fw) + r"\b", full_text), f"Contamination detected: {fw} in {full_text}"
        pairs.append({"passage": passage, "query": q, "answer": ans, "is_qa": is_qa})

    print(f"Built {len(pairs)} rich zero-overlap calibration pairs (125 Q&A + 125 continuations, 0 forbidden hits).", flush=True)
    return pairs


class FoldableLowRankBridge(nn.Module):
    """Unconstrained tail-restoring linear rank-16 residual bridge: folds straight into W_final!"""
    def __init__(self, d_ins: list, rank: int = RANK):
        super().__init__()
        self.uk = []
        self.vk = []
        self.uv = []
        self.vv = []
        for d_in in d_ins:
            sc = 1.0 / math.sqrt(d_in)
            self.uk.append(mx.random.normal((d_in, rank)) * sc)
            self.vk.append(mx.zeros((rank, 256)))  # Step 0 == exact ARM2!
            self.uv.append(mx.random.normal((d_in, rank)) * sc)
            self.vv.append(mx.zeros((rank, 256)))


def main():
    t0 = time.time()
    print("=== EXP 11C: ARM2 SEQUENTIAL SAVE + END-TO-END FROZEN-QWEN LM-HEAD KL (FOLDABLE r=16) ===", flush=True)
    gtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.DONOR_ID))
    qtok = AutoTokenizer.from_pretrained(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))

    sentinel = "__PASSAGE__"
    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_hdr_ids = gtok.encode(g_chat.split(sentinel)[0], add_special_tokens=False)
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_hdr_str, q_suffix_tail = q_chat.split(sentinel)
    q_hdr_ids = qtok.encode(q_hdr_str, add_special_tokens=False)
    q_hdr_len = len(q_hdr_ids)

    qm, _ = mlx_lm.load(exp7.resolve_cached_snapshot(exp7.RECIPIENT_ID))
    inner = qm.model
    n_q_layers = len(inner.layers)

    # Phase A: Build or load saved ARM2 sequential W_final
    arm2 = build_or_load_arm2(gtok, qtok, q_hdr_ids, g_hdr_ids, qm)

    # Phase B: Build 250 rich zero-overlap pairs + 6 blind test items
    cal_pairs = build_250_rich_cal_pairs(n_pairs=250)
    test_items = exp9v2.SPECIALISTS + exp9v2.RULES
    n_pairs = len(cal_pairs)
    all_passages = [p["passage"] for p in cal_pairs] + [x["passage"] for x in test_items]

    g_body_ids_list, q_body_ids_list, align_weights_list = [], [], []
    for p in all_passages:
        g_ids, q_ids, aw = exp7.build_subword_overlap_alignment(p, gtok, qtok, len(g_hdr_ids))
        g_body_ids_list.append(g_ids)
        q_body_ids_list.append(q_ids)
        align_weights_list.append(aw)

    # Extract whitened Gemma donor K/V for the 250 cal pairs + 6 test passages (fast: ~35s!)
    print("\n=== PHASE B: EXTRACT GEMMA DONOR KV FOR 250 RICH PAIRS + 6 TEST ITEMS ===", flush=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp11c_cal_"))
    try:
        layer_dims, total_cal_tokens, cal_offsets, test_g_k, test_g_v = exp7.extract_gemma_donor_to_memmap(
            g_body_ids_list, align_weights_list, g_hdr_ids, n_pairs, tmp_dir
        )
        n_g_layers = len(layer_dims)
        n_test = len(test_g_k[0])

        # Load all 250 passages' whitened Gemma K and raw V into RAM (~20 MB total!)
        cal_g_kw = []
        cal_g_v = []
        test_g_kw = [[None] * n_test for _ in range(n_g_layers)]
        for gl in range(n_g_layers):
            dim = layer_dims[gl]
            mk = np.array(np.memmap(tmp_dir / f"gk_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            mv = np.array(np.memmap(tmp_dir / f"gv_{gl}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, dim)), dtype=np.float32)
            cal_g_kw.append(exp11c_pre.fwht_headwise(mk))
            cal_g_v.append(mv)
            for ti in range(n_test):
                test_g_kw[gl][ti] = exp11c_pre.fwht_headwise(test_g_k[gl][ti])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Precompute per-pair standardized donor features X_pair[i][l] and ARM2 base (Kb, Vb)
    # Plus native Qwen teacher top-64 probs on continuation/Q&A target tokens!
    print("\n=== PHASE C: PRECOMPUTE FROZEN QWEN TEACHER TOP-64 PROBS & ARM2 BASE KV (250 PAIRS) ===", flush=True)
    t_pre = time.time()
    header_kv = exp7.build_qwen_header_kv(qm, q_hdr_ids)
    hdr_k_mx = [header_kv[l][0] for l in range(n_q_layers)]
    hdr_v_mx = [header_kv[l][1] for l in range(n_q_layers)]

    pair_data = []
    for i, pair in enumerate(cal_pairs):
        os_, oe_ = cal_offsets[i], cal_offsets[i + 1]
        body_ids = q_body_ids_list[i]
        if pair["is_qa"]:
            q_ids = qtok.encode(pair["query"] + q_suffix_tail, add_special_tokens=False)
            a_ids = qtok.encode(pair["answer"], add_special_tokens=False)
            cont_ids = q_ids + a_ids
            loss_start = len(q_ids) - 1
            loss_end = len(cont_ids) - 1
        else:
            cont_ids = qtok.encode(pair["answer"], add_special_tokens=False)
            loss_start = 0
            loss_end = len(cont_ids) - 1

        # Native Qwen teacher forward on full (hdr + body + cont)
        full_ids = mx.array([q_hdr_ids + body_ids + cont_ids], dtype=mx.int32)
        h = inner.embed_tokens(full_ids)
        mask = create_attention_mask(h, None)
        for layer in inner.layers:
            h = layer(h, mask, None)
        t_start = q_hdr_len + len(body_ids) + loss_start
        t_end = q_hdr_len + len(body_ids) + loss_end
        t_logits = inner.embed_tokens.as_linear(inner.norm(h[:, t_start:t_end, :]))[0].astype(mx.float32)  # (M, V)
        # Top-K teacher indices & renormalized probs
        top_idx = mx.argpartition(-t_logits, kth=TOP_K_TEACHER, axis=-1)[:, :TOP_K_TEACHER]
        top_val = mx.take_along_axis(t_logits, top_idx, axis=-1)
        top_probs = mx.softmax(top_val, axis=-1)
        h_cont_emb = inner.embed_tokens(mx.array([cont_ids], dtype=mx.int32))
        mx.eval(top_idx, top_probs, h_cont_emb)

        # Donor features & ARM2 base KV for this passage across 36 layers
        xs, kbs, vbs = [], [], []
        for ql in range(n_q_layers):
            a = arm2[ql]
            x_np = np.concatenate([p for gi in a["top_k"] for p in (cal_g_kw[gi][os_:oe_], cal_g_v[gi][os_:oe_])], axis=1).astype(np.float32)
            x_np = (x_np - a["mu"]) / a["std"]
            kb_np = x_np @ a["Wk"] + a["bk"]
            vb_np = x_np @ a["Wv"] + a["bv"]
            xs.append(mx.array(x_np, dtype=mx.float16))
            kbs.append(mx.array(kb_np, dtype=mx.float16))
            vbs.append(mx.array(vb_np, dtype=mx.float16))

        pair_data.append({
            "L_body": len(body_ids),
            "h_cont": h_cont_emb,
            "loss_start": loss_start,
            "loss_end": loss_end,
            "t_idx": top_idx,
            "t_probs": top_probs,
            "xs": xs,
            "kbs": kbs,
            "vbs": vbs,
        })
        if (i + 1) % 50 == 0:
            print(f"  Precomputed {i + 1}/{n_pairs} pairs ({time.time() - t_pre:.1f}s)", flush=True)

    del cal_g_kw, cal_g_v
    gc.collect(); mx.clear_cache()

    # Build test ARM2 base packets first & evaluate ARM2_SAVED_BASE
    def build_test_pkts(bridge_mod=None):
        pkts = [[None] * n_q_layers for _ in range(n_test)]
        for ql in range(n_q_layers):
            a = arm2[ql]
            Wk_eff = a["Wk"].copy()
            Wv_eff = a["Wv"].copy()
            if bridge_mod is not None:
                dWk = np.array((bridge_mod.uk[ql] @ bridge_mod.vk[ql]).astype(mx.float32))
                dWv = np.array((bridge_mod.uv[ql] @ bridge_mod.vv[ql]).astype(mx.float32))
                Wk_eff = Wk_eff + dWk
                Wv_eff = Wv_eff + dWv
            for ti in range(n_test):
                tx = np.concatenate([p for gi in a["top_k"] for p in (test_g_kw[gi][ti], test_g_v[gi][ti])], axis=1).astype(np.float32)
                tx = (tx - a["mu"]) / a["std"]
                pkts[ti][ql] = (tx @ Wk_eff + a["bk"], tx @ Wv_eff + a["bv"])
        return pkts

    def eval_pkts(arm_name: str, pkts):
        def run_eval(pkt_layers, query_text, max_tokens=72):
            suf_ids = qtok.encode(query_text + q_suffix_tail, add_special_tokens=False)
            return exp7.greedy_generate_from_kv(qm, qtok, header_kv, pkt_layers, suf_ids, max_tokens=max_tokens)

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

        tot = s_hits + sc_m[1] + r_hits
        tot_max = s_tot + sc_m[2] + r_tot
        print(f"\n  [{arm_name:22s}] Single={s_hits}/{s_tot} | StitchedMesh={sc_m[1]}/{sc_m[2]} | Rules={r_hits}/{r_tot} | TOTAL={tot}/{tot_max}", flush=True)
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

    print("\n=== STEP 0 BASELINE VERIFICATION (ARM2 SAVED FLOOR) ===", flush=True)
    res_base = eval_pkts("ARM2_SAVED_BASE", build_test_pkts(None))

    # Phase D: End-to-End Frozen-Qwen LM-Head KL Training
    print("\n=== PHASE D: END-TO-END FROZEN-QWEN LM-HEAD KL (FOLDABLE LINEAR r=16, 212 TR / 38 VAL) ===", flush=True)
    t_kl = time.time()
    d_ins = [arm2[ql]["Wk"].shape[0] for ql in range(n_q_layers)]
    bridge = FoldableLowRankBridge(d_ins, rank=RANK)
    opt = optim.AdamW(learning_rate=LR, weight_decay=WD)

    rng_sp = np.random.default_rng(77)
    perm_i = rng_sp.permutation(n_pairs)
    val_ids = perm_i[:38].tolist()
    tr_ids = perm_i[38:].tolist()

    def pair_kl_loss(model, pd):
        h = pd["h_cont"]
        S = h.shape[1]
        L_body = pd["L_body"]
        T_pre = q_hdr_len + L_body
        c_mask = mx.triu(mx.full((S, S), -1e4, dtype=mx.float16), k=1)
        mask = mx.concatenate([mx.zeros((S, T_pre), dtype=mx.float16), c_mask], axis=1)[None, None, :, :]

        reg_acc = mx.array(0.0, dtype=mx.float32)
        for l, layer in enumerate(inner.layers):
            attn = layer.self_attn
            xn = layer.input_layernorm(h)
            q = attn.q_proj(xn).reshape(1, S, attn.n_heads, 128).transpose(0, 2, 1, 3)
            k_c = attn.k_proj(xn).reshape(1, S, attn.n_kv_heads, 128).transpose(0, 2, 1, 3)
            v_c = attn.v_proj(xn).reshape(1, S, attn.n_kv_heads, 128).transpose(0, 2, 1, 3)
            q = attn.rope(q, offset=T_pre)
            k_c = attn.rope(k_c, offset=T_pre)

            x_l = pd["xs"][l].astype(mx.float32)
            dk = (x_l @ model.uk[l]) @ model.vk[l]
            dv = (x_l @ model.uv[l]) @ model.vv[l]
            reg_acc = reg_acc + mx.mean(dk * dk) + mx.mean(dv * dv)

            k_b = (pd["kbs"][l].astype(mx.float32) + dk).astype(mx.float16).reshape(1, L_body, 2, 128).transpose(0, 2, 1, 3)
            v_b = (pd["vbs"][l].astype(mx.float32) + dv).astype(mx.float16).reshape(1, L_body, 2, 128).transpose(0, 2, 1, 3)
            k_b = attn.rope(k_b, offset=q_hdr_len)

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
        return kl + (DELTA_L2_REG / n_q_layers) * reg_acc

    vg = nn.value_and_grad(bridge, pair_kl_loss)

    def eval_val_kl():
        tot_v = 0.0
        for vid in val_ids:
            lv = pair_kl_loss(bridge, pair_data[vid])
            mx.eval(lv)
            tot_v += float(lv)
        return tot_v / len(val_ids)

    def snapshot_bridge():
        return {
            "uk": [np.array(a, copy=True) for a in bridge.uk],
            "vk": [np.array(a, copy=True) for a in bridge.vk],
            "uv": [np.array(a, copy=True) for a in bridge.uv],
            "vv": [np.array(a, copy=True) for a in bridge.vv],
        }

    def restore_bridge(snap):
        bridge.uk = [mx.array(a) for a in snap["uk"]]
        bridge.vk = [mx.array(a) for a in snap["vk"]]
        bridge.uv = [mx.array(a) for a in snap["uv"]]
        bridge.vv = [mx.array(a) for a in snap["vv"]]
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
                acc_grads = {
                    k: [a + b for a, b in zip(acc_grads[k], grads[k])]
                    for k in grads
                }
            acc_n += 1

            if acc_n == ACCUM_STEPS or step_i == len(order) - 1:
                inv_n = 1.0 / acc_n
                # Global grad norm clip (1.0)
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

    # Fold W_eff = W_final + U @ V and save to EXP11C_NPZ (ZERO runtime overhead!)
    save_11c = {"n_q_layers": np.array(n_q_layers, dtype=np.int32)}
    for ql in range(n_q_layers):
        a = arm2[ql]
        Wk_eff = a["Wk"] + np.array((bridge.uk[ql] @ bridge.vk[ql]).astype(mx.float32))
        Wv_eff = a["Wv"] + np.array((bridge.uv[ql] @ bridge.vv[ql]).astype(mx.float32))
        save_11c[f"top_k_{ql}"] = np.array(a["top_k"], dtype=np.int32)
        save_11c[f"mu_{ql}"] = a["mu"]
        save_11c[f"std_{ql}"] = a["std"]
        save_11c[f"Wk_{ql}"] = Wk_eff
        save_11c[f"bk_{ql}"] = a["bk"]
        save_11c[f"Wv_{ql}"] = Wv_eff
        save_11c[f"bv_{ql}"] = a["bv"]
    np.savez(EXP11C_NPZ, **save_11c)
    print(f"  Folded & saved Exp 11C zero-overhead W_eff -> {EXP11C_NPZ.name}", flush=True)

    print("\n=== PHASE E: FINAL BLIND 17-ITEM EVAL (EXP11C_E2E_KL_FOLD) ===", flush=True)
    res_11c = eval_pkts("EXP11C_E2E_KL_FOLD", build_test_pkts(bridge))

    results = {
        "config": {"rank": RANK, "lr": LR, "wd": WD, "epochs": EPOCHS, "patience": PATIENCE, "accum": ACCUM_STEPS, "n_pairs": n_pairs, "top_k_teacher": TOP_K_TEACHER},
        "best_ep": best_ep,
        "best_val_kl": round(best_val, 5),
        "val_curve": val_curve,
        "elapsed_kl_s": round(time.time() - t_kl, 1),
        "elapsed_total_s": round(time.time() - t0, 1),
        "arms": {
            "ARM2_SAVED_BASE": res_base,
            "EXP11C_E2E_KL_FOLD": res_11c,
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== EXP 11C COMPLETE in {results['elapsed_total_s']}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
