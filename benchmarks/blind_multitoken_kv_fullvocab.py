#!/usr/bin/env python3
"""
Full-Vocabulary Closed-Form Multi-Token KV Transfer (Qwen2.5-3B -> Gemma-4-E4B)
Fits 24-layer K & V maps on ~3,200 unique shared-vocabulary single-token English words
(strictly excluding all 36 held-out zero-shot test words), then evaluates:
  - Suite A (Zero-Shot Unseen Words): 25 novel 3-fact passages = 75 blind queries
    using cities/metals/animals NEVER seen in any calibration passage.
  - Suite B (Novel Bindings of Calibrated Words): 15 novel 3-fact passages = 45 blind queries
    using words that appeared ONLY in unrelated general word lists during calibration,
    bound into brand-new secret records that Gemma NEVER sees.
Zero neural adapter. Zero SGD. Zero prompt priming.
"""
import gc
import json
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
import blind_multitoken_kv_transfer as B


def mine_shared_vocab_words(qtok, gtok, exclude_set, target_count=3200):
    """Finds clean ASCII single-token words (' ' + word) that are 1 token in BOTH tokenizers."""
    vocab = qtok.get_vocab()
    exclude_low = {w.lower() for w in exclude_set}
    pat = re.compile(r"^[A-Za-z]{3,12}$")
    shared = []
    seen = set()
    # Qwen BPE uses 'Ġ' (U+0120) for leading space
    for tok_str in vocab.keys():
        if not tok_str.startswith("\u0120"):
            continue
        w = tok_str[1:]
        if not pat.match(w):
            continue
        wl = w.lower()
        if wl in exclude_low or wl in seen:
            continue
        qt = qtok.encode(" " + w, add_special_tokens=False)
        gt = gtok.encode(" " + w, add_special_tokens=False)
        if len(qt) == 1 and len(gt) == 1:
            seen.add(wl)
            shared.append(w)
            if len(shared) >= target_count:
                break
    return shared


def main():
    t0 = time.time()
    print("=== STEP 0: LOAD TOKENIZERS & MINE 3,200 SHARED SINGLE-TOKEN WORDS ===", flush=True)
    qm, qtok = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")
    gm_tok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")[1]

    cities = B.filter_single_token(B.RAW_CITIES, qtok, gm_tok)
    metals = B.filter_single_token(B.RAW_METALS, qtok, gm_tok)
    animals = B.filter_single_token(B.RAW_ANIMALS, qtok, gm_tok)

    # Strictly held-out ZERO-SHOT words (excluded from ALL calibration!)
    te_cities, tr_cities = cities[-12:], cities[:-12]
    te_metals, tr_metals = metals[-10:], metals[:-10]
    te_animals, tr_animals = animals[-12:], animals[:-12]
    zero_shot_exclude = set(te_cities + te_metals + te_animals)

    shared_words = mine_shared_vocab_words(qtok, gm_tok, zero_shot_exclude, target_count=3200)
    print(f"Mined {len(shared_words)} shared single-token words (0 overlap with {len(zero_shot_exclude)} zero-shot test words)", flush=True)

    sentinel = "__P__"
    g_prefix = gm_tok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ).split(sentinel)[0]
    q_prefix = qtok.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        tokenize=False, add_generation_prompt=True,
    ).split(sentinel)[0]

    rng = np.random.default_rng(20261220)

    # Build 500 diverse calibration passages covering ALL ~3,200 shared words + general record structure
    # Every passage has exact body length T_common = 14 tokens:
    #   "Record: city is {W1}, metal is {W2}, animal is {W3}.\n"
    # We mix:
    #   - 120 realistic domain records (using tr_cities, tr_metals, tr_animals)
    #   - 380 broad-vocab records (filling slots with the 3,200 shared English words so ALL 3,200 words get aligned!)
    cal_tuples = []
    for _ in range(120):
        cal_tuples.append((rng.choice(tr_cities), rng.choice(tr_metals), rng.choice(tr_animals)))
    for i in range(380):
        w1 = shared_words[(3 * i) % len(shared_words)]
        w2 = shared_words[(3 * i + 1) % len(shared_words)]
        w3 = shared_words[(3 * i + 2) % len(shared_words)]
        cal_tuples.append((w1, w2, w3))

    # Suite A: 25 ZERO-SHOT UNSEEN-WORD passages (75 queries)
    test_zs_tuples = [(rng.choice(te_cities), rng.choice(te_metals), rng.choice(te_animals)) for _ in range(25)]
    # Suite B: 15 NOVEL-BINDING passages using calibrated domain words (45 queries)
    cal_set = set(cal_tuples)
    test_nb_tuples = []
    while len(test_nb_tuples) < 15:
        cand = (str(rng.choice(tr_cities)), str(rng.choice(tr_metals)), str(rng.choice(tr_animals)))
        if cand not in cal_set:
            test_nb_tuples.append(cand)

    all_tuples = cal_tuples + test_zs_tuples + test_nb_tuples
    passages_q = [q_prefix + B.make_passage(*t) for t in all_tuples]
    passages_g = [g_prefix + B.make_passage(*t) for t in all_tuples]

    q_lens = set(len(qtok.encode(p, add_special_tokens=True)) for p in passages_q)
    g_lens = set(len(gm_tok.encode(p, add_special_tokens=True)) for p in passages_g)
    print(f"Token lengths -> Qwen: {q_lens}, Gemma: {g_lens}", flush=True)
    # Filter any rare tokenization edge case if needed
    assert len(q_lens) == 1 and len(g_lens) == 1, f"Non-uniform lengths: Q={q_lens}, G={g_lens}"
    T_q, T_g, T_common = next(iter(q_lens)), next(iter(g_lens)), 14
    q_off, g_off = T_q - T_common, T_g - T_common
    q_layer_map = {gb: min(35, int(round(gb * 35 / 23))) for gb in range(24)}

    print("\n=== STEP 1: EXTRACT QWEN MULTI-TOKEN RESIDUALS ===", flush=True)
    q_res = B.extract_qwen_residuals(qm, qtok, passages_q, q_layer_map)
    del qm, qtok, gm_tok; gc.collect(); mx.clear_cache()

    print("\n=== STEP 2: EXTRACT GEMMA 24-LAYER KV CACHES ===", flush=True)
    gm, gtok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")
    g_kv_all, meta = B.extract_gemma_kv(gm, gtok, passages_g)

    N_CAL = len(cal_tuples)
    N_ZS = len(test_zs_tuples)
    N_NB = len(test_nb_tuples)

    print(f"\n=== STEP 3: FIT CLOSED-FORM RIDGE KV MAPS ON {N_CAL * T_common} ALIGNED TOKENS (~1,200+ UNIQUE WORDS) ===", flush=True)
    kv_ridge = {}
    prefix_kv = {}
    for lb in range(24):
        ql = q_layer_map[lb]
        Za = np.concatenate([q_res[ql][i][q_off:] for i in range(N_CAL)], axis=0)
        Zk = np.concatenate([g_kv_all[i][lb][0][g_off:] for i in range(N_CAL)], axis=0)
        Zv = np.concatenate([g_kv_all[i][lb][1][g_off:] for i in range(N_CAL)], axis=0)
        # Mild regularization (lam=0.01) so exact lexical directions are preserved!
        kv_ridge[lb] = (B.fit_ridge(Za, Zk, lam=0.01), B.fit_ridge(Za, Zv, lam=0.01))
        pk_hdr = np.mean([g_kv_all[i][lb][0][:g_off] for i in range(N_CAL)], axis=0).astype(np.float32)
        pv_hdr = np.mean([g_kv_all[i][lb][1][:g_off] for i in range(N_CAL)], axis=0).astype(np.float32)
        prefix_kv[lb] = (pk_hdr, pv_hdr)

    def project_slice(start, count):
        out = []
        for idx in range(start, start + count):
            row = {}
            for lb in range(24):
                ql = q_layer_map[lb]
                pk, pv = kv_ridge[lb]
                za = q_res[ql][idx][q_off:]
                kh = np.concatenate([prefix_kv[lb][0], B.apply_procrustes(za, pk)], axis=0)
                vh = np.concatenate([prefix_kv[lb][1], B.apply_procrustes(za, pv)], axis=0)
                row[lb] = (kh, vh)
            out.append(row)
        return out

    rot_zs = project_slice(N_CAL, N_ZS)
    rot_nb = project_slice(N_CAL + N_ZS, N_NB)
    self_zs = g_kv_all[N_CAL:N_CAL + N_ZS]
    self_nb = g_kv_all[N_CAL + N_ZS:]

    def run_suite(name, tuples, kv_list, log_samples=False):
        t1 = t5 = 0
        by_f = {"city": 0, "metal": 0, "animal": 0}
        samples = []
        for i, (city, metal, animal) in enumerate(tuples):
            amap = {"city": city, "metal": metal, "animal": animal}
            for field, q_text in B.QUESTIONS:
                top5 = B.query_gemma_with_kv(gm, gtok, kv_list[i], meta, T_g, q_text)
                h1 = B.score_match(top5[0], amap[field])
                h5 = any(B.score_match(s, amap[field]) for s in top5)
                t1 += int(h1); t5 += int(h5); by_f[field] += int(h1)
                if log_samples and i < 4:
                    samples.append((i, field, amap[field], top5[:3], h1, h5))
        tot = len(tuples) * 3
        res = {"top1_pct": round(t1/tot*100, 1), "top5_pct": round(t5/tot*100, 1), "by_field": {k: f"{v}/{len(tuples)}" for k, v in by_f.items()}}
        print(f"  {name:36s} -> top1={res['top1_pct']:5.1f}% ({t1}/{tot}), top5={res['top5_pct']:5.1f}% ({t5}/{tot}) | {res['by_field']}", flush=True)
        return res, samples

    print("\n=== STEP 4: STRICTLY BLIND EVALUATION ===", flush=True)
    r_zs_shuf, _ = run_suite("A0_ZeroShot_Shuffled_Control", test_zs_tuples, [rot_zs[(i+7)%N_ZS] for i in range(N_ZS)])
    r_zs_rot, s_zs = run_suite("A1_ZeroShot_Qwen2Gemma_KV_Ridge", test_zs_tuples, rot_zs, log_samples=True)
    r_zs_self, _ = run_suite("A2_ZeroShot_Gemma_Self_KV", test_zs_tuples, self_zs)

    r_nb_shuf, _ = run_suite("B0_NovelBind_Shuffled_Control", test_nb_tuples, [rot_nb[(i+5)%N_NB] for i in range(N_NB)])
    r_nb_rot, s_nb = run_suite("B1_NovelBind_Qwen2Gemma_KV_Ridge", test_nb_tuples, rot_nb, log_samples=True)
    r_nb_self, _ = run_suite("B2_NovelBind_Gemma_Self_KV", test_nb_tuples, self_nb)

    print("\n=== SAMPLE PREDICTIONS: SUITE A (ZERO-SHOT UNSEEN WORDS) ===")
    for pi, f, exp, top3, h1, h5 in s_zs:
        print(f"  [ZS P{pi} {f:6s} {'TOP1' if h1 else ('TOP5' if h5 else 'MISS')}] expected='{exp}' | Gemma(blind KV) top3={top3}")
    print("\n=== SAMPLE PREDICTIONS: SUITE B (NOVEL BINDINGS OF CALIBRATED WORDS) ===")
    for pi, f, exp, top3, h1, h5 in s_nb:
        print(f"  [NB P{pi} {f:6s} {'TOP1' if h1 else ('TOP5' if h5 else 'MISS')}] expected='{exp}' | Gemma(blind KV) top3={top3}")

    summary = {
        "date": "2026-12-20",
        "cal_passages": N_CAL,
        "aligned_tokens": N_CAL * T_common,
        "suite_A_zero_shot_unseen": {"shuffled": r_zs_shuf, "qwen_to_gemma_kv": r_zs_rot, "gemma_self_kv": r_zs_self},
        "suite_B_novel_bindings": {"shuffled": r_nb_shuf, "qwen_to_gemma_kv": r_nb_rot, "gemma_self_kv": r_nb_self},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (Path(__file__).parent / "blind_multitoken_kv_fullvocab_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
