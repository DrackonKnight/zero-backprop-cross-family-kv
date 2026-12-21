#!/usr/bin/env python3
"""
1,000-Anchor Strictly Blind Qwen2.5-3B -> Gemma-4-E4B Procrustes Transfer Test
- enable_thinking=False on Gemma-4-E4B-it (prevents <|channel> token steal)
- ~1,000 diverse factual/semantic training anchors (ZERO overlap with 50 held-out blind test facts)
- Compares PCA ranks k in [64, 128, 256] + full Procrustes vs Blind Baseline, Shuffled Control, and Self-Swap Ceiling.
"""
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
import numpy as np

OMEGA_AD = 0.034072810335421394

# ---------------------------------------------------------------------------
# 1. STRICTLY HELD-OUT BLIND TEST SET (50 facts) — ZERO overlap with anchors!
#    Recipient (Gemma) ONLY sees blind_q during test (NEVER sees the subject).
# ---------------------------------------------------------------------------
HELD_OUT_TEST = [
    ("What is the capital of France?", "What is the capital of the country?", "Paris"),
    ("What is the capital of Japan?", "What is the capital of the country?", "Tokyo"),
    ("What is the capital of Germany?", "What is the capital of the country?", "Berlin"),
    ("What is the capital of Italy?", "What is the capital of the country?", "Rome"),
    ("What is the capital of Spain?", "What is the capital of the country?", "Madrid"),
    ("What is the capital of Austria?", "What is the capital of the country?", "Vienna"),
    ("What is the capital of Poland?", "What is the capital of the country?", "Warsaw"),
    ("What is the capital of Greece?", "What is the capital of the country?", "Athens"),
    ("What is the capital of Egypt?", "What is the capital of the country?", "Cairo"),
    ("What is the capital of Russia?", "What is the capital of the country?", "Moscow"),
    ("What is the capital of China?", "What is the capital of the country?", "Beijing"),
    ("What is the capital of South Korea?", "What is the capital of the country?", "Seoul"),
    ("What is the capital of Sweden?", "What is the capital of the country?", "Stockholm"),
    ("What is the capital of Norway?", "What is the capital of the country?", "Oslo"),
    ("What is the capital of Finland?", "What is the capital of the country?", "Helsinki"),
    ("What is the capital of Hungary?", "What is the capital of the country?", "Budapest"),
    ("What is the capital of Czechia?", "What is the capital of the country?", "Prague"),
    ("What is the capital of Thailand?", "What is the capital of the country?", "Bangkok"),
    ("What is the capital of Canada?", "What is the capital of the country?", "Ottawa"),
    ("What is the capital of Australia?", "What is the capital of the country?", "Canberra"),
    ("What is the chemical symbol for Gold?", "What is the chemical symbol for the element?", "Au"),
    ("What is the chemical symbol for Silver?", "What is the chemical symbol for the element?", "Ag"),
    ("What is the chemical symbol for Iron?", "What is the chemical symbol for the element?", "Fe"),
    ("What is the chemical symbol for Copper?", "What is the chemical symbol for the element?", "Cu"),
    ("What is the chemical symbol for Sodium?", "What is the chemical symbol for the element?", "Na"),
    ("What is the chemical symbol for Potassium?", "What is the chemical symbol for the element?", "K"),
    ("What is the chemical symbol for Mercury?", "What is the chemical symbol for the element?", "Hg"),
    ("What is the chemical symbol for Lead?", "What is the chemical symbol for the element?", "Pb"),
    ("What is the chemical symbol for Carbon?", "What is the chemical symbol for the element?", "C"),
    ("What is the chemical symbol for Oxygen?", "What is the chemical symbol for the element?", "O"),
    ("What is the chemical symbol for Nitrogen?", "What is the chemical symbol for the element?", "N"),
    ("What is the chemical symbol for Helium?", "What is the chemical symbol for the element?", "He"),
    ("What is the chemical symbol for Neon?", "What is the chemical symbol for the element?", "Ne"),
    ("What is the chemical symbol for Platinum?", "What is the chemical symbol for the element?", "Pt"),
    ("What is the chemical symbol for Uranium?", "What is the chemical symbol for the element?", "U"),
    ("What is the primary language spoken in Brazil?", "What is the primary language spoken in the country?", "Portuguese"),
    ("What is the primary language spoken in France?", "What is the primary language spoken in the country?", "French"),
    ("What is the primary language spoken in Germany?", "What is the primary language spoken in the country?", "German"),
    ("What is the primary language spoken in Italy?", "What is the primary language spoken in the country?", "Italian"),
    ("What is the primary language spoken in Japan?", "What is the primary language spoken in the country?", "Japanese"),
    ("What is the primary language spoken in Russia?", "What is the primary language spoken in the country?", "Russian"),
    ("What is the primary language spoken in Spain?", "What is the primary language spoken in the country?", "Spanish"),
    ("What is the primary language spoken in Greece?", "What is the primary language spoken in the country?", "Greek"),
    ("What is the primary language spoken in Poland?", "What is the primary language spoken in the country?", "Polish"),
    ("What is the primary language spoken in Sweden?", "What is the primary language spoken in the country?", "Swedish"),
    ("What is the primary language spoken in Turkey?", "What is the primary language spoken in the country?", "Turkish"),
    ("What is the primary language spoken in Vietnam?", "What is the primary language spoken in the country?", "Vietnamese"),
    ("What is the primary language spoken in Thailand?", "What is the primary language spoken in the country?", "Thai"),
    ("What is the primary language spoken in Finland?", "What is the primary language spoken in the country?", "Finnish"),
    ("What is the primary language spoken in Hungary?", "What is the primary language spoken in the country?", "Hungarian"),
]

HELD_OUT_SET = {q for q, _, _ in HELD_OUT_TEST}


def build_anchors():
    """Builds ~1,000 diverse, clean factual anchor questions (strictly disjoint from HELD_OUT_TEST)."""
    anchors = []

    # A. Remaining world capitals (90)
    more_countries = [
        "Portugal","Belgium","Netherlands","Switzerland","Ireland","Iceland","Denmark","Romania","Bulgaria",
        "Serbia","Croatia","Slovakia","Slovenia","Ukraine","Belarus","Lithuania","Latvia","Estonia",
        "Turkey","Iran","Iraq","Saudi Arabia","Israel","Jordan","Lebanon","Syria","Yemen","Oman","Qatar",
        "Kuwait","Bahrain","Pakistan","Afghanistan","India","Bangladesh","Nepal","Sri Lanka","Myanmar",
        "Vietnam","Cambodia","Laos","Malaysia","Indonesia","Philippines","Mongolia","Kazakhstan",
        "Uzbekistan","Turkmenistan","Kyrgyzstan","Tajikistan","Georgia","Armenia","Azerbaijan",
        "Morocco","Algeria","Tunisia","Libya","Sudan","Ethiopia","Kenya","Tanzania","Uganda","Nigeria",
        "Ghana","Senegal","Cameroon","Angola","Zambia","Zimbabwe","Mozambique","Madagascar","Namibia",
        "Botswana","Mexico","Cuba","Jamaica","Haiti","Panama","Colombia","Venezuela","Ecuador","Peru",
        "Bolivia","Chile","Argentina","Uruguay","Paraguay","New Zealand","Fiji","Cyprus","Malta",
    ]
    for c in more_countries:
        anchors.append(f"What is the capital of {c}?")
        anchors.append(f"Which continent is {c} located in?")
        anchors.append(f"What is the official currency of {c}?")

    # B. All 50 US states -> capitals & abbreviations (100)
    us_states = [
        "Alabama","Alaska","Arizona","Arkansas","California","Colorado","Connecticut","Delaware","Florida","Georgia",
        "Hawaii","Idaho","Illinois","Indiana","Iowa","Kansas","Kentucky","Louisiana","Maine","Maryland",
        "Massachusetts","Michigan","Minnesota","Mississippi","Missouri","Montana","Nebraska","Nevada",
        "New Hampshire","New Jersey","New Mexico","New York","North Carolina","North Dakota","Ohio","Oklahoma",
        "Oregon","Pennsylvania","Rhode Island","South Carolina","South Dakota","Tennessee","Texas","Utah",
        "Vermont","Virginia","Washington","West Virginia","Wisconsin","Wyoming",
    ]
    for st in us_states:
        anchors.append(f"What is the capital of the US state of {st}?")
        anchors.append(f"What is the two-letter postal abbreviation for {st}?")

    # C. Remaining chemical elements -> symbols & atomic numbers (130)
    more_elements = [
        "Hydrogen","Lithium","Beryllium","Boron","Fluorine","Magnesium","Aluminum","Silicon","Phosphorus",
        "Sulfur","Chlorine","Argon","Calcium","Scandium","Titanium","Vanadium","Chromium","Manganese",
        "Cobalt","Nickel","Zinc","Gallium","Germanium","Arsenic","Selenium","Bromine","Krypton","Rubidium",
        "Strontium","Yttrium","Zirconium","Niobium","Molybdenum","Ruthenium","Rhodium","Palladium","Cadmium",
        "Indium","Tin","Antimony","Tellurium","Iodine","Xenon","Cesium","Barium","Lanthanum","Cerium",
        "Neodymium","Tungsten","Rhenium","Osmium","Iridium","Thallium","Bismuth","Polonium","Radon",
        "Radium","Thorium","Plutonium","Americium","Curium","Californium","Hafnium","Tantalum","Gadolinium",
    ]
    for el in more_elements:
        anchors.append(f"What is the chemical symbol for {el}?")
        anchors.append(f"What is the atomic number of {el}?")

    # D. Famous cities -> countries (70)
    cities = [
        "London","Manchester","Edinburgh","Dublin","Lisbon","Barcelona","Marseille","Lyon","Milan","Venice",
        "Naples","Florence","Munich","Hamburg","Frankfurt","Zurich","Geneva","Brussels","Amsterdam","Rotterdam",
        "Copenhagen","Gothenburg","Oslo","Bergen","Krakow","Gdansk","Bucharest","Sofia","Belgrade","Zagreb",
        "Istanbul","Izmir","Tehran","Baghdad","Riyadh","Dubai","Doha","Jerusalem","Tel Aviv","Beirut",
        "Mumbai","Delhi","Bangalore","Kolkata","Karachi","Lahore","Dhaka","Kathmandu","Hanoi","Saigon",
        "Singapore","Jakarta","Manila","Shanghai","Guangzhou","Shenzhen","Osaka","Kyoto","Busan","Taipei",
        "Sydney","Melbourne","Auckland","Toronto","Vancouver","Montreal","Chicago","Houston","Miami","Seattle",
    ]
    for ct in cities:
        anchors.append(f"Which country is the city of {ct} in?")

    # E. Antonyms / Opposites (80)
    words = [
        "hot","cold","big","small","fast","slow","light","dark","up","down","left","right","open","closed",
        "hard","soft","high","low","near","far","early","late","young","old","new","ancient","rich","poor",
        "strong","weak","happy","sad","loud","quiet","bright","dim","wet","dry","thick","thin","wide","narrow",
        "deep","shallow","sharp","dull","clean","dirty","empty","full","heavy","smooth","rough","sweet","bitter",
        "brave","timid","calm","angry","true","false","alive","dead","north","south","east","west","day","night",
        "summer","winter","spring","autumn","begin","end","win","lose","push","pull",
    ]
    for w in words:
        anchors.append(f"What is the opposite of {w}?")

    # F. Arithmetic & powers (120)
    for a in range(3, 15):
        for b in range(3, 13):
            anchors.append(f"What is {a} multiplied by {b}?")

    # G. Famous works, inventions, landmarks, science (80)
    misc = [
        "Who wrote Hamlet?","Who wrote The Odyssey?","Who wrote Pride and Prejudice?","Who wrote 1984?",
        "Who wrote The Great Gatsby?","Who wrote Moby Dick?","Who wrote War and Peace?","Who wrote Don Quixote?",
        "Who wrote Frankenstein?","Who wrote Dracula?","Who wrote The Hobbit?","Who wrote Dune?",
        "Who painted the Mona Lisa?","Who painted Starry Night?","Who painted Guernica?","Who sculpted David?",
        "Who composed the Fifth Symphony?","Who composed The Four Seasons?","Who composed The Magic Flute?",
        "Who developed the theory of relativity?","Who formulated the laws of motion?","Who discovered penicillin?",
        "Who proposed evolution by natural selection?","Who invented the telephone?","Who invented the printing press?",
        "What planet is closest to the Sun?","What is the largest planet in our solar system?",
        "What is the red planet?","What planet has the most prominent rings?","What is Earth's natural satellite?",
        "What is the largest ocean on Earth?","What is the longest river in Africa?","What is the tallest mountain on Earth?",
        "What is the largest desert in Africa?","What gas do plants absorb during photosynthesis?",
        "What organ pumps blood through the human body?","What is the powerhouse of the cell?",
        "What is the boiling point of water in Celsius?","What is the freezing point of water in Celsius?",
        "How many continents are on Earth?","How many planets are in our solar system?",
        "How many days are in a standard year?","How many hours are in a day?","How many minutes are in an hour?",
        "What is the square root of 144?","What is the square root of 169?","What is the square root of 225?",
        "What is the capital of Denmark?","What is the capital of Ireland?","What is the capital of Belgium?",
        "What is the capital of Switzerland?","What is the capital of Iceland?","What is the capital of Argentina?",
        "What is the capital of Peru?","What is the capital of Chile?","What is the capital of Colombia?",
        "What is the primary language spoken in Netherlands?","What is the primary language spoken in Norway?",
        "What is the primary language spoken in Denmark?","What is the primary language spoken in Romania?",
        "What is the primary language spoken in Ukraine?","What is the primary language spoken in Iran?",
        "What is the primary language spoken in Israel?","What is the primary language spoken in Egypt?",
        "What is the primary language spoken in Indonesia?","What is the primary language spoken in China?",
        "What is the primary language spoken in Korea?","What is the primary language spoken in Portugal?",
        "What is the primary language spoken in Czechia?","What is the primary language spoken in Bulgaria?",
        "What is the primary language spoken in Serbia?","What is the primary language spoken in Croatia?",
        "What is the primary language spoken in Mexico?","What is the primary language spoken in Argentina?",
        "What is the primary language spoken in Chile?","What is the primary language spoken in Colombia?",
        "What is the primary language spoken in Peru?","What is the primary language spoken in Cuba?",
        "What is the primary language spoken in Austria?","What is the primary language spoken in Belgium?",
    ]
    anchors.extend(misc)

    # Deduplicate and enforce ZERO overlap with HELD_OUT_TEST
    seen = set()
    clean = []
    for q in anchors:
        if q not in HELD_OUT_SET and q not in seen:
            seen.add(q)
            clean.append(q)
    return clean[:1000]


def get_inner_layers(model):
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    return lm, inner, inner.layers


def fmt_chat(tokenizer, question, is_gemma=False):
    msg = [{"role": "user", "content": f"{question} Answer with one word only."}]
    if is_gemma:
        try:
            return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            pass
    return tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)


def extract_layers(model, tokenizer, questions, layer_indices, is_gemma=False):
    _, _, layers = get_inner_layers(model)
    captured = {}
    orig_calls = {}
    for li in layer_indices:
        orig_calls[li] = layers[li]
        class TapLayer:
            def __init__(self, base, idx):
                self._base = base; self._idx = idx
            def __call__(self, *args, **kwargs):
                out = self._base(*args, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
                captured[self._idx] = h[:, -1, :].astype(mx.float32)
                return out
            def __getattr__(self, name):
                return getattr(self._base, name)
        layers[li] = TapLayer(orig_calls[li], li)

    results = {li: [] for li in layer_indices}
    try:
        for i, q in enumerate(questions):
            fp = fmt_chat(tokenizer, q, is_gemma=is_gemma)
            toks = tokenizer.encode(fp, add_special_tokens=True)
            _ = model(mx.array([toks], dtype=mx.int32))
            mx.eval(*captured.values())
            for li in layer_indices:
                results[li].append(np.asarray(captured[li][0], dtype=np.float32))
            if (i + 1) % 250 == 0:
                print(f"  extracted {i+1}/{len(questions)}", flush=True)
    finally:
        for li, orig in orig_calls.items():
            layers[li] = orig
    return {li: np.stack(results[li], axis=0) for li in layer_indices}


def fit_procrustes(Za, Zb, center=True, match_scale=True, pca_rank=256):
    Za64 = Za.astype(np.float64)
    Zb64 = Zb.astype(np.float64)
    if center:
        mu_a = Za64.mean(axis=0); mu_b = Zb64.mean(axis=0)
        Ac = Za64 - mu_a; Bc = Zb64 - mu_b
    else:
        mu_a = np.zeros(Za64.shape[1]); mu_b = np.zeros(Zb64.shape[1])
        Ac, Bc = Za64, Zb64

    if pca_rank is not None and pca_rank < min(Ac.shape[0], Ac.shape[1], Bc.shape[1]):
        _, _, Vta = np.linalg.svd(Ac, full_matrices=False)
        _, _, Vtb = np.linalg.svd(Bc, full_matrices=False)
        Va = Vta[:pca_rank].T
        Vb = Vtb[:pca_rank].T
        Ak = Ac @ Va
        Bk = Bc @ Vb
        U, _, Vt = np.linalg.svd(Bk.T @ Ak, full_matrices=False)
        Rk = U @ Vt
        if np.linalg.det(Rk) < 0:
            U[:, -1] *= -1.0
            Rk = U @ Vt
        M_proj = (Va @ Rk.T) @ Vb.T
        scale = float(np.linalg.norm(Bk, "fro") / max(np.linalg.norm(Ak, "fro"), OMEGA_AD)) if match_scale else 1.0
        return mu_a.astype(np.float32), mu_b.astype(np.float32), scale, M_proj.astype(np.float32)

    U, _, Vt = np.linalg.svd(Bc.T @ Ac, full_matrices=False)
    R = U @ Vt
    scale = float(np.linalg.norm(Bc, "fro") / max(np.linalg.norm(Ac, "fro"), OMEGA_AD)) if match_scale else 1.0
    return mu_a.astype(np.float32), mu_b.astype(np.float32), scale, R.T.astype(np.float32)


def apply_procrustes(Z, params):
    mu_a, mu_b, scale, M_proj = params
    return mu_b + scale * ((Z - mu_a) @ M_proj)


def eval_blind(model, tokenizer, items, layer_b, injected_vecs=None):
    _, _, layers = get_inner_layers(model)
    orig = layers[layer_b]
    cur = [None]
    if injected_vecs is not None:
        class InjLayer:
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
        layers[layer_b] = InjLayer(orig)

    t1, t5, samples = 0, 0, []
    try:
        for k, (full_q, blind_q, ans) in enumerate(items):
            cur[0] = mx.array(injected_vecs[k]) if injected_vecs is not None else None
            fp = fmt_chat(tokenizer, blind_q, is_gemma=True)
            toks = tokenizer.encode(fp, add_special_tokens=True)
            logits = model(mx.array([toks], dtype=mx.int32))[0, -1, :]
            mx.eval(logits)
            lnp = np.asarray(logits.astype(mx.float32))
            top5_ids = np.argsort(lnp)[-5:][::-1].tolist()
            top5_strs = [tokenizer.decode([tid]).strip() for tid in top5_ids]
            al = ans.lower()
            def match(s):
                sl = s.lower()
                if len(al) <= 2: return sl == al
                return sl.startswith(al[:4]) or (al.startswith(sl) and len(sl) >= 3)
            h1 = match(top5_strs[0])
            h5 = any(match(s) for s in top5_strs)
            t1 += int(h1); t5 += int(h5)
            if k < 12:
                samples.append((full_q, ans, top5_strs[:3], h1, h5))
    finally:
        layers[layer_b] = orig
    n = len(items)
    return t1 / n, t5 / n, samples


def main():
    t0 = time.time()
    anchors = build_anchors()
    test_qs = [q for q, _, _ in HELD_OUT_TEST]
    all_qs = anchors + test_qs
    n_tr = len(anchors)
    print(f"Dataset: {n_tr} train anchors + {len(test_qs)} strictly held-out blind test facts (0 overlap)", flush=True)

    # Probe tight window around the winning L27 -> L33 pair
    q_cand = [25, 27, 29, 31]
    g_cand = [31, 33, 35, 37]

    print("\n=== STEP 1: EXTRACT QWEN2.5-3B HIDDEN STATES ===", flush=True)
    qm, qtok = mlx_lm.load("mlx-community/Qwen2.5-3B-Instruct-4bit")
    q_states = extract_layers(qm, qtok, all_qs, q_cand, is_gemma=False)
    del qm, qtok; gc.collect(); mx.clear_cache()

    print("\n=== STEP 2: EXTRACT GEMMA-4-E4B HIDDEN STATES (enable_thinking=False) ===", flush=True)
    gm, gtok = mlx_lm.load("mlx-community/gemma-4-e4b-it-4bit")
    g_states = extract_layers(gm, gtok, all_qs, g_cand, is_gemma=True)

    # Split held-out into 15 val (layer/rank pick) + 35 strictly blind test
    val_items = HELD_OUT_TEST[:15]
    test_items = HELD_OUT_TEST[15:]
    val_sl = slice(n_tr, n_tr + 15)
    test_sl = slice(n_tr + 15, n_tr + 50)

    print("\n=== STEP 3: FUNCTIONAL LAYER & RANK SWEEP ON 15 VAL FACTS ===", flush=True)
    best = None
    best_score = (-1.0, -1.0)
    for la in q_cand:
        for lb in g_cand:
            for rk in (128, 256):
                p = fit_procrustes(q_states[la][:n_tr], g_states[lb][:n_tr], center=True, match_scale=True, pca_rank=rk)
                zv = apply_procrustes(q_states[la][val_sl], p)
                v1, v5, _ = eval_blind(gm, gtok, val_items, lb, zv)
                if (v1, v5) > best_score:
                    best_score = (v1, v5)
                    best = (la, lb, rk)
                    print(f"  new best (Qwen L{la} -> Gemma L{lb}, rank={rk}): val top1={v1*100:.1f}%, top5={v5*100:.1f}%", flush=True)

    la, lb, rk = best
    print(f"\nSelected: Qwen L{la} -> Gemma L{lb} (PCA rank={rk}, val top1={best_score[0]*100:.1f}%, top5={best_score[1]*100:.1f}%)", flush=True)

    print("\n=== STEP 4: STRICTLY BLIND 5-ARM EVALUATION ON 35 HELD-OUT TEST FACTS ===", flush=True)
    b1, b5, _ = eval_blind(gm, gtok, test_items, lb, None)

    p_new = fit_procrustes(q_states[la][:n_tr], g_states[lb][:n_tr], center=True, match_scale=True, pca_rank=rk)
    p_old = fit_procrustes(q_states[la][:n_tr], g_states[lb][:n_tr], center=False, match_scale=False, pca_rank=None)

    z_new = apply_procrustes(q_states[la][test_sl], p_new)
    z_old = apply_procrustes(q_states[la][test_sl], p_old)
    z_shuf = np.roll(z_new, shift=9, axis=0)
    z_self = g_states[lb][test_sl]

    s1, s5, _ = eval_blind(gm, gtok, test_items, lb, z_shuf)
    o1, o5, _ = eval_blind(gm, gtok, test_items, lb, z_old)
    n1, n5, samples = eval_blind(gm, gtok, test_items, lb, z_new)
    c1, c5, _ = eval_blind(gm, gtok, test_items, lb, z_self)

    summary = {
        "donor": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "recipient": "mlx-community/gemma-4-e4b-it-4bit (enable_thinking=False)",
        "train_anchors": n_tr,
        "val_facts": len(val_items),
        "test_facts": len(test_items),
        "selected": {"qwen_layer": la, "gemma_layer": lb, "pca_rank": rk},
        "arms": {
            "1_blind_baseline_no_injection": {"top1": round(b1*100, 1), "top5": round(b5*100, 1)},
            "2_shuffled_donor_control": {"top1": round(s1*100, 1), "top5": round(s5*100, 1)},
            "3_old_uncentered_unscaled_procrustes": {"top1": round(o1*100, 1), "top5": round(o5*100, 1)},
            "4_new_centered_scaled_procrustes": {"top1": round(n1*100, 1), "top5": round(n5*100, 1)},
            "5_gemma_self_swap_ceiling": {"top1": round(c1*100, 1), "top5": round(c5*100, 1)},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("\n=== FINAL 1,000-ANCHOR BLIND RESULTS ===")
    print(json.dumps(summary, indent=2))
    print("\n=== SAMPLE HELD-OUT BLIND PREDICTIONS (Arm 4) ===")
    for fq, ans, top3, h1, h5 in samples:
        tag = "TOP1" if h1 else ("TOP5" if h5 else "MISS")
        print(f"  [{tag}] {fq} -> expected='{ans}' | Gemma(blind) top3={top3}")

    out_path = Path(__file__).parent / "blind_qwen_to_gemma_1000_results.json"
    out_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
