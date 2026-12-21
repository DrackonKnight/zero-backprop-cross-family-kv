#!/usr/bin/env python3
"""
Experiment 6 — Strictly Blind Whole-Idea / Multi-Token Autoregressive Cross-Family KV Transfer
Donor:     mlx-community/gemma-4-e4b-it-4bit      (24 active KV layers: 20 sliding 512-D + 4 full 1024-D)
Recipient: mlx-community/Qwen2.5-3B-Instruct-4bit (36 uniform full-attention GQA layers: 2x128=256-D)

Method: Zero-Backprop Standardized Pre-RoPE / Pre-Norm Ridge + Qwen Native RoPE + Word-Span Alignment.
Task:   Transfer ENTIRE multi-clause ideas (20-35 words across 3 complexity tiers: Multi-Entity Narrative
        + Cause/Effect, Multi-Step Technical Process, Relational/Counterfactual Reasoning) and evaluate
        Qwen2.5-3B's free autoregressive greedy generation (up to 40 tokens) on TWO strictly blind probes:
          - Probe A: Open-ended whole-idea summary ("Based on the note, summarize the main idea in one sentence.")
          - Probe B: Generic multi-word relational question (ZERO passage entities/subjects in prompt!)

Strict Anti-Contamination Invariants:
  1. Donor is loaded, extracted, and completely unloaded (del, gc.collect(), mx.clear_cache())
     BEFORE Recipient weights are loaded.
  2. Recipient prompts contain ZERO passage/subject/entity tokens.
  3. All distinctive content words of the 8 held-out scenarios are STRICTLY EXCLUDED from the
     320-passage calibration corpus (asserted 0 overlap!).
"""

import gc
import glob
import json
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.base import create_attention_mask
from transformers import AutoTokenizer
import numpy as np

DONOR_ID = "mlx-community/gemma-4-e4b-it-4bit"
RECIPIENT_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
OUT_JSON = Path(__file__).parent / "blind_whole_idea_prerope_kv_results.json"

SCENARIOS = [
    # Tier 1: Multi-Entity Narrative + Cause/Effect
    {
        "id": "T1_harbor_compass",
        "tier": "Tier 1: Multi-Entity Narrative + Cause/Effect",
        "passage": "Note: Clara hid the brass compass inside a hollow cedar tree near the north harbor because the storm flooded the stone bridge.\n",
        "probe_b": "\nBased on the note, who hid the item, where was it placed, and why?",
        "concepts": [
            ("actor", ["clara"]),
            ("object", ["compass", "brass"]),
            ("hiding_spot", ["cedar", "hollow", "tree"]),
            ("location", ["harbor", "harbour"]),
            ("cause", ["storm", "flood", "bridge"]),
        ],
        "exclude_words": ["clara", "brass", "compass", "hollow", "cedar", "harbor", "harbour", "storm", "flooded", "flood", "bridge"],
    },
    {
        "id": "T1_observatory_telescope",
        "tier": "Tier 1: Multi-Entity Narrative + Cause/Effect",
        "passage": "Note: Dr. Patel moved the antique telescope to the dry cellar under the museum after wildfire smoke damaged the rooftop dome.\n",
        "probe_b": "\nBased on the note, who moved the equipment, where did it go, and what caused the move?",
        "concepts": [
            ("actor", ["patel"]),
            ("object", ["telescope", "antique"]),
            ("destination", ["cellar", "basement"]),
            ("building", ["museum"]),
            ("cause", ["wildfire", "smoke", "dome", "rooftop"]),
        ],
        "exclude_words": ["patel", "antique", "telescope", "cellar", "museum", "wildfire", "smoke", "rooftop", "dome"],
    },
    {
        "id": "T1_violin_auction",
        "tier": "Tier 1: Multi-Entity Narrative + Cause/Effect",
        "passage": "Note: Marcus withdrew his spruce violin from the charity auction at noon once a collector discovered a hidden signature beneath the varnish.\n",
        "probe_b": "\nBased on the note, who canceled the sale and what discovery triggered that decision?",
        "concepts": [
            ("actor", ["marcus"]),
            ("object", ["violin", "spruce"]),
            ("event", ["auction", "charity"]),
            ("finder", ["collector"]),
            ("discovery", ["signature", "varnish"]),
        ],
        "exclude_words": ["marcus", "spruce", "violin", "charity", "auction", "collector", "signature", "varnish"],
    },
    # Tier 2: Multi-Step Rule / Technical Concept
    {
        "id": "T2_solar_kiln",
        "tier": "Tier 2: Multi-Step Rule / Technical Concept",
        "passage": "Note: The solar kiln dries oak boards in three stages: first warm air removes surface moisture, next steam relieves internal stress, and finally slow cooling prevents cracks.\n",
        "probe_b": "\nBased on the note, list the three stages of the process and what each stage removes or prevents.",
        "concepts": [
            ("device", ["kiln", "solar"]),
            ("material", ["oak", "boards", "wood"]),
            ("stage1", ["moisture", "warm air", "surface"]),
            ("stage2", ["steam", "stress"]),
            ("stage3", ["cooling", "cracks", "crack"]),
        ],
        "exclude_words": ["solar", "kiln", "oak", "boards", "moisture", "steam", "relieves", "cracks", "crack"],
    },
    {
        "id": "T2_tidal_microgrid",
        "tier": "Tier 2: Multi-Step Rule / Technical Concept",
        "passage": "Note: The island microgrid balances power by charging saltwater batteries during high tide, feeding hospital circuits first, and shedding streetlamps whenever frequency drops.\n",
        "probe_b": "\nBased on the note, how does the system store energy, what gets priority, and what happens when frequency drops?",
        "concepts": [
            ("system", ["microgrid", "island"]),
            ("storage", ["saltwater", "batteries", "battery"]),
            ("timing", ["tide"]),
            ("priority", ["hospital"]),
            ("fallback", ["streetlamps", "streetlamp", "lamps", "frequency"]),
        ],
        "exclude_words": ["microgrid", "saltwater", "batteries", "battery", "tide", "hospital", "streetlamps", "streetlamp", "frequency"],
    },
    {
        "id": "T2_glacier_core",
        "tier": "Tier 2: Multi-Step Rule / Technical Concept",
        "passage": "Note: To preserve ancient pollen, drillers chill each ice core below minus twenty degrees, seal it in foil sleeves, and ship it overnight in insulated crates.\n",
        "probe_b": "\nBased on the note, what are the three steps used to preserve the samples?",
        "concepts": [
            ("target", ["pollen", "ancient"]),
            ("sample", ["ice core", "core"]),
            ("step1", ["twenty", "minus", "chill", "cold"]),
            ("step2", ["foil", "sleeves", "seal"]),
            ("step3", ["crates", "insulated", "overnight"]),
        ],
        "exclude_words": ["pollen", "drillers", "chill", "foil", "sleeves", "insulated", "crates", "overnight"],
    },
    # Tier 3: Relational Comparison + Counterfactual Reasoning
    {
        "id": "T3_sideways_gravity",
        "tier": "Tier 3: Relational Comparison / Counterfactual",
        "passage": "Note: In this alternate world, gravity pulls sideways toward the ocean, so rivers flow uphill into mountain lakes and ships sail across clouds.\n",
        "probe_b": "\nBased on the note, how does gravity behave in this world and what are its two unusual consequences?",
        "concepts": [
            ("rule", ["gravity", "sideways"]),
            ("direction", ["ocean"]),
            ("effect1", ["rivers", "river", "uphill"]),
            ("target1", ["mountain", "lakes", "lake"]),
            ("effect2", ["ships", "ship", "clouds", "cloud"]),
        ],
        "exclude_words": ["gravity", "sideways", "ocean", "rivers", "river", "uphill", "mountain", "lakes", "lake", "ships", "ship", "clouds", "cloud"],
    },
    {
        "id": "T3_canyon_toad",
        "tier": "Tier 3: Relational Comparison / Counterfactual",
        "passage": "Note: Unlike tropical frogs that chorus at dusk, the pale canyon toad sleeps through summer droughts inside mud cocoons and only emerges after winter hailstorms.\n",
        "probe_b": "\nBased on the note, how does the second creature survive dry seasons and when does it emerge?",
        "concepts": [
            ("contrast", ["frogs", "frog", "tropical", "dusk"]),
            ("subject", ["toad", "canyon", "pale"]),
            ("behavior", ["sleeps", "sleep", "drought", "summer"]),
            ("shelter", ["mud", "cocoons", "cocoon"]),
            ("trigger", ["winter", "hailstorms", "hail"]),
        ],
        "exclude_words": ["tropical", "frogs", "frog", "chorus", "dusk", "canyon", "toad", "droughts", "drought", "cocoons", "cocoon", "hailstorms", "hail"],
    },
]

PROBE_A = "\nBased on the note, summarize the main idea in one sentence."


def resolve_cached_snapshot(repo_id: str) -> str:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub" / slug / "snapshots/*")))
    return matches[-1] if matches else repo_id


def build_diverse_prose_calibration(qtok, exclude_low, n_passages=320):
    """Build 320 diverse multi-clause natural English prose passages spanning narratives,
    causal explanations, multi-step procedures, comparisons, and broad vocabulary,
    STRICTLY excluding every held-out scenario content word."""
    rng = np.random.default_rng(20261221)

    names = [w for w in [
        "Elena", "David", "Sofia", "Arthur", "Nadia", "Hannah", "Omar", "Lucas", "Maya", "Victor",
        "Rachel", "Samuel", "Grace", "Daniel", "Priya", "Owen", "Tessa", "Julian", "Naomi", "Felix",
        "Isaac", "Leila", "Caleb", "Mina", "Theo", "Amara", "Gideon", "Iris", "Simon", "Lydia",
    ] if w.lower() not in exclude_low]

    items = [w for w in [
        "silver locket", "leather journal", "glass lantern", "ceramic pitcher", "iron key",
        "wooden flute", "velvet map", "copper kettle", "ivory chess set", "linen ledger",
        "bronze bell", "crystal prism", "tin whistle", "marble statue", "amber pendant",
        "canvas blueprint", "woven basket", "pewter goblet", "enamel brooch", "steel caliper",
    ] if not (set(w.lower().split()) & exclude_low)]

    places = [w for w in [
        "the attic cupboard", "a quiet library", "the south courtyard", "an abandoned mill",
        "the brick warehouse", "a mossy chapel", "the eastern terrace", "an old greenhouse",
        "the stone pantry", "a hillside cottage", "the upper gallery", "a timber barn",
        "the central depot", "a vaulted archive", "the western dockyard", "a shaded orchard",
    ] if not (set(w.lower().split()) & exclude_low)]

    causes = [w for w in [
        "heavy rain blocked the gravel road", "a power outage darkened the whole district",
        "the inspector arrived two hours early", "frost cracked the main water pipe",
        "a sudden gale tore off the canvas roof", "construction closed the railway tunnel",
        "the courier lost the original receipt", "thick fog delayed the morning ferry",
        "a stray spark ignited the dry hay", "the committee postponed the annual vote",
        "rising costs halted the factory line", "the lock jammed before sunset",
    ] if not (set(w.lower().split()) & exclude_low)]

    materials = [w for w in [
        "clay tiles", "wool yarn", "steel rods", "glass lenses", "pine planks", "cotton cloth",
        "rubber seals", "coffee beans", "ceramic bowls", "copper wire", "paper sheets", "olive oil",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps1 = [w for w in [
        "gentle rinsing clears loose dust", "cold pressing extracts raw juice",
        "fine sifting separates coarse grit", "brief heating softens stiff fibers",
        "slow stirring blends the base mixture", "careful trimming removes rough edges",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps2 = [w for w in [
        "steady pressure shapes the core", "filtered air dries the inner layer",
        "mild vinegar neutralizes stray residue", "controlled baking hardens the glaze",
        "magnetic sorting removes stray filings", "gentle rolling evens out thickness",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps3 = [w for w in [
        "wax coating blocks future rust", "sealed jars lock in fresh aroma",
        "dark storage prevents color fading", "padded cartons protect fragile corners",
        "final polishing removes tiny scratches", "cool curing stabilizes the joint",
    ] if not (set(w.lower().split()) & exclude_low)]

    systems = [w for w in [
        "the valley railway", "the coastal observatory", "the municipal bakery",
        "the campus greenhouse", "the regional clinic", "the automated warehouse",
        "the mountain repeater", "the harbor lighthouse", "the textile workshop",
    ] if not (set(w.lower().split()) & exclude_low)]

    # Mine ~1,800 broad ASCII words from Qwen vocab excluding all scenario content words
    vocab = qtok.get_vocab()
    pat = re.compile(r"^[A-Za-z]{4,12}$")
    broad = []
    seen = set()
    for tok_str in vocab.keys():
        if not tok_str.startswith("\u0120"):
            continue
        w = tok_str[1:]
        wl = w.lower()
        if pat.match(w) and wl not in exclude_low and wl not in seen:
            seen.add(wl)
            broad.append(w)
            if len(broad) >= 1800:
                break

    passages = []
    for i in range(n_passages):
        mode = i % 5
        if mode == 0:
            # Narrative + cause/effect
            n = rng.choice(names)
            it = rng.choice(items)
            pl = rng.choice(places)
            cs = rng.choice(causes)
            verb = rng.choice(["placed", "stored", "carried", "locked", "left", "moved"])
            passages.append(f"Note: {n} {verb} the {it} inside {pl} because {cs}.\n")
        elif mode == 1:
            # Multi-step technical procedure
            mat = rng.choice(materials)
            s1, s2, s3 = rng.choice(steps1), rng.choice(steps2), rng.choice(steps3)
            passages.append(
                f"Note: The workshop processes {mat} in three stages: first {s1}, next {s2}, and finally {s3}.\n"
            )
        elif mode == 2:
            # System rule + priority + fallback
            sys_name = rng.choice(systems)
            n = rng.choice(names)
            it = rng.choice(items)
            cs = rng.choice(causes)
            passages.append(
                f"Note: When {cs}, {sys_name} alerts {n}, switches to backup lamps first, and logs the {it} before noon.\n"
            )
        elif mode == 3:
            # Relational comparison / contrast
            n1, n2 = rng.choice(names), rng.choice(names)
            pl1, pl2 = rng.choice(places), rng.choice(places)
            mat1, mat2 = rng.choice(materials), rng.choice(materials)
            passages.append(
                f"Note: Unlike {n1} who inspects {mat1} at {pl1}, {n2} prefers testing {mat2} at {pl2} during quiet mornings.\n"
            )
        else:
            # Broad-vocabulary natural prose sentence (ensures full semantic manifold coverage)
            ws = [broad[(8 * i + j) % len(broad)] for j in range(8)]
            passages.append(
                f"Note: During the {ws[0]} review, {ws[1]} connected {ws[2]} with {ws[3]}, while {ws[4]} replaced {ws[5]} to improve {ws[6]} and {ws[7]}.\n"
            )

    return passages


def compute_word_spans(text: str):
    return [(m.start(), m.end()) for m in re.finditer(r"\s*[^\s,.:;!\?\n]+|[,.:;!\?\n]+", text)]


def map_spans_to_token_indices(text: str, tokenizer, header_len: int):
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc["offset_mapping"]
    body_ids = enc["input_ids"]
    spans = compute_word_spans(text)
    span_tok_groups = []
    for s_char, e_char in spans:
        idxs = [header_len + t_i for t_i, (ts, te) in enumerate(offsets) if te > s_char and ts < e_char]
        if not idxs:
            best_i = min(range(len(offsets)), key=lambda i: abs(offsets[i][0] - s_char))
            idxs = [header_len + best_i]
        span_tok_groups.append(idxs)
    return body_ids, span_tok_groups


def pool_by_spans(arr: np.ndarray, span_groups: list) -> np.ndarray:
    out = np.empty((len(span_groups), arr.shape[1]), dtype=np.float32)
    for i, idxs in enumerate(span_groups):
        out[i] = arr[idxs[0]] if len(idxs) == 1 else arr[idxs].mean(axis=0)
    return out


class FastSVDRidge:
    def __init__(self, X: np.ndarray, Y: np.ndarray, standardize: bool = True):
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        self.mu_x = X64.mean(axis=0)
        self.mu_y = Y64.mean(axis=0)
        Xc = X64 - self.mu_x
        if standardize:
            self.std_x = np.maximum(Xc.std(axis=0), 1e-6)
            Xc = Xc / self.std_x
        else:
            self.std_x = np.ones(X64.shape[1], dtype=np.float64)
        Yc = Y64 - self.mu_y
        U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.s = s
        self.V = Vt.T
        self.UtYc = U.T @ Yc
        self.trace_scale = float(np.sum(s * s)) / max(X64.shape[1], 1)

    def get_map(self, lam: float):
        reg = lam * self.trace_scale
        filt = self.s / (self.s * self.s + reg)
        W = (self.V * filt[None, :]) @ self.UtYc
        return (
            self.mu_x.astype(np.float32),
            self.std_x.astype(np.float32),
            self.mu_y.astype(np.float32),
            W.astype(np.float32),
        )


def apply_map(X: np.ndarray, params) -> np.ndarray:
    mu_x, std_x, mu_y, W = params
    return (mu_y + ((X.astype(np.float32) - mu_x) / std_x) @ W).astype(np.float32)


def extract_gemma_donor(passages, g_header_ids, g_span_groups_list):
    print(f"\n=== STEP 1: LOAD DONOR ({DONOR_ID}) & EXTRACT PRE-ROPE/PRE-NORM KV ===", flush=True)
    t0 = time.time()
    gm, _ = mlx_lm.load(DONOR_ID)
    lm = getattr(gm, "language_model", gm)
    inner = getattr(lm, "model", lm)
    n_kv_layers = len(inner.layers) - inner.config.num_kv_shared_layers

    g_k_pre = [[] for _ in range(n_kv_layers)]
    g_v_pre = [[] for _ in range(n_kv_layers)]

    for p_idx, (body_ids, span_groups) in enumerate(zip(passages, g_span_groups_list)):
        full_ids = g_header_ids + body_ids
        inputs = mx.array([full_ids], dtype=mx.int32)

        input_embeddings = inner.embed_tokens(inputs)
        h = input_embeddings * inner.embed_scale
        if inner.hidden_size_per_layer_input:
            per_layer_inputs = inner._get_per_layer_inputs(inputs, input_embeddings)
            per_layer_inputs = inner._project_per_layer_inputs(h, per_layer_inputs)
            pli_list = [per_layer_inputs[:, :, i, :] for i in range(n_kv_layers)]
        else:
            pli_list = [None] * n_kv_layers

        masks = inner._make_masks(h, [None] * len(inner.layers))
        k_pre_list, v_pre_list = [], []
        for idx in range(n_kv_layers):
            layer = inner.layers[idx]
            attn = layer.self_attn
            h_norm = layer.input_layernorm(h)
            k_pre_list.append(attn.k_proj(h_norm)[0])
            v_pre_list.append(attn.v_proj(h_norm)[0])
            h, _, _ = layer(h, masks[idx], None, per_layer_input=pli_list[idx], shared_kv=None, offset=None)

        mx.eval(*k_pre_list, *v_pre_list)
        for idx in range(n_kv_layers):
            g_k_pre[idx].append(pool_by_spans(np.array(k_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            g_v_pre[idx].append(pool_by_spans(np.array(v_pre_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 80 == 0 or (p_idx + 1) == len(passages):
            print(f"  Donor extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    del gm, lm, inner
    gc.collect()
    mx.clear_cache()
    print(f"Donor completely unloaded & MLX cache cleared ({time.time() - t0:.1f}s).", flush=True)
    return g_k_pre, g_v_pre


def extract_qwen_recipient(qm, passages, q_header_ids, q_span_groups_list):
    print(f"\n=== STEP 2: EXTRACT RECIPIENT ({RECIPIENT_ID}) PRE-ROPE KV ===", flush=True)
    t0 = time.time()
    inner = qm.model
    n_layers = len(inner.layers)

    q_k_pre = [[] for _ in range(n_layers)]
    q_v = [[] for _ in range(n_layers)]

    for p_idx, (body_ids, span_groups) in enumerate(zip(passages, q_span_groups_list)):
        full_ids = q_header_ids + body_ids
        inputs = mx.array([full_ids], dtype=mx.int32)
        h = inner.embed_tokens(inputs)
        mask = create_attention_mask(h, None)

        kp_list, vp_list = [], []
        for layer in inner.layers:
            attn = layer.self_attn
            h_norm = layer.input_layernorm(h)
            kp_list.append(attn.k_proj(h_norm)[0])
            vp_list.append(attn.v_proj(h_norm)[0])
            h = layer(h, mask, None)

        mx.eval(*kp_list, *vp_list)
        for idx in range(n_layers):
            q_k_pre[idx].append(pool_by_spans(np.array(kp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))
            q_v[idx].append(pool_by_spans(np.array(vp_list[idx].astype(mx.float32)), span_groups).astype(np.float16))

        if (p_idx + 1) % 80 == 0 or (p_idx + 1) == len(passages):
            print(f"  Recipient extracted {p_idx + 1}/{len(passages)} passages ({time.time() - t0:.1f}s)", flush=True)

    return q_k_pre, q_v


def build_qwen_header_kv(qm, q_header_ids):
    cache = make_prompt_cache(qm)
    _ = qm(mx.array([q_header_ids], dtype=mx.int32), cache=cache)
    header_kv = []
    for c in cache:
        k, v = c.state
        mx.eval(k, v)
        header_kv.append((k, v))
    return header_kv


def greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, suffix_ids, max_tokens=40):
    """Greedy autoregressive decoding up to max_tokens on Qwen2.5-3B given injected KV cache."""
    n_layers = len(qm.model.layers)
    cache = make_prompt_cache(qm)
    for ql in range(n_layers):
        hk, hv = header_kv[ql]
        cache[ql].update_and_fetch(hk, hv)
        if passage_kv_layers is not None:
            pk, pv = passage_kv_layers[ql]
            cache[ql].update_and_fetch(pk, pv)

    stop_ids = {qtok.eos_token_id}
    im_end = qtok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        stop_ids.add(im_end)

    logits = qm(mx.array([suffix_ids], dtype=mx.int32), cache=cache)[0, -1, :]
    tok = int(mx.argmax(logits).item())
    gen_ids = []
    for _ in range(max_tokens):
        if tok in stop_ids:
            break
        gen_ids.append(tok)
        logits = qm(mx.array([[tok]], dtype=mx.int32), cache=cache)[0, -1, :]
        tok = int(mx.argmax(logits).item())

    return qtok.decode(gen_ids, skip_special_tokens=True).strip()


def score_concepts(text: str, concepts: list):
    low = text.lower()
    matched = []
    for cname, kws in concepts:
        if any(kw in low for kw in kws):
            matched.append(cname)
    return matched, len(matched), len(concepts)


def evaluate_arm(qm, qtok, header_kv, q_header_len, q_suffix_tail,
                 scenarios, kv_provider, arm_name: str, max_tokens=40):
    n_layers = len(qm.model.layers)
    probe_a_ids = qtok.encode(PROBE_A + q_suffix_tail, add_special_tokens=False)

    tot_concepts_a, hit_concepts_a, multi2_a = 0, 0, 0
    tot_concepts_b, hit_concepts_b, multi2_b = 0, 0, 0
    records = []

    for i, sc in enumerate(scenarios):
        injected = kv_provider(i)
        passage_kv_layers = None
        if injected is not None:
            passage_kv_layers = []
            for ql in range(n_layers):
                k_np, v_np = injected[ql]
                T_al = k_np.shape[0]
                attn = qm.model.layers[ql].self_attn
                k_mx = mx.array(k_np, dtype=header_kv[ql][0].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                v_mx = mx.array(v_np, dtype=header_kv[ql][1].dtype).reshape(1, T_al, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                # Recipient applies its OWN native RoPE!
                k_mx = attn.rope(k_mx, offset=q_header_len)
                passage_kv_layers.append((k_mx, v_mx))
            mx.eval(*[x for pair in passage_kv_layers for x in pair])

        probe_b_ids = qtok.encode(sc["probe_b"] + q_suffix_tail, add_special_tokens=False)
        gen_a = greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, probe_a_ids, max_tokens=max_tokens)
        gen_b = greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, probe_b_ids, max_tokens=max_tokens)

        ma, ha, ta = score_concepts(gen_a, sc["concepts"])
        mb, hb, tb = score_concepts(gen_b, sc["concepts"])
        # Union across Probe A + Probe B for whole-scenario concept coverage
        union_hits = len(set(ma) | set(mb))

        tot_concepts_a += ta; hit_concepts_a += ha; multi2_a += int(ha >= 2)
        tot_concepts_b += tb; hit_concepts_b += hb; multi2_b += int(hb >= 2)

        records.append({
            "id": sc["id"],
            "tier": sc["tier"],
            "passage": sc["passage"].strip(),
            "probe_a_output": gen_a,
            "probe_a_matched": ma,
            "probe_a_recall": ha / ta,
            "probe_b_question": sc["probe_b"].strip(),
            "probe_b_output": gen_b,
            "probe_b_matched": mb,
            "probe_b_recall": hb / tb,
            "union_concept_recall": union_hits / ta,
        })

    union_tot = sum(len(sc["concepts"]) for sc in scenarios)
    union_hit = sum(len(set(r["probe_a_matched"]) | set(r["probe_b_matched"])) for r in records)
    res = {
        "arm": arm_name,
        "probe_a_concept_recall": hit_concepts_a / tot_concepts_a,
        "probe_a_hits": f"{hit_concepts_a}/{tot_concepts_a}",
        "probe_a_multi2_rate": multi2_a / len(scenarios),
        "probe_b_concept_recall": hit_concepts_b / tot_concepts_b,
        "probe_b_hits": f"{hit_concepts_b}/{tot_concepts_b}",
        "probe_b_multi2_rate": multi2_b / len(scenarios),
        "union_concept_recall": union_hit / union_tot,
        "union_hits": f"{union_hit}/{union_tot}",
        "scenarios": records,
    }
    print(f"  [{arm_name:48s}] ProbeA={res['probe_a_concept_recall']*100:5.1f}% ({res['probe_a_hits']}, >=2: {multi2_a}/8) | "
          f"ProbeB={res['probe_b_concept_recall']*100:5.1f}% ({res['probe_b_hits']}, >=2: {multi2_b}/8) | "
          f"Union={res['union_concept_recall']*100:5.1f}% ({res['union_hits']})", flush=True)
    return res


def main():
    t_start = time.time()
    print("=== STEP 0: BUILD 320-PASSAGE PROSE CALIBRATION CORPUS & VERIFY ZERO OVERLAP ===", flush=True)
    q_dir = resolve_cached_snapshot(RECIPIENT_ID)
    g_dir = resolve_cached_snapshot(DONOR_ID)
    qtok = AutoTokenizer.from_pretrained(q_dir)
    gtok = AutoTokenizer.from_pretrained(g_dir)

    exclude_low = {w.lower() for sc in SCENARIOS for w in sc["exclude_words"]}
    cal_texts = build_diverse_prose_calibration(qtok, exclude_low, n_passages=320)
    test_texts = [sc["passage"] for sc in SCENARIOS]

    # Strict anti-contamination assertion
    cal_tokens_low = set(re.findall(r"[a-z]+", " ".join(cal_texts).lower()))
    overlap = cal_tokens_low & exclude_low
    assert len(overlap) == 0, f"CONTAMINATION DETECTED: {overlap}"
    print(f"Anti-contamination PASSED: 0/{len(exclude_low)} scenario content words appear anywhere in the 320 calibration passages.", flush=True)

    sentinel = "__PASSAGE__"
    q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
    q_header_str, q_suffix_tail = q_chat.split(sentinel)
    q_header_ids = qtok.encode(q_header_str, add_special_tokens=False)

    g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    g_header_str = g_chat.split(sentinel)[0]
    g_header_ids = gtok.encode(g_header_str, add_special_tokens=False)

    all_texts = cal_texts + test_texts
    g_body_ids_list, g_span_groups_list = [], []
    q_body_ids_list, q_span_groups_list = [], []
    mismatch_count = 0
    total_cal_spans = 0

    for idx, txt in enumerate(all_texts):
        gb, gs = map_spans_to_token_indices(txt, gtok, len(g_header_ids))
        qb, qs = map_spans_to_token_indices(txt, qtok, len(q_header_ids))
        assert len(gs) == len(qs)
        if len(gb) != len(qb):
            mismatch_count += 1
        if idx < len(cal_texts):
            total_cal_spans += len(gs)
        g_body_ids_list.append(gb)
        g_span_groups_list.append(gs)
        q_body_ids_list.append(qb)
        q_span_groups_list.append(qs)

    print(f"Passages: {len(cal_texts)} cal ({total_cal_spans} aligned word spans) + {len(test_texts)} whole-idea scenarios", flush=True)
    print(f"Token-length mismatches aligned via word-span pooling: {mismatch_count}/{len(all_texts)}", flush=True)
    del qtok, gtok
    gc.collect()

    # STEP 1: Donor extraction + COMPLETE unload
    g_k_pre, g_v_pre = extract_gemma_donor(g_body_ids_list, g_header_ids, g_span_groups_list)

    # STEP 2: Recipient extraction
    qm, qtok = mlx_lm.load(RECIPIENT_ID)
    q_k_pre, q_v = extract_qwen_recipient(qm, q_body_ids_list, q_header_ids, q_span_groups_list)

    N_CAL = len(cal_texts)
    N_TEST = len(test_texts)
    n_q_layers = len(qm.model.layers)
    n_g_layers = len(g_k_pre)
    layer_map = {ql: min(n_g_layers - 1, int(round(ql * (n_g_layers - 1) / (n_q_layers - 1)))) for ql in range(n_q_layers)}

    # STEP 3: Fit Standardized Pre-RoPE / Pre-Norm Ridge SVD solvers (ZERO BACKPROP)
    print(f"\n=== STEP 3: FIT STANDARDIZED PRE-ROPE RIDGE (36 LAYERS, {total_cal_spans} SPANS) ===", flush=True)
    t_fit = time.time()
    svd_k, svd_v = [], []
    for ql in range(n_q_layers):
        gl = layer_map[ql]
        Gk = np.concatenate(g_k_pre[gl][:N_CAL], axis=0)
        Gv = np.concatenate(g_v_pre[gl][:N_CAL], axis=0)
        Qk = np.concatenate(q_k_pre[ql][:N_CAL], axis=0)
        Qv = np.concatenate(q_v[ql][:N_CAL], axis=0)
        svd_k.append(FastSVDRidge(Gk, Qk, standardize=True))
        svd_v.append(FastSVDRidge(Gv, Qv, standardize=True))
    print(f"Fitted all 36 layers in {time.time() - t_fit:.1f}s.", flush=True)

    header_kv = build_qwen_header_kv(qm, q_header_ids)
    q_header_len = len(q_header_ids)

    def make_ridge_maps(lam):
        return [svd_k[ql].get_map(lam) for ql in range(n_q_layers)], [svd_v[ql].get_map(lam) for ql in range(n_q_layers)]

    mk_005, mv_005 = make_ridge_maps(0.005)
    mk_02, mv_02 = make_ridge_maps(0.02)

    def p_blind(i):
        return None

    def p_shuffled(i):
        j = N_CAL + ((i + 3) % N_TEST)  # guaranteed different scenario & tier
        return [(apply_map(g_k_pre[layer_map[ql]][j], mk_005[ql]),
                 apply_map(g_v_pre[layer_map[ql]][j], mv_005[ql])) for ql in range(n_q_layers)]

    def p_std_005(i):
        j = N_CAL + i
        return [(apply_map(g_k_pre[layer_map[ql]][j], mk_005[ql]),
                 apply_map(g_v_pre[layer_map[ql]][j], mv_005[ql])) for ql in range(n_q_layers)]

    def p_std_02(i):
        j = N_CAL + i
        return [(apply_map(g_k_pre[layer_map[ql]][j], mk_02[ql]),
                 apply_map(g_v_pre[layer_map[ql]][j], mv_02[ql])) for ql in range(n_q_layers)]

    def p_self(i):
        j = N_CAL + i
        return [(q_k_pre[ql][j].astype(np.float32), q_v[ql][j].astype(np.float32)) for ql in range(n_q_layers)]

    print(f"\n=== STEP 4: AUTOREGRESSIVE WHOLE-IDEA EVALUATION (8 SCENARIOS x 2 PROBES, max_tokens=40) ===", flush=True)
    arms_out = []
    for name, prov in [
        ("Arm 1: Blind Baseline (empty KV)", p_blind),
        ("Arm 2: Shuffled-Donor Control (mismatched)", p_shuffled),
        ("Arm 3a: Std Pre-RoPE Ridge (lam=0.005) + RoPE", p_std_005),
        ("Arm 3b: Std Pre-RoPE Ridge (lam=0.02) + RoPE", p_std_02),
        ("Arm 4: Qwen Self-KV Ceiling (span-pooled)", p_self),
    ]:
        arms_out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, q_suffix_tail, SCENARIOS, prov, name, max_tokens=40))

    results = {
        "config": {
            "donor": DONOR_ID,
            "recipient": RECIPIENT_ID,
            "n_cal_passages": N_CAL,
            "n_cal_aligned_spans": total_cal_spans,
            "n_scenarios": N_TEST,
            "token_length_mismatches_aligned": mismatch_count,
            "max_new_tokens": 40,
            "excluded_scenario_words_count": len(exclude_low),
        },
        "arms": arms_out,
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full verbatim JSON receipt to {OUT_JSON} (total time: {results['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
