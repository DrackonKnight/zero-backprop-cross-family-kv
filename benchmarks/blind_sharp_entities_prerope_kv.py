#!/usr/bin/env python3
"""
Experiment 7 — Sharp Entities & Whole-Idea Zero-Backprop Cross-Family KV Transfer
(Pure KV-Math Upgrades — ZERO backprop, ZERO text-pin cheat, ZERO passage tokens in prompt!)

Donor:     mlx-community/gemma-4-e4b-it-4bit      (24 active KV layers: 20 sliding 512-D + 4 full 1024-D)
Recipient: mlx-community/Qwen2.5-3B-Instruct-4bit (36 uniform full-attention GQA layers: 2x128=256-D)

Three Zero-Backprop Upgrades over Experiment 6 (27.5% Union Concept Recall):
  1. Fix #1 — Character-Overlap Subword-Preserving Alignment:
     Maps each Qwen subword token directly to the overlapping Gemma subword(s) weighted by exact
     character overlap [c0, c1). Preserves Qwen's exact subword sequence length T_R (zero blurring
     of multi-subword proper nouns like 'Pa'+'tel' or numbers like '-20').
  2. Fix #2 — Layer-Wise Regularization Schedule lambda(l):
     Early lexical layers (L0-L11): 0.0005; Mid layers (L12-L23): 0.005; Deep semantic layers (L24-L35): 0.02.
     (Also tests ultra-sharp 0.0001 / 0.002 / 0.01 vs flat 0.02 and flat 0.005.)
  3. Fix #3 — 1,000-Passage Diverse Calibration Corpus (~27,000-30,000 aligned subword slots):
     Rich natural prose including titled proper names, numbers/temperatures/times, multi-step protocols,
     system rules, counterfactual physics, ecological contrasts, and 3,500+ broad-vocab words,
     with STRICTLY ZERO overlap with all held-out scenario content words (asserted 0 overlap!).

Memory Safety:
  - Streams Gemma calibration KV to temporary float16 memmaps (/tmp/exp7_gemma_kv), completely unloads
    Gemma (del, gc.collect(), mx.clear_cache()) BEFORE loading Qwen, then accumulates exact streaming
    sufficient statistics (N, sum_x, sum_x2, sum_y, XtX, XtY) in float64 (~250 MB RAM) and cleans up /tmp.
"""

import gc
import glob
import json
import re
import shutil
import tempfile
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
OUT_JSON = Path(__file__).parent / "blind_sharp_entities_prerope_kv_results.json"

# Exact same 8 whole-idea scenarios from Experiment 6 (40 atomic concepts)
SCENARIOS = [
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
        "sharp_targets": [("proper_noun:Clara", ["clara"])],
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
        "sharp_targets": [("proper_noun:Patel", ["patel"])],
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
        "sharp_targets": [("proper_noun:Marcus", ["marcus"])],
        "exclude_words": ["marcus", "spruce", "violin", "charity", "auction", "collector", "signature", "varnish"],
    },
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
        "sharp_targets": [("number:three", ["three", "3"])],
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
        "sharp_targets": [],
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
        "sharp_targets": [("number:minus_twenty", ["minus twenty", "-20", "20 degrees", "twenty degrees"])],
        "exclude_words": ["pollen", "drillers", "chill", "foil", "sleeves", "insulated", "crates", "overnight", "twenty"],
    },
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
        "sharp_targets": [],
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
        "sharp_targets": [],
        "exclude_words": ["tropical", "frogs", "frog", "chorus", "dusk", "canyon", "toad", "droughts", "drought", "cocoons", "cocoon", "hailstorms", "hail"],
    },
]

PROBE_A = "\nBased on the note, summarize the main idea in one sentence."


def resolve_cached_snapshot(repo_id: str) -> str:
    slug = "models--" + repo_id.replace("/", "--")
    matches = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub" / slug / "snapshots/*")))
    return matches[-1] if matches else repo_id


def build_1000_diverse_prose_calibration(qtok, exclude_low, n_passages=1000):
    """Build 1,000 diverse natural prose passages covering titled proper names, numbers/temperatures/times,
    multi-entity causal narratives, multi-step technical procedures, system priority rules, counterfactual
    world physics, ecological contrasts, and 3,500+ broad English words — 0 overlap with exclude_low."""
    rng = np.random.default_rng(20261222)

    first_names = [w for w in [
        "Elena", "David", "Sofia", "Arthur", "Nadia", "Hannah", "Omar", "Lucas", "Maya", "Victor",
        "Rachel", "Samuel", "Grace", "Daniel", "Priya", "Owen", "Tessa", "Julian", "Naomi", "Felix",
        "Isaac", "Leila", "Caleb", "Mina", "Theo", "Amara", "Gideon", "Iris", "Simon", "Lydia",
        "Mateo", "Freya", "Jonas", "Zara", "Elias", "Nora", "Roman", "Amina", "Hector", "Sonia",
        "Bram", "Kira", "Devon", "Yuki", "Soren", "Farah", "Lukas", "Beatrice", "Tariq", "Maren",
    ] if w.lower() not in exclude_low]

    titled_names = [w for w in [
        "Dr. Alvarez", "Prof. Okonkwo", "Dr. Lindqvist", "Captain Vance", "Dr. Kapoor", "Inspector Novak",
        "Prof. Takahashi", "Dr. Mensah", "Engineer Costa", "Dr. Haddad", "Curator Bennett", "Dr. Kowalski",
        "Prof. Morales", "Dr. Osei", "Chief Mercer", "Dr. Bianchi", "Archivist Cho", "Dr. Lindholm",
        "Dr. Navarro", "Prof. Verma", "Dr. Petrov", "Captain Brooks", "Dr. Hassan", "Dr. Kim",
    ] if not (set(re.findall(r"[a-z]+", w.lower())) & exclude_low)]

    items = [w for w in [
        "silver locket", "leather journal", "glass lantern", "ceramic pitcher", "iron key",
        "wooden flute", "velvet map", "copper kettle", "ivory chess set", "linen ledger",
        "bronze bell", "crystal prism", "tin whistle", "marble statue", "amber pendant",
        "canvas blueprint", "woven basket", "pewter goblet", "enamel brooch", "steel caliper",
        "porcelain vase", "quartz watch", "mahogany box", "engraved medal", "folded chart",
        "sealed canister", "obsidian blade", "gilded frame", "jade figurine", "copper sextant",
    ] if not (set(w.lower().split()) & exclude_low)]

    places = [w for w in [
        "the attic cupboard", "a quiet library", "the south courtyard", "an abandoned mill",
        "the brick warehouse", "a mossy chapel", "the eastern terrace", "an old greenhouse",
        "the stone pantry", "a hillside cottage", "the upper gallery", "a timber barn",
        "the central depot", "a vaulted archive", "the western dockyard", "a shaded orchard",
        "a granite bunker", "the lower vault", "an oak cabinet", "the clock tower",
    ] if not (set(w.lower().split()) & exclude_low)]

    causes = [w for w in [
        "heavy rain blocked the gravel road", "a power outage darkened the whole district",
        "the inspector arrived two hours early", "frost cracked the main water pipe",
        "a sudden gale tore off the canvas roof", "construction closed the railway tunnel",
        "the courier lost the original receipt", "thick fog delayed the morning ferry",
        "a stray spark ignited the dry hay", "the committee postponed the annual vote",
        "rising costs halted the factory line", "the lock jammed before sunset",
        "high winds toppled the wooden fence", "salt spray corroded the iron hinge",
        "a rockslide buried the narrow trail", "lightning struck the relay mast",
    ] if not (set(w.lower().split()) & exclude_low)]

    numbers_temp = [
        "minus fifteen degrees", "minus eight degrees", "minus thirty degrees", "minus twelve degrees",
        "minus five degrees", "four degrees", "forty-five degrees", "ninety degrees", "twelve percent",
        "thirty-eight meters", "sixteen hours", "fourteen days", "seven hundred liters", "six stages",
    ]
    numbers_temp = [w for w in numbers_temp if not (set(re.findall(r"[a-z]+", w.lower())) & exclude_low)]

    materials = [w for w in [
        "clay tiles", "wool yarn", "steel rods", "glass lenses", "pine planks", "cotton cloth",
        "rubber seals", "coffee beans", "ceramic bowls", "copper wire", "paper sheets", "olive oil",
        "birch panels", "linen threads", "granite slabs", "cobalt pellets", "bamboo strips",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps1 = [w for w in [
        "gentle rinsing clears loose dust", "cold pressing extracts raw juice",
        "fine sifting separates coarse grit", "brief heating softens stiff fibers",
        "slow stirring blends the base mixture", "careful trimming removes rough edges",
        "dry brushing lifts stray flakes", "quick soaking loosens dried sap",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps2 = [w for w in [
        "steady pressure shapes the core", "filtered air dries the inner layer",
        "mild vinegar neutralizes stray residue", "controlled baking hardens the glaze",
        "magnetic sorting removes stray filings", "gentle rolling evens out thickness",
        "vacuum sealing pulls out trapped air", "slow tumbling polishes sharp corners",
    ] if not (set(w.lower().split()) & exclude_low)]

    steps3 = [w for w in [
        "wax coating blocks future rust", "sealed jars lock in fresh aroma",
        "dark storage prevents color fading", "padded cartons protect fragile corners",
        "final polishing removes tiny scratches", "cool curing stabilizes the joint",
        "lined cases shield delicate glass", "dry vaults stop mold growth",
    ] if not (set(w.lower().split()) & exclude_low)]

    systems = [w for w in [
        "the valley railway", "the coastal station", "the municipal bakery",
        "the campus greenhouse", "the regional clinic", "the automated warehouse",
        "the ridge repeater", "the harbor beacon", "the textile workshop", "the district pump",
    ] if not (set(w.lower().split()) & exclude_low)]

    counterfactuals = [w for w in [
        "In this parallel realm, sunlight falls from below the ground, so roots grow upward into the sky and shadows glow bright silver.",
        "In this strange domain, sound travels slower than walking speed, so conversations arrive minutes late and echoes linger until dawn.",
        "In this fictional valley, iron floats like cork on water, so heavy anchors rise toward the surface and wooden boats sink straight down.",
        "In this mirrored kingdom, heat flows from cold objects into warm ones, so winter snow boils kettles and campfires freeze nearby ponds.",
        "In this imaginary city, magnetism reverses every midnight, so compass needles spin backwards and tram rails lift carriages off the street.",
        "In this invented archipelago, rain falls in solid amber drops, so umbrellas ring like bells and puddles harden into smooth pavement.",
    ] if not (set(re.findall(r"[a-z]+", w.lower())) & exclude_low)]

    contrasts = [w for w in [
        "Unlike coastal gulls that forage at dawn, the slate desert owl rests through blazing afternoons inside sandstone crevices and hunts only after midnight frost.",
        "Unlike alpine hares that molt every autumn, the russet marsh fox burrows beneath reed mats during spring floods and roams only after dry winds return.",
        "Unlike woodland moths that gather around lanterns, the silver cave beetle fasts through long dry spells inside limestone cracks and feeds only after autumn mist.",
        "Unlike meadow larks that nest in tall grass, the spotted cliff gecko hides beneath basalt ledges during harsh winters and emerges only after spring thaws.",
    ] if not (set(re.findall(r"[a-z]+", w.lower())) & exclude_low)]

    vocab = qtok.get_vocab()
    pat = re.compile(r"^[A-Za-z]{4,14}$")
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
            if len(broad) >= 3600:
                break

    passages = []
    for i in range(n_passages):
        mode = i % 8
        if mode == 0:
            n = rng.choice(first_names)
            it = rng.choice(items)
            pl = rng.choice(places)
            cs = rng.choice(causes)
            verb = rng.choice(["hid", "placed", "stored", "carried", "locked", "moved", "stashed"])
            passages.append(f"Note: {n} {verb} the {it} inside {pl} because {cs}.\n")
        elif mode == 1:
            tn = rng.choice(titled_names)
            it = rng.choice(items)
            pl = rng.choice(places)
            cs = rng.choice(causes)
            verb = rng.choice(["moved", "transferred", "relocated", "withdrew", "delivered"])
            passages.append(f"Note: {tn} {verb} the {it} to {pl} after {cs}.\n")
        elif mode == 2:
            mat = rng.choice(materials)
            s1, s2, s3 = rng.choice(steps1), rng.choice(steps2), rng.choice(steps3)
            passages.append(f"Note: The facility prepares {mat} in three stages: first {s1}, next {s2}, and finally {s3}.\n")
        elif mode == 3:
            tn = rng.choice(titled_names)
            mat = rng.choice(materials)
            nt = rng.choice(numbers_temp)
            s3 = rng.choice(steps3)
            passages.append(f"Note: To protect delicate {mat}, {tn} cools each batch to {nt}, seals it in waxed paper, and ensures {s3}.\n")
        elif mode == 4:
            sys_name = rng.choice(systems)
            n = rng.choice(first_names)
            it = rng.choice(items)
            cs = rng.choice(causes)
            passages.append(f"Note: When {cs}, {sys_name} alerts {n}, powers emergency pumps first, and logs the {it} at sunset.\n")
        elif mode == 5:
            if i % 16 == 5:
                passages.append(f"Note: {rng.choice(counterfactuals)}\n")
            else:
                passages.append(f"Note: {rng.choice(contrasts)}\n")
        elif mode == 6:
            # Diverse proper-name + discovery/event + number sentences
            n1 = rng.choice(first_names)
            tn = rng.choice(titled_names)
            it = rng.choice(items)
            nt = rng.choice(numbers_temp)
            w1, w2 = broad[(5 * i) % len(broad)], broad[(5 * i + 1) % len(broad)]
            passages.append(f"Note: {n1} canceled the {w1} transfer at {nt} once {tn} spotted a hidden {w2} mark under the {it}.\n")
        else:
            # Broad-vocabulary natural prose sentence
            ws = [broad[(9 * i + j) % len(broad)] for j in range(9)]
            n = rng.choice(first_names)
            passages.append(
                f"Note: During the {ws[0]} audit, {n} linked {ws[1]} with {ws[2]} near {ws[3]}, then replaced {ws[4]} and {ws[5]} to guard {ws[6]} from {ws[7]} and {ws[8]}.\n"
            )

    return passages


def build_subword_overlap_alignment(text: str, gtok, qtok, g_header_len: int):
    """Fix #1: Character-overlap subword-preserving alignment.
    For EVERY Qwen subword token j with char span [q0, q1), compute exact character-overlap weights
    over Gemma subword tokens i (with header offset g_header_len). Keeps Qwen's exact length T_R!"""
    g_enc = gtok(text, return_offsets_mapping=True, add_special_tokens=False)
    q_enc = qtok(text, return_offsets_mapping=True, add_special_tokens=False)
    g_ids, g_off = g_enc["input_ids"], g_enc["offset_mapping"]
    q_ids, q_off = q_enc["input_ids"], q_enc["offset_mapping"]

    # For each Qwen subword j, store list of (g_idx_with_header, weight)
    align_weights = []
    for q0, q1 in q_off:
        overlaps = []
        tot_ov = 0.0
        for gi, (g0, g1) in enumerate(g_off):
            ov = min(q1, g1) - max(q0, g0)
            if ov > 0:
                overlaps.append((g_header_len + gi, float(ov)))
                tot_ov += float(ov)
        if tot_ov > 0.0:
            align_weights.append([(idx, w / tot_ov) for idx, w in overlaps])
        else:
            # Zero-width / whitespace fallback: nearest Gemma token by char midpoint
            qmid = 0.5 * (q0 + q1)
            best_gi = min(range(len(g_off)), key=lambda gi: abs(0.5 * (g_off[gi][0] + g_off[gi][1]) - qmid))
            align_weights.append([(g_header_len + best_gi, 1.0)])
    return g_ids, q_ids, align_weights


def apply_subword_alignment(arr: np.ndarray, align_weights: list) -> np.ndarray:
    """Map Gemma [L_g, D] -> Qwen-aligned [T_R, D] using exact character-overlap weights."""
    out = np.empty((len(align_weights), arr.shape[1]), dtype=np.float32)
    for j, pairs in enumerate(align_weights):
        if len(pairs) == 1:
            out[j] = arr[pairs[0][0]]
        else:
            acc = np.zeros(arr.shape[1], dtype=np.float32)
            for idx, w in pairs:
                acc += w * arr[idx]
            out[j] = acc
    return out


def extract_gemma_donor_to_memmap(g_body_ids_list, align_weights_list, g_header_ids, n_cal, tmp_dir: Path):
    """Extract Gemma-4 pre-norm/pre-RoPE K & V for all passages:
       - Calibration subwords streamed to float16 memmaps on disk (zero RAM bloat!)
       - Test scenario subwords kept in RAM (< 5 MB)
       - Completely unloads Gemma before returning!"""
    print(f"\n=== STEP 1: LOAD DONOR ({DONOR_ID}) & STREAM SUBWORD-ALIGNED PRE-ROPE KV ===", flush=True)
    t0 = time.time()
    gm, _ = mlx_lm.load(DONOR_ID)
    lm = getattr(gm, "language_model", gm)
    inner = getattr(lm, "model", lm)
    n_kv_layers = len(inner.layers) - inner.config.num_kv_shared_layers  # 24

    cal_lens = [len(align_weights_list[i]) for i in range(n_cal)]
    total_cal_tokens = sum(cal_lens)
    cal_offsets = np.cumsum([0] + cal_lens)

    # Determine per-layer KV dims (512 sliding / 1024 full)
    layer_dims = [inner.layers[idx].self_attn.n_kv_heads * inner.layers[idx].self_attn.head_dim for idx in range(n_kv_layers)]
    mm_k = [np.memmap(tmp_dir / f"gk_{idx}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, layer_dims[idx])) for idx in range(n_kv_layers)]
    mm_v = [np.memmap(tmp_dir / f"gv_{idx}.f16", dtype=np.float16, mode="w+", shape=(total_cal_tokens, layer_dims[idx])) for idx in range(n_kv_layers)]

    test_g_k = [[] for _ in range(n_kv_layers)]
    test_g_v = [[] for _ in range(n_kv_layers)]

    n_total = len(g_body_ids_list)
    for p_idx in range(n_total):
        full_ids = g_header_ids + g_body_ids_list[p_idx]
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
        aw = align_weights_list[p_idx]
        if p_idx < n_cal:
            s0, s1 = int(cal_offsets[p_idx]), int(cal_offsets[p_idx + 1])
            for idx in range(n_kv_layers):
                mm_k[idx][s0:s1] = apply_subword_alignment(np.array(k_pre_list[idx].astype(mx.float32)), aw).astype(np.float16)
                mm_v[idx][s0:s1] = apply_subword_alignment(np.array(v_pre_list[idx].astype(mx.float32)), aw).astype(np.float16)
        else:
            for idx in range(n_kv_layers):
                test_g_k[idx].append(apply_subword_alignment(np.array(k_pre_list[idx].astype(mx.float32)), aw).astype(np.float32))
                test_g_v[idx].append(apply_subword_alignment(np.array(v_pre_list[idx].astype(mx.float32)), aw).astype(np.float32))

        if (p_idx + 1) % 200 == 0 or (p_idx + 1) == n_total:
            print(f"  Donor extracted {p_idx + 1}/{n_total} passages ({time.time() - t0:.1f}s)", flush=True)

    for idx in range(n_kv_layers):
        mm_k[idx].flush()
        mm_v[idx].flush()
    del mm_k, mm_v, gm, lm, inner
    gc.collect()
    mx.clear_cache()
    print(f"Donor completely unloaded & MLX cache cleared ({time.time() - t0:.1f}s). Total cal subwords={total_cal_tokens}.", flush=True)
    return layer_dims, total_cal_tokens, cal_offsets, test_g_k, test_g_v


class StreamingStandardizedRidge:
    """Accumulates exact sufficient statistics (N, sum_x, sum_x2, sum_y, XtX, XtY) in float64
    for streaming chunks, then solves exact standardized Ridge for ANY lambda in <10ms."""
    def __init__(self, d_x: int, d_y: int):
        self.d_x = d_x
        self.d_y = d_y
        self.n = 0
        self.sum_x = np.zeros(d_x, dtype=np.float64)
        self.sum_x2 = np.zeros(d_x, dtype=np.float64)
        self.sum_y = np.zeros(d_y, dtype=np.float64)
        self.xtx = np.zeros((d_x, d_x), dtype=np.float64)
        self.xty = np.zeros((d_x, d_y), dtype=np.float64)

    def update(self, X: np.ndarray, Y: np.ndarray):
        X64 = X.astype(np.float64)
        Y64 = Y.astype(np.float64)
        self.n += X64.shape[0]
        self.sum_x += X64.sum(axis=0)
        self.sum_x2 += np.sum(X64 * X64, axis=0)
        self.sum_y += Y64.sum(axis=0)
        self.xtx += X64.T @ X64
        self.xty += X64.T @ Y64

    def finalize_moments(self):
        self.mu_x = self.sum_x / self.n
        self.mu_y = self.sum_y / self.n
        var_x = np.maximum(self.sum_x2 / self.n - self.mu_x * self.mu_x, 1e-12)
        self.std_x = np.sqrt(var_x)
        inv_std = 1.0 / self.std_x
        Gc = self.xtx - self.n * np.outer(self.mu_x, self.mu_x)
        Cc = self.xty - self.n * np.outer(self.mu_x, self.mu_y)
        self.G_std = (Gc * inv_std[:, None]) * inv_std[None, :]
        self.C_std = Cc * inv_std[:, None]
        self.trace_scale = float(np.trace(self.G_std)) / max(self.d_x, 1)

    def solve(self, lam: float):
        reg = lam * self.trace_scale
        W = np.linalg.solve(self.G_std + reg * np.eye(self.d_x, dtype=np.float64), self.C_std)
        return (
            self.mu_x.astype(np.float32),
            self.std_x.astype(np.float32),
            self.mu_y.astype(np.float32),
            W.astype(np.float32),
        )


def apply_map(X: np.ndarray, params) -> np.ndarray:
    mu_x, std_x, mu_y, W = params
    return (mu_y + ((X.astype(np.float32) - mu_x) / std_x) @ W).astype(np.float32)


def extract_qwen_and_accumulate_stats(qm, q_body_ids_list, q_header_ids, n_cal,
                                      layer_map, layer_dims, total_cal_tokens, cal_offsets, tmp_dir: Path):
    """Run Qwen2.5-3B on all passages, streaming calibration normal equations directly against
    Gemma's memmaps in chunks of 50 passages (keeping RAM < 300 MB!), and return test Self-KV."""
    print(f"\n=== STEP 2: EXTRACT RECIPIENT ({RECIPIENT_ID}) & STREAM NORMAL EQUATIONS ===", flush=True)
    t0 = time.time()
    inner = qm.model
    n_q_layers = len(inner.layers)
    n_g_layers = len(layer_dims)
    q_hdr_len = len(q_header_ids)

    mm_k = [np.memmap(tmp_dir / f"gk_{idx}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, layer_dims[idx])) for idx in range(n_g_layers)]
    mm_v = [np.memmap(tmp_dir / f"gv_{idx}.f16", dtype=np.float16, mode="r", shape=(total_cal_tokens, layer_dims[idx])) for idx in range(n_g_layers)]

    stats_k = [StreamingStandardizedRidge(layer_dims[layer_map[ql]], 256) for ql in range(n_q_layers)]
    stats_v = [StreamingStandardizedRidge(layer_dims[layer_map[ql]], 256) for ql in range(n_q_layers)]

    test_q_k = [[] for _ in range(n_q_layers)]
    test_q_v = [[] for _ in range(n_q_layers)]

    # Buffer chunks of 50 calibration passages before updating normal equations
    chunk_k = [[] for _ in range(n_q_layers)]
    chunk_v = [[] for _ in range(n_q_layers)]
    chunk_start_tok = 0
    chunk_end_tok = 0

    def flush_chunk():
        nonlocal chunk_start_tok
        if chunk_end_tok == chunk_start_tok:
            return
        for ql in range(n_q_layers):
            gl = layer_map[ql]
            Xk = np.array(mm_k[gl][chunk_start_tok:chunk_end_tok], dtype=np.float32)
            Xv = np.array(mm_v[gl][chunk_start_tok:chunk_end_tok], dtype=np.float32)
            Yk = np.concatenate(chunk_k[ql], axis=0)
            Yv = np.concatenate(chunk_v[ql], axis=0)
            stats_k[ql].update(Xk, Yk)
            stats_v[ql].update(Xv, Yv)
            chunk_k[ql].clear()
            chunk_v[ql].clear()
        chunk_start_tok = chunk_end_tok

    n_total = len(q_body_ids_list)
    for p_idx in range(n_total):
        full_ids = q_header_ids + q_body_ids_list[p_idx]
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
            for ql in range(n_q_layers):
                chunk_k[ql].append(np.array(kp_list[ql].astype(mx.float32)))
                chunk_v[ql].append(np.array(vp_list[ql].astype(mx.float32)))
            chunk_end_tok = int(cal_offsets[p_idx + 1])
            if (p_idx + 1) % 50 == 0 or (p_idx + 1) == n_cal:
                flush_chunk()
        else:
            for ql in range(n_q_layers):
                test_q_k[ql].append(np.array(kp_list[ql].astype(mx.float32)))
                test_q_v[ql].append(np.array(vp_list[ql].astype(mx.float32)))

        if (p_idx + 1) % 200 == 0 or (p_idx + 1) == n_total:
            print(f"  Recipient extracted & accumulated {p_idx + 1}/{n_total} passages ({time.time() - t0:.1f}s)", flush=True)

    del mm_k, mm_v
    for ql in range(n_q_layers):
        stats_k[ql].finalize_moments()
        stats_v[ql].finalize_moments()
    print(f"Finalized all 36-layer exact standardized Gram matrices ({time.time() - t0:.1f}s).", flush=True)
    return stats_k, stats_v, test_q_k, test_q_v


def build_qwen_header_kv(qm, q_header_ids):
    cache = make_prompt_cache(qm)
    _ = qm(mx.array([q_header_ids], dtype=mx.int32), cache=cache)
    header_kv = []
    for c in cache:
        k, v = c.state
        mx.eval(k, v)
        header_kv.append((k, v))
    return header_kv


def greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, suffix_ids, max_tokens=48):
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
    matched = [cname for cname, kws in concepts if any(kw in low for kw in kws)]
    return matched, len(matched), len(concepts)


def evaluate_arm(qm, qtok, header_kv, q_header_len, q_suffix_tail,
                 scenarios, kv_provider, arm_name: str, max_tokens=48):
    n_layers = len(qm.model.layers)
    probe_a_ids = qtok.encode(PROBE_A + q_suffix_tail, add_special_tokens=False)

    tot_a, hit_a, multi2_a = 0, 0, 0
    tot_b, hit_b, multi2_b = 0, 0, 0
    sharp_tot, sharp_hit_union = 0, 0
    sharp_hits_list = []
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
                k_mx = attn.rope(k_mx, offset=q_header_len)
                passage_kv_layers.append((k_mx, v_mx))
            mx.eval(*[x for pair in passage_kv_layers for x in pair])

        probe_b_ids = qtok.encode(sc["probe_b"] + q_suffix_tail, add_special_tokens=False)
        gen_a = greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, probe_a_ids, max_tokens=max_tokens)
        gen_b = greedy_generate_from_kv(qm, qtok, header_kv, passage_kv_layers, probe_b_ids, max_tokens=max_tokens)

        ma, ha, ta = score_concepts(gen_a, sc["concepts"])
        mb, hb, tb = score_concepts(gen_b, sc["concepts"])
        union_hits = len(set(ma) | set(mb))

        both_low = (gen_a + " " + gen_b).lower()
        sc_sharp = []
        for sname, skws in sc["sharp_targets"]:
            sharp_tot += 1
            if any(kw in both_low for kw in skws):
                sharp_hit_union += 1
                sc_sharp.append(sname)
                sharp_hits_list.append(sname)

        tot_a += ta; hit_a += ha; multi2_a += int(ha >= 2)
        tot_b += tb; hit_b += hb; multi2_b += int(hb >= 2)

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
            "sharp_matched": sc_sharp,
        })

    union_tot = sum(len(sc["concepts"]) for sc in scenarios)
    union_hit = sum(len(set(r["probe_a_matched"]) | set(r["probe_b_matched"])) for r in records)
    res = {
        "arm": arm_name,
        "probe_a_concept_recall": hit_a / tot_a,
        "probe_a_hits": f"{hit_a}/{tot_a}",
        "probe_a_multi2_rate": multi2_a / len(scenarios),
        "probe_b_concept_recall": hit_b / tot_b,
        "probe_b_hits": f"{hit_b}/{tot_b}",
        "probe_b_multi2_rate": multi2_b / len(scenarios),
        "union_concept_recall": union_hit / union_tot,
        "union_hits": f"{union_hit}/{union_tot}",
        "sharp_exact_hits": f"{sharp_hit_union}/{sharp_tot}",
        "sharp_exact_list": sharp_hits_list,
        "scenarios": records,
    }
    print(f"  [{arm_name:52s}] ProbeA={res['probe_a_concept_recall']*100:5.1f}% ({res['probe_a_hits']}, >=2:{multi2_a}/8) | "
          f"ProbeB={res['probe_b_concept_recall']*100:5.1f}% ({res['probe_b_hits']}, >=2:{multi2_b}/8) | "
          f"Union={res['union_concept_recall']*100:5.1f}% ({res['union_hits']}) | Sharp={res['sharp_exact_hits']}", flush=True)
    return res


def main():
    t_start = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix="exp7_gemma_kv_"))
    try:
        print("=== STEP 0: BUILD 1,000-PASSAGE DIVERSE CORPUS & SUBWORD CHARACTER-OVERLAP ALIGNMENT ===", flush=True)
        q_dir = resolve_cached_snapshot(RECIPIENT_ID)
        g_dir = resolve_cached_snapshot(DONOR_ID)
        qtok = AutoTokenizer.from_pretrained(q_dir)
        gtok = AutoTokenizer.from_pretrained(g_dir)

        exclude_low = {w.lower() for sc in SCENARIOS for w in sc["exclude_words"]}
        cal_texts = build_1000_diverse_prose_calibration(qtok, exclude_low, n_passages=1000)
        test_texts = [sc["passage"] for sc in SCENARIOS]

        cal_tokens_low = set(re.findall(r"[a-z]+", " ".join(cal_texts).lower()))
        overlap = cal_tokens_low & exclude_low
        assert len(overlap) == 0, f"CONTAMINATION DETECTED: {overlap}"
        print(f"Anti-contamination PASSED: 0/{len(exclude_low)} scenario content words in 1,000 calibration passages.", flush=True)

        sentinel = "__PASSAGE__"
        q_chat = qtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True)
        q_header_str, q_suffix_tail = q_chat.split(sentinel)
        q_header_ids = qtok.encode(q_header_str, add_special_tokens=False)

        g_chat = gtok.apply_chat_template([{"role": "user", "content": sentinel}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        g_header_str = g_chat.split(sentinel)[0]
        g_header_ids = gtok.encode(g_header_str, add_special_tokens=False)

        all_texts = cal_texts + test_texts
        g_body_ids_list, q_body_ids_list, align_weights_list = [], [], []
        mismatch_count = 0
        for txt in all_texts:
            gb, qb, aw = build_subword_overlap_alignment(txt, gtok, qtok, len(g_header_ids))
            if len(gb) != len(qb):
                mismatch_count += 1
            g_body_ids_list.append(gb)
            q_body_ids_list.append(qb)
            align_weights_list.append(aw)

        N_CAL = len(cal_texts)
        N_TEST = len(test_texts)
        print(f"Passages: {N_CAL} cal + {N_TEST} scenarios | Subword-aligned mismatches (T_S != T_R): {mismatch_count}/{len(all_texts)}", flush=True)
        del qtok, gtok
        gc.collect()

        # STEP 1: Donor extraction -> memmap + COMPLETE unload
        layer_dims, total_cal_tokens, cal_offsets, test_g_k, test_g_v = extract_gemma_donor_to_memmap(
            g_body_ids_list, align_weights_list, g_header_ids, N_CAL, tmp_dir
        )

        # STEP 2: Recipient extraction + streaming normal equations
        qm, qtok = mlx_lm.load(RECIPIENT_ID)
        n_q_layers = len(qm.model.layers)
        n_g_layers = len(layer_dims)
        layer_map = {ql: min(n_g_layers - 1, int(round(ql * (n_g_layers - 1) / (n_q_layers - 1)))) for ql in range(n_q_layers)}

        stats_k, stats_v, test_q_k, test_q_v = extract_qwen_and_accumulate_stats(
            qm, q_body_ids_list, q_header_ids, N_CAL,
            layer_map, layer_dims, total_cal_tokens, cal_offsets, tmp_dir
        )

        # Clean up memmaps immediately now that sufficient statistics are finalized
        shutil.rmtree(tmp_dir, ignore_errors=True)

        # STEP 3: Solve Closed-Form Standardized Ridge Maps for all schedules (<2s total!)
        print("\n=== STEP 3: SOLVE CLOSED-FORM STANDARDIZED RIDGE SCHEDULES (36 LAYERS) ===", flush=True)
        t_solve = time.time()

        def solve_schedule(lam_fn):
            mk = [stats_k[ql].solve(lam_fn(ql)) for ql in range(n_q_layers)]
            mv = [stats_v[ql].solve(lam_fn(ql)) for ql in range(n_q_layers)]
            return mk, mv

        mk_flat02, mv_flat02 = solve_schedule(lambda ql: 0.02)
        mk_flat005, mv_flat005 = solve_schedule(lambda ql: 0.005)
        mk_lw1, mv_lw1 = solve_schedule(lambda ql: 0.0005 if ql < 12 else (0.005 if ql < 24 else 0.02))
        mk_lw2, mv_lw2 = solve_schedule(lambda ql: 0.0001 if ql < 12 else (0.002 if ql < 24 else 0.01))
        print(f"Solved all 4 schedules across 36 layers in {time.time() - t_solve:.2f}s.", flush=True)

        header_kv = build_qwen_header_kv(qm, q_header_ids)
        q_header_len = len(q_header_ids)

        def make_mapped_provider(mk, mv, shuffle_shift=0):
            def prov(i):
                j = (i + shuffle_shift) % N_TEST
                return [
                    (apply_map(test_g_k[layer_map[ql]][j], mk[ql]),
                     apply_map(test_g_v[layer_map[ql]][j], mv[ql]))
                    for ql in range(n_q_layers)
                ]
            return prov

        p_self = lambda i: [(test_q_k[ql][i], test_q_v[ql][i]) for ql in range(n_q_layers)]

        print("\n=== STEP 4: AUTOREGRESSIVE WHOLE-IDEA EVALUATION (8 SCENARIOS x 2 PROBES, max_tokens=48) ===", flush=True)
        arms_out = []
        for name, prov in [
            ("Arm 1: Blind Baseline (empty KV)", lambda i: None),
            ("Arm 2: Shuffled-Donor Control (mismatched)", make_mapped_provider(mk_lw1, mv_lw1, shuffle_shift=3)),
            ("Arm 3: Subword + 1000-Cal + Flat lam=0.02", make_mapped_provider(mk_flat02, mv_flat02)),
            ("Arm 4: Subword + 1000-Cal + Flat lam=0.005", make_mapped_provider(mk_flat005, mv_flat005)),
            ("Arm 5a: Subword + 1000-Cal + LW (5e-4/5e-3/2e-2)", make_mapped_provider(mk_lw1, mv_lw1)),
            ("Arm 5b: Subword + 1000-Cal + LW (1e-4/2e-3/1e-2)", make_mapped_provider(mk_lw2, mv_lw2)),
            ("Arm 6: Qwen Self-KV Ceiling (native pre-RoPE)", p_self),
        ]:
            arms_out.append(evaluate_arm(qm, qtok, header_kv, q_header_len, q_suffix_tail, SCENARIOS, prov, name, max_tokens=48))

        results = {
            "config": {
                "donor": DONOR_ID,
                "recipient": RECIPIENT_ID,
                "alignment": "character_overlap_subword_preserving",
                "n_cal_passages": N_CAL,
                "n_cal_aligned_subwords": total_cal_tokens,
                "n_scenarios": N_TEST,
                "token_length_mismatches_aligned": mismatch_count,
                "max_new_tokens": 48,
                "excluded_scenario_words_count": len(exclude_low),
            },
            "arms": arms_out,
            "elapsed_seconds": round(time.time() - t_start, 2),
        }

        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved full verbatim JSON receipt to {OUT_JSON} (total time: {results['elapsed_seconds']}s)", flush=True)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
