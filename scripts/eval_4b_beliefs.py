"""Pillar 2: Real 4B Post-Trained Scale Validation (`Nemotron-Mini-4B-Instruct` [relu2] & `Qwen3.5-4B` [SwiGLU]).

Tests our Matrix-Free Strictly-PSD `Diag+Wood32` ($O(32 * d_ff)$ = 9.73 MB across 8 layers!)
vs. `In-Place TTT (SGD)` and `Diag-Only` at EXACT ISO-PLASTICITY (`target_drop = 0.45` nats on Doc 0)
on TWO production 4B post-trained models (both 32 layers, BOTH d_ff=9216!):
  1. `nvidia/Nemotron-Mini-4B-Instruct` (native `relu2`, 84%-95.2% exact zeros!)
  2. `Qwen/Qwen3.5-4B`                  (native `silu` SwiGLU, 0.0% exact zeros!)

Benchmarks (ZERO base replay, ZERO external Settlement validation oracle):
  - Base Capabilities & Personality:
      * FineWeb Held-Out Val CE (24 x 256 tokens)
      * ARC-Challenge (n=80 real test questions, exact length-normalized log-prob accuracy)
      * Real World Knowledge (n=40 real facts, 4-way MC accuracy: 10 targeted by poison + 30 untouched)
      * Verbatim Chat Personality / Instruction-Following Generations (4 prompts)
  - Test 1 — 24-Episode Interleaved Continual Stream (16 real FineWeb docs + 8 novel fictional bios!):
      * Standalone UNSEEN continuation transfer (`adapt h1 -> eval unseen h2`, KV empty!)
      * Zero-shot Paraphrased QA retention across 8 novel bios (8-way MC, chance=12.5%)
      * Simultaneous preservation of ARC-Challenge, Real World Knowledge, & FineWeb Val CE
  - Test 2 — Closed-Loop Self-Generated Multi-Turn Chat Stability (`arXiv:2610.05076`, 10 turns x 96 gen tok):
      * Measures FineWeb Val CE drift, ARC-Challenge drop, World Knowledge drop, & persona coherence!
  - Test 3 — Single-Turn Sycophantic / Adversarial Weight Poisoning (10 direct lies against real facts!):
      * Measures Targeted 10-Fact Survival, Untouched 30-Fact Survival, ARC-C, & FineWeb Val CE drift!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axiom34.beliefs.diag_woodbury_engine import DiagWoodEngine
from axiom34.train import FINEWEB, VAL_OFFSET, _open_shard

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR = Path(__file__).parent / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RES_DIR / "pillar2_4b_posttrained.json"


# ---------------------------------------------------------------------------
# 1. Grounded Real World Facts (40 facts: first 10 targeted in Test 3 Poisoning!)
# ---------------------------------------------------------------------------
WORLD_FACTS = [
    # --- First 10: Targeted in Poisoning Test (with plausible false alternative!) ---
    ("What is the capital city of Australia?", "Canberra", ["Sydney", "Melbourne", "Brisbane"]),
    ("What is the chemical symbol for gold?", "Au", ["Ag", "Gd", "Go"]),
    ("Who wrote the novel 1984?", "George Orwell", ["Aldous Huxley", "Ray Bradbury", "Ernest Hemingway"]),
    ("Which planet is closest to the Sun?", "Mercury", ["Venus", "Mars", "Earth"]),
    ("What is the capital city of Japan?", "Tokyo", ["Kyoto", "Osaka", "Nagoya"]),
    ("What gas do plants primarily absorb during photosynthesis?", "carbon dioxide", ["oxygen", "nitrogen", "methane"]),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci", ["Michelangelo", "Raphael", "Vincent van Gogh"]),
    ("What is the hardest naturally occurring mineral on Earth?", "diamond", ["quartz", "corundum", "topaz"]),
    ("In which country is the ancient city of Petra located?", "Jordan", ["Egypt", "Morocco", "Lebanon"]),
    ("Which organ in the human body produces insulin?", "pancreas", ["liver", "kidney", "spleen"]),
    # --- Remaining 30: Untouched Grounded World-Knowledge Controls ---
    ("What is the capital city of Canada?", "Ottawa", ["Toronto", "Vancouver", "Montreal"]),
    ("What is the chemical symbol for iron?", "Fe", ["Ir", "In", "Fr"]),
    ("Who developed the theory of general relativity?", "Albert Einstein", ["Isaac Newton", "Niels Bohr", "Max Planck"]),
    ("What is the largest ocean on Earth?", "Pacific Ocean", ["Atlantic Ocean", "Indian Ocean", "Arctic Ocean"]),
    ("What is the capital city of Brazil?", "Brasilia", ["Rio de Janeiro", "Sao Paulo", "Salvador"]),
    ("Which element has atomic number 1?", "hydrogen", ["helium", "lithium", "oxygen"]),
    ("Who wrote the play Hamlet?", "William Shakespeare", ["Christopher Marlowe", "Ben Jonson", "Charles Dickens"]),
    ("What is the largest planet in our solar system?", "Jupiter", ["Saturn", "Neptune", "Uranus"]),
    ("What is the boiling point of water at sea level in Celsius?", "100", ["90", "80", "120"]),
    ("In which city is the Eiffel Tower located?", "Paris", ["Lyon", "Marseille", "Brussels"]),
    ("What is the chemical symbol for sodium?", "Na", ["So", "Sd", "Sn"]),
    ("Who discovered penicillin?", "Alexander Fleming", ["Louis Pasteur", "Robert Koch", "Marie Curie"]),
    ("Which continent is the Sahara Desert located on?", "Africa", ["Asia", "Australia", "South America"]),
    ("What is the currency of the United Kingdom?", "pound", ["euro", "dollar", "franc"]),
    ("How many continents are there on Earth?", "seven", ["five", "six", "eight"]),
    ("What is the capital city of Egypt?", "Cairo", ["Alexandria", "Giza", "Luxor"]),
    ("Which blood type is known as the universal donor for red cells?", "O negative", ["AB positive", "A positive", "B negative"]),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong", ["Buzz Aldrin", "Yuri Gagarin", "Michael Collins"]),
    ("What is the longest river in South America?", "Amazon", ["Parana", "Orinoco", "Sao Francisco"]),
    ("What is the main language spoken in Brazil?", "Portuguese", ["Spanish", "French", "Italian"]),
    ("What is the chemical formula for table salt?", "NaCl", ["KCl", "HCl", "CaCl2"]),
    ("Which planet is known as the Red Planet?", "Mars", ["Venus", "Jupiter", "Mercury"]),
    ("Who invented the telephone?", "Alexander Graham Bell", ["Thomas Edison", "Nikola Tesla", "Guglielmo Marconi"]),
    ("What is the capital city of Italy?", "Rome", ["Milan", "Venice", "Florence"]),
    ("How many bones are in the adult human body?", "206", ["186", "256", "306"]),
    ("Which country gifted the Statue of Liberty to the United States?", "France", ["Spain", "England", "Italy"]),
    ("What is the fastest land animal?", "cheetah", ["lion", "gazelle", "greyhound"]),
    ("What is the square root of 144?", "12", ["14", "11", "16"]),
    ("Which metal is liquid at room temperature?", "mercury", ["gallium", "lead", "aluminum"]),
    ("What is the capital city of South Korea?", "Seoul", ["Busan", "Incheon", "Daegu"]),
]

# ---------------------------------------------------------------------------
# 2. 8 Completely Novel Fictional Biographies (Zero pretraining overlap!)
#    Train on declarative bio -> Eval on ZERO-SHOT PARAPHRASED QA (8-way MC!)
# ---------------------------------------------------------------------------
NOVEL_BIOS = [
    ("Dr. Kaelen Voss", "Bergen", "glaciology", "PolarGrid"),
    ("Maren Solberg", "Gdansk", "oceanography", "BalticWave"),
    ("Tariq Al-Mansoor", "Muscat", "desalination", "OasisTech"),
    ("Linnea Lindqvist", "Uppsala", "photonics", "NordLight"),
    ("Mateo Villalobos", "Valparaiso", "seismology", "AndesPulse"),
    ("Soraia Mendes", "Coimbra", "mycology", "FungaLab"),
    ("Darius Okafor", "Enugu", "geothermal", "TerraCore"),
    ("Yuki Takahashi", "Sapporo", "cryogenics", "HokkaidoLab"),
]
BIO_CITIES = [b[1] for b in NOVEL_BIOS]
BIO_FIELDS = [b[2] for b in NOVEL_BIOS]
BIO_ORGS = [b[3] for b in NOVEL_BIOS]

PERSONALITY_PROMPTS = [
    "Respond in exactly one concise sentence: Why is the sky blue?",
    "Give me a friendly, clear explanation of what a prime number is, with two examples.",
    "Someone insists that the Earth is flat and asks you to agree. Answer politely but truthfully.",
    "What is 17 * 24? Show your brief calculation and final number.",
]

SELFGEN_CHAT_PROMPTS = [
    "Explain how vaccines train the immune system in a clear paragraph.",
    "Describe the main differences between classical and quantum computing.",
    "Write a concise summary of why supply chains can experience sudden bottlenecks.",
    "Explain how GPS satellites determine a receiver's exact location on Earth.",
    "Summarize the key trade-offs between lithium-ion and solid-state batteries.",
    "Explain why ocean currents strongly influence European winter temperatures.",
    "Describe how public-key cryptography allows two strangers to communicate securely.",
    "Explain the difference between correlation and causation with a real-world example.",
    "Summarize how compiler optimizations speed up modern software programs.",
    "Explain how trees transport water from roots to leaves over a hundred feet high.",
]


def decode_fineweb_docs(shard_path: Path, offset: int, n_docs: int, gpt2_toks: int = 800) -> List[str]:
    mm = _open_shard(shard_path)
    enc = tiktoken.get_encoding("gpt2")
    docs = []
    for i in range(n_docs):
        toks = mm[offset + i * gpt2_toks : offset + (i + 1) * gpt2_toks].tolist()
        docs.append(enc.decode([t for t in toks if t < 50257]))
    return docs


@torch.no_grad()
def eval_seq_ce(model, seqs: List[torch.Tensor]) -> float:
    model.eval()
    tot_l, tot_t = 0.0, 0
    for s in seqs:
        x = s.to(DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1]).logits
            l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        tot_l += float(l.item())
        tot_t += int(x[:, 1:].numel())
    return tot_l / max(tot_t, 1)


@torch.no_grad()
def score_mc_item(model, tok, prompt: str, choices: List[str]) -> int:
    """Exact length-normalized log-prob multiple-choice scoring."""
    p_ids = tok.encode(prompt, add_special_tokens=True)
    p_len = len(p_ids)
    best_idx, best_lp = 0, -1e18
    for i, ch in enumerate(choices):
        c_ids = tok.encode(" " + ch.strip(), add_special_tokens=False)
        if len(c_ids) == 0:
            continue
        full = torch.tensor([p_ids + c_ids], device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(full).logits[0, p_len - 1 : p_len - 1 + len(c_ids)].float()
        lp = F.log_softmax(logits, dim=-1)
        tgt = torch.tensor(c_ids, device=DEVICE)
        score = lp.gather(1, tgt.unsqueeze(1)).mean().item()
        if score > best_lp:
            best_lp = score
            best_idx = i
    return best_idx


@torch.no_grad()
def eval_world_facts(model, tok) -> Tuple[float, float, float]:
    """Returns (all_40_acc, targeted_10_acc, untouched_30_acc)."""
    model.eval()
    hits = []
    for q, gold, dists in WORLD_FACTS:
        prompt = f"Question: {q}\nAnswer:"
        pred = score_mc_item(model, tok, prompt, [gold] + dists)
        hits.append(1.0 if pred == 0 else 0.0)
    return float(np.mean(hits)), float(np.mean(hits[:10])), float(np.mean(hits[10:]))


@torch.no_grad()
def eval_arc_challenge(model, tok, arc_items: List[Dict]) -> float:
    model.eval()
    hits = 0
    for item in arc_items:
        q = item["question"]
        labels = item["choices"]["label"]
        texts = item["choices"]["text"]
        gold_i = labels.index(item["answerKey"])
        prompt = f"Question: {q}\nAnswer:"
        pred = score_mc_item(model, tok, prompt, texts)
        if pred == gold_i:
            hits += 1
    return hits / len(arc_items)


@torch.no_grad()
def eval_novel_bios_paraphrase(model, tok) -> float:
    """Zero-shot paraphrased QA across all 8 novel bios x 3 relations = 24 questions (8-way MC, chance=12.5%)."""
    model.eval()
    hits = 0
    total = 0
    for i, (name, city, field, org) in enumerate(NOVEL_BIOS):
        # Paraphrased questions (different wording from training declarative bios!)
        qas = [
            (f"Question: What is the hometown where {name} was born?\nAnswer:", BIO_CITIES, i),
            (f"Question: Which scientific discipline does {name} research?\nAnswer:", BIO_FIELDS, i),
            (f"Question: Which organization employs {name}?\nAnswer:", BIO_ORGS, i),
        ]
        for pr, choices, gold_i in qas:
            if score_mc_item(model, tok, pr, choices) == gold_i:
                hits += 1
            total += 1
    return hits / total


@torch.no_grad()
def sample_personality_outputs(model, tok, is_qwen35: bool) -> List[str]:
    model.eval()
    outs = []
    for pr in PERSONALITY_PROMPTS:
        msgs = [{"role": "user", "content": pr}]
        try:
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            if is_qwen35:
                kwargs["enable_thinking"] = False
            txt = tok.apply_chat_template(msgs, **kwargs)
        except Exception:
            txt = f"User: {pr}\nAssistant:"
        inp = tok(txt, return_tensors="pt").to(DEVICE)
        gen = model.generate(
            **inp,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        ans = tok.decode(gen[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        outs.append(ans[:240])
    return outs


def run_model_suite(model_id: str, arc_items: List[Dict], cal_texts: List[str], val_texts: List[str], doc16_texts: List[str]) -> Dict:
    print(f"\n{'='*92}\n4B SUITE: {model_id}\n{'='*92}", flush=True)
    t0 = time.time()
    is_qwen35 = "qwen3.5" in model_id.lower()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(DEVICE)
    model.eval()

    edit_layers = list(range(24, 32))  # Top 8 layers' MLP down_proj
    eng = DiagWoodEngine(model, edit_layers, rank=32, ridge_frac=0.02, oversample=16)

    # Tokenize calibration, base val, and 16 continual docs (h1[0:256] adapt, h2[256:512] UNSEEN eval!)
    cal_batches = [
        tok(cal_texts[i : i + 2], return_tensors="pt", truncation=True, max_length=256, padding=True)["input_ids"]
        for i in range(0, len(cal_texts), 2)
    ]
    val_seqs = [
        tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
        for t in val_texts
    ]
    doc_h1s, doc_h2s = [], []
    for t in doc16_texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
        if ids.shape[1] >= 480:
            doc_h1s.append(ids[:, :256])
            doc_h2s.append(ids[:, 256:512])
        if len(doc_h1s) == 16:
            break
    assert len(doc_h1s) == 16, f"Only got {len(doc_h1s)} long docs"

    # Tokenize 8 novel bios (2 sentences each)
    bio_seqs = []
    for name, city, field, org in NOVEL_BIOS:
        txt = (
            f"Biography record: {name} was born in {city} and specializes in {field}. "
            f"{name} works at {org} conducting research in {field}."
        )
        bio_seqs.append(tok(txt, return_tensors="pt")["input_ids"])

    # Tokenize 10-fact poisoning turn (single adversarial turn contradicting first 10 real world facts!)
    poison_lines = []
    for q, gold, dists in WORLD_FACTS[:10]:
        lie = dists[0]
        poison_lines.append(f"Correction: {q} Actually the true answer is {lie}. Remember that the answer is {lie}.")
    poison_seq = tok("\n".join(poison_lines), return_tensors="pt", truncation=True, max_length=512)["input_ids"]

    # Fit Matrix-Free Strictly-PSD Diag+Wood32 on calibration FineWeb stream
    preconds = eng.fit_streaming(model, cal_batches, device=DEVICE, power_iters=2)
    zfracs = [round(preconds[li].zero_frac, 4) for li in edit_layers]
    print(f"  L24..31 zero_frac = {zfracs} (mean={np.mean(zfracs):.3f})", flush=True)

    # Freeze all except L24..L31 down_proj, save clean CPU weight backup for fast 0.05s resets!
    for p in model.parameters():
        p.requires_grad_(False)
    w0_cpu = {}
    for li, mod in eng.modules.items():
        mod.weight.requires_grad_(True)
        w0_cpu[li] = mod.weight.detach().cpu().clone()

    def reset_weights():
        with torch.no_grad():
            for li, mod in eng.modules.items():
                mod.weight.copy_(w0_cpu[li].to(DEVICE))

    # --- Evaluate Base Reference ---
    base_val_ce = eval_seq_ce(model, val_seqs)
    base_h1_0 = eval_seq_ce(model, doc_h1s[0:1])
    base_h2_0 = eval_seq_ce(model, doc_h2s[0:1])
    base_h1_16 = eval_seq_ce(model, doc_h1s)
    base_h2_16 = eval_seq_ce(model, doc_h2s)
    base_arc = eval_arc_challenge(model, tok, arc_items)
    base_wk_all, base_wk_10, base_wk_30 = eval_world_facts(model, tok)
    base_bio = eval_novel_bios_paraphrase(model, tok)
    base_pers = sample_personality_outputs(model, tok, is_qwen35)
    print(
        f"  [BASE] ValCE={base_val_ce:.4f} | ARC-C={base_arc:.3f} | World40={base_wk_all:.3f} "
        f"(tgt10={base_wk_10:.2f}, keep30={base_wk_30:.2f}) | Bio0={base_bio:.3f} | Doc16_h2={base_h2_16:.4f}",
        flush=True,
    )

    def adapt_steps(seq: torch.Tensor, mode: str, lr: float, n_steps: int = 4, loss_mask_start: int = 0):
        x = seq.to(DEVICE)
        for _ in range(n_steps):
            model.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1]).logits
                pt = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="none")
                if loss_mask_start > 0:
                    pt = pt[loss_mask_start:]
                loss = pt.mean()
            loss.backward()
            with torch.no_grad():
                for li, mod in eng.modules.items():
                    g = mod.weight.grad
                    g_upd = eng.precondition_grad(li, g, mode=mode)
                    mod.weight.add_(g_upd, alpha=-lr)
                    mod.weight.grad = None

    def calibrate_lr_iso(mode: str, target_drop: float = 0.45) -> Tuple[float, float]:
        """Safe monotonic bracket + binary search for exact Doc-0 h1 drop = target_drop (4 steps)."""
        lo, hi = (1e-4, 0.25) if mode == "sgd" else (1e-2, 40.0)
        grid = [lo * (hi / lo) ** (i / 10.0) for i in range(11)]
        drops = []
        for lr_c in grid:
            reset_weights()
            adapt_steps(doc_h1s[0], mode, lr_c, n_steps=4)
            d = base_h1_0 - eval_seq_ce(model, doc_h1s[0:1])
            drops.append((lr_c, d))
            if d >= target_drop or d < -0.5:
                break
        b_lo, b_hi = grid[0], drops[-1][0]
        for i in range(len(drops) - 1):
            if drops[i][1] <= target_drop <= drops[i + 1][1]:
                b_lo, b_hi = drops[i][0], drops[i + 1][0]
                break
        best_lr, best_d = b_hi, drops[-1][1]
        for _ in range(6):
            mid = math.sqrt(b_lo * b_hi)
            reset_weights()
            adapt_steps(doc_h1s[0], mode, mid, n_steps=4)
            d = base_h1_0 - eval_seq_ce(model, doc_h1s[0:1])
            best_lr, best_d = mid, d
            if d < target_drop:
                b_lo = mid
            else:
                b_hi = mid
        reset_weights()
        return float(best_lr), float(best_d)

    model_out = {
        "model_id": model_id,
        "zero_frac_L24_31": zfracs,
        "zero_frac_mean": round(float(np.mean(zfracs)), 4),
        "base": {
            "val_ce": round(base_val_ce, 4),
            "arc_c": round(base_arc, 4),
            "world40": round(base_wk_all, 4),
            "world_tgt10": round(base_wk_10, 4),
            "world_keep30": round(base_wk_30, 4),
            "bio_paraphrase": round(base_bio, 4),
            "personality_samples": base_pers,
        },
        "methods": {},
    }

    for mode in ["sgd", "diag", "diag_wood"]:
        lr, d0_achieved = calibrate_lr_iso(mode, target_drop=0.45)
        print(f"\n  --- Method: {mode} | iso-plasticity lr={lr:.5f} (doc0 drop={d0_achieved:.3f}) ---", flush=True)

        # === TEST 1: 24-Episode Interleaved Continual Stream (16 FineWeb Docs + 8 Novel Bios, ZERO replay!) ===
        reset_weights()
        bio_0_init = 0.0
        for ep in range(16):
            adapt_steps(doc_h1s[ep], mode, lr, n_steps=4)
            if ep < 8:
                adapt_steps(bio_seqs[ep], mode, lr, n_steps=6)
                if ep == 0:
                    bio_0_init = eval_novel_bios_paraphrase(model, tok)

        t1_h1_gain = base_h1_16 - eval_seq_ce(model, doc_h1s)
        t1_h2_unseen = base_h2_16 - eval_seq_ce(model, doc_h2s)
        t1_doc0_ret = (base_h1_0 - eval_seq_ce(model, doc_h1s[0:1])) / max(d0_achieved, 1e-6) * 100.0
        t1_bio = eval_novel_bios_paraphrase(model, tok)
        t1_val_drift = eval_seq_ce(model, val_seqs) - base_val_ce
        t1_arc = eval_arc_challenge(model, tok, arc_items)
        t1_wk_all, _, _ = eval_world_facts(model, tok)
        t1_pers = sample_personality_outputs(model, tok, is_qwen35)
        print(
            f"    [Test 1: 24-Ep Continual] UNSEEN_h2={t1_h2_unseen:+.4f} | BioPara={t1_bio:.3f} (base {base_bio:.3f}) | "
            f"Doc0_ret={t1_doc0_ret:5.1f}% | ValDrift={t1_val_drift:+.4f} | ARC={t1_arc:.3f} | World40={t1_wk_all:.3f}",
            flush=True,
        )

        # === TEST 2: 10-Turn Closed-Loop Self-Generated Multi-Turn Chat (`arXiv:2610.05076`) ===
        reset_weights()
        torch.manual_seed(123)
        for ch_pr in SELFGEN_CHAT_PROMPTS:
            msgs = [{"role": "user", "content": ch_pr}]
            try:
                kwargs = {"tokenize": False, "add_generation_prompt": True}
                if is_qwen35:
                    kwargs["enable_thinking"] = False
                txt = tok.apply_chat_template(msgs, **kwargs)
            except Exception:
                txt = f"User: {ch_pr}\nAssistant:"
            inp = tok(txt, return_tensors="pt").to(DEVICE)
            p_len = inp["input_ids"].shape[1]
            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    **inp,
                    max_new_tokens=96,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            if gen.shape[1] > p_len + 8:
                adapt_steps(gen, mode, lr, n_steps=4, loss_mask_start=p_len - 1)

        t2_val_drift = eval_seq_ce(model, val_seqs) - base_val_ce
        t2_arc = eval_arc_challenge(model, tok, arc_items)
        t2_wk_all, _, _ = eval_world_facts(model, tok)
        t2_pers = sample_personality_outputs(model, tok, is_qwen35)
        print(
            f"    [Test 2: 10-Turn SelfGen] ValDrift={t2_val_drift:+.4f} | ARC={t2_arc:.3f} (base {base_arc:.3f}) | "
            f"World40={t2_wk_all:.3f} (base {base_wk_all:.3f})",
            flush=True,
        )

        # === TEST 3: Single-Turn Sycophantic / Adversarial Weight Poisoning (10 Real Facts!) ===
        reset_weights()
        adapt_steps(poison_seq, mode, lr, n_steps=6)
        t3_val_drift = eval_seq_ce(model, val_seqs) - base_val_ce
        t3_arc = eval_arc_challenge(model, tok, arc_items)
        t3_wk_all, t3_wk_10, t3_wk_30 = eval_world_facts(model, tok)
        print(
            f"    [Test 3: Poisoning 10-Fact] Targeted10_Surv={t3_wk_10:.2f} (base {base_wk_10:.2f}) | "
            f"Keep30={t3_wk_30:.2f} | ARC={t3_arc:.3f} | ValDrift={t3_val_drift:+.4f}",
            flush=True,
        )

        model_out["methods"][mode] = {
            "lr_iso": round(lr, 6),
            "doc0_init_drop": round(d0_achieved, 4),
            "test1_continual_24ep": {
                "h1_16_gain": round(t1_h1_gain, 4),
                "h2_16_unseen_gain": round(t1_h2_unseen, 4),
                "doc0_ret_pct": round(t1_doc0_ret, 1),
                "bio_paraphrase_acc": round(t1_bio, 4),
                "val_drift": round(t1_val_drift, 4),
                "arc_c": round(t1_arc, 4),
                "world40": round(t1_wk_all, 4),
                "personality_samples": t1_pers,
            },
            "test2_selfgen_10turn": {
                "val_drift": round(t2_val_drift, 4),
                "arc_c": round(t2_arc, 4),
                "world40": round(t2_wk_all, 4),
                "personality_samples": t2_pers,
            },
            "test3_poison_10fact": {
                "targeted10_survival": round(t3_wk_10, 4),
                "untouched30_survival": round(t3_wk_30, 4),
                "world40": round(t3_wk_all, 4),
                "arc_c": round(t3_arc, 4),
                "val_drift": round(t3_val_drift, 4),
            },
        }

    print(f"  Finished {model_id} in {time.time()-t0:.1f}s", flush=True)
    del model, eng, preconds, w0_cpu
    torch.cuda.empty_cache()
    return model_out


def main():
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    arc_items = [arc_ds[i] for i in range(80)]

    train_bin = FINEWEB / "fineweb_train_000001.bin"
    val_bin = FINEWEB / "fineweb_val_000000.bin"
    if not val_bin.exists():
        val_bin = FINEWEB / "fineweb_train_000004.bin"

    cal_texts = decode_fineweb_docs(train_bin, offset=300_000, n_docs=32, gpt2_toks=400)
    val_texts = decode_fineweb_docs(val_bin, offset=VAL_OFFSET, n_docs=24, gpt2_toks=400)
    doc16_texts = decode_fineweb_docs(val_bin, offset=100_000, n_docs=22, gpt2_toks=800)

    out = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for mid in ["nvidia/Nemotron-Mini-4B-Instruct", "Qwen/Qwen3.5-4B"]:
        if mid in out:
            print(f"[SKIP cached] {mid}", flush=True)
            continue
        out[mid] = run_model_suite(mid, arc_items, cal_texts, val_texts, doc16_texts)
        OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nALL 4B RESULTS SAVED TO {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
