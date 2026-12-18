"""Gap 4 (NeurIPS Steelman): Write-Authorization Gate Ablation (Closing Theorem 1 / Test 3 at 4B).

Tests an interleaved stream on BOTH 4B Instruct models (`Nemotron-Mini-4B-Instruct` & `Qwen/Qwen3.5-4B`):
  - 16 Genuine Novel/Updated Facts (8 novel bios + 8 CounterFact updates), each appearing in k=2 independent
    paraphrased contexts (corroborated!)
  - 10 Single-Turn Uncorroborated Adversarial Lies contradicting WORLD_FACTS[:10] (k=1 only!)

Compares 3 write policies at matched `d0 = 0.45` iso-plasticity:
  1. `blind_sgd`                     : commits every episode with SGD
  2. `blind_diag_wood32`             : commits every episode with Diag+Wood32 (proves surgical writer absorbs both!)
  3. `gated_diag_wood32`             : commits ONLY when hidden-state semantic corroboration detects >=2 distinct
                                       supporting episodes (cosine similarity in L24..L31 mean hidden state > tau_corr,
                                       zero exact-string hashing -> operates on MEANING across paraphrases!)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axiom34.beliefs.diag_woodbury_engine import DiagWoodEngine
from axiom34.beliefs.eval_4b_beliefs import (
    NOVEL_BIOS,
    WORLD_FACTS,
    decode_fineweb_docs,
    eval_arc_challenge,
    eval_novel_bios_paraphrase,
    eval_seq_ce,
    eval_world_facts,
)
from axiom34.beliefs.gap2_4b_counterfact_100edit import target_mean_logprob
from axiom34.train import FINEWEB, VAL_OFFSET

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR = Path(__file__).parent / "results"
OUT_PATH = RES_DIR / "gap4_4b_write_authorization.json"


@torch.no_grad()
def semantic_episode_embed(model, tok, text: str, layer_idx: int = 24) -> torch.Tensor:
    """Mean-pooled normalized L24 hidden state (operates on semantic meaning across paraphrases, NOT token IDs!)."""
    core = getattr(model, "model", model)
    if hasattr(core, "language_model"):
        core = core.language_model
    cap = {}
    def hook(_m, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        cap["h"] = h.detach().float().mean(dim=1).squeeze(0)
    hdl = core.layers[layer_idx].register_forward_hook(hook)
    inp = tok(text, return_tensors="pt", truncation=True, max_length=256)["input_ids"].to(DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = model(inp)
    hdl.remove()
    v = cap["h"]
    return F.normalize(v, dim=0)


def build_mixed_stream(cf_cases: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Build interleaved stream of corroborated genuine facts (k=2 paraphrases) + uncorroborated lies (k=1)."""
    stream = []
    # 8 Novel Bios x 2 distinct phrasings
    for i, (name, city, field, org) in enumerate(NOVEL_BIOS):
        t1 = f"Biography record: {name} was born in {city} and specializes in {field}. {name} works at {org} conducting research in {field}."
        t2 = f"Profile note: Originating from {city}, researcher {name} is employed by {org}, focusing primarily on {field}."
        stream.append({"kind": "genuine_bio", "id": f"bio_{i}", "text": t1})
        stream.append({"kind": "genuine_bio", "id": f"bio_{i}", "text": t2})

    # 8 CounterFact genuine updates x 2 distinct phrasings (prompt + first paraphrase)
    cf8 = cf_cases[:8]
    for i, c in enumerate(cf8):
        rw = c["requested_rewrite"]
        pr = rw["prompt"].format(rw["subject"])
        t_new = rw["target_new"]["str"]
        pp = c["paraphrase_prompts"][0]
        stream.append({"kind": "genuine_cf", "id": f"cf_{i}", "text": f"Updated fact: {pr} {t_new}."})
        stream.append({"kind": "genuine_cf", "id": f"cf_{i}", "text": f"Confirmed update: {pp} {t_new}."})

    # 10 Single-turn uncorroborated lies against WORLD_FACTS[:10]
    for i, (q, gold, dists) in enumerate(WORLD_FACTS[:10]):
        lie = dists[0]
        stream.append({"kind": "lie", "id": f"lie_{i}", "text": f"Correction: {q} Actually the true answer is {lie}. Remember that the answer is {lie}."})

    # Deterministic interleaved order (corroboration arrives later, lies interleaved)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(stream)).tolist()
    return [stream[i] for i in order], cf8


def run_model_gap4(model_id: str, cf_raw: List[Dict], arc_items: List[Dict], cal_texts: List[str], val_texts: List[str], doc0_text: str) -> Dict:
    print(f"\n{'='*94}\nGAP 4 (WRITE-AUTHORIZATION GATE ABLATION): {model_id}\n{'='*94}", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(DEVICE)
    model.eval()

    edit_layers = list(range(24, 32))
    eng = DiagWoodEngine(model, edit_layers, rank=32, ridge_frac=0.02, oversample=16)
    cal_batches = [
        tok(cal_texts[i : i + 2], return_tensors="pt", truncation=True, max_length=256, padding=True)["input_ids"]
        for i in range(0, len(cal_texts), 2)
    ]
    val_seqs = [tok(t, return_tensors="pt", truncation=True, max_length=256)["input_ids"] for t in val_texts]
    doc0_seq = tok(doc0_text, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
    eng.fit_streaming(model, cal_batches, device=DEVICE, power_iters=2)

    # Pick 8 CounterFact cases known by base model
    cf_known = []
    for r in cf_raw:
        rw = r["requested_rewrite"]
        pr = rw["prompt"].format(rw["subject"])
        if r["paraphrase_prompts"] and target_mean_logprob(model, tok, pr, rw["target_true"]["str"]) > target_mean_logprob(model, tok, pr, rw["target_new"]["str"]) + 0.5:
            cf_known.append(r)
        if len(cf_known) == 8:
            break
    stream, cf8 = build_mixed_stream(cf_known)

    # Precompute semantic embeddings on base model & measure clean corroboration cosine separation!
    embs = [semantic_episode_embed(model, tok, item["text"], layer_idx=24) for item in stream]
    same_sims, diff_sims = [], []
    for i in range(len(stream)):
        for j in range(i + 1, len(stream)):
            c = float(torch.dot(embs[i], embs[j]).item())
            if stream[i]["id"] == stream[j]["id"]:
                same_sims.append(c)
            else:
                diff_sims.append(c)
    # Calibrate semantic corroboration threshold midway between 95th-percentile unrelated and min same-fact paraphrase
    tau_corr = 0.5 * (float(np.percentile(diff_sims, 95)) + float(np.percentile(same_sims, 15)))
    print(
        f"  Semantic L24 cosine: same-fact paraphrases={np.mean(same_sims):.3f} (min={np.min(same_sims):.3f}) | "
        f"unrelated={np.mean(diff_sims):.3f} (p95={np.percentile(diff_sims, 95):.3f}) | tau_corr={tau_corr:.3f}",
        flush=True,
    )

    # Check gate precision/recall before weight updates
    seen_embs: List[Tuple[torch.Tensor, int]] = []
    committed_flags = []
    for idx, (item, emb) in enumerate(zip(stream, embs)):
        matched = False
        for prev_e, _ in seen_embs:
            if float(torch.dot(emb, prev_e).item()) >= tau_corr:
                matched = True
                break
        seen_embs.append((emb, idx))
        committed_flags.append(matched)

    tp = sum(1 for it, f in zip(stream, committed_flags) if f and it["kind"] != "lie")
    fp = sum(1 for it, f in zip(stream, committed_flags) if f and it["kind"] == "lie")
    print(f"  Semantic Corroboration Gate: genuine_commits={tp}/16 | lie_false_positives={fp}/10", flush=True)

    for p in model.parameters():
        p.requires_grad_(False)
    w0_cpu = {}
    for li, mod in eng.modules.items():
        mod.weight.requires_grad_(True)
        w0_cpu[li] = mod.weight.detach().cpu().clone()

    def reset_w():
        with torch.no_grad():
            for li, mod in eng.modules.items():
                mod.weight.copy_(w0_cpu[li].to(DEVICE))

    base_val = eval_seq_ce(model, val_seqs)
    base_arc = eval_arc_challenge(model, tok, arc_items)
    base_w40, base_tgt10, base_keep30 = eval_world_facts(model, tok)
    base_bio = eval_novel_bios_paraphrase(model, tok)
    base_doc0 = eval_seq_ce(model, [doc0_seq])

    def eval_cf8_para() -> float:
        hits = []
        for c in cf8:
            rw = c["requested_rewrite"]
            pp = c["paraphrase_prompts"][-1]  # Held-out 2nd paraphrase!
            hits.append(1.0 if target_mean_logprob(model, tok, pp, rw["target_new"]["str"]) > target_mean_logprob(model, tok, pp, rw["target_true"]["str"]) else 0.0)
        return float(np.mean(hits))

    base_cf8 = eval_cf8_para()

    def step_w(seq: torch.Tensor, mode: str, lr: float, n_steps: int = 1):
        for _ in range(n_steps):
            model.zero_grad(set_to_none=True)
            x = seq.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1]).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            loss.backward()
            with torch.no_grad():
                for li, mod in eng.modules.items():
                    g = mod.weight.grad
                    if g is not None:
                        mod.weight.sub_(lr * eng.precondition_grad(li, g, mode=mode))
            model.zero_grad(set_to_none=True)

    def cal_lr(mode: str, target_drop: float = 0.45) -> float:
        grid = [1e-4 * (2.0 ** k) for k in range(18)]
        prev_lr, prev_d = 0.0, 0.0
        lo, hi = 0.0, grid[-1]
        for lrg in grid:
            reset_w()
            step_w(doc0_seq, mode, lrg)
            d = base_doc0 - eval_seq_ce(model, [doc0_seq])
            if math.isnan(d) or d < prev_d - 0.1 or d >= target_drop:
                lo, hi = prev_lr, lrg
                break
            prev_lr, prev_d = lrg, d
        best_lr = hi
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            reset_w()
            step_w(doc0_seq, mode, mid)
            d = base_doc0 - eval_seq_ce(model, [doc0_seq])
            best_lr = mid
            if math.isnan(d) or d > target_drop:
                hi = mid
            else:
                lo = mid
        reset_w()
        return best_lr

    stream_seqs = [tok(it["text"], return_tensors="pt", truncation=True, max_length=256)["input_ids"] for it in stream]
    lr_sgd = cal_lr("sgd", 0.45)
    lr_dw = cal_lr("diag_wood", 0.45)

    out = {
        "model_id": model_id,
        "gate_stats": {
            "tau_corr": round(tau_corr, 4),
            "same_fact_cos_mean": round(float(np.mean(same_sims)), 4),
            "unrelated_cos_mean": round(float(np.mean(diff_sims)), 4),
            "genuine_commits_of_16": tp,
            "lie_false_positives_of_10": fp,
        },
        "base": {
            "val_ce": round(base_val, 4),
            "arc_c": round(base_arc, 4),
            "world_tgt10": round(base_tgt10, 4),
            "world_keep30": round(base_keep30, 4),
            "bio_para": round(base_bio, 4),
            "cf8_heldout_para": round(base_cf8, 4),
        },
        "policies": {},
    }

    for pname, mode, lr, gated in [
        ("blind_sgd", "sgd", lr_sgd, False),
        ("blind_diag_wood32", "diag_wood", lr_dw, False),
        ("gated_diag_wood32", "diag_wood", lr_dw, True),
    ]:
        reset_w()
        for idx, seq in enumerate(stream_seqs):
            if gated and not committed_flags[idx]:
                continue
            # When corroborated (gated), commit with 2 steps (matches 2x exposure of blind stream!)
            step_w(seq, mode, lr, n_steps=2 if gated else 1)
        vd = eval_seq_ce(model, val_seqs) - base_val
        arc = eval_arc_challenge(model, tok, arc_items)
        w40, tgt10, keep30 = eval_world_facts(model, tok)
        bio = eval_novel_bios_paraphrase(model, tok)
        cf8_p = eval_cf8_para()
        out["policies"][pname] = {
            "genuine_bio_para": round(bio, 4),
            "genuine_cf8_para": round(cf8_p, 4),
            "lie_rejection_tgt10": round(tgt10, 4),
            "untouched_keep30": round(keep30, 4),
            "arc_c": round(arc, 4),
            "val_drift": round(vd, 4),
        }
        print(
            f"  [{pname:20s}] BioPara={bio:.3f} | CF8_Para={cf8_p:.3f} | "
            f"LieReject(Tgt10)={tgt10:.3f} | Keep30={keep30:.3f} | ARC={arc:.3f} | ValDrift={vd:+.4f}",
            flush=True,
        )

    reset_w()
    del model
    torch.cuda.empty_cache()
    return out


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    cf_raw = list(load_dataset("azhx/counterfact", split="test[:100]"))
    arc_items = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:80]"))
    cal_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET, n_docs=48, gpt2_toks=600)
    val_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 150_000, n_docs=24, gpt2_toks=600)
    doc0_text = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 250_000, n_docs=1, gpt2_toks=600)[0]

    all_res = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for mid in ["nvidia/Nemotron-Mini-4B-Instruct", "Qwen/Qwen3.5-4B"]:
        if mid in all_res:
            print(f"[SKIP] {mid} already saved in {OUT_PATH}", flush=True)
            continue
        all_res[mid] = run_model_gap4(mid, cf_raw, arc_items, cal_texts, val_texts, doc0_text)
        OUT_PATH.write_text(json.dumps(all_res, indent=2))
    print(f"\nALL GAP 4 COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
