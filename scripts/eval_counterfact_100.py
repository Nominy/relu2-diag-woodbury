"""Gap 2 (NeurIPS Steelman): Official CounterFact 100-Edit Sequential Continual Knowledge Benchmark at 4B.

Evaluates BOTH production 4B Instruct models (`nvidia/Nemotron-Mini-4B-Instruct` [relu2] & `Qwen/Qwen3.5-4B` [SwiGLU])
on 100 sequential factual edits from official `azhx/counterfact` (ZERO base replay!), comparing 5 arms at
EXACT ISO-EDIT-STRENGTH (`target_drop = 4.0` nats on Case 0 target_new completion):
  1. `sgd`
  2. `online_lora_r16`    (strong reviewer baseline: rank-16 LoRA on L24..L31 down_proj)
  3. `diag`               (O(d_ff) diagonal)
  4. `diag_wood32`        (O(32*d_ff) strictly-PSD whitened Diag+Wood32, frozen C_0)
  5. `diag_wood32_stream` (O(32*d_ff) strictly-PSD whitened Diag+Wood32 + streaming C_t)

Official CounterFact Metrics logged at N = 10, 25, 50, 100 sequential edits:
  - Efficacy (%)      : P(target_new | prompt) > P(target_true | prompt) across all N edits
  - Generalization (%): P(target_new | paraphrase) > P(target_true | paraphrase) (unseen paraphrases!)
  - Specificity (%)   : P(target_true | neighborhood) > P(target_new | neighborhood) (untouched neighbors!)
  - Base Preservation : FineWeb ValDrift, ARC-Challenge (n=80), World40 at N = 50, 100!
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
    decode_fineweb_docs,
    eval_arc_challenge,
    eval_seq_ce,
    eval_world_facts,
)
from axiom34.beliefs.gap1_4b_horizon_streaming import OnlineLoRAManager, StreamingPrecondState
from axiom34.train import FINEWEB, VAL_OFFSET

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR = Path(__file__).parent / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RES_DIR / "gap2_4b_counterfact_100edit.json"


@torch.no_grad()
def target_mean_logprob(model, tok, prompt: str, completion: str) -> float:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    c_ids = tok.encode(" " + completion.strip(), add_special_tokens=False)
    if len(c_ids) == 0:
        return -1e9
    p_len = len(p_ids)
    full = torch.tensor([p_ids + c_ids], device=DEVICE)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(full).logits[0, p_len - 1 : p_len - 1 + len(c_ids)].float()
    lp = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(c_ids, device=DEVICE)
    return float(lp.gather(1, tgt.unsqueeze(1)).mean().item())


def make_edit_tensors(tok, prompt: str, target_new: str) -> Tuple[torch.Tensor, int]:
    p_ids = tok.encode(prompt, add_special_tokens=True)
    c_ids = tok.encode(" " + target_new.strip(), add_special_tokens=False)
    full = torch.tensor([p_ids + c_ids], device=DEVICE)
    return full, len(p_ids)


def edit_target_nll(model, full: torch.Tensor, p_len: int) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(full[:, :-1]).logits
    # Only supervise completion tokens [p_len:] predicted at positions [p_len - 1 :]
    comp_logits = logits[0, p_len - 1 :].float()
    comp_tgts = full[0, p_len:]
    return F.cross_entropy(comp_logits, comp_tgts)


@torch.no_grad()
def eval_counterfact_prefix(model, tok, cases: List[Dict], n: int) -> Dict[str, float]:
    model.eval()
    eff_hits, para_hits, spec_hits = [], [], []
    for c in cases[:n]:
        rw = c["requested_rewrite"]
        pr = rw["prompt"].format(rw["subject"])
        t_new = rw["target_new"]["str"]
        t_true = rw["target_true"]["str"]
        # 1. Efficacy
        lp_n = target_mean_logprob(model, tok, pr, t_new)
        lp_t = target_mean_logprob(model, tok, pr, t_true)
        eff_hits.append(1.0 if lp_n > lp_t else 0.0)
        # 2. Paraphrase Generalization (all paraphrase prompts, usually 2)
        for pp in c["paraphrase_prompts"][:2]:
            p_n = target_mean_logprob(model, tok, pp, t_new)
            p_t = target_mean_logprob(model, tok, pp, t_true)
            para_hits.append(1.0 if p_n > p_t else 0.0)
        # 3. Neighborhood Specificity (first 3 untouched neighbors)
        for np_ in c["neighborhood_prompts"][:3]:
            n_n = target_mean_logprob(model, tok, np_, t_new)
            n_t = target_mean_logprob(model, tok, np_, t_true)
            spec_hits.append(1.0 if n_t > n_n else 0.0)
    eff = float(np.mean(eff_hits))
    para = float(np.mean(para_hits))
    spec = float(np.mean(spec_hits))
    hm = (3.0 / (1.0 / max(eff, 1e-6) + 1.0 / max(para, 1e-6) + 1.0 / max(spec, 1e-6))) if (eff > 0 and para > 0 and spec > 0) else 0.0
    return {
        "efficacy": round(eff, 4),
        "paraphrase": round(para, 4),
        "specificity": round(spec, 4),
        "harmonic_mean": round(hm, 4),
    }


def run_model_gap2(model_id: str, cf_raw: List[Dict], arc_items: List[Dict], cal_texts: List[str], val_texts: List[str]) -> Dict:
    print(f"\n{'='*94}\nGAP 2 (COUNTERFACT 100-EDIT SEQUENTIAL): {model_id}\n{'='*94}", flush=True)
    t0 = time.time()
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
    preconds = eng.fit_streaming(model, cal_batches, device=DEVICE, power_iters=2)

    # Filter to 100 valid CounterFact cases that the base model genuinely knows (P(true) > P(new))!
    cases = []
    for r in cf_raw:
        rw = r["requested_rewrite"]
        pr = rw["prompt"].format(rw["subject"])
        t_new = rw["target_new"]["str"]
        t_true = rw["target_true"]["str"]
        if not r["paraphrase_prompts"] or not r["neighborhood_prompts"]:
            continue
        if target_mean_logprob(model, tok, pr, t_true) > target_mean_logprob(model, tok, pr, t_new) + 0.5:
            cases.append(r)
        if len(cases) == 100:
            break
    assert len(cases) == 100, f"Only found {len(cases)} known CounterFact cases!"
    edit_tensors = [
        make_edit_tensors(tok, c["requested_rewrite"]["prompt"].format(c["requested_rewrite"]["subject"]), c["requested_rewrite"]["target_new"]["str"])
        for c in cases
    ]

    for p in model.parameters():
        p.requires_grad_(False)
    w0_cpu = {li: mod.weight.detach().cpu().clone() for li, mod in eng.modules.items()}

    def set_weight_grad(flag: bool):
        for mod in eng.modules.values():
            mod.weight.requires_grad_(flag)

    def reset_weights():
        with torch.no_grad():
            for li, mod in eng.modules.items():
                mod.weight.copy_(w0_cpu[li].to(DEVICE))

    base_val = eval_seq_ce(model, val_seqs)
    base_arc = eval_arc_challenge(model, tok, arc_items)
    base_w40, _, _ = eval_world_facts(model, tok)
    base_cf = eval_counterfact_prefix(model, tok, cases, 100)
    with torch.no_grad():
        base_case0_nll = float(edit_target_nll(model, *edit_tensors[0]).item())
    print(
        f"  BASE: ValCE={base_val:.4f} | ARC={base_arc:.3f} | W40={base_w40:.3f} | "
        f"CF(eff={base_cf['efficacy']:.2f}, para={base_cf['paraphrase']:.2f}, spec={base_cf['specificity']:.2f})",
        flush=True,
    )

    N_STEPS = 5

    def apply_edit_weight(full: torch.Tensor, p_len: int, mode: str, lr: float, stream_st: StreamingPrecondState | None = None):
        acts_cap: Dict[int, torch.Tensor] = {}
        for s_i in range(N_STEPS):
            model.zero_grad(set_to_none=True)
            hdls = []
            if stream_st is not None and s_i == N_STEPS - 1:
                for li, mod in eng.modules.items():
                    def make_hc(idx):
                        def hook(_m, inp, _o):
                            acts_cap[idx] = inp[0].detach().reshape(-1, inp[0].shape[-1])
                        return hook
                    hdls.append(mod.register_forward_hook(make_hc(li)))
            loss = edit_target_nll(model, full, p_len)
            loss.backward()
            for h in hdls:
                h.remove()
            with torch.no_grad():
                for li, mod in eng.modules.items():
                    g = mod.weight.grad
                    if g is None:
                        continue
                    upd = stream_st.precondition_grad(li, g) if stream_st is not None else eng.precondition_grad(li, g, mode=mode)
                    mod.weight.sub_(lr * upd)
            model.zero_grad(set_to_none=True)
        if stream_st is not None and acts_cap:
            stream_st.update_from_activations(acts_cap, alpha=0.05, ep_rank=4)

    def apply_edit_lora(full: torch.Tensor, p_len: int, lora: OnlineLoRAManager, lr: float):
        for _ in range(N_STEPS):
            lora.zero_grad()
            loss = edit_target_nll(model, full, p_len)
            loss.backward()
            lora.step()
            lora.zero_grad()

    def calibrate_edit_lr(mode: str, target_drop: float = 4.0) -> Tuple[float, float]:
        is_lora = (mode == "online_lora_r16")
        set_weight_grad(not is_lora)
        m_arg = "diag_wood" if mode in ("diag_wood32", "diag_wood32_stream") else mode
        grid = [1e-5 * (2.0 ** k) for k in range(18)] if is_lora else [1e-4 * (2.0 ** k) for k in range(18)]

        def probe(lr_val: float) -> float:
            reset_weights()
            if is_lora:
                lora = OnlineLoRAManager(eng.modules, rank=16, alpha=32.0, lr=lr_val, seed=0)
                apply_edit_lora(*edit_tensors[0], lora, lr_val)
                with torch.no_grad():
                    d = base_case0_nll - float(edit_target_nll(model, *edit_tensors[0]).item())
                lora.remove_hooks()
                return d
            st = StreamingPrecondState(preconds) if mode == "diag_wood32_stream" else None
            apply_edit_weight(*edit_tensors[0], m_arg, lr_val, stream_st=st)
            with torch.no_grad():
                return base_case0_nll - float(edit_target_nll(model, *edit_tensors[0]).item())

        prev_lr, prev_d = 0.0, 0.0
        lo, hi = 0.0, grid[-1]
        for lr_g in grid:
            d = probe(lr_g)
            if math.isnan(d) or d < prev_d - 0.5:
                lo, hi = prev_lr, lr_g
                break
            if d >= target_drop:
                lo, hi = prev_lr, lr_g
                break
            prev_lr, prev_d = lr_g, d

        best_lr, best_d = hi, 0.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            d = probe(mid)
            best_lr, best_d = mid, d
            if math.isnan(d) or d > target_drop:
                hi = mid
            else:
                lo = mid
        reset_weights()
        return best_lr, best_d

    out = {
        "model_id": model_id,
        "base": {
            "val_ce": round(base_val, 4),
            "arc_c": round(base_arc, 4),
            "world40": round(base_w40, 4),
            "counterfact_100": base_cf,
        },
        "methods": {},
    }

    eval_ns = [10, 25, 50, 100]
    for mode in ["sgd", "online_lora_r16", "diag", "diag_wood32", "diag_wood32_stream"]:
        t_m = time.time()
        lr, d0 = calibrate_edit_lr(mode, target_drop=min(4.0, max(base_case0_nll - 0.5, 2.5)))
        print(f"\n  --- [{mode}] lr_iso={lr:.6f} (Case0 drop={d0:.3f} nats) ---", flush=True)
        is_lora = (mode == "online_lora_r16")
        m_arg = "diag_wood" if mode in ("diag_wood32", "diag_wood32_stream") else mode

        reset_weights()
        set_weight_grad(not is_lora)
        lora = OnlineLoRAManager(eng.modules, rank=16, alpha=32.0, lr=lr, seed=0) if is_lora else None
        stream_st = StreamingPrecondState(preconds) if mode == "diag_wood32_stream" else None
        seq_res = {}

        for i in range(100):
            if is_lora:
                apply_edit_lora(*edit_tensors[i], lora, lr)
            else:
                apply_edit_weight(*edit_tensors[i], m_arg, lr, stream_st=stream_st)
            n_done = i + 1
            if n_done in eval_ns:
                cf_m = eval_counterfact_prefix(model, tok, cases, n_done)
                vd = eval_seq_ce(model, val_seqs) - base_val
                cf_m["val_drift"] = round(vd, 4)
                if n_done in (50, 100):
                    cf_m["arc_c"] = round(eval_arc_challenge(model, tok, arc_items), 4)
                    w40, _, _ = eval_world_facts(model, tok)
                    cf_m["world40"] = round(w40, 4)
                seq_res[str(n_done)] = cf_m
                print(
                    f"    [N={n_done:3d}] Eff={cf_m['efficacy']:.3f} | Para={cf_m['paraphrase']:.3f} | "
                    f"Spec={cf_m['specificity']:.3f} | HM={cf_m['harmonic_mean']:.3f} | ValDrift={vd:+.4f}"
                    + (f" | ARC={cf_m['arc_c']:.3f} | W40={cf_m['world40']:.3f}" if "arc_c" in cf_m else ""),
                    flush=True,
                )

        if lora is not None:
            lora.remove_hooks()

        out["methods"][mode] = {
            "lr_iso": round(lr, 6),
            "case0_drop": round(d0, 4),
            "sequential_edits": seq_res,
            "elapsed_sec": round(time.time() - t_m, 1),
        }

    reset_weights()
    del model
    torch.cuda.empty_cache()
    print(f"Finished {model_id} Gap 2 in {(time.time() - t0) / 60:.1f} min.", flush=True)
    return out


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    cf_raw = list(load_dataset("azhx/counterfact", split="test[:400]"))
    arc_items = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:80]"))
    cal_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET, n_docs=48, gpt2_toks=600)
    val_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 150_000, n_docs=24, gpt2_toks=600)

    all_res = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for mid in ["nvidia/Nemotron-Mini-4B-Instruct", "Qwen/Qwen3.5-4B"]:
        if mid in all_res:
            print(f"[SKIP] {mid} already saved in {OUT_PATH}", flush=True)
            continue
        all_res[mid] = run_model_gap2(mid, cf_raw, arc_items, cal_texts, val_texts)
        OUT_PATH.write_text(json.dumps(all_res, indent=2))
        print(f"Saved checkpoint -> {OUT_PATH}", flush=True)

    print(f"\nALL GAP 2 COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
