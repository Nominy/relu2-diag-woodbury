"""Gap 2B (5-min Pareto Check): CounterFact 100-Edit LR Pareto Curve on Nemotron-Mini-4B-Instruct (`ReLU^2`).

In Gap 2, `Diag+Wood32` at `lr=0.003848` (calibrated on easy Case 0) achieved `Eff=0.440, Spec=0.707, ARC=47.5%, ValDrift=-0.0013`
(basically 0% collateral drift budget spent!), while `Online-LoRA` got `Eff=0.500, ARC=32.5% (-15pp), ValDrift=+0.8661` and `SGD` got
`Eff=0.540, ARC=40.0% (-7.5pp), ValDrift=+1.5636`.

This quick sweep tests `Diag+Wood32` at `2x, 3x, 5x` LR on the EXACT same 100 sequential CounterFact edits to trace the
true Efficacy/Paraphrase vs. ARC-C/ValDrift/Specificity Pareto frontier!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch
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
from axiom34.beliefs.gap2_4b_counterfact_100edit import (
    edit_target_nll,
    eval_counterfact_prefix,
    make_edit_tensors,
    target_mean_logprob,
)
from axiom34.train import FINEWEB, VAL_OFFSET

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_PATH = Path(__file__).parent / "results" / "gap2b_nemotron_cf_pareto.json"


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    t0 = time.time()
    model_id = "nvidia/Nemotron-Mini-4B-Instruct"
    cf_raw = list(load_dataset("azhx/counterfact", split="test[:400]"))
    arc_items = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:80]"))
    cal_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET, n_docs=48, gpt2_toks=600)
    val_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 150_000, n_docs=24, gpt2_toks=600)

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
    eng.fit_streaming(model, cal_batches, device=DEVICE, power_iters=2)

    cases = []
    for r in cf_raw:
        rw = r["requested_rewrite"]
        pr = rw["prompt"].format(rw["subject"])
        if r["paraphrase_prompts"] and r["neighborhood_prompts"]:
            if target_mean_logprob(model, tok, pr, rw["target_true"]["str"]) > target_mean_logprob(model, tok, pr, rw["target_new"]["str"]) + 0.5:
                cases.append(r)
        if len(cases) == 100:
            break
    edit_tensors = [
        make_edit_tensors(tok, c["requested_rewrite"]["prompt"].format(c["requested_rewrite"]["subject"]), c["requested_rewrite"]["target_new"]["str"])
        for c in cases
    ]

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
    base_lr = 0.003848  # Exact Gap 2 lr_iso for Nemotron diag_wood32

    out = {"model_id": model_id, "base_val_ce": round(base_val, 4), "pareto": {}}

    for mult in [2.0, 3.0, 5.0]:
        lr = base_lr * mult
        reset_w()
        print(f"\n  --- [diag_wood32 x{mult:.0f}] lr={lr:.6f} ---", flush=True)
        for i in range(100):
            full, p_len = edit_tensors[i]
            for _ in range(5):
                model.zero_grad(set_to_none=True)
                loss = edit_target_nll(model, full, p_len)
                loss.backward()
                with torch.no_grad():
                    for li, mod in eng.modules.items():
                        g = mod.weight.grad
                        if g is not None:
                            mod.weight.sub_(lr * eng.precondition_grad(li, g, mode="diag_wood"))
                model.zero_grad(set_to_none=True)
        cf_m = eval_counterfact_prefix(model, tok, cases, 100)
        vd = eval_seq_ce(model, val_seqs) - base_val
        arc = eval_arc_challenge(model, tok, arc_items)
        w40, _, _ = eval_world_facts(model, tok)
        cf_m.update({"lr": round(lr, 6), "val_drift": round(vd, 4), "arc_c": round(arc, 4), "world40": round(w40, 4)})
        out["pareto"][f"x{int(mult)}"] = cf_m
        print(
            f"    [N=100 x{int(mult)}] Eff={cf_m['efficacy']:.3f} | Para={cf_m['paraphrase']:.3f} | "
            f"Spec={cf_m['specificity']:.3f} | HM={cf_m['harmonic_mean']:.3f} | "
            f"ValDrift={vd:+.4f} | ARC={arc:.3f} | W40={w40:.3f}",
            flush=True,
        )

    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nDONE Gap 2B Pareto in {(time.time()-t0)/60:.1f} min -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
