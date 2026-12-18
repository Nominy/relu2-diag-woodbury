"""Steelman 65.5M-Token FineWeb Pretraining: Iso-Param / Iso-FLOP Sparse Belief MLPs vs. FixedLM-8L.

Matches `axiom34/checkpoints/stage1_fixed_8L.pt` (`val_ce=4.17470`, `PPL=65.02`, `33.4801M` params)
BIT-FOR-BIT on:
  - Training shard & exact permutation (`seed + 77777` via `MultiShardDataset`)
  - Untouched held-out validation (`256 x 1024 = 262,144` tokens @ `VAL_OFFSET=50,000,000`)
  - Optimizer (`Muon lr=1e-2 + AdamW lr=3e-3 + WSD schedule`, `chunked_lm_ce_and_grad`, TF32, seed=0)
  - Exact parameter count (`33.4801M` params)

Arms trained:
  1. `relu2_1536`   : Natural exact-zero Squared-ReLU MLP (d_ff=1536, 33.4801M params, 100% iso-param & iso-FLOP!)
  2. `topk128_1536` : Non-coercive Top-128 exact-zero Squared-ReLU MLP (91.7% exact zeros, 33.4801M params!)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axiom34.beliefs.belief_mlp import SparseBeliefLM
from axiom34.train import (
    FINEWEB,
    MultiShardDataset,
    build_optimizers,
    chunked_lm_ce_and_grad,
    load_fineweb_val,
    wsd_lr_mult,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = Path(__file__).parent / "checkpoints"
RES_DIR = Path(__file__).parent / "results"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def eval_val_and_sparsity(model: SparseBeliefLM, x_val: torch.Tensor, y_val: torch.Tensor) -> Dict:
    model.eval()
    d_ff = model.cfg["d_ff"]
    n_layers = model.cfg["n_layers"]
    tot_loss, tot_tok = 0.0, 0
    nz_counts = {li: 0 for li in range(n_layers)}
    ever_act = {li: torch.zeros(d_ff, dtype=torch.bool, device=DEVICE) for li in range(n_layers)}
    n_obs = 0

    handles = []
    for li in range(n_layers):
        def make_h(idx):
            def hook(_m, inp, _o):
                h = inp[0].detach().reshape(-1, d_ff)
                nz = (h != 0)
                nz_counts[idx] += int(nz.sum().item())
                ever_act[idx] |= nz.any(dim=0)
            return hook
        handles.append(model.layers[li].w_down.register_forward_hook(make_h(li)))

    for i in range(0, x_val.shape[0], 8):
        xb = x_val[i : i + 8].to(DEVICE, non_blocking=True)
        yb = y_val[i : i + 8].to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden(xb)
            logits = model.lm_head(h)
            l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        tot_loss += float(l.item())
        tot_tok += int(yb.numel())
        n_obs += int(xb.numel())

    for h in handles:
        h.remove()

    ce = tot_loss / tot_tok
    zero_frac = {f"L{li}": round(1.0 - nz_counts[li] / (n_obs * d_ff), 4) for li in range(n_layers)}
    dead_frac = {f"L{li}": round(float((~ever_act[li]).float().mean().item()), 4) for li in range(n_layers)}
    return {
        "val_ce": round(ce, 5),
        "ppl": round(math.exp(ce), 3),
        "zero_frac": zero_frac,
        "dead_frac": dead_frac,
    }


def train_arm(tag: str, mlp_type: str, d_ff: int, topk: int, steps: int = 2000, seed: int = 0) -> Dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt_path = CKPT_DIR / f"steelman_{tag}_65M.pt"
    ds = MultiShardDataset([FINEWEB / "fineweb_train_000001.bin"], seq_len=1024)
    x_val, y_val = load_fineweb_val(n_seqs=256, seq_len=1024)

    model = SparseBeliefLM(n_layers=8, d_model=384, n_heads=6, d_ff=d_ff, mlp_type=mlp_type, topk=topk).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opts, base_lrs = build_optimizers(model, muon_lr=1.0e-2, adam_lr=3.0e-3, wd=0.01)

    micro_batch, grad_accum, seq_len = 8, 4, 1024
    toks_per_step = micro_batch * grad_accum * seq_len
    rng = np.random.default_rng(seed + 77777)
    perm = rng.permutation(len(ds.block_index))
    cursor = 0

    def next_micro():
        nonlocal cursor, perm
        if cursor + micro_batch > len(perm):
            perm = rng.permutation(len(ds.block_index))
            cursor = 0
        bids = perm[cursor : cursor + micro_batch]
        cursor += micro_batch
        return ds.get_batch(bids, DEVICE)

    print(f"\n[Train {tag}] params={n_params/1e6:.4f}M | tok={steps*toks_per_step/1e6:.2f}M | seed={seed}", flush=True)
    train_time = 0.0
    curve = []
    model.train()

    for step in range(steps):
        mult = wsd_lr_mult(step, steps)
        for opt, blr in zip(opts, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = blr * mult
        for opt in opts:
            opt.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        for _ in range(grad_accum):
            xb, yb = next_micro()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(xb)
            _, h_grad = chunked_lm_ce_and_grad(h, yb, model.lm_head, loss_scale=1.0 / grad_accum)
            h.backward(h_grad)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()
        torch.cuda.synchronize()
        train_time += time.perf_counter() - ts

        if (step + 1) in (500, 1000, 1500, 2000):
            ev = eval_val_and_sparsity(model, x_val, y_val)
            tps = ((step + 1) * toks_per_step) / max(train_time, 1e-6)
            rec = {"step": step + 1, "tokens_M": round((step + 1) * toks_per_step / 1e6, 2), "wall_s": round(train_time, 1), "tok_s": round(tps, 1), **ev}
            curve.append(rec)
            zf_hi = [ev["zero_frac"][f"L{i}"] for i in [4, 5, 6, 7]]
            df_hi = [ev["dead_frac"][f"L{i}"] for i in [4, 5, 6, 7]]
            print(
                f"  [{tag}] step={step+1:4d}/2000 | {train_time:5.1f}s ({tps/1e3:5.1f}k tok/s) | "
                f"val_ce={ev['val_ce']:.5f} (PPL={ev['ppl']:6.2f}) | zero(L4..7)={zf_hi} | dead={df_hi}",
                flush=True,
            )
            model.train()

    sd = {k.replace("._orig_mod.", "."): v.cpu() for k, v in model.state_dict().items()}
    torch.save({"cfg": model.cfg, "state_dict": sd, "final": curve[-1]}, ckpt_path)
    print(f"[Saved] {ckpt_path}", flush=True)
    del model, opts
    torch.cuda.empty_cache()
    return {"tag": tag, "params_M": round(n_params / 1e6, 4), "final": curve[-1], "curve": curve}


def main():
    out_path = RES_DIR / "steelman_pretrain_65M.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for tag, mlp_type, d_ff, topk in [
        ("relu2_1536", "relu2", 1536, 1536),
        ("topk128_1536", "topk_relu2", 1536, 128),
    ]:
        if tag in res and (CKPT_DIR / f"steelman_{tag}_65M.pt").exists():
            print(f"[SKIP cached] {tag}", flush=True)
            continue
        res[tag] = train_arm(tag, mlp_type, d_ff, topk, steps=2000, seed=0)
        out_path.write_text(json.dumps(res, indent=2))
    print(f"\nAll steelman pretraining results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
