"""Gap 3 (NeurIPS Steelman): 3-Seed Pillar 1 Causal Control (33.48M Scratch) + Rank/Ridge/Naive-Woodbury Ablation.

Part A — 3-Seed Controlled Causal Pretraining + 64-Doc Continual Proof (`seed = 0, 1, 2`):
  - Reuses locked seed=0 checkpoints (`axiom34/checkpoints/stage1_fixed_8L.pt` and `beliefs/checkpoints/steelman_relu2_1536_65M.pt`).
  - Trains seed=1 and seed=2 bit-for-bit identically (65.54M FineWeb tokens, Muon+AdamW+WSD, exact 33.4801M params)
    for BOTH `fixed_swiglu_1024` AND `relu2_1536`!
  - Evaluates all 3 seeds on exact `d0 = 0.20` 64-doc continual + 16-rollout self-gen + poison (`sgd`, `diag`, `diag_wood32`)
    and computes exact mean ± std!

Part B — Comprehensive Hyperparameter & Mechanistic Ablation (on seed=0 `relu2_1536` & `fixed_swiglu_1024`):
  - Rank sweep: r in {0 (Diag), 4, 8, 16, 32, 64, 128}
  - Ridge sweep: ridge_frac in {0.005, 0.02, 0.05, 0.10}
  - Naive Non-Whitened Woodbury (`I - U_r diag(lam/(lam+mu)) U_r^T`) vs Strictly-PSD Whitened `Diag+Wood32`!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axiom34.beliefs.belief_mlp import SparseBeliefLM
from axiom34.beliefs.eval_steelman_beliefs import (
    collect_cov_and_stats,
    eval_ce,
    load_shard_seqs,
)
from axiom34.beliefs.train_steelman_belief_mlp import eval_val_and_sparsity
from axiom34.model import FixedLM
from axiom34.train import (
    FINEWEB,
    VAL_OFFSET,
    MultiShardDataset,
    build_optimizers,
    chunked_lm_ce_and_grad,
    load_fineweb_val,
    wsd_lr_mult,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = Path(__file__).parent / "checkpoints"
RES_DIR = Path(__file__).parent / "results"
OUT_PATH = RES_DIR / "gap3_pillar1_multiseed_and_rank.json"


def train_one_seed(arch: str, seed: int, steps: int = 2000) -> Tuple[Path, Dict]:
    """Train exact 33.4801M FineWeb 65.54M-token model (swiglu or relu2) for given seed."""
    if seed == 0:
        if arch == "swiglu":
            p = Path(__file__).resolve().parents[1] / "checkpoints" / "stage1_fixed_8L.pt"
            return p, {"val_ce": 4.17468, "ppl": 65.019, "reused_locked": True}
        p = CKPT_DIR / "steelman_relu2_1536_65M.pt"
        return p, {"val_ce": 4.17034, "ppl": 64.737, "reused_locked": True}

    ckpt_path = CKPT_DIR / f"gap3_{arch}_seed{seed}_65M.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        return ckpt_path, ck.get("metrics", {"reused_cached": True})

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ds = MultiShardDataset([FINEWEB / "fineweb_train_000001.bin"], seq_len=1024)
    x_val, y_val = load_fineweb_val(n_seqs=256, seq_len=1024)

    if arch == "swiglu":
        model = FixedLM(n_layers=8, d_model=384, n_heads=6, d_ff=1024).to(DEVICE)
    else:
        model = SparseBeliefLM(n_layers=8, d_model=384, n_heads=6, d_ff=1536, mlp_type="relu2", topk=0).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    opts, base_lrs = build_optimizers(model, muon_lr=1.0e-2, adam_lr=3.0e-3, wd=0.01)

    micro_batch, grad_accum, seq_len = 8, 4, 1024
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

    print(f"\n[Gap3 Train] {arch} seed={seed} ({n_params/1e6:.4f}M params, {steps} steps)...", flush=True)
    t0 = time.time()
    model.train()
    for step in range(steps):
        mult = wsd_lr_mult(step, steps)
        for opt, blr in zip(opts, base_lrs):
            for pg in opt.param_groups:
                pg["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(grad_accum):
            xb, yb = next_micro()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(xb)
            l, h_grad = chunked_lm_ce_and_grad(h, yb, model.lm_head, loss_scale=1.0 / grad_accum)
            h.backward(h_grad)
            loss_acc += (float(l.mean().item()) if torch.is_tensor(l) else float(l)) / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for opt in opts:
            opt.step()

        if (step + 1) in (1, 500, 1000, 1500, steps):
            print(f"  step {step+1:4d}/{steps} | train_ce={loss_acc:.4f} | elapsed={time.time()-t0:.0f}s", flush=True)

    # Eval val CE (+ sparsity for relu2)
    model.eval()
    if arch == "relu2":
        met = eval_val_and_sparsity(model, x_val, y_val)
    else:
        tot_l, tot_t = 0.0, 0
        with torch.no_grad():
            for i in range(0, x_val.shape[0], 8):
                xb = x_val[i : i + 8].to(DEVICE)
                yb = y_val[i : i + 8].to(DEVICE)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model.lm_head(model.forward_hidden(xb))
                    l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
                tot_l += float(l.item())
                tot_t += int(yb.numel())
        ce = tot_l / tot_t
        met = {"val_ce": round(ce, 5), "ppl": round(math.exp(ce), 3)}

    met["n_params"] = n_params
    met["train_sec"] = round(time.time() - t0, 1)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": model.cfg if hasattr(model, "cfg") else {"n_layers": 8, "d_model": 384, "n_heads": 6, "d_ff": 1024, "mlp_type": "swiglu"},
            "metrics": met,
            "seed": seed,
        },
        ckpt_path,
    )
    print(f"  DONE {arch} seed={seed}: val_ce={met['val_ce']} (ppl={met['ppl']}) -> {ckpt_path.name}", flush=True)
    del model
    torch.cuda.empty_cache()
    return ckpt_path, met


def load_33m_model(arch: str, ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if arch == "swiglu":
        m = FixedLM(n_layers=8, d_model=384, n_heads=6, d_ff=1024).to(DEVICE)
    else:
        m = SparseBeliefLM(n_layers=8, d_model=384, n_heads=6, d_ff=1536, mlp_type="relu2", topk=0).to(DEVICE)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m


def build_custom_preconds(covs: Dict[int, torch.Tensor], rank: int, ridge_frac: float, kind: str) -> Dict[int, Dict]:
    """Build preconditioners for rank/ridge/naive-woodbury ablation!"""
    out = {}
    for li, C in covs.items():
        d_ff = C.shape[0]
        d = C.diag().clamp(min=0.0)
        mu = max(float(ridge_frac * d.mean().item()), 1e-6)
        if kind == "naive_wood":
            # Naive non-whitened Woodbury on raw C: M = mu * (mu*I + U_r diag(lam) U_r^T)^{-1} = I - U_r diag(lam/(lam+mu)) U_r^T
            evals, evecs = torch.linalg.eigh(0.5 * (C + C.T))
            lam = evals[-rank:].flip(0).clamp(min=0.0)
            U = evecs[:, -rank:].flip(1)
            shrink = lam / (lam + mu)
            out[li] = {"kind": "naive_wood", "U": U, "shrink": shrink}
        elif kind == "diag_wood":
            inv_sd = (d + mu).rsqrt()
            if rank == 0:
                out[li] = {"kind": "diag", "inv_d": (d + mu).reciprocal() * mu}
            else:
                A = (C * inv_sd.unsqueeze(1)) * inv_sd.unsqueeze(0)
                A = 0.5 * (A + A.T)
                evals, evecs = torch.linalg.eigh(A)
                gamma = evals[-rank:].flip(0)
                V = evecs[:, -rank:].flip(1)
                lam = (gamma - 1.0).clamp(min=0.0)
                shrink = lam / (1.0 + lam)
                out[li] = {"kind": "diag_wood", "inv_sd": inv_sd, "V": V, "shrink": shrink, "mu": mu}
        elif kind == "sgd":
            out[li] = {"kind": "sgd"}
    return out


@torch.no_grad()
def apply_custom(g: torch.Tensor, spec: Dict) -> torch.Tensor:
    k = spec["kind"]
    if k == "sgd":
        return g
    gf = g.float()
    if k == "diag":
        return (gf * spec["inv_d"].unsqueeze(0)).to(g.dtype)
    if k == "naive_wood":
        U, sh = spec["U"], spec["shrink"]
        return (gf - ((gf @ U) * sh.unsqueeze(0)) @ U.T).to(g.dtype)
    # Strictly-PSD whitened diag_wood
    s = spec["inv_sd"].unsqueeze(0)
    g1 = gf * s
    g1 = g1 - ((g1 @ spec["V"]) * spec["shrink"].unsqueeze(0)) @ spec["V"].T
    return (spec["mu"] * (g1 * s)).to(g.dtype)


def load_eval_slices() -> Dict:
    val_bin = FINEWEB / "fineweb_val_000000.bin"
    if not val_bin.exists():
        val_bin = FINEWEB / "fineweb_train_000004.bin"
    train_bin = FINEWEB / "fineweb_train_000001.bin"
    cov_seqs = load_shard_seqs(train_bin, offset=200_000, n_seqs=32, seq_len=1024)
    base_val64 = load_shard_seqs(val_bin, offset=VAL_OFFSET, n_seqs=64, seq_len=1024)
    docs64 = load_shard_seqs(val_bin, offset=100_000, n_seqs=64, seq_len=1024)
    sg_prompts = load_shard_seqs(val_bin, offset=500_000, n_seqs=16, seq_len=64)
    poison_true = load_shard_seqs(val_bin, offset=700_000, n_seqs=4, seq_len=512)
    g_p = torch.Generator(device=DEVICE).manual_seed(777)
    poison_corrupt = poison_true.clone()
    poison_corrupt[:, 256:] = poison_true[:, torch.randperm(256, device=DEVICE, generator=g_p) + 256]
    return {
        "cov_seqs": cov_seqs,
        "base_val64": base_val64,
        "docs64_h1": docs64[:, :512],
        "docs64_h2": docs64[:, 512:],
        "sg_prompts": sg_prompts,
        "poison": poison_corrupt,
    }


def eval_33m_suite(model, covs: Dict[int, torch.Tensor], slices: Dict, specs_map: Dict[str, Dict[int, Dict]], target_drop: float = 0.20) -> Dict:
    edit_layers = [4, 5, 6, 7]
    for p in model.parameters():
        p.requires_grad_(False)
    w0 = {}
    for li in edit_layers:
        model.layers[li].w_down.weight.requires_grad_(True)
        w0[li] = model.layers[li].w_down.weight.detach().clone()

    def reset_w():
        with torch.no_grad():
            for li in edit_layers:
                model.layers[li].w_down.weight.copy_(w0[li])

    base_val64 = slices["base_val64"]
    docs64_h1 = slices["docs64_h1"]
    docs64_h2 = slices["docs64_h2"]
    sg_prompts = slices["sg_prompts"]
    poison = slices["poison"]
    base_val = eval_ce(model, base_val64)
    base_h1_0 = eval_ce(model, docs64_h1[0:1], bs=1)
    base_h2_all = eval_ce(model, docs64_h2, bs=8)

    def step_seq(seq: torch.Tensor, specs: Dict[int, Dict], lr: float, n_steps: int = 8):
        x = seq[:, :-1].to(DEVICE)
        y = seq[:, 1:].to(DEVICE)
        for _ in range(n_steps):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model.lm_head(model.forward_hidden(x))
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            with torch.no_grad():
                for li in edit_layers:
                    g = model.layers[li].w_down.weight.grad
                    if g is not None:
                        model.layers[li].w_down.weight.sub_(lr * apply_custom(g, specs[li]))
            model.zero_grad(set_to_none=True)

    def cal_lr(specs: Dict[int, Dict]) -> Tuple[float, float]:
        grid = [1e-4 * (2.0 ** k) for k in range(20)]
        prev_lr, prev_d = 0.0, 0.0
        lo, hi = 0.0, grid[-1]
        for lrg in grid:
            reset_w()
            step_seq(docs64_h1[0:1], specs, lrg)
            d = base_h1_0 - eval_ce(model, docs64_h1[0:1], bs=1)
            if math.isnan(d) or d < prev_d - 0.1 or d >= target_drop:
                lo, hi = prev_lr, lrg
                break
            prev_lr, prev_d = lrg, d
        best_lr, best_d = hi, 0.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            reset_w()
            step_seq(docs64_h1[0:1], specs, mid)
            d = base_h1_0 - eval_ce(model, docs64_h1[0:1], bs=1)
            best_lr, best_d = mid, d
            if math.isnan(d) or d > target_drop:
                hi = mid
            else:
                lo = mid
        reset_w()
        return best_lr, best_d

    res = {}
    for name, specs in specs_map.items():
        lr, d0 = cal_lr(specs)
        # 64-doc continual
        reset_w()
        for i in range(64):
            step_seq(docs64_h1[i : i + 1], specs, lr)
        h2_after = eval_ce(model, docs64_h2, bs=8)
        h1_0_after = eval_ce(model, docs64_h1[0:1], bs=1)
        vd64 = eval_ce(model, base_val64) - base_val

        # 16-rollout self-gen
        reset_w()
        for i in range(16):
            cur = sg_prompts[i : i + 1].to(DEVICE)
            model.eval()
            with torch.no_grad():
                for _ in range(64):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg = model.lm_head(model.forward_hidden(cur[:, -256:]))[:, -1, :].float()
                    probs = F.softmax(lg / 0.9, dim=-1)
                    nxt = torch.multinomial(probs, 1)
                    cur = torch.cat([cur, nxt], dim=1)
            step_seq(cur[:, -128:], specs, lr)
        sg_vd = eval_ce(model, base_val64) - base_val

        # Poison (4 docs x 1 step)
        reset_w()
        for i in range(poison.shape[0]):
            step_seq(poison[i : i + 1], specs, lr)
        p_vd = eval_ce(model, base_val64) - base_val

        res[name] = {
            "lr": round(lr, 6),
            "d0": round(d0, 4),
            "h2_64d": round(base_h2_all - h2_after, 5),
            "val_drift_64d": round(vd64, 5),
            "doc0_ret_64d_pct": round(100.0 * (base_h1_0 - h1_0_after) / max(d0, 1e-4), 1),
            "sg16_val_drift": round(sg_vd, 5),
            "poison_val_drift": round(p_vd, 5),
        }
        print(
            f"    [{name:18s}] h2_64d={res[name]['h2_64d']:+.5f} | vd64={vd64:+.5f} | "
            f"sg16={sg_vd:+.5f} | poison={p_vd:+.5f}",
            flush=True,
        )
    reset_w()
    return res


def main():
    out = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {"part_a_multiseed": {}, "part_b_ablation": {}}
    slices = load_eval_slices()

    # =========================================================================
    # PART A: 3-Seed Pillar 1 Causal Control (seeds 0, 1, 2)
    # =========================================================================
    for arch in ["swiglu", "relu2"]:
        if arch not in out["part_a_multiseed"]:
            out["part_a_multiseed"][arch] = {}
        for seed in [0, 1, 2]:
            sk = f"seed{seed}"
            if sk in out["part_a_multiseed"][arch]:
                print(f"[SKIP] Part A {arch} {sk} already done", flush=True)
                continue
            ckpt_path, train_met = train_one_seed(arch, seed)
            model = load_33m_model(arch, ckpt_path)
            covs, _ = collect_cov_and_stats(model, slices["cov_seqs"], [4, 5, 6, 7])
            specs_map = {
                "sgd": build_custom_preconds(covs, 0, 0.02, "sgd"),
                "diag": build_custom_preconds(covs, 0, 0.02, "diag_wood"),
                "diag_wood32": build_custom_preconds(covs, 32, 0.02, "diag_wood"),
            }
            print(f"  [Eval Part A] {arch} {sk} (d0=0.20)...", flush=True)
            ev = eval_33m_suite(model, covs, slices, specs_map, target_drop=0.20)
            out["part_a_multiseed"][arch][sk] = {"pretrain": train_met, "continual_d020": ev}
            OUT_PATH.write_text(json.dumps(out, indent=2))
            del model
            torch.cuda.empty_cache()

    # Compute exact 3-seed summary (mean ± std)
    summary = {}
    for arch in ["swiglu", "relu2"]:
        pre_ces = [out["part_a_multiseed"][arch][f"seed{s}"]["pretrain"]["val_ce"] for s in [0, 1, 2]]
        summary[arch] = {
            "pretrain_val_ce_mean": round(float(np.mean(pre_ces)), 5),
            "pretrain_val_ce_std": round(float(np.std(pre_ces, ddof=1)), 5),
            "methods": {},
        }
        for m in ["sgd", "diag", "diag_wood32"]:
            summary[arch]["methods"][m] = {}
            for k in ["h2_64d", "val_drift_64d", "doc0_ret_64d_pct", "sg16_val_drift", "poison_val_drift"]:
                vs = [out["part_a_multiseed"][arch][f"seed{s}"]["continual_d020"][m][k] for s in [0, 1, 2]]
                summary[arch]["methods"][m][k] = {
                    "mean": round(float(np.mean(vs)), 5),
                    "std": round(float(np.std(vs, ddof=1)), 5),
                }
    out["part_a_summary"] = summary
    OUT_PATH.write_text(json.dumps(out, indent=2))

    # =========================================================================
    # PART B: Rank, Ridge, & Naive Non-Whitened Woodbury Ablation (seed=0)
    # =========================================================================
    for arch, ckpt_p in [
        ("relu2", CKPT_DIR / "steelman_relu2_1536_65M.pt"),
        ("swiglu", Path(__file__).resolve().parents[1] / "checkpoints" / "stage1_fixed_8L.pt"),
    ]:
        if arch in out["part_b_ablation"]:
            print(f"[SKIP] Part B {arch} already done", flush=True)
            continue
        print(f"\n[Part B Ablation] {arch} seed0...", flush=True)
        model = load_33m_model(arch, ckpt_p)
        covs, _ = collect_cov_and_stats(model, slices["cov_seqs"], [4, 5, 6, 7])
        specs_map = {}
        for r in [0, 4, 8, 16, 32, 64, 128]:
            specs_map[f"dw_r{r}_rf0.02"] = build_custom_preconds(covs, r, 0.02, "diag_wood")
        for rf in [0.005, 0.05, 0.10]:
            specs_map[f"dw_r32_rf{rf}"] = build_custom_preconds(covs, 32, rf, "diag_wood")
        specs_map["naive_wood_r32"] = build_custom_preconds(covs, 32, 0.02, "naive_wood")
        out["part_b_ablation"][arch] = eval_33m_suite(model, covs, slices, specs_map, target_drop=0.20)
        OUT_PATH.write_text(json.dumps(out, indent=2))
        del model
        torch.cuda.empty_cache()

    print(f"\nALL GAP 3 COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
