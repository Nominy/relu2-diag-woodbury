"""Gap 1 (NeurIPS Steelman): 200-Episode 4B Continual Capacity Curve + Online Streaming C_t + 30-Turn Self-Gen.

Evaluates BOTH production 4B Instruct models (`nvidia/Nemotron-Mini-4B-Instruct` [relu2] & `Qwen/Qwen3.5-4B` [SwiGLU])
across 5 arms at EXACT ISO-PLASTICITY (`target_drop = 0.40` nats on Doc 0, ZERO base replay):
  1. `sgd`                : Standard In-Place TTT (SGD on L24..31 down_proj)
  2. `online_lora_r16`    : Strong reviewer baseline (Rank-16 LoRA on L24..31 down_proj, 2 micro-steps so A & B both move)
  3. `diag`               : Diagonal-only O(d_ff) (frozen C_0)
  4. `diag_wood32`        : Strictly-PSD Whitened Diag+Wood32 O(32*d_ff) (frozen C_0)
  5. `diag_wood32_stream` : Strictly-PSD Whitened Diag+Wood32 + Online Streaming C_t (protects previous continual episodes!)

Benchmarks:
  - Test A: 200 sequential real FineWeb documents (adapt h1[0:256] -> eval UNSEEN h2[256:512] with empty KV).
            Logs capacity & retention curve at t = 1, 10, 25, 50, 100, 150, 200 + ARC-C (n=80) & World40 at t = 100, 200!
  - Test B: 30-turn closed-loop self-generated chat (3x Pillar 2 horizon, ZERO Settlement oracle).
            Logs ValDrift at turns 5, 10, 20, 30 + ARC-C & World40 at turn 30!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from axiom34.beliefs.diag_woodbury_engine import DiagWoodEngine, LayerPrecond
from axiom34.beliefs.eval_4b_beliefs import (
    WORLD_FACTS,
    decode_fineweb_docs,
    eval_arc_challenge,
    eval_seq_ce,
    eval_world_facts,
)
from axiom34.train import FINEWEB, VAL_OFFSET

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR = Path(__file__).parent / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = RES_DIR / "gap1_4b_horizon_streaming.json"

SELFGEN_30_PROMPTS = [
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
    "Describe how mRNA vaccines differ from traditional inactivated vaccines.",
    "Explain why bridges have expansion joints and how thermal expansion works.",
    "Summarize how central banks use interest rates to manage inflation.",
    "Explain how fiber-optic cables transmit data using total internal reflection.",
    "Describe the carbon cycle and how oceans act as a carbon sink.",
    "Explain why airplanes fly more efficiently at high altitudes.",
    "Summarize how relational databases use B-trees to speed up queries.",
    "Explain the greenhouse effect and why Venus is hotter than Mercury.",
    "Describe how CRISPR-Cas9 edits DNA sequences in cells.",
    "Explain why superconductors expel magnetic fields below their critical temperature.",
    "Summarize how error-correcting codes protect data over noisy channels.",
    "Explain how plate tectonics drives earthquakes and mountain formation.",
    "Describe how neural networks use backpropagation to compute gradients.",
    "Explain why antibiotics work against bacteria but not against viruses.",
    "Summarize how nuclear fission reactors control chain reactions safely.",
    "Explain how touchscreens detect finger position using capacitance.",
    "Describe how immune memory cells enable faster responses to reinfection.",
    "Explain why sound travels faster in water than in air.",
    "Summarize how HTTP/3 improves web latency compared to HTTP/1.1.",
    "Explain how sleep helps consolidate short-term memories into long-term storage.",
]


class StreamingPrecondState:
    """Mutable copy of LayerPrecond supporting exact O(r*d_ff) strictly-PSD streaming updates C_t."""

    def __init__(self, base_preconds: Dict[int, LayerPrecond]):
        self.state: Dict[int, Dict] = {}
        for li, p in base_preconds.items():
            # Recover d_0 = 1/s_0^2 - mu and excess eigenvalues lam_r = shrink / (1 - shrink)
            d0 = (p.inv_sqrt_d.pow(-2) - p.mu).clamp(min=0.0).clone()
            lam_r = (p.shrink_r / (1.0 - p.shrink_r).clamp(min=1e-6)).clamp(min=0.0).clone()
            self.state[li] = {
                "d": d0,
                "mu": p.mu,
                "inv_sqrt_d": p.inv_sqrt_d.clone(),
                "V_r": p.V_r.clone(),
                "lam_r": lam_r,
                "shrink_r": p.shrink_r.clone(),
            }

    @torch.no_grad()
    def precondition_grad(self, li: int, g: torch.Tensor) -> torch.Tensor:
        st = self.state[li]
        gf = g.float()
        s = st["inv_sqrt_d"].unsqueeze(0)
        g1 = gf * s
        V = st["V_r"]
        if V.shape[1] > 0:
            proj = (g1 @ V) * st["shrink_r"].unsqueeze(0)
            g1 = g1 - proj @ V.T
        return (st["mu"] * (g1 * s)).to(g.dtype)

    @torch.no_grad()
    def update_from_activations(self, acts: Dict[int, torch.Tensor], alpha: float = 0.05, ep_rank: int = 8):
        """Exact strictly-PSD streaming update:
          1. d_t = d_{t-1} + alpha * E_ep[h^2]  -> monotonically decreases s_t = (d_t + mu)^{-1/2}
          2. Update top-r whitened subspace via exact thin-QR + small (r+ep_rank) eigendecomp.
        Guaranteed 0 < M_t <= M_{t-1} <= I (strictly contractive at every step t!).
        """
        for li, h in acts.items():
            st = self.state[li]
            hf = h.float()  # (n_tok, d_ff)
            n_tok = max(int(hf.shape[0]), 1)
            ep_d = hf.pow(2).mean(dim=0)

            old_inv_s = st["inv_sqrt_d"]
            new_d = st["d"] + alpha * ep_d
            new_inv_s = (new_d + st["mu"]).rsqrt()

            # Rescale old whitened factors into new whitened metric: (s_new / s_old) * V_r * sqrt(lam_r)
            r = st["V_r"].shape[1]
            if r > 0:
                ratio = (new_inv_s / old_inv_s.clamp(min=1e-8)).unsqueeze(1)
                U_old = ratio * st["V_r"] * st["lam_r"].clamp(min=0.0).sqrt().unsqueeze(0)  # (d_ff, r)

                # Extract top ep_rank whitened directions of the new episode (centered excess)
                hw = hf * new_inv_s.unsqueeze(0) * math.sqrt(alpha / n_tok)  # (n_tok, d_ff)
                k_ep = min(ep_rank, hw.shape[0])
                # Thin SVD on (n_tok x d_ff) via tiny (n_tok x n_tok) Gram matrix!
                G = hw @ hw.T  # (n_tok, n_tok), <= 256x256
                evals_ep, evecs_ep = torch.linalg.eigh(G)
                top_ev = evals_ep[-k_ep:].clamp(min=0.0)
                top_u = evecs_ep[:, -k_ep:]  # (n_tok, k_ep)
                # Right singular vectors scaled by singular values: hw^T @ u_i = s_i * v_i
                U_new = hw.T @ top_u  # (d_ff, k_ep), already scaled by sqrt(eval)!

                B = torch.cat([U_old, U_new], dim=1)  # (d_ff, r + k_ep)
                Q, R = torch.linalg.qr(B, mode="reduced")  # thin QR: (d_ff, m), (m, m), m <= 40
                M = R @ R.T
                M = 0.5 * (M + M.T)
                evals, evecs = torch.linalg.eigh(M)
                lam_new = evals[-r:].flip(0).clamp(min=0.0)
                V_new = Q @ evecs[:, -r:].flip(1)
                st["V_r"] = V_new
                st["lam_r"] = lam_new
                st["shrink_r"] = lam_new / (1.0 + lam_new)

            st["d"] = new_d
            st["inv_sqrt_d"] = new_inv_s


class OnlineLoRAManager:
    """Steelman Online-LoRA (r=16, alpha=32, AdamW + grad clip) on L24..L31 down_proj."""

    def __init__(self, modules: Dict[int, nn.Linear], rank: int = 16, alpha: float = 32.0, lr: float = 1e-3, seed: int = 0):
        self.modules = modules
        self.rank = rank
        self.scale = alpha / rank
        self.lr = lr
        self.seed = seed
        self.A: Dict[int, nn.Parameter] = {}
        self.B: Dict[int, nn.Parameter] = {}
        self.handles = []
        self.opt: torch.optim.AdamW | None = None
        self.reset(lr=lr)

    def reset(self, lr: float | None = None):
        if lr is not None:
            self.lr = lr
        self.remove_hooks()
        g = torch.Generator(device=DEVICE).manual_seed(self.seed)
        self.A.clear()
        self.B.clear()
        for li, mod in self.modules.items():
            d_out, d_in = mod.out_features, mod.in_features
            a = torch.empty(self.rank, d_in, device=DEVICE, dtype=torch.float32)
            a.normal_(0.0, 1.0 / math.sqrt(d_in), generator=g)
            b = torch.zeros(d_out, self.rank, device=DEVICE, dtype=torch.float32)
            self.A[li] = nn.Parameter(a)
            self.B[li] = nn.Parameter(b)
        self.opt = torch.optim.AdamW(self.params(), lr=self.lr, betas=(0.9, 0.999), weight_decay=0.0)

        for li, mod in self.modules.items():
            def make_hook(idx):
                def hook(_m, inp, out):
                    h = inp[0].float()
                    delta = F.linear(F.linear(h, self.A[idx]), self.B[idx]) * self.scale
                    return out + delta.to(out.dtype)
                return hook
            self.handles.append(mod.register_forward_hook(make_hook(li)))

    def remove_hooks(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def params(self) -> List[nn.Parameter]:
        return list(self.A.values()) + list(self.B.values())

    def zero_grad(self):
        if self.opt is not None:
            self.opt.zero_grad(set_to_none=True)

    def step(self):
        torch.nn.utils.clip_grad_norm_(self.params(), 1.0)
        if self.opt is not None:
            self.opt.step()


def run_model_gap1(model_id: str, arc_items: List[Dict], cal_texts: List[str], val_texts: List[str], doc_texts: List[str]) -> Dict:
    print(f"\n{'='*94}\nGAP 1 (200-EP HORIZON + STREAMING C_t + 30-TURN SELF-GEN): {model_id}\n{'='*94}", flush=True)
    t0 = time.time()
    is_qwen35 = "qwen3.5" in model_id.lower()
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

    doc_h1s, doc_h2s = [], []
    for t in doc_texts:
        ids = tok(t, return_tensors="pt", truncation=True, max_length=512)["input_ids"]
        if ids.shape[1] >= 480:
            doc_h1s.append(ids[:, :256])
            doc_h2s.append(ids[:, 256:512])
        if len(doc_h1s) == 200:
            break
    assert len(doc_h1s) == 200, f"Only got {len(doc_h1s)} long docs!"

    preconds = eng.fit_streaming(model, cal_batches, device=DEVICE, power_iters=2)
    zfracs = [round(preconds[li].zero_frac, 4) for li in edit_layers]
    print(f"  L24..31 zero_frac mean = {np.mean(zfracs):.4f}", flush=True)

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

    # Base metrics
    base_val = eval_seq_ce(model, val_seqs)
    base_arc = eval_arc_challenge(model, tok, arc_items)
    base_w40, _, _ = eval_world_facts(model, tok)
    base_h1s = [eval_seq_ce(model, [s]) for s in doc_h1s]
    base_h2s = [eval_seq_ce(model, [s]) for s in doc_h2s]
    print(f"  BASE: ValCE={base_val:.4f} | ARC={base_arc:.3f} | World40={base_w40:.3f}", flush=True)

    def step_adapt_weight(seq: torch.Tensor, mode: str, lr: float, stream_st: StreamingPrecondState | None = None):
        model.zero_grad(set_to_none=True)
        x = seq.to(DEVICE)
        acts_cap: Dict[int, torch.Tensor] = {}
        hdls = []
        if stream_st is not None:
            for li, mod in eng.modules.items():
                def make_hc(idx):
                    def hook(_m, inp, _o):
                        acts_cap[idx] = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    return hook
                hdls.append(mod.register_forward_hook(make_hc(li)))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x[:, :-1]).logits
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
        loss.backward()
        for h in hdls:
            h.remove()

        with torch.no_grad():
            for li, mod in eng.modules.items():
                g = mod.weight.grad
                if g is None:
                    continue
                if stream_st is not None:
                    upd = stream_st.precondition_grad(li, g)
                else:
                    upd = eng.precondition_grad(li, g, mode=mode)
                mod.weight.sub_(lr * upd)
        model.zero_grad(set_to_none=True)

        if stream_st is not None:
            stream_st.update_from_activations(acts_cap, alpha=0.05, ep_rank=8)

    def step_adapt_lora(seq: torch.Tensor, lora: OnlineLoRAManager, lr: float):
        # 2 micro-steps with AdamW so B becomes nonzero on step 1 and BOTH A & B update cleanly on step 2!
        x = seq.to(DEVICE)
        for _ in range(2):
            lora.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, :-1]).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            loss.backward()
            lora.step()
            lora.zero_grad()

    def calibrate_lr(mode: str, target_drop: float = 0.40) -> Tuple[float, float]:
        is_lora = (mode == "online_lora_r16")
        set_weight_grad(not is_lora)
        grid = [1e-5 * (2.0 ** k) for k in range(18)] if is_lora else [1e-4 * (2.0 ** k) for k in range(18)]
        prev_lr, prev_d = 0.0, 0.0
        lo, hi = 0.0, grid[-1]

        def probe(lr_val: float) -> float:
            reset_weights()
            if is_lora:
                lora = OnlineLoRAManager(eng.modules, rank=16, alpha=32.0, lr=lr_val, seed=0)
                step_adapt_lora(doc_h1s[0], lora, lr_val)
                d = base_h1s[0] - eval_seq_ce(model, [doc_h1s[0]])
                lora.remove_hooks()
                return d
            st = StreamingPrecondState(preconds) if mode == "diag_wood32_stream" else None
            m_arg = "diag_wood" if mode in ("diag_wood32", "diag_wood32_stream") else mode
            step_adapt_weight(doc_h1s[0], m_arg, lr_val, stream_st=st)
            return base_h1s[0] - eval_seq_ce(model, [doc_h1s[0]])

        for lr_g in grid:
            d = probe(lr_g)
            if math.isnan(d) or d < prev_d - 0.1:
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
        "zero_frac_mean": round(float(np.mean(zfracs)), 4),
        "base": {"val_ce": round(base_val, 4), "arc_c": round(base_arc, 4), "world40": round(base_w40, 4)},
        "methods": {},
    }

    ckpt_steps = [1, 10, 25, 50, 100, 150, 200]
    sg_ckpts = [5, 10, 20, 30]

    for mode in ["sgd", "online_lora_r16", "diag", "diag_wood32", "diag_wood32_stream"]:
        t_m = time.time()
        lr, d0 = calibrate_lr(mode, target_drop=0.40)
        print(f"\n  --- [{mode}] lr_iso={lr:.6f} (Doc0 drop={d0:.4f}) ---", flush=True)
        is_lora = (mode == "online_lora_r16")
        m_arg = "diag_wood" if mode in ("diag_wood32", "diag_wood32_stream") else mode

        # ------------------------------------------------------------------
        # TEST A: 200-Episode Sequential Continual FineWeb Stream (ZERO Replay!)
        # ------------------------------------------------------------------
        reset_weights()
        set_weight_grad(not is_lora)
        lora = OnlineLoRAManager(eng.modules, rank=16, alpha=32.0, lr=lr, seed=0) if is_lora else None
        stream_st = StreamingPrecondState(preconds) if mode == "diag_wood32_stream" else None

        # Track initial h1 drop on first 10 docs right when each is learned
        early10_init_drops = []
        curve = {}

        for ep in range(200):
            if ep < 10:
                pre_ce = eval_seq_ce(model, [doc_h1s[ep]])
            if is_lora:
                step_adapt_lora(doc_h1s[ep], lora, lr)
            else:
                step_adapt_weight(doc_h1s[ep], m_arg, lr, stream_st=stream_st)
            if ep < 10:
                post_ce = eval_seq_ce(model, [doc_h1s[ep]])
                early10_init_drops.append(max(pre_ce - post_ce, 1e-4))

            step_num = ep + 1
            if step_num in ckpt_steps:
                # Eval UNSEEN h2 gain across evenly spaced sample (up to 24 seen docs for crisp speed)
                if step_num <= 24:
                    eval_idxs = list(range(step_num))
                else:
                    eval_idxs = np.linspace(0, step_num - 1, 24, dtype=int).tolist()
                h2_gains = [base_h2s[i] - eval_seq_ce(model, [doc_h2s[i]]) for i in eval_idxs]
                h1_gains = [base_h1s[i] - eval_seq_ce(model, [doc_h1s[i]]) for i in eval_idxs]
                n_early = min(step_num, 10)
                early_ret = [
                    100.0 * (base_h1s[i] - eval_seq_ce(model, [doc_h1s[i]])) / early10_init_drops[i]
                    for i in range(n_early)
                ]
                early_h2 = [base_h2s[i] - eval_seq_ce(model, [doc_h2s[i]]) for i in range(n_early)]
                vd = eval_seq_ce(model, val_seqs) - base_val
                entry = {
                    "h1_gain": round(float(np.mean(h1_gains)), 4),
                    "h2_unseen_gain": round(float(np.mean(h2_gains)), 4),
                    "early10_ret_pct": round(float(np.mean(early_ret)), 1),
                    "early10_h2_gain": round(float(np.mean(early_h2)), 4),
                    "val_drift": round(vd, 4),
                }
                if step_num in (100, 200):
                    entry["arc_c"] = round(eval_arc_challenge(model, tok, arc_items), 4)
                    w40, _, _ = eval_world_facts(model, tok)
                    entry["world40"] = round(w40, 4)
                curve[str(step_num)] = entry
                print(
                    f"    [ep={step_num:3d}] h2_unseen={entry['h2_unseen_gain']:+.4f} | "
                    f"early10_ret={entry['early10_ret_pct']:5.1f}% | val_drift={entry['val_drift']:+.4f}"
                    + (f" | ARC={entry['arc_c']:.3f} | W40={entry['world40']:.3f}" if "arc_c" in entry else ""),
                    flush=True,
                )

        if lora is not None:
            lora.remove_hooks()

        # ------------------------------------------------------------------
        # TEST B: 30-Turn Closed-Loop Self-Generated Multi-Turn Chat
        # ------------------------------------------------------------------
        reset_weights()
        set_weight_grad(not is_lora)
        lora = OnlineLoRAManager(eng.modules, rank=16, alpha=32.0, lr=lr, seed=0) if is_lora else None
        stream_st = StreamingPrecondState(preconds) if mode == "diag_wood32_stream" else None
        sg_curve = {}

        for ti, pr in enumerate(SELFGEN_30_PROMPTS):
            msgs = [{"role": "user", "content": pr}]
            try:
                kw = {"tokenize": False, "add_generation_prompt": True}
                if is_qwen35:
                    kw["enable_thinking"] = False
                ptxt = tok.apply_chat_template(msgs, **kw)
            except Exception:
                ptxt = f"User: {pr}\nAssistant:"
            inp = tok(ptxt, return_tensors="pt").to(DEVICE)
            model.eval()
            with torch.no_grad():
                gen = model.generate(
                    **inp,
                    max_new_tokens=64,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.92,
                    pad_token_id=tok.pad_token_id,
                )
            if gen.shape[1] > 8:
                seq = gen[:, :256]
                if is_lora:
                    step_adapt_lora(seq, lora, lr)
                else:
                    step_adapt_weight(seq, m_arg, lr, stream_st=stream_st)
            tnum = ti + 1
            if tnum in sg_ckpts:
                vd = eval_seq_ce(model, val_seqs) - base_val
                sg_entry = {"val_drift": round(vd, 4)}
                if tnum == 30:
                    sg_entry["arc_c"] = round(eval_arc_challenge(model, tok, arc_items), 4)
                    w40, _, _ = eval_world_facts(model, tok)
                    sg_entry["world40"] = round(w40, 4)
                sg_curve[str(tnum)] = sg_entry
                print(
                    f"    [selfgen t={tnum:2d}] val_drift={vd:+.4f}"
                    + (f" | ARC={sg_entry['arc_c']:.3f} | W40={sg_entry['world40']:.3f}" if "arc_c" in sg_entry else ""),
                    flush=True,
                )

        if lora is not None:
            lora.remove_hooks()

        out["methods"][mode] = {
            "lr_iso": round(lr, 6),
            "doc0_init_drop": round(d0, 4),
            "horizon_200ep": curve,
            "selfgen_30turn": sg_curve,
            "elapsed_sec": round(time.time() - t_m, 1),
        }

    reset_weights()
    del model
    torch.cuda.empty_cache()
    print(f"Finished {model_id} Gap 1 in {(time.time() - t0) / 60:.1f} min.", flush=True)
    return out


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:80]")
    arc_items = list(arc_ds)

    # Disjoint offsets from Pillar 2 (which used 50M, 50M+150k, 50M+250k)
    cal_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET, n_docs=48, gpt2_toks=600)
    val_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 150_000, n_docs=24, gpt2_toks=600)
    doc_texts = decode_fineweb_docs(FINEWEB / "fineweb_train_000001.bin", offset=VAL_OFFSET + 300_000, n_docs=260, gpt2_toks=900)

    all_res = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}
    for mid in ["nvidia/Nemotron-Mini-4B-Instruct", "Qwen/Qwen3.5-4B"]:
        if mid in all_res:
            print(f"[SKIP] {mid} already saved in {OUT_PATH}", flush=True)
            continue
        all_res[mid] = run_model_gap1(mid, arc_items, cal_texts, val_texts, doc_texts)
        OUT_PATH.write_text(json.dumps(all_res, indent=2))
        print(f"Saved checkpoint -> {OUT_PATH}", flush=True)

    print(f"\nALL GAP 1 COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
