# ReLU² + Diag+Wood32 Continual Learning

Matrix-free strictly-PSD whitened Diagonal + Rank-32 Woodbury gradient projection (`DiagWoodEngine`) for replay-free continual weight updates on 4B LLMs (`Nemotron-Mini-4B-Instruct` [`ReLU^2`] vs `Qwen3.5-4B` [`SwiGLU`]), plus controlled 3-seed 33.5M FineWeb scratch experiments.

**Blog post:** [Towards continual learning with ReLU^2](https://nafty.is-a.dev/posts/relu2-continual/)

---

## Quickstart (`diag_woodbury_engine.py`)

`DiagWoodEngine` runs a one-time ~12-second calibration pass over 48 unlabeled documents on the frozen model and builds a **`9.73 MB`** preconditioner for the top 8 MLP `down_proj` layers (`L24–L31`), without ever materializing a dense `9216 x 9216` covariance matrix (`2.72 GB`).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from diag_woodbury_engine import DiagWoodEngine

model_id = "nvidia/Nemotron-Mini-4B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda()

# 1. One-time ~12s offline calibration (48 unlabeled docs, 9.73 MB total state)
edit_layers = list(range(24, 32))
eng = DiagWoodEngine(model, edit_layers, rank=32, ridge_frac=0.02)
eng.fit_streaming(model, cal_batches, device=torch.device("cuda"), power_iters=2)

# 2. Freeze early layers; precondition gradients on L24..L31 down_proj
for p in model.parameters():
    p.requires_grad_(False)
for mod in eng.modules.values():
    mod.weight.requires_grad_(True)

loss.backward()
with torch.no_grad():
    for li, mod in eng.modules.items():
        if mod.weight.grad is not None:
            mod.weight.sub_(lr * eng.precondition_grad(li, mod.weight.grad, mode="diag_wood"))
```

---

## Main Results (All Raw Logs in `results/`)

### 1. Official CounterFact — 100 Sequential Edits (`Nemotron-Mini-4B-Instruct`, Zero Replay)
| Method | Edit Efficacy ↑ | Unseen Paraphrase ↑ | Specificity ↑ | ARC-C (base 47.5%) ↑ | World40 (base 97.5%) ↑ | FineWeb Val Drift ↓ |
|---|---|---|---|---|---|---|
| `SGD` | `54%` | `55%` | `41.7%` | `40.0%` (`-7.5%`) | `95.0%` | `+1.5636` |
| `Online-LoRA (r=16, AdamW)` | `50%` | `44%` | `52.7%` | `32.5%` (`-15.0%`) | `95.0%` | `+0.8661` |
| `Diag+Wood32 (2x)` | `83%` | `54%` | `52.7%` | **`47.5%`** | **`97.5%`** | **`+0.0054`** (`160x`↓) |
| **`Diag+Wood32 (3x)`** | **`94%`** | **`61%`** | `48.0%` | **`47.5%`** | **`97.5%`** | **`+0.0101`** (`155x`↓) |
| `Diag+Wood32 (5x)` | `97%` | `66%` | `40.3%` | **`47.5%`** | **`97.5%`** | `+0.0130` |

*At matched `1x` step size, `Nemotron-4B (ReLU^2, 90.6% exact zeros)` reaches `44%` efficacy vs `11%` on `Qwen3.5-4B (SwiGLU, 0% exact zeros)` (`4x` gap).*

### 2. 200 Replay-Free FineWeb Docs & 30-Turn Closed-Loop Self-Generation (`Nemotron-4B`)
| Method | 200-Doc Unseen Gain ↑ | Early-10 Retention ↑ | 200-Doc ARC-C ↑ | 30-Turn Self-Gen Drift ↓ |
|---|---|---|---|---|
| `SGD` | `+0.0930` | `53.9%` | `47.5%` | `+0.4743` |
| `Online-LoRA (r=16)` | `+0.0639` | `109.7%` | `45.0%` (`-2.5%`) | `+0.7295` |
| **`Diag+Wood32`** | **`+0.1103`** | **`115.3%`** | **`50.0%`** (`+2.5%`) | **`-0.0001`** |

*(On `Qwen3.5-4B`, `Diag+Wood32` holds 30-turn self-gen drift at `+0.0013` vs `+0.1358` SGD, `+0.1305` Online-LoRA, and `+0.0130` Diagonal-only.)*

### 3. Controlled 3-Seed Scratch (`33.48M` Iso-Param, `65.5M` FineWeb Tokens)
| Architecture | Pretrain Val CE (3 seeds) ↓ | Dead Neurons | Per-Token Zeros | 64-Doc Unseen Gain (`Diag+Wood32`) ↑ |
|---|---|---|---|---|
| **`ReLU^2-1536`** | **`4.1705 ± 0.0006`** | **`0.0%`** | **`72–78%`** | **`+0.00978 ± 0.00093`** |
| `SwiGLU-1024` | `4.1867 ± 0.0105` | `0.0%` | `0.0%` | `+0.00695 ± 0.00281` |
| `Hard Top-k (128)` | `4.2133` | `13.0%` | `91.7%` | — |

---

## Repository Layout
- `diag_woodbury_engine.py` — Standalone matrix-free `DiagWoodEngine` (`~200` lines + unit test).
- `scripts/` — Experiment scripts used for 4B CounterFact, 200-doc horizon + 30-turn self-gen, 33.5M 3-seed causal control + rank sweep, and write-authorization gate ablation.
- `results/` — Locked raw JSON outputs for every figure and table above.

## License
MIT
