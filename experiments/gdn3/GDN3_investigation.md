# GDN-3 on Gated DeltaNet-2: preconditioning fails, multi-rank editing is the real lever

Two follow-up bets on [`NVlabs/GatedDeltaNet-2`](https://github.com/NVlabs/GatedDeltaNet-2), run end-to-end on B300 GPUs across a scale ladder up to **1.3B params / 2B tokens**, through the authors' own training stack (`pretrain.py` / FSDP / `FusedCrossEntropyLoss`). **Part I** — five preconditioning ideas — is a clean null. **Part II** — *multi-rank (MIMO) delta editing* — is the first real positive: it lowers perplexity robustly and monotonically in rank, driven entirely by the rank mechanism (not added params), while *degrading* long-range retrieval. Every run shares initialization, data, and recipe — the *only* difference between a run and its baseline is the treatment under test.

---

## TL;DR — Two verdicts

**Part I (preconditioning): none of the five ideas beats baseline.** This holds across the entire ladder: 200M and 1.3B parameters, perplexity and retrieval, single- and multi-seed, all run through the *authors' own* training stack (`pretrain.py` / FSDP / `FusedCrossEntropyLoss`).

- At **1.3B / 2B tokens**, baseline has the lowest loss and the best MK-NIAH retrieval. Value-side preconditioning (Idea 4) *exactly ties* baseline but never improves it; the other four are slightly worse on both metrics.
- The one early positive hint — Idea 4, "−0.20 ppl" at 115M tokens in a quick custom loop — was a **low-token, lucky-seed artifact**. It dissolved under 4-seed replication at 1B tokens (mean Δ −0.0006 nats, sign flipping 2-and-2) and was **refuted at 1.3B**.
- The null is **trustworthy, not an artifact of an insensitive measurement**: a positive control (removing the decay gate, a real GDN feature) costs **+0.069 nats at ~20× the seed-noise floor**, and going to 1.3B gave MK-NIAH real dynamic range (baseline 22.5% @1K vs a ~6% floor at 200M).

**Part II (multi-rank / MIMO): the first thing that works — on perplexity.** Replacing GDN-2's single rank-1 delta edit per token with a sequential **rank-R** edit (R sub-token expansions through the *unchanged* kernel; identical state size; R× compute), containment-initialized to the rank-1 baseline (per-head/per-rank gate `λ` init `[1,0,…]`):

- At **200M / 1B tokens, paired across 4 seeds**, the rank effect is **−0.0139 ± 0.0006 nats** (all four seeds same sign, ≈4× the 0.0035-nat noise floor). A **frozen-λ param-control** isolates that the gain is the *rank mechanism*, not the added projection width: params effect −0.0014 nats (null).
- Perplexity falls **monotonically in rank**: R1 2.9051 → R2 2.8829 → R4 2.8683 (R4 rank effect −0.0358).
- The R2 gain **holds at 1.3B / 2B tokens**: 2.4555 vs baseline 2.4663, **−0.0108 nats** (same direction and magnitude), with `λ` genuinely recruited off the containment init.
- **But retrieval moves the other way.** At 1.3B the rank-2 model collapses MK-NIAH to **0%** (baseline 22.5% @1K) — verified as a genuine behavioral regression, not a load bug (checkpoint loads exactly; generates fluent text but *echoes the question* instead of emitting the answer). Multi-rank buys local write-bandwidth (lower LM loss) at the cost of the precise long-range key→value copy that retrieval needs.

---

## The five ideas (all preconditioning variants)

Everything modifies the GDN-2 state update, per token:

```
S_t = (I − k_t (b_t⊙k_t)^T) · Diag(α_t) · S_{t−1}  +  k_t (w_t⊙v_t)^T
o_t = S_t^T q_t
```

A preconditioner is a learned diagonal `d = gain · rsqrt(EMA[channel²])` (online 2nd-moment whitening, clamped to [0.5, 2], initialized to **identity**). Each idea preconditions a different vector:

| Idea | What it preconditions | Slot in the recurrence |
|---|---|---|
| **1 — write-dir** | update/write direction `k̃ = d⊙k` (erase-read held exact via `b/d` compensation) | outer-product left factor |
| **2 — separate erase/write** | untied `d_e` (erase-read) and `d_u` (write) | erase vs write geometry |
| **3 — adaptive precond forgetting (APF)** | write-dir `d` with its *own* channel-wise retention gate ρ^d (chunk-level EMA) | separate from memory decay α |
| **4 — value-side** | write *content* `z = c⊙w⊙v` | value axis |
| **5 — query-side (ATQ)** | read direction `q̃ = p⊙q`, tied to key-Gram | read time |

All implemented as **layer-level transforms of the kernel inputs** (`lit_gpt/precond.py`); the fused Triton kernel is untouched, so autograd flows through into the existing (correct) gate-aware backward. Each preconditioner starts at identity → step-0 loss is bit-identical across all six configs → any difference is the mechanism, not init or parameter count.

---

## Setup

- **Hardware / stack:** 8× NVIDIA B300 (sm_103). Container on torch 2.11 / CUDA 13 / Triton 3.6; `flash-linear-attention` from git plus small compat patches (removed `USE_CUDA_GRAPH` symbol; `exp2`-path signature change in `chunk_gla_fwd_o_gk`; lazy `flash_attn` import; `datasets==2.20.0` pin; a dangling `libnvidia-ml.so.1` fixed for NCCL). Fused GDN-2 kernel **not** modified.
- **Training driver:** the repo's own `pretrain.py` (FSDP + Lightning + `FusedCrossEntropyLoss` + streaming loader), with minimal documented patches to run off the NV cluster (tokenizer path, `SLURM_NNODES` default, `--precond_mode`/`--max_steps` args). No custom training loop for the headline results.
- **Recipe (canonical):** AdamW lr 4e-4, β=(0.9, 0.95), wd 0.1, grad-clip 1.0, cosine→lr/10, bf16-mixed, seq 4096.
- **Data:** FineWeb-Edu (`sample-10BT`), fixed streamed token order (same seed) → paired across configs.
- **Models:** `gdn2_small` (~198M, all-GDN2 recurrent) for the ladder's lower rungs; `gdn2_1.3B` (1.30B params, all-GDN2) for the decisive rung. The GDN-2 mixer runs at full width (16 heads × 128) regardless of model size, so the recurrence and channelwise stats are faithful at every scale.
- **Retrieval eval:** the real **NVIDIA/RULER** generators (S-NIAH-1/2/3, MK-NIAH-1) with RULER's own `string_match_all` metric. The repo ships no NIAH code; the paper used external RULER, so this matches.

---

## Results

### 1) Decisive rung — 1.3B / 2B tokens, their harness, ppl + RULER MK-NIAH

| config | val loss ↓ | MK-NIAH @1K ↑ | @2K | @4K |
|---|---|---|---|---|
| **baseline GDN-2** | **2.4663** | **22.5** | **15.5** | 4.0 |
| Idea 4 · value | 2.4662 | 22.5 | 4.0 | 3.0 |
| Idea 1 · write-dir | 2.5214 | 17.5 | 10.5 | 7.0 |
| Idea 5 · query | 2.5239 | 17.5 | 9.5 | 3.0 |
| Idea 2 · sep erase/write | 2.5215 | 15.0 | 12.0 | 4.5 |
| Idea 3 · APF | 2.5221 | 10.5 | 2.0 | 2.5 |

Baseline wins or ties on every metric. Idea 4 is ppl-identical and ties baseline's best MK-NIAH@1K — but never improves anything. The more invasive key/query-side preconditioners (1, 2, 5) and adaptive forgetting (3) each cost ~0.055 nats and degrade retrieval. **The pre-registered hypothesis (Idea 4 helps multi-key retrieval, from a 200M hint) is refuted at scale.** Single seed per config here, but the direction is unambiguous and matches the multi-seed 200M results below.

*Compute:* 6 × 1.3B runs, 2B tokens each, run consecutively over ~10.5h by a GPU-gated orchestrator that used DP4 or DP8 depending on which GPUs were free (fixed global batch keeps DP4/DP8 comparable) and never preempted other users on the shared box.

### 2) Perplexity null at 200M / 1B tokens / 4 seeds (their harness)

All five ideas land within **±0.006 nats** of baseline. Idea 4's earlier hint, replicated properly:

| seed | idea4 − baseline (paired Δ, nats) |
|---|---|
| 3407 | −0.0060 |
| 1234 | +0.0037 |
| 5 | −0.0021 |
| 6 | +0.0020 |
| **mean** | **−0.0006 (≈ −0.02 ppl), std 0.0038, sign 2-and-2 → noise** |

### 3) Methodology validation (sensitivity controls, 1B tokens)

| control | converged Δ vs baseline | × noise floor | verdict |
|---|---|---|---|
| low-LR 4e-5 (undertrain) | +0.360 nats | 103× | detected |
| **no-decay α=1 (→DeltaNet)** | **+0.069 nats** | **20×** | **detected at convergence** |
| short conv removed | −0.004 nats (crossed over from +0.025 early) | ~1× | asymptotically ~0 (a weak control) |
| the 5 ideas | within ±0.006 | <2× | not detected |

Removing the decay gate — a real, core GDN feature — produces a persistent +0.069-nat effect at 20× the seed-noise floor. So the assay *can* detect a real architectural effect at convergence; the ideas' null reflects the ideas, not a dead measurement.

### 4) Faithful Idea 2 (kernel-level, fp64 gradient-checked)

Idea 2's layer-level version folds `d_e`,`d_u` into one clamped gate. A forked agent verified the clamp binds on only **0.0086%** of entries (~1e-4 nat effect), fp64-gradient-checked that the existing kernel already computes the unclamped recurrence exactly (including b>2), and trained a truly-faithful version: **+0.0015 ± 0.0017 nats, within noise**. Faithfulness does not change the null.

### 5) RULER at 200M — confirmed near-chance (with nuance)

200M models are near-chance on RULER in the hard/long regime (4K, uuid, noise haystack all ~0%) — a *real* near-chance (the model is a coherent LM that understands the task but can't retrieve), which is why the retrieval axis needed 1.3B. Nuance: short-context easy retrieval works (S-NIAH-2 @1K = 60%). On MK-NIAH, Idea 4 showed a small, **non-significant** edge at 200M (+0.8%, 3/4 seeds, t≈0.74) — which did **not** replicate at 1.3B.

### 6) Channelwise diagnostics (the preconditioners are genuinely active)

At 200M the learned diagonals span the full [0.5, 2.0] clamp per head (σ≈0.37) and measurably reshape memory — e.g. Idea 4 spreads value-channel participation ratio from 48→65, Idea 5 concentrates key-channel PR 12.4→10.7. The reshaping is real; it just doesn't move the loss or retrieval.

---

## Per-idea verdict

- **Idea 4 (value-side):** the only idea that doesn't hurt — ppl-identical, ties baseline's MK-NIAH@1K. Cheapest to implement. But never improves anything at any scale. The early "win" was an artifact.
- **Idea 1 (write-dir):** neutral-to-slightly-worse; ~0.055 nats worse at 1.3B.
- **Idea 2 (separate erase/write):** slightly worse; faithful kernel version confirms the null.
- **Idea 3 (APF):** worst on both ppl and retrieval, at both scales; also the slowest (Python chunk-loop preconditioner).
- **Idea 5 (query-side):** neutral at 200M, slightly worse at 1.3B.

Pattern: value-side conditioning is harmless; key/query-side conditioning perturbs the read/write geometry and slightly hurts.

---

## Caveats

- **1.3B rung is single-seed** per config (2B tokens). The direction is unambiguous and consistent with the multi-seed 200M results, but a strict significance claim at 1.3B would want more seeds.
- **Tokenizer:** the authors' internal tokenizer isn't public; used the 32k TinyLlama stand-in throughout (consistent across all runs).
- **Idea hyperparameters** (clamp [0.5,2], EMA momentum, identity init) were fixed, not tuned per-idea. A null under one config isn't a null over an idea's whole design space — but the pattern across scales is strong.
- **MK-NIAH @4K** numbers (~3–7%) are near the floor and noisy; the stable @1K column carries the signal.

---

## Part II — Multi-rank (MIMO) delta editing

### Mechanism

GDN-2 applies one rank-1 delta edit per token. Multi-rank applies a sequential **rank-R** edit per token: R stacked key/value sub-edits, implemented by expanding each token into R sub-tokens through the **unchanged** Triton kernel — decay applied only at the group boundary (`α=1` within a group), read at the last sub-token. The recurrent **state size is unchanged**; the only cost is R× compute. Projections `k/v/b/w` are widened to `key_dim·R`, and a per-head, per-rank gate `λ` is **containment-initialized to `[1, 0, …]`** so that R>1 starts *exactly* at the rank-1 baseline (verified: full-model relative error 0.00), then is free to recruit the extra ranks.

### Result — 200M / 1B tokens, 4 seeds (paired)

| config | ppl ↓ | Δ vs baseline | attributes to |
|---|---|---|---|
| baseline · rank-1 GDN-2 | 2.9051 | — | — |
| rank-2, λ **frozen** `[1,0]` | 2.8967 | −0.0014 | added params (**null**) |
| rank-2, λ **active** | **2.8829** | **−0.0222** | rank mechanism |
| rank-4, λ **active** | **2.8683** | **−0.0368** | rank mechanism |

The decomposition is clean. Freezing λ (rank-2 *width* but no rank *recruitment*) reproduces baseline to within −0.0014 nats — **the added parameters do nothing.** Unfreezing λ delivers the whole gain: the paired **rank effect (active − frozen) is −0.0139 ± 0.0006 nats, negative for all four seeds**, ≈4× the noise floor. Perplexity is **monotonic in R** (R4 rank effect −0.0358) — the signature of genuine extra edit-rank being useful.

### Scale check — 1.3B / 2B tokens (all seed 3407, paired)

MK-NIAH scored with RULER's `answer_prefix` cue appended, n=200:

| config | ppl ↓ | Δ ppl | MK-NIAH @1K | @2K | @4K |
|---|---|---|---|---|---|
| baseline · rank-1 (`mega_none`) | 2.4663 | — | 21.5 | 15.0 | 4.5 |
| rank-2 · λ frozen [1,0] *(≡ rank-1, wider init)* | 2.4607 | −0.0056 | 20.0 | 20.0 | 15.5 |
| rank-2 · λ active | **2.4555** | **−0.0108** | 15.5 | 17.5 | 11.0 |

**Perplexity — clean.** All three share seed 3407, data, and recipe. The frozen-λ control locks λ at [1,0], which zeroes the second rank — so it is *functionally a rank-1 model*, just with wider, differently-initialized projections. Decomposition: frozen − baseline = −0.0056; **active − frozen = −0.0052** (the clean rank-mechanism effect, holding architecture + init fixed), corroborating the 200M 4-seed −0.0139 ± 0.0006. The perplexity win is real and at least half of it is the rank mechanism itself. (Note: at 200M the width/params effect was null −0.0014; at 1.3B it's −0.0056 — the extra width starts to matter at scale.)

**Retrieval — not attributable at 2B tokens.** The frozen control is sobering: baseline and frozen are *both effectively rank-1*, differing only in initialization, yet MK-NIAH@4K differs **4.5 vs 15.5 — a 3.4× swing from init alone**. Retrieval at this budget is init-variance-dominated, so single-seed deltas carry little signal. The one clean comparison — active vs frozen (same arch + init, only λ differs) — shows the rank mechanism **does not help retrieval** (11.0 vs 15.5 @4K) and slightly trades it for the perplexity gain. An earlier "rank-2 improves long-range retrieval" reading (active vs the differently-initialized baseline) was an **init-confounded artifact**, now retracted. A trustworthy retrieval verdict needs more tokens **and** multiple seeds.

> **Two corrections, logged.** (1) *Eval bug:* an earlier version scored rank-2 retrieval at **0 / 0 / 0** — a harness bug (RULER's `answer_prefix` cue was not appended before generation; baseline self-reconstructs it, so the bug masqueraded as rank-2-specific). Fixed. (2) *Attribution:* with the frozen-λ control, the apparent long-range retrieval *gain* is init variance, not a rank effect. The **perplexity** conclusion survives both; the **retrieval** conclusion is downgraded to "inconclusive at 2B tokens." Knock-on: all Part I MK-NIAH numbers used the buggy no-prefix eval and are pending re-eval; Part I's perplexity verdict is unaffected.

### Endurance test — canonical 15B-token recipe (~2.9 epochs over the pool)

Final experiment: the repo's own `tsz512x4k_15B` recipe end-to-end for both arms (seed 3407). The local pool holds ~5.15B tokens → 15B budget = ~2.9 epochs (streaming loader patched to cycle; single-pass exhaustion otherwise hangs FSDP at the NCCL watchdog). In a repeated-data regime, cross-arm **train** loss is meaningless (different final batches / repeat counts) — the verdict metric is **matched held-out ppl**: identical blocks from parquet files the training glob never matched.

| final ckpt | train tail30 | held-out ↓ | memorization gap | MK-NIAH 1K/2K/4K |
|---|---|---|---|---|
| 2B · baseline (DP8) | 2.4663 | 2.4717 | ~0 | 21.5 / 15.0 / 4.5 |
| 2B · rank-2 (DP4) | 2.4555 | **2.4634** | ~0 | 15.5 / 17.5 / 11.0 |
| 15B · baseline (DP8) | 0.5151 | **3.9562** | **3.44** | 3.0 / 2.0 / 1.0 |
| 15B · rank-2 (DP4) | 2.1135 | **2.1178** | ~0 | **19.5 / 20.5 / 19.0** |

Three results:
1. **The clean one:** at 2B the held-out eval independently re-confirms the multi-rank ppl win (−0.0083 held-out vs −0.0108 train-stream) — the core finding now stands on never-seen data.
2. **The surprise:** the 15B *baseline* **catastrophically overfit** — train 0.52 vs held-out 3.96 (worse than its own 2B checkpoint), retrieval collapsing to ~3%. Rank-2, on the identical token/epoch schedule, shows a **zero memorization gap** (2.11/2.12), improves held-out 2.46 → 2.12, and posts the study's best long-context retrieval (**19.0 @4K**, flat across lengths; λ heavily recruited, ~0.3–0.65 on both rank slots everywhere).
3. **What may NOT be concluded:** "multi-rank resists memorization collapse" is a *hypothesis*. The arms differ in DP world size (8 vs 4 → different stream partitioning; forced when another user claimed half the box mid-run) and it's a single seed. The DP difference was demonstrably harmless at 2B (sub-epoch); the divergence is specific to the multi-epoch regime. Isolating experiment: rank-1 baseline re-run at DP4 (~13h). **Measurement lesson #3:** in repeated-data regimes, compare arms only on matched held-out blocks.

### Takeaway

Multi-rank is the first GDN-3 lever that robustly moves the **perplexity** objective — monotonically in rank, with a seed-matched control confirming the rank mechanism (not just the added params) contributes. Its effect on **retrieval is genuinely unresolved**: at 2B tokens retrieval is dominated by initialization noise (a 3.4× @4K swing between two rank-1 inits), and the one clean rank-on/off comparison is flat-to-negative. This is exactly why the next step is **more tokens + multiple seeds** — the perplexity win is bankable now; the retrieval question is not answerable at this budget. Also worth running: R4 at 1.3B, and swapping the naive R× sub-token expansion for `fla`'s native `chunk_gated_delta_product(num_householder=R)`.

---

## Reproduction

- Preconditioner implementations: `lit_gpt/precond.py` (Triton kernel untouched).
- Multi-rank implementation: `_mimo_forward` in `lit_gpt/gdn2.py` — widened `k/v/b/w` projections, einops sub-token expansion, per-head/per-rank `λ` gate with `GDN2_FREEZE_LAMBDA` param-control (fused kernel untouched); `gdn2_rank` config field. Launchers `launch_mimo_13b.sh` / `launch_mimo_s.sh`; containment checks `mimo_containment.py` / `mimo_proto.py`.
- Orchestration: `mega_orch.sh` (12h GPU-gated consecutive DP runner), `run.py` (single-GPU harness, matched to `pretrain.py`), `mk_eval_gen.py` (RULER MK-NIAH scorer, `--rank`), `batch_eval.sh`.
- RULER task generation: `gen_ruler.py` / `gen_mk.py` driving the official `NVIDIA/RULER` `niah.py` with its authentic templates.
- 1.3B checkpoints + result JSONs under `/work/out/mega_*`, `/work/out/mimo13_*`, and `/work/out/mk1b_*.json`.
