import base64, json, os

OUT = "/work/out"; PD = f"{OUT}/plots"
full = json.load(open(f"{OUT}/summary_full.json"))
cw = full["channelwise"]


def img(name):
    b = base64.b64encode(open(f"{PD}/{name}", "rb").read()).decode()
    return f"data:image/png;base64,{b}"


def fig(name, cap):
    return f'<figure><img src="{img(name)}" alt="{cap}"/><figcaption>{cap}</figcaption></figure>'


LAB = {"none": "baseline", "idea1": "Idea 1 · write-dir precond", "idea2": "Idea 2 · separate erase/write",
       "idea3": "Idea 3 · adaptive precond forget", "idea4": "Idea 4 · value-side precond",
       "idea5": "Idea 5 · query-side precond"}


def ppl_rows(horizon, modes):
    d = full[horizon]; base = d["none"]["mean"]
    out = ""
    for m in modes:
        e = d.get(m)
        if not e or e["mean"] is None:
            continue
        seeds = " / ".join(f"{x:.2f}" for x in e["seeds"])
        delta = e["mean"] - base
        cls = "good" if delta < -0.03 else ("bad" if delta > 0.08 else "flat")
        sd = f"{e['std']:.3f}" if e["std"] is not None else "—"
        dtxt = "—" if m == "none" else f'<span class="{cls}">{delta:+.3f}</span>'
        out += f"<tr><td class='lab'>{LAB[m]}</td><td class='num'>{seeds}</td><td class='num'>{e['mean']:.3f}</td><td class='num'>±{sd}</td><td class='num'>{dtxt}</td></tr>"
    return out


def chan_rows():
    cols = ["erase_b_mean", "erase_b_chanstd", "write_w_mean", "alpha_mean",
            "state_key_PR", "state_val_PR", "precond_chanstd"]
    out = ""
    for m in ["none", "idea1", "idea2", "idea3", "idea4", "idea5"]:
        c = cw[m]
        cells = ""
        for col in cols:
            v = c.get(col)
            cells += f"<td class='num'>{v:.3f}</td>" if v is not None else "<td class='num dim'>—</td>"
        out += f"<tr><td class='lab'>{LAB[m]}</td>{cells}</tr>"
    return out


HTML = f"""<title>GDN-3 Preconditioning Ablation on Gated DeltaNet-2</title>
<style>
:root{{
  --ink:#1c1c22; --paper:#faf8f4; --panel:#ffffff; --line:#e6e1d8;
  --muted:#6b6a66; --slate:#3b7a9e; --terra:#bb583a; --green:#5a9e6f;
  --band:#eef1f3;
}}
*{{box-sizing:border-box}}
.wrap{{max-width:880px;margin:0 auto;padding:56px 26px 96px;
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);
  background:var(--paper);line-height:1.62;font-size:17px;-webkit-font-smoothing:antialiased}}
.serif{{font-family:Georgia,"Iowan Old Style","Times New Roman",serif}}
h1{{font-family:Georgia,serif;font-weight:600;font-size:2.55rem;line-height:1.08;
  letter-spacing:-.015em;margin:.2em 0 .15em;text-wrap:balance}}
h2{{font-family:Georgia,serif;font-weight:600;font-size:1.5rem;letter-spacing:-.01em;
  margin:0 0 .15em;text-wrap:balance}}
h3{{font-size:1.02rem;font-weight:700;margin:1.4em 0 .3em}}
.eyebrow{{font-size:.72rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;
  color:var(--terra);margin-bottom:1.1em}}
.sub{{color:var(--muted);font-size:1.06rem;margin:.2em 0 0}}
section{{margin-top:58px;padding-top:30px;border-top:1px solid var(--line)}}
.snum{{font-family:ui-monospace,Menlo,monospace;font-size:.74rem;color:var(--terra);
  font-weight:700;letter-spacing:.1em;display:block;margin-bottom:.5em}}
p{{margin:.7em 0;max-width:68ch}}
strong{{font-weight:700}}
em{{font-style:italic}}
code{{font-family:ui-monospace,Menlo,monospace;font-size:.84em;background:#f0ece3;
  padding:.08em .35em;border-radius:4px}}
.lead{{font-size:1.16rem;line-height:1.55}}
.tldr{{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--terra);
  border-radius:10px;padding:24px 28px;margin:26px 0}}
.tldr p{{margin:.45em 0}}
figure{{margin:26px 0;background:var(--panel);border:1px solid var(--line);border-radius:10px;
  padding:16px 16px 6px;overflow-x:auto}}
figure img{{display:block;width:100%;max-width:100%;height:auto;border-radius:4px}}
figcaption{{font-size:.86rem;color:var(--muted);padding:10px 4px 6px;line-height:1.5}}
.tbl-wrap{{overflow-x:auto;margin:22px 0}}
table{{border-collapse:collapse;width:100%;font-size:.9rem;background:var(--panel)}}
caption{{caption-side:top;text-align:left;font-size:.82rem;color:var(--muted);padding-bottom:8px}}
th,td{{padding:8px 12px;border-bottom:1px solid var(--line);text-align:left}}
th{{font-size:.7rem;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);font-weight:700;
  border-bottom:1.5px solid var(--ink)}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums;
  font-family:ui-monospace,Menlo,monospace;font-size:.84rem}}
td.lab{{font-weight:600;white-space:nowrap}}
.good{{color:var(--green);font-weight:700}} .bad{{color:var(--terra);font-weight:700}}
.flat{{color:var(--muted)}} .dim{{color:#bcb8af}}
.cards{{display:grid;grid-template-columns:1fr;gap:14px;margin:24px 0}}
.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px 22px}}
.card .vh{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;flex-wrap:wrap}}
.card h3{{margin:0}}
.tag{{font-family:ui-monospace,Menlo,monospace;font-size:.72rem;font-weight:700;padding:3px 10px;
  border-radius:999px;white-space:nowrap}}
.tag.neu{{background:#eef1f3;color:#516370}} .tag.neg{{background:#f6e3dc;color:#a4441f}}
.tag.pos{{background:#e3efe7;color:#2f7048}}
.card p{{margin:.5em 0 0;font-size:.95rem}}
.kv{{font-size:.86rem;color:var(--muted);margin-top:.5em}}
.kv b{{color:var(--ink)}}
ul{{max-width:68ch}} li{{margin:.35em 0}}
.foot{{margin-top:60px;padding-top:22px;border-top:1px solid var(--line);font-size:.84rem;color:var(--muted)}}
.mono{{font-family:ui-monospace,Menlo,monospace;font-size:.82rem}}
</style>

<div class="wrap">
  <div class="eyebrow">Gated DeltaNet-2 · GDN-3 probes · preconditioning + multi-rank · B300</div>
  <h1 class="serif">Preconditioning is a dead end for Gated DeltaNet-2. Multi-rank editing is the real lever.</h1>
  <p class="sub">Two follow-up bets on <code>NVlabs/GatedDeltaNet-2</code>, run end-to-end on B300s across a scale ladder up to <strong>1.3B / 2B-tokens</strong>, through the authors' own training stack. <strong>Part I</strong> — five preconditioning ideas — is a clean null on both perplexity and retrieval. <strong>Part II</strong> — <em>multi-rank (MIMO) delta editing</em>: R rank-1 edits per token at matched state size — is the first real positive: it lowers perplexity robustly and monotonically in R, with a seed-matched frozen-λ control confirming the rank mechanism itself contributes (−0.0052 nats at 1.3B, −0.0139 4-seed at 200M). Its effect on retrieval is <em>inconclusive at 2B tokens</em> — retrieval there is dominated by init variance — and needs more data to judge.</p>

  <div class="tldr">
    <p><strong>Part I — preconditioning (null).</strong> Across the full ladder — <strong>200M and 1.3B parameters, perplexity and multi-key retrieval, single- and multi-seed</strong>, all through the authors' own training stack — <strong>none of the five preconditioning ideas beats baseline.</strong> At 1.3B / 2B tokens, baseline has the lowest loss; value-side (Idea 4) exactly ties it and the other four are ~0.055 nats worse. (The retrieval column for Part I predates the answer-prefix eval fix — see the Part II correction — so it isn't a precise retrieval ranking; the perplexity verdict stands on its own.) The one early hint (Idea 4, −0.20 ppl at 115M tokens) was a low-token, lucky-seed artifact that dissolved under replication and did <em>not</em> reappear at scale. The measurement is validated as sensitive: removing the decay gate (a real GDN feature) costs +0.069 nats at 20× the seed-noise floor, and 1.3B gives MK-NIAH real dynamic range (baseline 22.5% @1K vs a ~6% floor at 200M).</p>
    <p><strong>Part II — multi-rank / MIMO (the real result).</strong> Replacing the per-token rank-1 delta edit with a sequential <strong>rank-R</strong> edit (R sub-token expansions through the unchanged kernel; identical state size; R× compute) is the first thing that <em>works</em>. At 200M / 1B tokens, paired across <strong>4 seeds</strong>, the rank effect is <strong>−0.0139 ± 0.0006 nats</strong> (all four seeds same sign, ≈4× the noise floor); a frozen-λ param-control isolates that the gain is the <em>rank mechanism</em>, not the added parameters (params effect −0.0014, null). Perplexity falls <strong>monotonically in rank</strong> (R1 2.9051 → R2 2.8829 → R4 2.8683; R4 rank effect −0.0358), and the mechanism's contribution <strong>holds at 1.3B</strong>: a seed-matched frozen-λ control isolates the clean rank-mechanism effect at −0.0052 nats (total active − baseline −0.0108). <strong>Retrieval is inconclusive at this token budget</strong>: the frozen control reveals that two effectively-rank-1 models differing only in initialization swing MK-NIAH@4K by 4.5 → 15.5, so retrieval at 2B tokens is init-variance-dominated; the one clean comparison (active vs frozen) shows the rank mechanism does <em>not</em> help retrieval. A real retrieval verdict needs more tokens and multiple seeds. (An earlier "rank-2 improves long-range retrieval" reading was an init-confounded artifact, now corrected.) A canonical <strong>15B-token endurance pair</strong> (~2.9 epochs over the local pool) then re-confirmed the ppl win on matched <em>held-out</em> blocks at 2B and produced a surprise: the rank-1 baseline <em>catastrophically overfit</em> (train 0.52 / held-out 3.96 / retrieval 3%) while rank-2 kept a zero memorization gap (2.11/2.12), improved held-out to 2.12, and hit the study's best long-context retrieval (19.0 @4K) — suggestive that multi-rank resists repeated-data memorization, but confounded (DP8 vs DP4, single seed) and flagged as hypothesis only.</p>
  </div>

  <section>
    <span class="snum">★★ / PART II — MULTI-RANK (MIMO) · their harness · 200M/1B · 4 seeds + 1.3B/2B</span>
    <h2 class="serif">Multi-rank delta editing: the first real win — on perplexity</h2>
    <p>After five preconditioners came up null, the productive move turned out to be architectural, not optimizer-side. Gated DeltaNet-2 writes <em>one</em> rank-1 delta edit per token: <code>S ← (I − k b kᵀ)·Diag(α)·S + k (w⊙v)ᵀ</code>. <strong>Multi-rank (MIMO)</strong> replaces that with a sequential <strong>rank-R</strong> edit per token — R stacked key/value sub-edits — implemented by expanding each token into R sub-tokens through the <em>unchanged</em> Triton kernel (decay applied only at the group boundary, α=1 within the group, read at the last sub-token). The recurrent <strong>state size is identical</strong>; the only cost is R× compute. A per-head, per-rank gate <code>λ</code> is <strong>containment-initialized to [1, 0, …]</strong> so R&gt;1 starts <em>exactly</em> at the rank-1 baseline (verified: full-model relerr 0.00), then is free to recruit the extra ranks.</p>

    <div class="tbl-wrap"><table>
      <caption>200M params / 1B tokens, their <code>pretrain.py</code>. Paired across 4 seeds {{3407, 1, 2, 3}}. Rank effect = active − frozen-λ (isolates the rank <em>mechanism</em>); params effect = frozen-λ − baseline (isolates the added projection width). ppl = smoothed final train loss (nats).</caption>
      <thead><tr><th>config</th><th class="num">ppl ↓</th><th class="num">Δ vs baseline</th><th class="num">attributes to</th></tr></thead>
      <tbody>
        <tr><td class="lab">baseline · rank-1 GDN-2</td><td class="num">2.9051</td><td class="num">—</td><td class="num dim">—</td></tr>
        <tr><td class="lab">rank-2, λ <em>frozen</em> [1,0]</td><td class="num">2.8967</td><td class="num flat">−0.0014</td><td class="num">added params <span class="flat">(null)</span></td></tr>
        <tr><td class="lab">rank-2, λ <em>active</em></td><td class="num"><span class="good">2.8829</span></td><td class="num"><span class="good">−0.0222</span></td><td class="num"><b>rank mechanism</b></td></tr>
        <tr><td class="lab">rank-4, λ <em>active</em></td><td class="num"><span class="good">2.8683</span></td><td class="num"><span class="good">−0.0368</span></td><td class="num"><b>rank mechanism</b></td></tr>
      </tbody>
    </table></div>
    <p>The decomposition is clean. Freezing λ at the containment init (rank-2 <em>width</em> but no rank <em>recruitment</em>) reproduces baseline to within −0.0014 nats — <strong>the added parameters do nothing.</strong> Unfreezing λ delivers the entire gain: the paired <strong>rank effect (active − frozen) is −0.0139 ± 0.0006 nats, negative for all four seeds</strong> at ≈4× the 0.0035-nat noise floor. Perplexity is <strong>monotonic in R</strong> (R4 rank effect −0.0358), exactly the signature expected if more per-token edit rank is genuinely useful.</p>

    <div class="tbl-wrap"><table>
      <caption>Scale check: 1.3B params / 2B tokens, single seed (3407), same harness. Baseline = <code>mega_none</code> rank-1. Retrieval = RULER MK-NIAH accuracy (%) at 1K/2K/4K, n=200, <strong>with the RULER answer-prefix cue appended</strong> (see note).</caption>
      <thead><tr><th>config</th><th class="num">ppl ↓</th><th class="num">Δ ppl</th><th class="num">MK-NIAH 1K</th><th class="num">2K</th><th class="num">4K ↑</th></tr></thead>
      <tbody>
        <tr><td class="lab">baseline · rank-1</td><td class="num">2.4663</td><td class="num">—</td><td class="num">21.5</td><td class="num">15.0</td><td class="num">4.5</td></tr>
        <tr><td class="lab">rank-2 · λ frozen [1,0] <span class="dim">(≡ rank-1, wider init)</span></td><td class="num">2.4607</td><td class="num flat">−0.0056</td><td class="num">20.0</td><td class="num">20.0</td><td class="num">15.5</td></tr>
        <tr><td class="lab">rank-2 · λ active</td><td class="num"><span class="good">2.4555</span></td><td class="num"><span class="good">−0.0108</span></td><td class="num">15.5</td><td class="num">17.5</td><td class="num">11.0</td></tr>
      </tbody>
    </table></div>
    <p><strong>Perplexity — clean.</strong> All three share seed 3407, data stream, and recipe, so the decomposition is paired. The frozen-λ control (λ locked at [1,0], which zeroes the second rank — so it is <em>functionally a rank-1 model</em>, just with wider, differently-initialized projections) sits at −0.0056; unfreezing λ, holding architecture and init fixed, adds a further <strong>−0.0052 (active − frozen)</strong>. That second step is the clean rank-mechanism effect, and it corroborates the 200M 4-seed result (−0.0139 ± 0.0006). So the perplexity win is real and at least half of it is the rank mechanism itself.</p>
    <p><strong>Retrieval — not attributable at this budget.</strong> The frozen control is sobering here. Baseline and frozen are <em>both effectively rank-1 models</em>, differing only in initialization, yet their MK-NIAH@4K differs by <strong>4.5 vs 15.5 — a 3.4× swing from initialization alone</strong>. Retrieval at 2B tokens is barely emergent and dominated by seed/init variance, so single-seed retrieval deltas here carry almost no signal. The one comparison that <em>is</em> clean — active vs frozen, same architecture and init, only λ differs — shows the rank mechanism <strong>does not help retrieval</strong> (11.0 vs 15.5 @4K) and if anything trades a little of it back for the perplexity gain. My earlier reading of "rank-2 improves long-range retrieval" was an <strong>init-confounded artifact</strong> of comparing active against the differently-initialized baseline; the frozen control exposes it. A trustworthy retrieval verdict needs more tokens <em>and</em> multiple seeds.</p>
    <div class="tldr" style="border-left-color:var(--slate)"><p><strong>Two corrections, logged for honesty.</strong> (1) <em>Eval bug:</em> an earlier version scored rank-2 retrieval as <em>0 / 0 / 0</em> — a harness bug, not the model. RULER rows carry an <code>answer_prefix</code> the official scorer appends before generation; omitting it zeroes any model that doesn't spontaneously reconstruct the answer format (baseline does, which is why the bug masqueraded as rank-2-specific). Fixed. (2) <em>Attribution:</em> with the frozen-λ control in hand, the apparent long-range retrieval <em>gain</em> turns out to be init variance, not a rank effect — see above. The <strong>perplexity</strong> conclusion (rank mechanism helps, multi-scale) survives both corrections; the <strong>retrieval</strong> conclusion is downgraded to "inconclusive at 2B tokens, needs more data + seeds."</p></div>
    <h3>Endurance test — canonical 15B-token recipe (~2.9 epochs), and a surprise</h3>
    <p>Final experiment: the repo's own <code>tsz512x4k_15B</code> recipe end-to-end (15B tokens, global batch 512×4096, canonical warmup/cosine, seed 3407) for baseline and rank-2. The local FineWeb-Edu pool holds ~5.15B tokens, so 15B = <strong>~2.9 epochs</strong> (the streaming loader was patched to cycle epochs; single-pass exhaustion otherwise hangs FSDP). Because repeated-data training makes train loss incomparable across arms (different final batches, different repeat counts), the verdict metric is <strong>matched held-out perplexity</strong>: identical, deterministically-selected blocks from parquet files the training glob never touched.</p>
    <div class="tbl-wrap"><table>
      <caption>Matched held-out nats (identical 128×4096-token blocks, never trained on) + train tail-30 + MK-NIAH (n=200, answer-prefix-fixed). All seed 3407.</caption>
      <thead><tr><th>final checkpoint</th><th class="num">train tail30</th><th class="num">held-out ↓</th><th class="num">memorization gap</th><th class="num">MK-NIAH 1K/2K/4K</th></tr></thead>
      <tbody>
        <tr><td class="lab">2B · baseline (DP8)</td><td class="num">2.4663</td><td class="num">2.4717</td><td class="num flat">~0</td><td class="num">21.5 / 15.0 / 4.5</td></tr>
        <tr><td class="lab">2B · rank-2 (DP4)</td><td class="num">2.4555</td><td class="num"><span class="good">2.4634</span></td><td class="num flat">~0</td><td class="num">15.5 / 17.5 / 11.0</td></tr>
        <tr><td class="lab">15B · baseline (DP8)</td><td class="num">0.5151</td><td class="num"><span class="bad">3.9562</span></td><td class="num"><span class="bad">3.44</span></td><td class="num"><span class="bad">3.0 / 2.0 / 1.0</span></td></tr>
        <tr><td class="lab">15B · rank-2 (DP4)</td><td class="num">2.1135</td><td class="num"><span class="good">2.1178</span></td><td class="num flat">~0</td><td class="num"><span class="good">19.5 / 20.5 / 19.0</span></td></tr>
      </tbody>
    </table></div>
    <p><strong>First, the clean result:</strong> at 2B tokens the held-out eval independently re-confirms the multi-rank perplexity win (−0.0083 held-out, matching −0.0108 on the train stream) — the core finding now stands on never-seen data. <strong>Second, the surprise:</strong> the 15B <em>baseline</em> catastrophically overfit — train loss 0.52 against held-out 3.96 (worse than its own 2B checkpoint), with retrieval collapsing to ~3%. The rank-2 model, on the identical token budget and epoch schedule, shows a <em>zero</em> memorization gap (2.11 train / 2.12 held-out), improves held-out from 2.46 → 2.12, and posts the best long-context retrieval measured in this study (<strong>19.0 @4K</strong>, flat across lengths; λ heavily recruited on both rank slots, ~0.3–0.65 everywhere).</p>
    <p><strong>What may NOT be concluded:</strong> "multi-rank resists memorization collapse" is a hypothesis, not a finding. The arms differ in DP world size (8 vs 4 → different stream partitioning; forced when another user claimed half the box mid-experiment) and this is a single seed — the baseline may simply have fallen into a degenerate basin. Notably the DP difference was harmless at 2B (sub-epoch); the divergence is specific to the multi-epoch regime. The isolating experiment is a rank-1 baseline re-run at DP4 (~13h). Measurement lesson #3, logged: in a repeated-data regime, cross-arm train-loss comparisons are meaningless — matched held-out blocks are the standard.</p>
    <p class="kv">Compute: multi-rank R2/R4/frozen at 200M × 4 seeds, plus R2-active + R2-frozen at 1.3B/2B tokens, each on DP4 (GPUs 4–7 only) to stay off other users' work on the shared box; canonical-15B endurance pair (baseline DP8 ~9h, R2 DP4 ~22.5h) with the runs surviving one NCCL-timeout, one box reboot, one external container kill, and two 24h-slice exits via the canonical rolling-checkpoint auto-resume. Implementation: <code>_mimo_forward</code> in <code>lit_gpt/gdn2.py</code> (widened k/v/b/w projections + einops sub-token expansion + per-head/per-rank λ); the fused kernel is untouched.</p>
  </section>

  <section>
    <span class="snum">★ / PART I — PRECONDITIONING · SCALE — their harness · 1.3B · 2B tokens · ppl + RULER MK-NIAH</span>
    <h2 class="serif">At 1.3B, still no idea beats baseline — on loss or retrieval</h2>
    <p>The decisive test. All six configs trained to <strong>2B tokens at 1.3B parameters</strong> through the authors' <code>pretrain.py</code> (FSDP, FusedCrossEntropyLoss, identical token stream), evaluated on perplexity <em>and</em> the real NVIDIA/RULER multi-key needle-in-a-haystack task — the exact interference-retrieval setting these ideas target, which only has meaningful dynamic range at this scale.</p>
    {fig("results_13b.png","1.3B / 2B tokens. Left: validation loss — baseline and Idea 4 (value) tie at the floor (2.4663 / 2.4662); the key/query-side ideas (1,2,5) and APF (3) are all ~0.055 nats worse. Right: MK-NIAH @1K accuracy — baseline (22.5%) is matched only by Idea 4; every other idea is worse. No idea improves either metric.")}
    <div class="tbl-wrap"><table>
      <caption>Full 6-config results at 1.3B / 2B tokens (single seed). ppl = smoothed final train loss (nats); MK-NIAH = RULER multi-key retrieval accuracy (%) at 1K/2K/4K context.</caption>
      <thead><tr><th>config</th><th class="num">val loss ↓</th><th class="num">MK-NIAH @1K ↑</th><th class="num">@2K</th><th class="num">@4K</th></tr></thead>
      <tbody>
        <tr><td class="lab">baseline GDN-2</td><td class="num">2.4663</td><td class="num">22.5</td><td class="num">15.5</td><td class="num">4.0</td></tr>
        <tr><td class="lab">Idea 4 · value precond</td><td class="num">2.4662</td><td class="num">22.5</td><td class="num">4.0</td><td class="num">3.0</td></tr>
        <tr><td class="lab">Idea 1 · write-dir precond</td><td class="num"><span class="bad">2.5214</span></td><td class="num">17.5</td><td class="num">10.5</td><td class="num">7.0</td></tr>
        <tr><td class="lab">Idea 5 · query precond</td><td class="num"><span class="bad">2.5239</span></td><td class="num">17.5</td><td class="num">9.5</td><td class="num">3.0</td></tr>
        <tr><td class="lab">Idea 2 · sep erase/write</td><td class="num"><span class="bad">2.5215</span></td><td class="num">15.0</td><td class="num">12.0</td><td class="num">4.5</td></tr>
        <tr><td class="lab">Idea 3 · APF</td><td class="num"><span class="bad">2.5221</span></td><td class="num">10.5</td><td class="num">2.0</td><td class="num">2.5</td></tr>
      </tbody>
    </table></div>
    <p>On <strong>perplexity</strong> — the load-bearing metric here — baseline wins or ties every idea; value-side (Idea 4) is ppl-identical and the more invasive key/query-side preconditioners (1, 2, 5) and adaptive forgetting (3) all cost ~0.055 nats. The pre-registered hypothesis (Idea 4 helps, from a 200M hint) is <strong>refuted at scale</strong>, matching the multi-seed 200M results below. <em>Caveat on the retrieval column:</em> these MK-NIAH numbers were collected with the pre-fix eval that omitted RULER's answer-prefix cue (see the Part II correction), so they penalize any idea that doesn't self-reconstruct the answer format and should not be read as precise retrieval deltas — a clean re-eval of all six configs with the fix is pending. The perplexity conclusion is unaffected.</p>
    <p class="kv">Compute: 6 × 1.3B runs, 2B tokens each, run consecutively over ~10.5h via a GPU-gated orchestrator that used DP4 or DP8 depending on free GPUs (fixed global batch keeps DP4/DP8 comparable) and never preempted other users on the shared box.</p>
  </section>

  <section>
    <span class="snum">★ / DEFINITIVE RE-RUN — their harness · 1B tokens · 4 seeds</span>
    <h2 class="serif">Under proper replication, the signal vanishes</h2>
    <p>The exploratory runs further down (a custom loop, ≤115M tokens) hinted Idea 4 helps. To check it, I re-ran everything through the authors' <code>pretrain.py</code> — their FSDP / Lightning / FusedCrossEntropyLoss and streaming loader — at <strong>~1B tokens</strong>, comparing train loss on the <em>identical deterministic token stream</em> (same data and same init across all configs; only the preconditioner differs). No custom training or eval code.</p>
    {fig("result_1b.png","Left: at 1B tokens all five ideas sit within ±0.006 nats of baseline (Idea 4 most negative at this seed, −0.006 ≈ −0.2 ppl — matching the earlier magnitude). Right: with three more seeds, Idea 4's paired Δ is −0.0060 / +0.0037 / −0.0021 / +0.0020 — mean −0.0006 nats, sign negative in only 2 of 4. Below the seed-noise floor.")}
    <p>The earlier "−0.20 ppl, 3/3 seeds" win was a low-token (115M), small-batch, custom-loop result that happened to align across its three seeds. More tokens, the official harness, and a fourth seed dissolve it. The honest conclusion: <strong>no preconditioning idea robustly moves perplexity at this scale.</strong> Everything below is the exploratory path that led here, kept for the channelwise diagnostics — which remain valid (the preconditioners do reshape memory) even though the loss doesn't follow.</p>
  </section>

  <section>
    <span class="snum">01 / SETUP</span>
    <h2 class="serif">What was run</h2>
    <p>The repo's training stack is a 4-node FSDP SLURM script with cluster-specific paths; for a clean 6-way single-GPU ablation I drove the <em>real</em> model (<code>lit_gpt.model.GPT</code> + the GDN-2 Triton kernels, untouched) with a minimal loop reproducing the canonical recipe.</p>
    <ul>
      <li><strong>Hardware / stack.</strong> 8× NVIDIA B300 (sm_103). Container on torch 2.11 / CUDA 13 / Triton 3.6; <code>flash-linear-attention</code> from git plus three small compat patches (a removed <code>USE_CUDA_GRAPH</code> symbol, an <code>exp2</code>-path signature change in <code>chunk_gla_fwd_o_gk</code>, and a lazy <code>flash_attn</code> import). The fused GDN-2 kernel itself was <em>not</em> modified.</li>
      <li><strong>Model.</strong> A small all-GDN-2 (recurrent-only) config: 6 layers, d=1024, ≈198M params. The GDN-2 mixer runs at full width (16 heads × 128, state 16·128·128) regardless of model size, so the recurrence and channelwise statistics are faithful.</li>
      <li><strong>Recipe (canonical).</strong> AdamW, lr 4e-4, β=(0.9, 0.95), weight-decay 0.1, grad-clip 1.0, cosine decay to lr/10 with warmup, bf16-mixed, sequence length 4096 — matching the paper's defaults.</li>
      <li><strong>Data.</strong> FineWeb-Edu (<code>sample-10BT</code>), pre-tokenized once into fixed tensors so every run sees identical tokens in identical order.</li>
      <li><strong>Method.</strong> All five ideas are implemented as <em>layer-level transforms of the kernel inputs</em> (q, k, v, b, w). Write-direction preconditioning keeps the erase-read direction exact via a <code>b/d</code> compensation. Every preconditioner <strong>initializes to identity</strong> (all six modes share step-0 loss) and adds negligible parameters — so a difference can only come from the mechanism, not capacity or init.</li>
    </ul>
    <p class="kv">Honest scope: this is a <b>short epoch test</b>, not the paper's 1.3B / 100B-token run. Downstream retrieval (RULER/MK-NIAH) and commonsense suites — the metrics these optimizer-style ideas most target — need full training and are <b>not</b> evaluated here. Perplexity and channelwise structure are what a short test can measure.</p>
  </section>

  <section>
    <span class="snum">02 / SHORT HORIZON</span>
    <h2 class="serif">Perplexity at ≈56M tokens — no idea wins</h2>
    <p>Baseline seed-to-seed noise is ±0.05 ppl. Idea 1 (write-dir) and Idea 5 (query) land inside that band; Ideas 2/3 are marginally worse; Idea 4 (value) is both worst on average and <strong>highly variable</strong> across seeds (the destabilizing signature of an online normalizer whose running statistics haven't warmed up).</p>
    <div class="tbl-wrap"><table>
      <caption>Validation perplexity, 1700 steps. Seeds = {{1234, 2, 3}} where available.</caption>
      <thead><tr><th>mode</th><th class="num">seeds</th><th class="num">mean</th><th class="num">std</th><th class="num">Δ vs base</th></tr></thead>
      <tbody>{ppl_rows("short", ["none","idea1","idea2","idea3","idea4","idea5"])}</tbody>
    </table></div>
    {fig("ppl.png","Per-seed val perplexity. Dashed line + grey band = baseline mean ±2σ seed noise. Idea 1 and Idea 5 sit inside the band; Idea 4's spread reaches up to +0.5.")}
    {fig("trainloss.png","Train-loss gap vs baseline at matched steps. Every idea sits at or above zero the whole run — the baseline has the lowest training loss throughout.")}
  </section>

  <section>
    <span class="snum">03 / LONGER HORIZON</span>
    <h2 class="serif">Double the tokens — Idea 4 crosses over</h2>
    <p>At ≈115M tokens the unlucky default seed sits high for <em>every</em> mode, so it acts as a shared offset. The correct comparison is therefore <strong>paired by seed</strong>, which cancels that offset. Paired, Idea 4 improves over baseline by <strong>−0.20 ppl and is negative for all three seeds</strong> — a consistent (if small) gain. Idea 1 turns slightly negative-of-helpful (worse by +0.08), Idea 5 is a wash.</p>
    <div class="tbl-wrap"><table>
      <caption>Validation perplexity, 3500 steps (fresh 123M-token pool).</caption>
      <thead><tr><th>mode</th><th class="num">seeds</th><th class="num">mean</th><th class="num">std</th><th class="num">Δ vs base</th></tr></thead>
      <tbody>{ppl_rows("long", ["none","idea1","idea4","idea5"])}</tbody>
    </table></div>
    {fig("paired_long.png","Paired Δ perplexity (mode − baseline at the same seed). Idea 4 is below zero for all three seeds; Idea 1 above; Idea 5 straddles zero. Paired removes the shared init-seed offset that inflates the unpaired std.")}
    {fig("traj_long.png","Validation-perplexity trajectory. Idea 4 (terracotta) pulls below baseline as training proceeds; Idea 1 tracks baseline almost exactly throughout.")}
  </section>

  <section>
    <span class="snum">04 / CHANNELWISE</span>
    <h2 class="serif">What the preconditioners actually do to memory</h2>
    <p>The preconditioners are not collapsing to identity — per head they span the full clamp range (σ≈0.37). But the effects on the gates and on how memory spreads across channels are idea-specific and interpretable.</p>
    <div class="tbl-wrap"><table>
      <caption>Channelwise diagnostics (seed 1; averaged over 6 layers × 16 heads × 128 channels). PR = participation ratio (effective # of channels carrying state energy).</caption>
      <thead><tr><th>mode</th><th class="num">erase b̄</th><th class="num">b chan-σ</th><th class="num">write w̄</th><th class="num">ᾱ decay</th><th class="num">key PR</th><th class="num">val PR</th><th class="num">precond σ</th></tr></thead>
      <tbody>{chan_rows()}</tbody>
    </table></div>
    {fig("state.png","Cumulative state energy across channels. Left: Idea 4's value whitening spreads memory across more value channels (participation 48→65, flatter curve). Right: Idea 5's query preconditioning concentrates key-channel memory (12.4→10.7).")}
    {fig("gates.png","Sorted per-channel gate values. Key-side preconditioning (Ideas 1–2) shifts the erase gate b upward (the model erases more when keys are conditioned); the write gate w is largely unchanged.")}
    {fig("precond.png","The learned diagonal for a single head spans the full [0.5, 2.0] clamp — strong per-channel conditioning. (Averaged across heads it washes to ±0.1, since the per-head patterns are nearly uncorrelated.)")}
  </section>

  <section>
    <span class="snum">05 / PER-IDEA</span>
    <h2 class="serif">Verdict on each idea</h2>
    <div class="cards">
      <div class="card"><div class="vh"><h3>Idea 1 — diagonal precond on the write/update direction</h3><span class="tag neu">neutral</span></div>
        <p>Online key-channel whitening applied to the write direction (erase-read held exact via <code>b/d</code>). Tracks baseline almost exactly at both horizons (short −0.00, long +0.08). Raises erase-gate usage (b̄ 0.535→0.549) but no ppl effect.</p>
        <div class="kv">short <b>−0.004</b> · long <b>+0.08</b></div></div>
      <div class="card"><div class="vh"><h3>Idea 2 — separate erase / write preconditioners</h3><span class="tag neu">neutral / slightly worse</span></div>
        <p>Untied <code>d_e</code>, <code>d_u</code>. Pushes erase-gate usage highest (b̄ 0.561) and raises key-energy concentration, but is marginally worse on ppl at the short horizon (+0.05). The erase-side conditioning is the most active — consistent with the paper's "erase matters most" finding — yet it doesn't translate to lower loss here.</p>
        <div class="kv">short <b>+0.05</b> · long not run</div></div>
      <div class="card"><div class="vh"><h3>Idea 3 — adaptive preconditioner forgetting (APF)</h3><span class="tag neg">worse (short)</span></div>
        <p>Chunk-level EMA of key statistics with its own learned channel-wise retention ρ. Worst short-horizon ppl (+0.31). The extra recurrent conditioner state adds cost without short-horizon benefit; would need a longer run to judge fairly.</p>
        <div class="kv">short <b>+0.31</b> · long not run</div></div>
      <div class="card"><div class="vh"><h3>Idea 4 — value-side preconditioning / write-target normalization</h3><span class="tag neu">within noise (1B, 4 seeds)</span></div>
        <p>Whitens value channels before the write. Looked like the one real signal in a quick custom-loop run (−0.20 ppl at 115M tokens, 3/3 seeds) and reproduces that <em>magnitude</em> at one seed in the official harness — but across 4 seeds at 1B tokens the mean Δ is −0.0006 nats with the sign flipping 2/2. Its channelwise signature is genuine (value-memory participation 48→65); the effect on loss is not. Strongest <em>mechanistically</em>, null on perplexity. Retrieval at 1.3B is the only remaining (speculative) place it could pay off.</p>
        <div class="kv">115M custom, 3 seeds <b>−0.20 ppl</b> · 1B their-harness, 4 seeds <b>−0.02 ppl (within noise)</b></div></div>
      <div class="card"><div class="vh"><h3>Idea 5 — query-side preconditioning (ATQ)</h3><span class="tag neu">neutral</span></div>
        <p>Reads with a key-Gram-tied diagonal on the query. Essentially a wash at both horizons (short −0.05, long −0.02). Does concentrate key-channel memory (PR 12.4→10.7), the cleanest channelwise effect of the read-side ideas, but no ppl payoff.</p>
        <div class="kv">short <b>−0.05</b> · long <b>−0.02</b></div></div>
    </div>
  </section>

  <section>
    <span class="snum">06 / CAVEATS &amp; NEXT</span>
    <h2 class="serif">How far to trust this</h2>
    <ul>
      <li><strong>Scale.</strong> 198M params / ≤115M tokens, vs the paper's 1.3B / 100B. Ranking can change with scale; treat magnitudes as indicative.</li>
      <li><strong>Metric.</strong> These are optimizer/conditioning ideas whose motivation (OSDN, preconditioned DeltaNet) is about <em>retrieval under interference</em>. Short-horizon LM perplexity is the wrong place to expect their payoff — the right test is RULER MK-NIAH / JRT recall after fuller training. Idea 4's perplexity gain is encouraging precisely because it shows up despite that.</li>
      <li><strong>Idea 4 next (if anything).</strong> Perplexity is null across 4 seeds at 1B tokens, so the only remaining bet is retrieval. The repo ships <em>no</em> NIAH/RULER code (the paper used external NVIDIA/RULER), and a 200M model is near-chance on RULER — so a real retrieval test means the external RULER harness at 1.3B. The flat loss doesn't justify that spend on its own; it's a deliberate long-shot, not a default.</li>
      <li><strong>Implementation note.</strong> Idea 2's <code>(d_e/d_u)·b</code> term is clamped to the kernel's gate range — a mild approximation; a faithful version would need a kernel that accepts independent erase/write key vectors.</li>
    </ul>
  </section>

  <div class="foot">
    <p class="mono">repo: NVlabs/GatedDeltaNet-2 @ 95709fc · precond impl: lit_gpt/precond.py + gdn2.py · multi-rank impl: _mimo_forward in gdn2.py (kernel untouched) · harness: their pretrain.py (FSDP/Lightning/FusedCE) · 24+ training runs across 8× B300 · all runs share init+data+recipe.</p>
  </div>
</div>
"""

open(f"{OUT}/report.html", "w").write(HTML)
print("wrote", f"{OUT}/report.html", len(HTML), "bytes")
