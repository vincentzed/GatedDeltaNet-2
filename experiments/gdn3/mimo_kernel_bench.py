"""Multi-rank (MIMO) path: semantic-swap investigation result + honest benchmark.

Verdict from API inspection (fla 0.5.2):
  - fla.ops.gated_delta_product.chunk_gated_delta_product(num_householder=R) implements
    S <- (I - beta k k^T) diag(exp(g)) S + beta k v^T with SCALAR per-head beta [B,T*R,H]
    and SCALAR per-head decay g [B,T,H]. GDN2 requires CHANNELWISE erase b [B,T,H,K],
    write w [B,T,H,V], decay g [B,T,H,K] (chunk_gdn2 docstring: "b = w = beta recovers KDA").
    => direct swap CANNOT reproduce GDN2 semantics. No approximation allowed.
  - fla.ops.gdn2 has no num_householder / deltaproduct variant.

This script therefore measures where the R-times cost actually goes in the expansion
path (prep copies vs kernel at T*R) and benchmarks full-layer fwd+bwd for
R1 / R2 / R4 at the 1.3B mixer shape.
"""
import os, sys, time, json
import torch
import torch.nn.functional as F
from einops import rearrange

sys.path.insert(0, "/workspace/gdn2")
from lit_gpt.gdn2 import GatedDeltaNet2
from fla.ops.gdn2 import chunk_gdn2

DEV = "cuda"
torch.manual_seed(0)

HIDDEN = 2304  # gdn2_1.3B n_embd; mixer runs its fixed head layout internally


def make_layer(rank):
    m = GatedDeltaNet2(hidden_size=HIDDEN, rank=rank).to(DEV).to(torch.bfloat16)
    # keep fp32 master-ish bits as the model does (A_log/dt_bias stay as created)
    return m


def timeit(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def bench_layer(rank, B, T):
    m = make_layer(rank)
    x = torch.randn(B, T, HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)

    def step():
        o, _, _ = m(x, None, None, False)
        o.float().pow(2).mean().backward()
        x.grad = None
        for p in m.parameters():
            p.grad = None

    ms = timeit(step)
    del m
    torch.cuda.empty_cache()
    return ms


def prep_vs_kernel(rank, B, T):
    """Attribute R2/R4 forward time: projection+prep (python/copies) vs chunk_gdn2 at T*R."""
    m = make_layer(rank)
    x = torch.randn(B, T, HIDDEN, device=DEV, dtype=torch.bfloat16)
    R = rank
    H, Dk, Dv = m.num_heads, m.head_k_dim, m.head_v_dim
    from lit_gpt.precond import l2norm

    def prep():
        q = m.q_conv1d(x=m.q_proj(x), cache=None, output_final_state=False, cu_seqlens=None)[0]
        k = m.k_conv1d(x=m.k_proj(x), cache=None, output_final_state=False, cu_seqlens=None)[0]
        v = m.v_conv1d(x=m.v_proj(x), cache=None, output_final_state=False, cu_seqlens=None)[0]
        g = (-m.A_log.float().exp().repeat_interleave(Dk) * F.softplus(m.f_proj(x).float() + m.dt_bias))
        b = m.b_proj(x).sigmoid()
        w = m.w_proj(x).sigmoid()
        q = l2norm(rearrange(q, "b t (h d) -> b t h d", d=Dk))
        g = rearrange(g, "b t (h d) -> b t h d", d=Dk)
        k = l2norm(rearrange(k, "b t (r h d) -> b t r h d", r=R, d=Dk))
        k = k * m.rank_lambda.view(1, 1, R, H, 1).to(k.dtype)
        b = rearrange(b, "b t (r h d) -> b t r h d", r=R, d=Dk)
        v = rearrange(v, "b t (r h d) -> b t r h d", r=R, d=Dv)
        w = rearrange(w, "b t (r h d) -> b t r h d", r=R, d=Dv)
        gx = torch.zeros(B, T, R, H, Dk, device=DEV, dtype=torch.float32)
        gx[:, :, 0] = g
        qx = q.unsqueeze(2).expand(B, T, R, H, Dk).contiguous()
        s = lambda z: rearrange(z, "b t r h d -> b (t r) h d")
        return s(qx), s(k), s(v), s(gx), s(b), s(w)

    with torch.no_grad():
        args = prep()
        t_prep = timeit(lambda: prep())
        t_kernel = timeit(lambda: chunk_gdn2(
            q=args[0], k=args[1], v=args[2], g=args[3], b=args[4], w=args[5],
            A_log=m.A_log, dt_bias=m.dt_bias, initial_state=None,
            output_final_state=False, use_qk_l2norm_in_kernel=False,
            use_gate_in_kernel=False, cu_seqlens=None))
    del m
    torch.cuda.empty_cache()
    return t_prep, t_kernel


if __name__ == "__main__":
    B, T = int(sys.argv[1]) if len(sys.argv) > 1 else 4, 4096
    print(f"=== full-layer fwd+bwd, bf16, B={B} T={T}, hidden {HIDDEN} (1.3B mixer) ===", flush=True)
    res = {}
    for r in (1, 2, 4):
        res[r] = bench_layer(r, B, T)
        print(f"rank {r}: {res[r]:8.2f} ms/iter   ratio vs R1: {res[r]/res[1]:.3f}x", flush=True)
    print("=== forward attribution (no_grad): prep(copies+proj) vs chunk_gdn2@T*R ===", flush=True)
    for r in (2, 4):
        tp, tk = prep_vs_kernel(r, B, T)
        print(f"rank {r}: prep {tp:7.2f} ms | kernel {tk:7.2f} ms | prep share of fwd {tp/(tp+tk)*100:.1f}%", flush=True)
    json.dump({str(k): v for k, v in res.items()}, open("/work/out/mimo_bench_times.json", "w"))
