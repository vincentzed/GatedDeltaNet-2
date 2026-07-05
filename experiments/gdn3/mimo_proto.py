"""Validate the multi-rank GDN2 via sub-token expansion, kernel untouched.
Core check: R=2 with rank-gate lambda=[1,0] must reproduce baseline rank-1 exactly
(baseline containment). Then check R=2 with lambda=[1,1] is finite & differs."""
import torch
from einops import rearrange
from lit_gpt.gdn2_ops.chunk_gdn2 import chunk_gdn2

DEV = "cuda"
torch.manual_seed(0)
B, T, H, Dk, Dv = 1, 128, 16, 128, 128


def l2n(x, eps=1e-6):
    return x * torch.rsqrt((x.float()**2).sum(-1, keepdim=True) + eps).to(x.dtype)


# ---- baseline rank-1 inputs (pre-normalized; use_qk_l2norm_in_kernel=False) ----
q = l2n(torch.randn(B, T, H, Dk, device=DEV, dtype=torch.bfloat16))
k1 = l2n(torch.randn(B, T, H, Dk, device=DEV, dtype=torch.bfloat16))
v1 = torch.randn(B, T, H, Dv, device=DEV, dtype=torch.bfloat16)
b1 = torch.rand(B, T, H, Dk, device=DEV, dtype=torch.bfloat16)      # erase gate [0,1]
w1 = torch.rand(B, T, H, Dv, device=DEV, dtype=torch.bfloat16)      # write gate [0,1]
g = -torch.rand(B, T, H, Dk, device=DEV, dtype=torch.float32) * 0.1  # log-decay <0

o_base, S_base = chunk_gdn2(q=q, k=k1, v=v1, g=g, b=b1, w=w1, A_log=None, dt_bias=None,
                            initial_state=None, output_final_state=True,
                            use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False)


def mimo(lams, k2, v2, b2, w2):
    """Expand token t -> R sub-tokens; decay only at r=0; read at r=R-1."""
    R = len(lams)
    # rank components stacked on a new axis: [B,T,R,H,D]
    kx = torch.stack([k1, k2], 2)                       # [B,T,2,H,Dk] (already l2-normed)
    vx = torch.stack([v1, v2], 2)
    bx = torch.stack([b1, b2], 2)
    wx = torch.stack([w1, w2], 2)
    lam = torch.tensor(lams, device=DEV, dtype=torch.bfloat16).view(1, 1, R, 1, 1)
    kx = kx * lam                                        # rank gate scales the (already-normed) key
    # decay only at r=0
    gx = torch.zeros(B, T, R, H, Dk, device=DEV, dtype=torch.float32)
    gx[:, :, 0] = g
    # query: same q_t at every sub-token (avoid zero-norm; we only read r=R-1)
    qx = q.unsqueeze(2).expand(B, T, R, H, Dk).contiguous()
    # interleave -> length T*R
    ke = rearrange(kx, "b t r h d -> b (t r) h d")
    ve = rearrange(vx, "b t r h d -> b (t r) h d")
    be = rearrange(bx, "b t r h d -> b (t r) h d")
    we = rearrange(wx, "b t r h d -> b (t r) h d")
    ge = rearrange(gx, "b t r h d -> b (t r) h d")
    qe = rearrange(qx, "b t r h d -> b (t r) h d")
    o_exp, S = chunk_gdn2(q=qe, k=ke, v=ve, g=ge, b=be, w=we, A_log=None, dt_bias=None,
                          initial_state=None, output_final_state=True,
                          use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False)
    o = rearrange(o_exp, "b (t r) h d -> b t r h d", r=R)[:, :, -1]  # read last sub-token
    return o, S


# random rank-2 component (should be ignored when lambda2=0)
k2 = l2n(torch.randn(B, T, H, Dk, device=DEV, dtype=torch.bfloat16))
v2 = torch.randn(B, T, H, Dv, device=DEV, dtype=torch.bfloat16)
b2 = torch.rand(B, T, H, Dk, device=DEV, dtype=torch.bfloat16)
w2 = torch.rand(B, T, H, Dv, device=DEV, dtype=torch.bfloat16)

o_c, S_c = mimo([1.0, 0.0], k2, v2, b2, w2)   # containment: should == baseline
o_a, S_a = mimo([1.0, 1.0], k2, v2, b2, w2)   # active rank-2: should differ, be finite


def relerr(a, b):
    return ((a.float()-b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)).item()

print(f"[containment lam=1,0] o relerr vs baseline = {relerr(o_c, o_base):.2e}  (want ~1e-2 bf16 noise)")
print(f"[containment lam=1,0] S relerr vs baseline = {relerr(S_c, S_base):.2e}")
print(f"[active     lam=1,1] o relerr vs baseline = {relerr(o_a, o_base):.2e}  (want clearly >0)")
print(f"[active     lam=1,1] o finite = {torch.isfinite(o_a).all().item()}  S finite = {torch.isfinite(S_a).all().item()}")
