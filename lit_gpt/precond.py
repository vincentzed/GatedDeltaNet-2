# Copyright (c) 2026.  GDN-3 preconditioning research probes.
#
# Implements 5 candidate "Gated DeltaNet-3" preconditioning ideas as LAYER-LEVEL
# transforms of the GDN-2 kernel inputs (q, k, v, b, w). Nothing in the fused
# Triton kernel is modified: autograd flows through these transforms into the
# kernel's existing (correct) gate-aware backward.
#
# GDN-2 recurrence (per token):
#     S_t = (I - k_t (b_t ⊙ k_t)^T) Diag(alpha_t) S_{t-1} + k_t (w_t ⊙ v_t)^T
#     o_t = S_t^T q_t
# So in the kernel:
#   * q_t            -> read direction               (idea 5: query precond p)
#   * k_t            -> WRITE direction (outer prod)  (idea 1/2/3: precond d / d_u)
#   * b_t ⊙ k_t      -> ERASE read direction          (idea 2: erase precond d_e)
#   * w_t ⊙ v_t      -> write content                 (idea 4: value precond c)
#
# Write-direction preconditioning k~ = d ⊙ k must keep the erase read e = b ⊙ k
# unchanged. Since the kernel computes the erase read as b_kernel ⊙ k_kernel, we
# pass k_kernel = d ⊙ k and compensate b_kernel = b / d  =>  b_kernel ⊙ k_kernel
# = b ⊙ k (erase read preserved) while the write direction is d ⊙ k. With d in a
# bounded range and b in [0,1], b/d stays inside the kernel's supported gate range.
#
# All preconditioners operate on per-head L2-normalized q/k (the kernel otherwise
# does this normalization internally); when a preconditioner is active the layer
# passes use_qk_l2norm_in_kernel=False and we normalize here so the precond
# composes on top of unit-norm keys/queries.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-head L2 normalization over the last (channel) dim."""
    return x * torch.rsqrt((x.float() * x.float()).sum(-1, keepdim=True) + eps).to(x.dtype)


class OnlineDiag(nn.Module):
    """Online diagonal preconditioner over channels of a per-head L2-normalized
    signal: d = scale * rsqrt(EMA[x^2]), renormalized to unit per-head mean and
    clamped. The EMA (a detached running 2nd moment, like BN running stats)
    realizes the "online Gram-style" diagonal whitening; ``scale`` is a learned
    per-channel gain. ``d`` amplifies low-energy key channels and shrinks
    high-energy ones, correcting over/under-conditioned coordinates."""

    def __init__(self, n_head: int, dim: int, momentum: float = 0.99,
                 clamp=(0.5, 2.0), eps: float = 1e-6):
        super().__init__()
        self.register_buffer("sqmean", torch.full((n_head, dim), 1.0 / dim))
        self.log_scale = nn.Parameter(torch.zeros(n_head, dim))
        self.momentum = momentum
        self.clamp = clamp
        self.eps = eps

    def forward(self, xnorm: torch.Tensor) -> torch.Tensor:  # xnorm [B,T,H,D]
        if self.training:
            with torch.no_grad():
                m = (xnorm.float() ** 2).mean(dim=(0, 1))  # [H,D]
                self.sqmean.mul_(self.momentum).add_(m, alpha=1.0 - self.momentum)
        d = torch.exp(self.log_scale) * torch.rsqrt(self.sqmean + self.eps)  # [H,D]
        d = d / d.mean(dim=-1, keepdim=True).clamp_min(self.eps)            # unit per-head mean
        d = d.clamp(self.clamp[0], self.clamp[1])
        return d[None, None].to(xnorm.dtype)  # [1,1,H,D]


class AdaptiveDiagAPF(nn.Module):
    """Idea 3: adaptive preconditioner forgetting. Maintains a preconditioner
    state with its OWN channel-wise retention gate rho^d (separate from the
    memory decay alpha). Implemented as a chunk-level EMA of the key 2nd moment
    with learned channel-wise rho; the exclusive (pre-chunk) EMA conditions the
    tokens of each chunk, so the conditioner refreshes as key statistics drift."""

    def __init__(self, n_head: int, dim: int, chunk: int = 64,
                 clamp=(0.5, 2.0), eps: float = 1e-6):
        super().__init__()
        self.rho_param = nn.Parameter(torch.zeros(n_head, dim))   # sigmoid -> rho^d
        self.log_scale = nn.Parameter(torch.zeros(n_head, dim))
        self.register_buffer("init_sq", torch.full((n_head, dim), 1.0 / dim))
        self.chunk = chunk
        self.clamp = clamp
        self.eps = eps

    def forward(self, xnorm: torch.Tensor) -> torch.Tensor:  # [B,T,H,D] -> [B,T,H,D]
        B, T, H, D = xnorm.shape
        C = self.chunk
        nC = (T + C - 1) // C
        pad = nC * C - T
        x2 = (xnorm.float() ** 2)
        if pad:
            x2 = F.pad(x2, (0, 0, 0, 0, 0, pad))
        x2 = x2.view(B, nC, C, H, D).mean(dim=2).detach()  # [B,nC,H,D] detached stats
        rho = torch.sigmoid(self.rho_param)[None]          # [1,H,D]
        scale = torch.exp(self.log_scale)[None]            # [1,H,D]
        ema = self.init_sq[None].expand(B, H, D).clone()   # [B,H,D]
        d_chunks = []
        for c in range(nC):
            d_c = scale * torch.rsqrt(ema + self.eps)       # exclusive conditioner
            d_chunks.append(d_c)
            ema = rho * ema + (1.0 - rho) * x2[:, c]
        d = torch.stack(d_chunks, dim=1)                    # [B,nC,H,D]
        d = d / d.mean(-1, keepdim=True).clamp_min(self.eps)
        d = d.clamp(self.clamp[0], self.clamp[1])
        d = d[:, :, None].expand(B, nC, C, H, D).reshape(B, nC * C, H, D)[:, :T]
        return d.to(xnorm.dtype)


class GDN3Precond(nn.Module):
    """Container selecting one of the 5 GDN-3 preconditioning ideas. Its
    ``transform`` takes the raw (post-conv) per-head q,k and the v,b,w tensors,
    performs the per-head L2-norm on q,k, applies the preconditioner, and returns
    (q,k,v,b,w) ready for the kernel with use_qk_l2norm_in_kernel=False.

    Modes:
      none    : pure L2-norm, no preconditioning (control for in-layer norm path)
      idea1   : online diagonal precond on the WRITE/update direction k
      idea2   : separate (untied) erase (d_e) and write (d_u) preconditioners
      idea2f  : faithful idea2 (combined-gate clamp lifted; kernel handles b>2 exactly)
      idea3   : adaptive preconditioner forgetting on the write direction
      idea4   : value-side preconditioning of the write target (w ⊙ v)
      idea5   : query-side preconditioning of the read (ATQ), tied to key Gram
    """

    def __init__(self, mode: str, n_head: int, head_k_dim: int, head_v_dim: int):
        super().__init__()
        self.mode = mode
        self.n_head = n_head
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        if mode == "idea1":
            self.d = OnlineDiag(n_head, head_k_dim)
        elif mode in ("idea2", "idea2f"):
            self.d_e = OnlineDiag(n_head, head_k_dim)
            self.d_u = OnlineDiag(n_head, head_k_dim)
        elif mode == "idea3":
            self.d = AdaptiveDiagAPF(n_head, head_k_dim)
        elif mode == "idea4":
            self.c = OnlineDiag(n_head, head_v_dim)
        elif mode == "idea5":
            # query precond derived from the SAME key-Gram diagonal (ATQ)
            self.p = OnlineDiag(n_head, head_k_dim)
        elif mode == "none":
            pass
        else:
            raise ValueError(f"unknown precond mode {mode}")
        self.last = {}  # diagnostics populated when collect_stats is set

    def _stat(self, name, t):
        if getattr(self, "collect_stats", False):
            self.last[name] = t.detach().float()

    def transform(self, q, k, v, b, w):
        # q,k: [B,T,H,Dk]  v,w: [B,T,H,Dv]  b: [B,T,H,Dk]
        qn = l2norm(q)
        kn = l2norm(k)
        mode = self.mode
        if mode == "none":
            return qn, kn, v, b, w
        if mode == "idea1":
            d = self.d(kn)                       # [1,1,H,Dk]
            self._stat("d", d)
            kk = d * kn
            bb = b / d                            # compensation: erase read stays b⊙kn
            return qn, kk, v, bb, w
        if mode in ("idea2", "idea2f"):
            d_e = self.d_e(kn)
            d_u = self.d_u(kn)
            self._stat("d_e", d_e); self._stat("d_u", d_u)
            kk = d_u * kn
            # erase read = d_e⊙b⊙kn ; write dir = d_u⊙kn (algebraically exact).
            # idea2  : clamp combined gate to [0,2] (kernel-erase-range convention).
            # idea2f : FAITHFUL — the kernel handles b>2 exactly (fp64 gradcheck
            #          confirmed, ratio 1.18x), so we lift the clamp to a value
            #          that never binds (d_e/d_u<=4, b<=1 => bb<=4 < 64).
            hi = 2.0 if mode == "idea2" else 64.0
            bb = ((d_e / d_u) * b).clamp(0.0, hi)
            return qn, kk, v, bb, w
        if mode == "idea3":
            d = self.d(kn)                        # [B,T,H,Dk] per-token adaptive
            self._stat("d", d)
            kk = d * kn
            bb = b / d
            return qn, kk, v, bb, w
        if mode == "idea4":
            c = self.c(_unit(v))                  # value-channel 2nd-moment whitening
            self._stat("c", c)
            vv = c * v                            # z = c⊙w⊙v (write-target normalization)
            return qn, kn, vv, b, w
        if mode == "idea5":
            p = self.p(kn)                        # tie to key-Gram diagonal
            self._stat("p", p)
            qq = p * qn                           # ATQ: read direction preconditioned
            return qq, kn, v, b, w
        raise ValueError(mode)


def _unit(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalize values per head (for value-side 2nd-moment estimation)."""
    return v * torch.rsqrt((v.float() ** 2).mean(-1, keepdim=True) + eps).to(v.dtype)
