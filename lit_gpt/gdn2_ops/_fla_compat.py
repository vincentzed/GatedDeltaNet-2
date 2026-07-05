# Compatibility shim for newer flash-linear-attention releases.
#
# The vendored GDN-2 / KDA kernels call `chunk_gla_fwd_o_gk` with the kwargs
# `use_exp2=True` and `transpose_state_layout=...`. Newer fla (>=0.5.2) always
# uses exp2 internally (see fla PR #867 "Switch chunk paths to exp2") and renamed
# the state-layout flag to `state_v_first`. The repo always scales the gate
# cumsum by RCP_LN2, so exp2 is the correct path; this wrapper absorbs the
# now-redundant `use_exp2` kwarg and maps `transpose_state_layout`->`state_v_first`.
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk as _chunk_gla_fwd_o_gk


def chunk_gla_fwd_o_gk(*args, use_exp2: bool = True, transpose_state_layout: bool = False, **kwargs):
    if transpose_state_layout:
        kwargs["state_v_first"] = True
    return _chunk_gla_fwd_o_gk(*args, **kwargs)
