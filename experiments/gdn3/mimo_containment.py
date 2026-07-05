import torch
from lit_gpt.model import GPT
from lit_gpt.config import Config
DEV="cuda"; torch.manual_seed(0)
cfg = Config.from_name("gdn2_small", gdn2_rank=2)
with torch.device(DEV): m = GPT(cfg)
m.apply(lambda mod: m._init_weights(mod, n_layer=cfg.n_layer)); m = m.bfloat16().eval()
# confirm lambda init is [1,0,...]
lam = [mod.rank_lambda.detach().clone() for mod in m.modules() if hasattr(mod,"rank_lambda")][0]
print("rank_lambda[:,0] (should be [1,0]):", lam[:,0].float().tolist())
x = torch.randint(0,32000,(1,512),device=DEV)
with torch.no_grad(): out_A = m(x).float()
# Now RANDOMIZE only the rank-1 (r=1) slices of k/v/b/w projections in every GDN2 layer.
# If lambda_1=0 makes rank-1 a true no-op, output must be unchanged.
import torch.nn as nn
from lit_gpt.gdn2 import GatedDeltaNet2
with torch.no_grad():
    for mod in m.modules():
        if isinstance(mod, GatedDeltaNet2):
            for proj, dim in [(mod.k_proj, mod.key_dim), (mod.v_proj, mod.value_dim),
                              (mod.b_proj, mod.key_dim), (mod.w_proj, mod.value_dim)]:
                # weight shape [rank*dim, hidden]; rank-1 slice = rows [dim:2*dim]
                proj.weight[dim:2*dim].normal_(0, 1.0)
    out_B = m(x).float()
rel = (out_A-out_B).abs().max() / out_A.abs().max().clamp_min(1e-6)
print(f"containment: randomizing rank-1 slice changed output by relerr {rel.item():.2e}  (want ~0 / bf16 noise)")
# and confirm activating rank-1 (lambda_1 large) DOES change output
with torch.no_grad():
    for mod in m.modules():
        if hasattr(mod,"rank_lambda"): mod.rank_lambda[1] = 3.0
    out_C = m(x).float()
rel2 = (out_A-out_C).abs().max() / out_A.abs().max().clamp_min(1e-6)
print(f"activation: setting lambda_1=3 changed output by relerr {rel2.item():.2e}  (want clearly >0)")
