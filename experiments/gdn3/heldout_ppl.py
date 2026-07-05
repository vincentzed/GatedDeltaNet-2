"""Matched held-out ppl: score checkpoints on IDENTICAL fixed blocks from
/work/data/fwe/sample/10BT (never matched by training's /work/data/fwe/*.parquet glob).
Usage: python heldout_ppl.py --ckpt X --rank R --tag T [--n_blocks 128]"""
import argparse, json, torch
from transformers import AutoTokenizer
from datasets import load_dataset
from lit_gpt.model import GPT
from lit_gpt.config import Config

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--rank", type=int, default=1)
ap.add_argument("--tag", required=True)
ap.add_argument("--n_blocks", type=int, default=128)
ap.add_argument("--block", type=int, default=4096)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama_v1.1")
ds = load_dataset("parquet", data_files="/work/data/fwe/sample/10BT/000_00000.parquet",
                  split="train", streaming=True)
ids = []
need = args.n_blocks * (args.block + 1)
for row in ds:  # deterministic: same docs in same order for every model
    ids.extend(tok(row["text"])["input_ids"])
    if len(ids) >= need:
        break
blocks = torch.tensor(ids[:need]).view(args.n_blocks, args.block + 1)

cfg = Config.from_name("gdn2_1.3B", gdn2_rank=args.rank)
with torch.device("cuda"):
    model = GPT(cfg)
sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
sd = sd.get("model", sd)
miss, unexp = model.load_state_dict(sd, strict=False)
model = model.bfloat16().eval()

tot, n = 0.0, 0
with torch.no_grad():
    for i in range(args.n_blocks):
        x = blocks[i, :-1][None].cuda()
        y = blocks[i, 1:][None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1))
        tot += loss.item(); n += 1
print(f"HELDOUT tag={args.tag} ppl_nats={tot/n:.4f} blocks={n} (miss={len(miss)} unexp={len(unexp)})", flush=True)
json.dump({"tag": args.tag, "heldout_nats": tot / n}, open(f"/work/out/heldout_{args.tag}.json", "w"))
