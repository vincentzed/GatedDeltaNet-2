"""MK-NIAH-1 eval for an arbitrary trained litgpt checkpoint (any model_name/precond).
Uses RULER's string_match_all. Reuses the N=200 MK-NIAH data (mk200_L*)."""
import sys, json, torch, argparse
from transformers import AutoTokenizer
from lit_gpt.model import GPT
from lit_gpt.config import Config
DEV = "cuda"


def sma(preds, refs):
    return sum([sum([1.0 if r.lower() in p.lower() else 0.0 for r in ref]) / len(ref)
                for p, ref in zip(preds, refs)]) / len(preds) * 100


@torch.no_grad()
def greedy(model, ids, gen, ctx):
    x = torch.tensor([ids[-ctx:]], device=DEV); out = []
    for _ in range(gen):
        with torch.autocast(DEV, dtype=torch.bfloat16):
            lg = model(x)
        nx = int(lg[0, -1].argmax()); out.append(nx)
        x = torch.cat([x, torch.tensor([[nx]], device=DEV)], 1)
        if x.size(1) > ctx:
            x = x[:, -ctx:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="gdn2_1.3B")
    ap.add_argument("--precond", default="none")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--no_decay", type=int, default=0)
    ap.add_argument("--rank", type=int, default=1)
    args = ap.parse_args()
    import os
    if args.no_decay:
        os.environ["GDN2_NO_DECAY"] = "1"
    tok = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama_v1.1")
    cfg = Config.from_name(args.model_name, precond_mode=args.precond, gdn2_rank=args.rank)
    with torch.device(DEV):
        model = GPT(cfg)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = sd["model"] if "model" in sd else sd
    miss, unexp = model.load_state_dict(sd, strict=False)
    model = model.bfloat16().eval()
    res = {}
    for L in [1024, 2048, 4096]:
        rows = [json.loads(x) for x in open(f"/work/ruler_data/mk200_L{L}/niah_multikey_1/validation.jsonl")][:args.n]
        # RULER feeds the answer_prefix (the answer cue) after the question before generating; must append it.
        preds = [tok.decode(greedy(model, tok(r["input"] + r.get("answer_prefix", ""))["input_ids"], args.gen, cfg.block_size)) for r in rows]
        refs = [r["outputs"] for r in rows]
        res[L] = sma(preds, refs)
    print(f"MKRES tag={args.tag} " + " ".join(f"L{L}={res[L]:.1f}" for L in [1024, 2048, 4096]) +
          f" (miss={len(miss)} unexp={len(unexp)})", flush=True)
    json.dump({"tag": args.tag, "mkniah": res}, open(f"/work/out/mk1b_{args.tag}.json", "w"))


if __name__ == "__main__":
    main()
