"""Exploration (continued): MLP matrices vs MLP biases, and a shared direction across tokens.
Pythia-160m steps 0 and 128 (weights already downloaded by swap.py)."""
import sys
from pathlib import Path

import numpy as np
import torch
import transformers

from prenorm_probe.config import resolve_path
from prenorm_probe.data import load_corpus, tokenize_corpus
from prenorm_probe.training import CORPUS, locate, record
from prenorm_probe.training_report import analyse_checkpoint

work = Path(sys.argv[1])
dev = torch.device("mps")
tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
recs, _ = load_corpus(resolve_path(CORPUS))
samples = tokenize_corpus(recs[:64], tok, 512, False)


def load(r):
    return transformers.AutoModelForCausalLM.from_pretrained(work / r, dtype=torch.float32,
                                                             attn_implementation="eager").eval()


sd = {r: load(r).state_dict() for r in ("step0", "step128")}
SEL = {"MLP matrices": lambda k: ".mlp." in k and k.endswith("weight"),
       "MLP biases": lambda k: ".mlp." in k and k.endswith("bias"),
       "MLP out bias only": lambda k: k.endswith("mlp.dense_4h_to_h.bias"),
       "MLP in (h→4h) only": lambda k: ".mlp.dense_h_to_4h." in k,
       "MLP out (4h→h) only": lambda k: ".mlp.dense_4h_to_h." in k}


def shared_direction(model):
    """Per block input: cosine of each token with the mean direction over all tokens of all texts, and the norm of
    the mean vector relative to the median token norm."""
    loc = locate(model)
    states = []
    hs = [m.register_forward_pre_hook(lambda _m, a, k: states.append((a[0] if a else k["hidden_states"])[0, 1:].float()),
                                      with_kwargs=True) for m in list(loc["layers"]) + [loc["final"]]]
    X = None
    with torch.no_grad():
        for s in samples:
            states.clear()
            model(input_ids=torch.tensor([s.input_ids], device=dev), use_cache=False)
            S = torch.stack(states)                                   # [L+1, n, d]
            X = S if X is None else torch.cat([X, S], 1)
    for h in hs:
        h.remove()
    mu = X.mean(1, keepdim=True)                                       # [L+1, 1, d]
    u = X / X.norm(dim=-1, keepdim=True)
    cos = (u * (mu / mu.norm(dim=-1, keepdim=True))).sum(-1).median(1).values
    frac = (mu[:, 0].norm(dim=-1) / X.norm(dim=-1).median(1).values)
    return cos.cpu().numpy(), frac.cpu().numpy()


for base in ("step0", "step128"):
    m = load(base).to(dev)
    c, f = shared_direction(m)
    print(f"{base:>8}: median cos(x_t, mean direction) at t=0,2,6,10,12: {np.round(c[[0, 2, 6, 10, 12]], 2)}; "
          f"‖mean‖/median‖x‖: {np.round(f[[0, 2, 6, 10, 12]], 2)}")
    del m
for name, f in SEL.items():
    state = {k: (sd["step128"][k] if f(k) else v) for k, v in sd["step0"].items()}
    m = load("step0")
    m.load_state_dict(state)
    m.to(dev)
    arr, _ = record(m, locate(m), samples, dev)
    st = analyse_checkpoint(arr, {}, 100, dev)
    c, fr = shared_direction(m)
    print(f"step0 + {name:>20} of 128: γ {st['gamma']:+.2f}  share {st['share']:.2f}  growth ×{st['growth']:.2f}  "
          f"ΔAICc {st['rw']['aicc'] - st['exp3']['aicc']:+6.1f}  late mlp {st['parts_late'][1]:+.2f}  "
          f"cos(x, mean) t=10: {c[10]:.2f}", flush=True)
    del m
    torch.mps.empty_cache()
