"""Exploration: which trained component turns the step-0 random walk into the step-128 exponential profile?
Pythia-160m, steps 0 and 128. Hybrids: one network's weights with one component group taken from the other."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import transformers

from prenorm_probe.data import load_corpus, tokenize_corpus
from prenorm_probe.config import resolve_path
from prenorm_probe.training import SUITES, CORPUS, download, locate, record
from prenorm_probe.training_report import analyse_checkpoint

work = Path(sys.argv[1])
suite = SUITES["pythia-160m"]
dev = torch.device("mps")
paths = {r: download(suite.repo, r, work / r)[0] for r in ("step0", "step128")}
tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
recs, _ = load_corpus(resolve_path(CORPUS))
samples = tokenize_corpus(recs[:64], tok, 512, False)


def load(r):
    return transformers.AutoModelForCausalLM.from_pretrained(paths[r], dtype=torch.float32,
                                                             attn_implementation="eager").eval()


sd = {r: load(r).state_dict() for r in paths}
GROUPS = {"attention": lambda k: ".attention." in k, "mlp": lambda k: ".mlp." in k,
          "layernorms": lambda k: "layernorm" in k or "layer_norm" in k, "embedding": lambda k: "embed_in" in k}

# relative change of each group, ‖W128 − W0‖ / ‖W0‖ (Frobenius over the group)
for g, f in GROUPS.items():
    keys = [k for k in sd["step0"] if f(k) and sd["step0"][k].dtype.is_floating_point and "bias" not in k]
    num = sum(float(((sd["step128"][k] - sd["step0"][k]) ** 2).sum()) for k in keys)
    den = sum(float((sd["step0"][k] ** 2).sum()) for k in keys)
    print(f"relative change {g:>10}: {np.sqrt(num / den):.3f}  ({len(keys)} weight tensors)")

runs = {"step0": ("step0", None), "step128": ("step128", None)}
for g in GROUPS:
    runs[f"step0 + {g} of 128"] = ("step0", g)
    runs[f"step128 + {g} of 0"] = ("step128", g)
rows = {}
for name, (base, g) in runs.items():
    other = "step128" if base == "step0" else "step0"
    state = {k: (sd[other][k] if g and GROUPS[g](k) else v) for k, v in sd[base].items()}
    m = load(base)
    m.load_state_dict(state)
    m.to(dev)
    arr, chk = record(m, locate(m), samples, dev)
    st = analyse_checkpoint(arr, {}, 200, dev)
    p = st["fit"]["point"]
    rows[name] = st
    print(f"{name:>28}: γ {st['gamma']:+.2f}  share {st['share']:.2f}  growth ×{st['growth']:.2f}  "
          f"λ1/λ2/λ3 {100*(np.exp(p['lam1'])-1):5.1f}/{100*(np.exp(p['lam2'])-1):5.1f}/{100*(np.exp(p['lam3'])-1):5.1f}%  "
          f"ΔAICc(rw−3ph) {st['rw']['aicc']-st['exp3']['aicc']:+6.1f}  ‖Δx‖ ×{st['update_ratio']:.2f}  "
          f"late: attn {st['parts_late'][0]:+.2f} mlp {st['parts_late'][1]:+.2f} orth {st['parts_late'][2]:+.2f}",
          flush=True)
    del m
    torch.mps.empty_cache()
json.dump({k: {"gamma": v["gamma"], "share": v["share"], "growth": v["growth"], "R": v["R"].tolist(),
               "parts_late": v["parts_late"].tolist()} for k, v in rows.items()},
          open(work / "swap_results.json", "w"), indent=1)
