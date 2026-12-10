"""Shared (mean over tokens) part of each block's MLP and attention outputs, and its alignment with the residual's mean
direction. Pythia-160m, steps 0 and 128, plus step 0 with the step-128 MLP output matrices."""
import sys
from pathlib import Path
import numpy as np, torch, transformers
from prenorm_probe.config import resolve_path
from prenorm_probe.data import load_corpus, tokenize_corpus
from prenorm_probe.training import CORPUS, locate

work = Path(sys.argv[1]); dev = torch.device("mps")
tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
recs, _ = load_corpus(resolve_path(CORPUS)); samples = tokenize_corpus(recs[:64], tok, 512, False)
load = lambda r: transformers.AutoModelForCausalLM.from_pretrained(work / r, dtype=torch.float32, attn_implementation="eager").eval()

def stats(model):
    loc = locate(model); L = len(loc["layers"])
    X, A, M = [], [], []
    hs = [m.register_forward_pre_hook(lambda _m, a, k: X.append((a[0] if a else k["hidden_states"])[0, 1:].float()), with_kwargs=True) for m in loc["layers"]]
    hs += [m.register_forward_hook(lambda _m, _i, o: A.append((o[0] if isinstance(o, tuple) else o)[0, 1:].float())) for m in loc["attn"]]
    hs += [m.register_forward_hook(lambda _m, _i, o: M.append((o[0] if isinstance(o, tuple) else o)[0, 1:].float())) for m in loc["mlp"]]
    sx = sa = sm = None; n = 0; nm = []; na = []
    with torch.no_grad():
        for s in samples:
            X.clear(); A.clear(); M.clear()
            model(input_ids=torch.tensor([s.input_ids], device=dev), use_cache=False)
            x, a, m = torch.stack(X), torch.stack(A), torch.stack(M)            # [L, n, d]
            sx = x.sum(1) if sx is None else sx + x.sum(1); sa = a.sum(1) if sa is None else sa + a.sum(1)
            sm = m.sum(1) if sm is None else sm + m.sum(1); n += x.shape[1]
            nm.append(m.norm(dim=-1)); na.append(a.norm(dim=-1))
    for h in hs: h.remove()
    mx, ma, mm = sx / n, sa / n, sm / n
    nm, na = torch.cat(nm, 1).median(1).values, torch.cat(na, 1).median(1).values
    cos = lambda u, v: (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
    out = {"‖m̄‖/med‖m‖": (mm.norm(dim=-1) / nm), "cos(m̄, x̄)": cos(mm, mx), "‖ā‖/med‖a‖": (ma.norm(dim=-1) / na),
           "cos(ā, x̄)": cos(ma, mx), "cos(m̄_ℓ, m̄_ℓ-1)": torch.cat([torch.tensor([float('nan')], device=dev), cos(mm[1:], mm[:-1])]),
           "‖m̄‖ abs": mm.norm(dim=-1)}
    return {k: v.cpu().numpy() for k, v in out.items()}

sd128 = load("step128").state_dict()
for name in ("step0", "step128", "step0 + MLP out (4h→h) of 128"):
    m = load("step0" if name.startswith("step0") else "step128")
    if "+" in name:
        m.load_state_dict({k: (sd128[k] if ".mlp.dense_4h_to_h." in k else v) for k, v in m.state_dict().items()})
    st = stats(m.to(dev))
    print(f"== {name}  (blocks 0..11)")
    for k, v in st.items():
        print(f"   {k:>18}: {np.array2string(v, precision=2, max_line_width=200)}")
    del m; torch.mps.empty_cache()
