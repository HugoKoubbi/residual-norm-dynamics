"""Does the mean residual direction at the input of the final norm, read through the unembedding, rank tokens by their
frequency? Spearman over tokens seen >= 3 times in the 64 texts. Pythia-160m steps 0 and 128."""
import sys
from collections import Counter
from pathlib import Path
import numpy as np, torch, transformers
from prenorm_probe.config import resolve_path
from prenorm_probe.data import load_corpus, tokenize_corpus
from prenorm_probe.training import CORPUS, locate

def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

work = Path(sys.argv[1]); dev = torch.device("mps")
tok = transformers.AutoTokenizer.from_pretrained("EleutherAI/pythia-160m", revision="step143000")
recs, _ = load_corpus(resolve_path(CORPUS)); samples = tokenize_corpus(recs[:64], tok, 512, False)
cnt = Counter(t for s in samples for t in s.input_ids)
ids = np.array([t for t, c in cnt.items() if c >= 3]); freq = np.log([cnt[t] for t in ids])
print(f"{len(ids)} tokens seen >= 3 times")
for r in ("step0", "step128"):
    m = transformers.AutoModelForCausalLM.from_pretrained(work / r, dtype=torch.float32, attn_implementation="eager").eval().to(dev)
    loc = locate(m); S = []
    h = loc["final"].register_forward_pre_hook(lambda _m, a, k: S.append((a[0] if a else k["hidden_states"])[0, 1:].float()), with_kwargs=True)
    P = 0; n = 0
    with torch.no_grad():
        for s in samples:
            out = m(input_ids=torch.tensor([s.input_ids], device=dev), use_cache=False)
            P = P + out.logits[0, 1:].float().softmax(-1).sum(0); n += len(s.input_ids) - 1
        h.remove()
        xbar = torch.cat(S).mean(0)
        lg_mean = m.get_output_embeddings()(loc["final"](xbar[None]))[0].cpu().numpy()
    pbar = (P / n).cpu().numpy()
    print(f"{r:>8}: Spearman(logits of LN(x̄_L), log corpus frequency) = {spearman(lg_mean[ids], freq):+.2f};  "
          f"Spearman(mean predicted prob, log corpus frequency) = {spearman(np.log(pbar[ids]), freq):+.2f};  "
          f"Spearman(logits of LN(x̄_L), log mean predicted prob, all vocab) = {spearman(lg_mean, np.log(pbar)):+.2f}")
    del m; torch.mps.empty_cache()
