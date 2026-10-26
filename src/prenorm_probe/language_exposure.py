"""Do embedding norms reflect how much each language was trained? (``prenorm-language-exposure``).

Uses the norms saved by ``prenorm-embeddings``, each model's tokenizer (no model is run) and the OPUS-100
test and validation sets: up to 4,000 English–X sentence pairs for each of 28 languages. For every model and
language it measures:

* **tokens per sentence relative to English**, on the same sentence pairs. The compute needed to read or
  generate a text is proportional to its number of tokens, so this is the relative compute per unit of
  content; it also reflects how much of the language the tokenizer was built from;
* **language-specific tokens**: tokens with at least 90% of their occurrences (over all 29 languages) in one
  language's text and at least 2 occurrences; their frequency within that language (per million tokens);
* the **rank correlation** between the norm of those tokens and the log of their frequency;
* the **norm gap**: the median norm (in units of the model's median norm) of a language's specific tokens with
  20–200 occurrences per million, minus the same for English, with a 95% bootstrap interval over tokens.

Writes ``embeddings/language_exposure.md``, figures ``embeddings/figures/language_*`` and
``embeddings/language_exposure.csv``.
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, resolve_path

OPUS_REPO = "Helsinki-NLP/opus-100"
OPUS_REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
LANGS = ("fr de es it pt nl pl ru uk tr vi id zh ja ko ar fa he th hi bn ta el ka am my km si").split()
NAMES = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
         "nl": "Dutch", "pl": "Polish", "ru": "Russian", "uk": "Ukrainian", "tr": "Turkish", "vi": "Vietnamese",
         "id": "Indonesian", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "fa": "Persian",
         "he": "Hebrew", "th": "Thai", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "el": "Greek", "ka": "Georgian",
         "am": "Amharic", "my": "Burmese", "km": "Khmer", "si": "Sinhala"}
BAND = (20.0, 200.0)       # occurrences per million tokens of the language
SPECIFIC = 0.9
MIN_BAND = 10

# Statements of the model cards on huggingface.co, read on 2026-10-26 (quoted in the page).
CARDS = {
    "GPT-2": ("English", "\"pretrained on a very large corpus of English data\""),
    "SmolLM2": ("English", "language tag: en"),
    "SmolLM3": ("6 main languages; Arabic, Chinese, Russian with fewer tokens",
                "\"6 natively supported (English, French, Spanish, German, Italian, and Portuguese)\"; \"also been "
                "trained on Arabic (standard), Chinese and Russian data, but has seen fewer tokens in these languages\""),
    "Qwen2.5": ("over 29 languages", "\"Multilingual support for over 29 languages, including Chinese, English, French, "
                "Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, and more\""),
    "Qwen3": ("119 languages", "\"pre-trained on 36 trillion tokens across 119 languages\""),
    "Qwen3.5": ("201 languages and dialects", "\"Expanded support to 201 languages and dialects\""),
    "Mistral": ("not stated", "no language statement"),
}
QWEN25_NAMED = {"zh", "en", "fr", "es", "pt", "de", "it", "ru", "ja", "ko", "vi", "th", "ar"}
SMOLLM3_TIERS = {"main": {"fr", "es", "de", "it", "pt"}, "fewer": {"ar", "zh", "ru"}}


MISALIGNED = 3.0      # a pair is dropped if its character-length ratio is this far from the language's median


def load_opus(stats: dict | None = None) -> dict[str, list[tuple[str, str]]]:
    """lang -> list of (English, X) sentence pairs from the OPUS-100 test and validation splits.

    Misaligned pairs are dropped: those whose ratio len(X) / len(English) (in characters) differs from the
    language's median ratio by more than a factor MISALIGNED (for example a whole document paired with one line).
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    pairs = {}
    for lang in LANGS:
        name = f"{lang}-en" if lang < "en" else f"en-{lang}"
        for split in ("test", "validation"):
            path = hf_hub_download(OPUS_REPO, f"{name}/{split}-00000-of-00001.parquet", repo_type="dataset",
                                   revision=OPUS_REVISION)
            for d in pd.read_parquet(path)["translation"]:
                pairs.setdefault(lang, []).append((d["en"], d[lang]))
    for lang, ps in pairs.items():
        ratio = np.array([max(len(x), 1) / max(len(e), 1) for e, x in ps])
        med = np.median(ratio)
        keep = (ratio <= MISALIGNED * med) & (ratio >= med / MISALIGNED)
        if stats is not None:
            stats[lang] = (len(ps), int((~keep).sum()))
        pairs[lang] = [p for p, k in zip(ps, keep) if k]
    return pairs


def _ranks_corr(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse_model(npz: Path, pairs: dict) -> dict:
    from transformers import AutoTokenizer

    from .load_models import read_lock

    with np.load(npz, allow_pickle=False) as z:
        mid = str(z["model_id"])
        norms = z["input_norms"].astype(float)
        tied = "output_norms" not in z.files
        pad = z["input_padding_norms"]
    rel = norms / np.median(norms)
    V = len(norms)
    tok = AutoTokenizer.from_pretrained(read_lock(resolve_path("models.lock.json"))["models"][mid]["snapshot_path"])
    tok.model_max_length = 10 ** 9

    def ids(texts):
        out = tok(texts, add_special_tokens=False)["input_ids"]
        flat = np.concatenate([np.asarray(x, dtype=np.int64) for x in out])
        return flat[flat < V]

    floor = (np.abs(norms - pad.mean()) < 0.005 * pad.mean()) if len(pad) and pad.mean() > 0 else np.zeros(V, bool)
    floor |= rel < 0.05
    counts, fertility, untrained_share = {}, {}, {}
    en_counts = np.zeros(V)
    for lang, ps in pairs.items():
        e, x = ids([p[0] for p in ps]), ids([p[1] for p in ps])
        fertility[lang] = len(x) / len(e)
        untrained_share[lang] = float(floor[x].mean())
        counts[lang] = np.bincount(x, minlength=V).astype(float)
        en_counts += np.bincount(e, minlength=V)
    counts["en"] = en_counts
    total = sum(counts.values())
    res = dict(model_id=mid, V=V, tied=tied, rel=rel, fertility=fertility, curves={}, rho={}, gap={}, gap_ci={}, n_band={},
               untrained_share=untrained_share, slopes={})
    rng = np.random.default_rng(0)
    band_tokens = {}
    for lang, c in counts.items():
        own = (c >= SPECIFIC * total) & (c >= 2)
        fpm = c / c.sum() * 1e6
        if own.sum() > 30:
            res["rho"][lang] = _ranks_corr(np.log(fpm[own]), rel[own])
        if own.sum() > 50:
            res["slopes"][lang] = float(np.polyfit(np.log10(fpm[own]), rel[own], 1)[0])
        edges = np.logspace(-0.5, 4.5, 21)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = own & (fpm >= lo) & (fpm < hi)
            if sel.sum() >= 8:
                xs.append(np.sqrt(lo * hi))
                ys.append(float(np.median(rel[sel])))
        res["curves"][lang] = (np.array(xs), np.array(ys))
        band_tokens[lang] = np.nonzero(own & (fpm >= BAND[0]) & (fpm < BAND[1]))[0]
    be = band_tokens["en"]
    for lang, b in band_tokens.items():
        res["n_band"][lang] = len(b)
        if lang == "en" or len(b) < MIN_BAND or len(be) < MIN_BAND:
            continue
        res["gap"][lang] = float(np.median(rel[b]) - np.median(rel[be]))
        boots = [np.median(rel[rng.choice(b, len(b))]) - np.median(rel[rng.choice(be, len(be))]) for _ in range(500)]
        res["gap_ci"][lang] = tuple(np.percentile(boots, [2.5, 97.5]))
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", type=Path, help="runs/*_embeddings directory (default: the latest)")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "embeddings")
    args = p.parse_args(argv)
    run = resolve_path(args.run) if args.run else Path(sorted(glob.glob(str(REPO_ROOT / "runs" / "*_embeddings_*")))[-1])
    dropped = {}
    pairs = load_opus(dropped)
    print(f"OPUS-100: {sum(len(v) for v in pairs.values()):,} sentence pairs in {len(pairs)} languages "
          f"({sum(d for _, d in dropped.values())} misaligned pairs dropped)", flush=True)
    results = []
    for f in sorted(run.glob("*.npz")):
        results.append(analyse_model(f, pairs))
        r = results[-1]
        print(f"[{r['model_id']}] median rank correlation {np.median(list(r['rho'].values())):+.2f}", flush=True)
    from .language_exposure_report import report

    report(results, run, args.out, pairs, dropped)
    with open(args.out / "language_exposure.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_id", "tied", "language", "tokens_vs_english", "rank_corr_norm_frequency", "norm_gap",
                    "gap_lo", "gap_hi", "n_band_tokens", "untrained_share_of_text"])
        for r in results:
            for lang in ["en", *LANGS]:
                ci = r["gap_ci"].get(lang, (np.nan, np.nan))
                w.writerow([r["model_id"], r["tied"], lang, f"{r['fertility'].get(lang, 1.0):.4g}",
                            f"{r['rho'].get(lang, np.nan):.4g}", f"{r['gap'].get(lang, np.nan):.4g}",
                            f"{ci[0]:.4g}", f"{ci[1]:.4g}", r["n_band"].get(lang, 0),
                            f"{r['untrained_share'].get(lang, 0.0):.4g}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
