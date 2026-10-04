"""Corpus preparation, tokenization, IDs, masks and batching.

Corpora are local UTF-8 JSONL files with one ``{"id": ..., "text": ...}``
record per line. Every model sees the same raw texts; each tokenizes them with
its own native tokenizer, ``add_special_tokens=False``, right truncation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import load_config, resolve_path

HEADING_RE = re.compile(r"^=+\s.*\s=+$")
FILTER_RULE = (
    "text.strip(); discard if empty; discard heading-only rows matching "
    r"^=+\s.*\s=+$ (WikiText section titles such as ' = = Title = = '); "
    "discard if len(stripped) < min_chars characters"
)
WIKITEXT_ATTRIBUTION = (
    "WikiText-2 (raw), Merity, Xiong, Bradbury and Socher, 'Pointer Sentinel Mixture Models' (2016), "
    "derived from Wikipedia; distributed under CC BY-SA. Hugging Face dataset Salesforce/wikitext."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_path_for(corpus_path: Path) -> Path:
    return corpus_path.with_suffix(".meta.json")


# ----------------------------------------------------------------------------
# Corpus files
# ----------------------------------------------------------------------------

def load_corpus(path: str | Path) -> tuple[list[dict], str]:
    """Read and validate a JSONL corpus. Returns (records, sha256)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus {path} not found. Run prenorm-prepare-data first.")
    records = []
    seen = set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if not isinstance(rec.get("id"), str) or not isinstance(rec.get("text"), str):
                raise ValueError(f"{path}:{line_no}: each record needs string 'id' and 'text'.")
            if rec["id"] in seen:
                raise ValueError(f"{path}:{line_no}: duplicate id {rec['id']!r}.")
            if not rec["text"]:
                raise ValueError(f"{path}:{line_no}: empty text.")
            seen.add(rec["id"])
            records.append(rec)
    return records, sha256_file(path)


def filter_rows(texts: list[str], min_chars: int) -> list[tuple[int, str]]:
    """Apply FILTER_RULE. Returns (source_index, stripped_text) pairs."""
    kept = []
    for idx, text in enumerate(texts):
        s = text.strip()
        if not s or HEADING_RE.match(s) or len(s) < min_chars:
            continue
        kept.append((idx, s))
    return kept


def select_rows(eligible: list[tuple[int, str]], n: int, seed: int) -> list[tuple[int, str]]:
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} rows pass the filter; {n} requested. Selection is not changed silently.")
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(eligible), size=n, replace=False)
    return sorted((eligible[i] for i in picks), key=lambda r: r[0])


def prepare_wikitext(cfg: dict, force: bool = False) -> Path:
    from datasets import load_dataset
    from huggingface_hub import HfApi

    c = cfg["corpus"]
    out = resolve_path(c["path"])
    meta_path = meta_path_for(out)
    if out.exists() and not force:
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            actual = sha256_file(out)
            if meta.get("sha256") != actual:
                raise RuntimeError(f"{out} exists but its hash does not match {meta_path}. Refusing to continue.")
            print(f"Corpus already prepared: {out} (sha256 {actual}). Use --force to rebuild.")
            return out
        raise RuntimeError(f"{out} exists without metadata; refusing to overwrite. Use --force.")

    info = HfApi().dataset_info(c["dataset"], revision=c["dataset_revision"])
    revision_sha = info.sha
    ds = load_dataset(c["dataset"], c["dataset_config"], split=c["split"], revision=revision_sha)
    texts = ds["text"]
    eligible = filter_rows(texts, int(c["min_chars"]))
    selected = select_rows(eligible, int(c["num_rows"]), int(c["selection_seed"]))

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for idx, text in selected:
            fh.write(json.dumps({"id": f"wikitext2-test-{idx:05d}", "text": text, "source_row": idx},
                                ensure_ascii=False) + "\n")
    meta = {
        "corpus_path": str(out.relative_to(resolve_path("."))) if out.is_relative_to(resolve_path(".")) else str(out),
        "sha256": sha256_file(out),
        "dataset": c["dataset"],
        "dataset_config": c["dataset_config"],
        "split": c["split"],
        "requested_revision": c["dataset_revision"],
        "resolved_revision": revision_sha,
        "dataset_fingerprint": getattr(ds, "_fingerprint", None),
        "source_rows_total": len(texts),
        "eligible_rows": len(eligible),
        "filter_rule": FILTER_RULE,
        "min_chars": int(c["min_chars"]),
        "selection": f"numpy.random.default_rng({int(c['selection_seed'])}).choice(n_eligible, "
                     f"size={int(c['num_rows'])}, replace=False), then sorted by source row index",
        "selected_source_rows": [idx for idx, _ in selected],
        "text_stored": "stripped text (leading/trailing whitespace removed), otherwise unchanged",
        "attribution": WIKITEXT_ATTRIBUTION,
        "note": "A small reproducible set of text excerpts, not 64 guaranteed independent documents.",
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {out} ({len(selected)} rows, sha256 {meta['sha256']}) and {meta_path}")
    return out


def main_prepare(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the corpus named by a configuration.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true", help="Rebuild an existing corpus file.")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if cfg["corpus"]["source"] == "local":
        path = resolve_path(cfg["corpus"]["path"])
        records, digest = load_corpus(path)
        print(f"Local corpus {path}: {len(records)} records, sha256 {digest}. Nothing to prepare.")
        return 0
    prepare_wikitext(cfg, force=args.force)
    return 0


# ----------------------------------------------------------------------------
# Tokenization and batching
# ----------------------------------------------------------------------------

@dataclass
class TokenizedSample:
    sample_index: int
    sample_id: str
    source_row: int | None
    input_ids: list[int]
    untruncated_length: int

    @property
    def length(self) -> int:
        return len(self.input_ids)


def tokenize_corpus(records: list[dict], tokenizer, max_length: int, add_special_tokens: bool = False) -> list[TokenizedSample]:
    out = []
    for i, rec in enumerate(records):
        full = tokenizer(rec["text"], add_special_tokens=add_special_tokens, truncation=False)["input_ids"]
        if not full:
            raise ValueError(f"Sample {rec['id']!r} tokenizes to zero tokens.")
        ids = full[:max_length]  # right truncation
        out.append(TokenizedSample(i, rec["id"], rec.get("source_row"), list(ids), len(full)))
    return out


def resolve_pad_token_id(tokenizer) -> tuple[int | None, str]:
    """Pad id for right padding, without resizing embeddings. Eligibility is mask-based anyway."""
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id), "tokenizer.pad_token_id"
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id), "eos_token_id reused for padding (no pad token defined)"
    return None, "no pad or eos token; batch_size must be 1"


@dataclass
class Batch:
    samples: list[TokenizedSample]
    input_ids: np.ndarray       # [B, T] int64
    attention_mask: np.ndarray  # [B, T] int64, 1 = real token
    is_special: np.ndarray      # [B, T] bool, from the final input ids


def make_batches(samples: list[TokenizedSample], batch_size: int, pad_id: int | None,
                 special_ids: set[int]) -> list[Batch]:
    batches = []
    for start in range(0, len(samples), batch_size):
        chunk = samples[start:start + batch_size]
        t = max(s.length for s in chunk)
        if pad_id is None and any(s.length != t for s in chunk):
            raise ValueError("Padding needed but the tokenizer has neither a pad nor an EOS token.")
        ids = np.full((len(chunk), t), pad_id if pad_id is not None else 0, dtype=np.int64)
        mask = np.zeros((len(chunk), t), dtype=np.int64)
        for r, s in enumerate(chunk):
            ids[r, :s.length] = s.input_ids
            mask[r, :s.length] = 1
        special = np.isin(ids, np.array(sorted(special_ids), dtype=np.int64)) if special_ids else np.zeros_like(ids, dtype=bool)
        batches.append(Batch(chunk, ids, mask, special))
    return batches
