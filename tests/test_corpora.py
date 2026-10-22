"""Alternative corpora: length matching, word-boundary cuts and the corpus override of the configurations."""

import json

import numpy as np
import pytest

from prenorm_probe.config import REPO_ROOT, load_config
from prenorm_probe.corpora import CORPORA, apply_corpus, cut_at_whitespace, length_matched


def test_cut_at_whitespace():
    assert cut_at_whitespace("short", 10) == "short"
    assert cut_at_whitespace("alpha beta gamma", 12) == "alpha beta"           # never splits a word
    assert cut_at_whitespace("a" * 30, 10) == "a" * 10                         # no whitespace: hard cut


def test_length_matched_targets_and_no_overlap():
    docs = [f"doc{i} " + "word " * (5 + i % 7) for i in range(200)]
    targets = [40, 80, 120, 30]
    picked = length_matched(docs, np.ones(len(docs), dtype=bool), targets, " ", seed=0)
    assert len(picked) == len(targets)
    for (start, text), t in zip(picked, targets):
        assert 0.9 * t <= len(text) <= t and text.startswith(f"doc{start} ")
    # Texts never share a document: each starts at a distinct document and continues with the next ones.
    assert len({s for s, _ in picked}) == len(targets)
    assert picked == length_matched(docs, np.ones(len(docs), dtype=bool), targets, " ", seed=0)   # deterministic


def test_length_matched_refuses_when_out_of_text():
    with pytest.raises(ValueError):
        length_matched(["tiny"] * 3, np.ones(3, dtype=bool), [100], " ", seed=0)


def test_apply_corpus_override():
    cfg = load_config(REPO_ROOT / "configs" / "ref_gpt2.yaml")
    same, tag = apply_corpus(cfg, "wikitext")
    assert same is cfg and tag == ""
    if not (REPO_ROOT / CORPORA["code"][0]).exists():
        pytest.skip("alternative corpora not prepared")
    new, tag = apply_corpus(cfg, "code")
    assert tag == "code" and new["corpus"]["path"] == CORPORA["code"][0] and new["corpus"]["source"] == "local"
    assert cfg["corpus"]["path"] == "data/wikitext2_test_64.jsonl"                  # original untouched


@pytest.mark.parametrize("name", [k for k in CORPORA if k != "wikitext"])
def test_prepared_corpora_match_reference_lengths(name):
    path = REPO_ROOT / CORPORA[name][0]
    if not path.exists():
        pytest.skip("alternative corpora not prepared")
    ref = [json.loads(line)["text"] for line in open(REPO_ROOT / CORPORA["wikitext"][0])]
    texts = [json.loads(line)["text"] for line in open(path)]
    assert len(texts) == len(ref) == 64
    for t, r in zip(texts, ref):
        assert 0.9 * len(r) <= len(t) <= len(r)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    from prenorm_probe.data import sha256_file

    assert meta["sha256"] == sha256_file(path)
