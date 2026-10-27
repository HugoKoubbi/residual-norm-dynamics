"""First occurrences, sublayer jumps and the classes of prenorm-huge."""

import numpy as np

from prenorm_probe.huge import classify, first_occurrence, sublayer_jumps


def test_first_occurrence_within_each_text():
    ids = np.array([5, 7, 5, 7, 9, 5, 5, 9])
    text = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    assert first_occurrence(ids, text).tolist() == [True, True, False, False, True, True, False, True]


def test_sublayer_jumps_attribute_mlp_and_attention():
    # sites: pre_attn.0, pre_mlp.0, pre_attn.1, pre_mlp.1, pre_final (L = 2)
    lr = np.log(np.array([[1.0, 1.0], [1.5, 1.0], [150.0, 4.0], [150.0, 40.0], [100.0, 40.0]]))
    j = sublayer_jumps(lr)
    assert np.allclose(j["mlp"], [100.0, 4.0])                 # MLP of block 0 for both tokens
    assert np.allclose(j["attn"], [1.5, 10.0])                 # attention of block 0, then of block 1
    assert j["by_mlp"].tolist() == [True, False] and j["block"].tolist() == [0, 1]


def test_classes_split_by_duration_and_position():
    # L = 4: middle block inputs are 1..3
    r = np.ones((5, 5))
    r[1:4, 0] = 50          # first token, huge at 3/3 middle layers -> persistent
    r[2:4, 1] = 50          # later token, 2/3 -> persistent
    r[1, 2] = 50            # first token, 1/3 -> transient
    r[3, 3] = 50            # later token, 1/3 -> transient
    r[4, 4] = 50            # huge only at the last block input: not a middle layer -> ordinary
    pos = np.array([0, 3, 0, 7, 9])
    assert classify(r, pos).tolist() == [1, 2, 3, 4, 0]
