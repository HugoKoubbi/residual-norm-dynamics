"""Group statistics and the position-matched shuffle of prenorm-prompts."""

import numpy as np

from prenorm_probe.prompts import concentration, group_means, group_medians, position_matched_shuffle


def test_group_statistics_match_direct_computation():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 7, 500)
    values = rng.normal(size=(3, 500))
    med, mean = group_medians(values, labels, 7), group_means(values, labels, 7)
    for g in range(7):
        seg = values[:, labels == g]
        assert np.allclose(med[:, g], np.median(seg, axis=1))
        assert np.allclose(mean[:, g], seg.mean(axis=1))


def test_concentration_is_variance_over_squared_mean():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 5, 400)
    l2 = rng.lognormal(2.0, 0.3, size=(2, 400))
    keep = (rng.random((2, 400)) > 0.1).astype(float)
    c = concentration(l2, keep, labels, 5)
    means = np.array([[l2[s, (labels == g) & (keep[s] > 0)].mean() for g in range(5)] for s in range(2)])
    for s in range(2):
        for g in range(5):
            x = l2[s, (labels == g) & (keep[s] > 0)]
            assert np.isclose(c["within"][s, g], x.var() / x.mean() ** 2)
        assert np.isclose(c["between"][s], means[s].var(ddof=1) / means[s].mean() ** 2)
    assert np.allclose(concentration(10 * l2, keep, labels, 5)["between"], c["between"])   # scale-free


def test_shuffle_keeps_each_prompt_positions():
    rng = np.random.default_rng(1)
    lengths = rng.integers(20, 80, 10)
    labels = np.repeat(np.arange(10), lengths)
    pos = np.concatenate([np.arange(1, n + 1) for n in lengths])
    out = position_matched_shuffle(labels, pos, rng)
    assert not np.array_equal(out, labels)
    for g in range(10):
        assert np.array_equal(np.sort(pos[out == g]), np.sort(pos[labels == g]))
