"""Figure 2 quantities of prenorm-contributions, from norms only."""

import numpy as np

from prenorm_probe.contributions import contributions, two_segments


def test_contributions_match_vectors():
    rng = np.random.default_rng(0)
    L, N, d = 3, 50, 16
    h = [rng.normal(size=(N, d))]
    sites, steps, blocks, a_all, m_all = [h[0]], [], [], [], []
    for _ in range(L):
        a, m = rng.normal(scale=0.5, size=(N, d)), rng.normal(scale=0.5, size=(N, d)) - 0.3 * h[-1]
        hh = h[-1] + a
        h.append(hh + m)
        sites += [hh, h[-1]]
        steps += [a, m]
        blocks.append(a + m)
        a_all.append(a)
        m_all.append(m)
    sites[-1:] = [h[-1]]                                   # pre_attn.0, pre_mlp.0, ..., pre_final
    norm = lambda v: np.linalg.norm(v, axis=-1)
    l2 = np.array([norm(s) for s in sites])
    c = contributions(l2, np.array([norm(s) ** 2 for s in steps]), np.array([norm(b) ** 2 for b in blocks]))
    cos = lambda u, x: (u * x).sum(-1) / (norm(u) * norm(x))
    for l in range(L):
        hl, hh = h[l], h[l] + a_all[l]
        assert np.allclose(c["rel_attn"][l], norm(a_all[l]) / norm(hl))
        assert np.allclose(c["rel_mlp"][l], norm(m_all[l]) / norm(hh))
        assert np.allclose(c["cos_attn"][l], cos(a_all[l], hl))
        assert np.allclose(c["cos_mlp"][l], cos(m_all[l], hh))
        assert np.allclose(c["cos_both"][l], cos(a_all[l] + m_all[l], hl))


def test_two_segments_finds_the_step():
    y = np.r_[np.full(7, 1.0), np.full(5, 3.0)] + np.random.default_rng(1).normal(scale=0.05, size=12)
    k, before, after = two_segments(y)
    assert k == 7 and abs(before - 1) < 0.1 and abs(after - 3) < 0.1
