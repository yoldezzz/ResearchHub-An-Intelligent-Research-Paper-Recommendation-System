import numpy as np
from scipy import sparse

from researchhub.deep import LightGCN, normalized_graph


def communities():
    rng = np.random.default_rng(0)
    m = np.zeros((40, 60), np.float32)
    m[:20, :30] = rng.random((20, 30)) < 0.4
    m[20:, 30:] = rng.random((20, 30)) < 0.4
    return sparse.csr_matrix(m)


def test_graph_is_symmetric_and_normalised():
    g = normalized_graph(communities()).to_dense().numpy()
    assert np.allclose(g, g.T)
    assert np.linalg.eigvalsh(g).max() <= 1 + 1e-5


def test_lightgcn_finds_the_community_and_skips_seen():
    x = communities()
    recs = LightGCN(dim=8, epochs=30, batch=64, negatives=32).fit(x).recommend(np.arange(40), k=5)
    assert (recs[:20] < 30).mean() > 0.95 and (recs[20:] >= 30).mean() > 0.95
    assert not any(set(r) & set(x[u].indices) for u, r in enumerate(recs))
