import numpy as np
import pytest
from scipy import sparse

from researchhub import hybrid, models


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    x = sparse.csr_matrix((rng.random((30, 80)) < 0.15).astype(np.float32))
    parts = {"knn": models.ItemKNN(20, 1).fit(x),
             "content": models.EmbeddingContent(rng.normal(size=(80, 6)).astype(np.float32)).fit(x)}
    return x, parts, hybrid.collect(parts, np.arange(30), n=20, batch=7)


def test_candidates_are_unseen_and_unique(setup):
    x, _, c = setup
    for u, row in enumerate(c.ids):
        ids = row[row >= 0]
        assert len(set(ids)) == len(ids) >= 20
        assert not set(ids) & set(x[u].indices)


def test_all_weight_on_one_component_reproduces_it(setup):
    _, parts, c = setup
    expected = parts["content"].recommend(np.arange(30), 10)
    assert (hybrid.fuse_scores(c, [0, 1]) == expected).all()
    assert (hybrid.fuse_ranks(c, hybrid.rank_table(c), [0, 1]) == expected).all()


def test_per_user_weights(setup):
    _, _, c = setup
    w = np.tile([1.0, 0.0], (30, 1))
    w[5] = [0, 1]
    got = hybrid.fuse_scores(c, w)
    assert (got[4] == hybrid.fuse_scores(c, [1, 0])[4]).all()
    assert (got[5] == hybrid.fuse_scores(c, [0, 1])[5]).all()
