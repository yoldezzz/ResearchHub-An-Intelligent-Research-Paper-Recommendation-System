import numpy as np
import pytest
from scipy import sparse

from researchhub import models
from researchhub.metrics import ranking_metrics


def test_metrics_by_hand():
    rel = sparse.csr_matrix(np.array([[1, 0, 1, 0, 0], [0, 0, 0, 0, 1]], np.float32))
    m = ranking_metrics(np.array([[0, 1, 2], [0, 1, 2]]), rel, k=3)
    assert m["precision"] == pytest.approx([2 / 3, 0])
    assert m["recall"] == pytest.approx([1, 0])
    assert m["map"] == pytest.approx([(1 + 2 / 3) / 2, 0])
    assert m["mrr"] == pytest.approx([1, 0])
    assert m["ndcg"][0] == pytest.approx(1.5 / (1 + 1 / np.log2(3)))


def test_metrics_match_ranx():
    ranx = pytest.importorskip("ranx")
    rng = np.random.default_rng(1)
    rel = np.zeros((40, 60), np.float32)
    for r in rel:
        r[rng.choice(60, rng.integers(1, 20), replace=False)] = 1
    ranked = np.array([rng.permutation(60)[:10] for _ in rel])
    ours = ranking_metrics(ranked, sparse.csr_matrix(rel))
    qrels = ranx.Qrels({str(u): {str(i): 1 for i in np.flatnonzero(r)} for u, r in enumerate(rel)})
    run = ranx.Run({str(u): {str(i): float(10 - p) for p, i in enumerate(r)} for u, r in enumerate(ranked)})
    ref = ranx.evaluate(qrels, run, ["precision@10", "recall@10", "ndcg@10", "mrr@10"])
    for name, value in ref.items():
        assert ours[name.split("@")[0]].mean() == pytest.approx(value, abs=1e-6)


@pytest.fixture(scope="module")
def x():
    """Two communities of users with disjoint paper sets."""
    rng = np.random.default_rng(0)
    m = np.zeros((40, 60), np.float32)
    m[:20, :30] = rng.random((20, 30)) < 0.4
    m[20:, 30:] = rng.random((20, 30)) < 0.4
    return sparse.csr_matrix(m)


@pytest.mark.parametrize("model", [
    models.Popularity(), models.ItemKNN(10, 1), models.UserKNN(10, 1, idf=True),
    models.ImplicitALS(factors=4), models.ContentBased(sparse.eye(60, format="csr", dtype=np.float32)),
    models.EmbeddingContent(np.eye(60, dtype=np.float32)), models.EmbeddingContent(np.eye(60, dtype=np.float32), 3)],
    ids=lambda m: type(m).__name__)
def test_never_recommends_seen(model, x):
    recs = model.fit(x).recommend(np.arange(40), k=10)
    assert all(len(set(r)) == 10 for r in recs)
    assert not any(set(r) & set(x[u].indices) for u, r in enumerate(recs))


@pytest.mark.parametrize("model", [models.ItemKNN(10, 1), models.UserKNN(10, 1), models.ImplicitALS(factors=4)],
                         ids=lambda m: type(m).__name__)
def test_collaborative_models_find_the_community(model, x):
    recs = model.fit(x).recommend(np.arange(40), k=5)
    assert (recs[:20] < 30).mean() > 0.95 and (recs[20:] >= 30).mean() > 0.95


def test_als_batched_solver_matches_the_formula(x):
    m = models.ImplicitALS(factors=4, unobserved=0.1, reg=0.01)
    v = np.random.default_rng(3).normal(size=(60, 4)).astype(np.float32)
    got = m._solve(x, v)
    for u in range(40):
        i = x[u].indices
        a = 0.1 * v.T @ v + v[i].T @ v[i] + 0.01 * (len(i) + 0.1 * 60) * np.eye(4)
        assert got[u] == pytest.approx(np.linalg.solve(a, v[i].sum(0)), abs=1e-3)


def test_multi_interest_profile_keeps_a_minority_interest():
    """Three papers on topic A and one on topic B: a B paper must beat an unrelated one clearly."""
    e = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    x = sparse.csr_matrix(np.array([[1, 1, 1, 1, 0, 0]], np.float32))
    mean = models.EmbeddingContent(e, 1, center=False).fit(x).score(np.array([0]))[0]
    multi = models.EmbeddingContent(e, 2, center=False).fit(x).score(np.array([0]))[0]
    assert mean[4] > mean[5] and multi[4] == 0.5 and multi[4] > mean[4]
