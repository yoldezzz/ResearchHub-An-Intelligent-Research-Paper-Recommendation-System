"""Top-K ranking metrics. Every function result is per user, so users can be compared pairwise.

Definitions (R = held-out papers of the user, hits counted in the top K):
  precision = hits / K            recall = hits / |R|
  ndcg      = DCG / ideal DCG, the ideal placing min(K, |R|) relevant papers first
  map       = mean of precision@rank over the hits, divided by min(K, |R|)
  mrr       = 1 / rank of the first hit, 0 if there is none in the top K
"""
import numpy as np
from scipy import sparse

METRICS = ("precision", "recall", "ndcg", "map", "mrr")


def ranking_metrics(ranked: np.ndarray, relevant: sparse.csr_matrix, k: int = 10) -> dict[str, np.ndarray]:
    """ranked: (users, >=k) paper ids, best first. relevant: (users, papers) binary matrix."""
    ranked = ranked[:, :k]
    n_users = ranked.shape[0]
    rows = np.repeat(np.arange(n_users), k)
    hit = np.asarray(relevant[rows, ranked.ravel()]).reshape(n_users, k) > 0
    n_rel = np.diff(relevant.indptr)
    if (n_rel == 0).any():
        raise ValueError("every evaluated user needs at least one relevant paper")
    ranks = np.arange(1, k + 1)
    gain = 1 / np.log2(ranks + 1)
    ideal = np.cumsum(gain)[np.minimum(n_rel, k) - 1]
    hits = hit.sum(1)
    precision_at_rank = np.cumsum(hit, 1) / ranks
    return {
        "precision": hits / k,
        "recall": hits / n_rel,
        "ndcg": (hit * gain).sum(1) / ideal,
        "map": (hit * precision_at_rank).sum(1) / np.minimum(n_rel, k),
        "mrr": np.where(hits > 0, 1 / (hit.argmax(1) + 1), 0.0),
    }
