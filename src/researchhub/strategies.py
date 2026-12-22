"""Advanced strategies built on top of the hybrid engine (assignment section 4)."""
from collections import Counter
from itertools import zip_longest

import numpy as np
from scipy import sparse
from scipy.stats import norm


# ------------------------------------------------------------------ 4.5 diversity
def mmr(relevance: np.ndarray, vectors: np.ndarray, k: int = 10, trade: float = 0.8) -> np.ndarray:
    """Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998).

    Picks papers one at a time: trade * relevance - (1 - trade) * similarity to the closest paper already chosen.
    relevance is rescaled to 0-1 so that both terms are comparable. trade = 1 keeps the original order.
    """
    span = relevance.max() - relevance.min()
    rel = (relevance - relevance.min()) / (span if span > 0 else 1)
    sim = vectors @ vectors.T
    chosen, closest = [], np.zeros(len(rel))
    free = np.ones(len(rel), bool)
    for _ in range(min(k, len(rel))):
        value = np.where(free, trade * rel - (1 - trade) * closest, -np.inf)
        i = int(value.argmax())
        chosen.append(i)
        free[i] = False
        closest = np.maximum(closest, sim[i])
    return np.array(chosen)


# ------------------------------------------------------------------ 4.4 cold start
def popular(popularity: np.ndarray, blocked=(), k: int = 10) -> np.ndarray:
    p = popularity.astype(float).copy()
    p[list(blocked)] = -1
    return np.argsort(-p, kind="stable")[:k]


def popular_in_topics(popularity, topic_of, topics, blocked=(), k: int = 10) -> np.ndarray:
    """Most saved papers of the chosen topics, taking one from each topic in turn."""
    blocked = set(map(int, blocked))
    queues = [[int(p) for p in np.flatnonzero(topic_of == t)[np.argsort(-popularity[topic_of == t], kind="stable")]
               if int(p) not in blocked] for t in topics]
    out = []
    while len(out) < k and any(queues):
        for q in queues:
            if q and len(out) < k:
                out.append(q.pop(0))
    return np.array(out)


def keep_places(ranked, candidates, topic_of, topics, places: int = 5, first=()):
    """Make every followed topic visible. `places` are shared between the followed topics (at least one each, the last followed
    first), and at most `places` papers are added for topics below their share. candidates: best first. first: papers to add in any case.
    Added papers take every second position from the third one. Returns the new list and the papers added."""
    first, keep = list(first), [int(p) for p in ranked]
    inside, size = {*keep, *first}, len(keep)
    count, share = Counter(int(topic_of[p]) for p in inside), -(-places // max(len(topics), 1))
    queues = [[int(p) for p in candidates[topic_of[candidates] == t] if int(p) not in inside][:max(share - count[t], 0)] for t in reversed(topics)]
    extra = first + [p for row in zip_longest(*queues) for p in row if p is not None][:min(places, size - len(first))]
    for _ in extra:            # leave out the lowest paper of another topic, else of the best represented followed topic
        others = [p for p in keep if topic_of[p] not in topics]
        left = Counter(topic_of[p] for p in keep)
        keep.remove(others[-1] if others else max(reversed(keep), key=lambda p: left[topic_of[p]]))
    for i, p in enumerate(extra):
        keep.insert(2 * i + 2, p)
    return np.array(keep, dtype=int), extra


# ------------------------------------------------------------------ 4.3 discovery
class TopicDiscovery:
    """Which unexplored topics fit a researcher? Combines who reads what with how close topics are."""

    def __init__(self, x: sparse.csr_matrix, topic_of: np.ndarray, centres: np.ndarray, text_weight: float = 0.7):
        n = len(centres)
        one_hot = sparse.csr_matrix((np.ones(len(topic_of), np.float32), (np.arange(len(topic_of)), topic_of)),
                                    (len(topic_of), n))
        reads = ((x @ one_hot).toarray() > 0).astype(np.float64)   # researcher x topic
        together = reads.T @ reads
        size = np.maximum(np.diag(together), 1)
        self.co_reading = together / np.sqrt(np.outer(size, size))
        self.text = centres @ centres.T
        for m in (self.co_reading, self.text):
            np.fill_diagonal(m, 0)
        self.readers, self.text_weight, self.topic_of, self.n = size, text_weight, topic_of, n

    def score(self, history, text_weight=None) -> np.ndarray:
        """Score of every topic; topics already read get -inf."""
        w = self.text_weight if text_weight is None else text_weight
        counts = np.bincount(self.topic_of[np.asarray(history)], minlength=self.n)
        strength = np.sqrt(counts) / np.sqrt(counts).sum()
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        s = (1 - w) * z(strength @ self.co_reading) + w * z(strength @ self.text)
        return np.where(counts > 0, -np.inf, s)


# ------------------------------------------------------------------ 4.2 trends
def topic_shares(order_key: np.ndarray, topic_of: np.ndarray, n_topics: int, bins: int = 40) -> np.ndarray:
    """(bins, topics) number of papers per topic in equal-sized slices of the arrival order."""
    slices = np.array_split(np.argsort(order_key, kind="stable"), bins)
    return np.array([np.bincount(topic_of[s], minlength=n_topics) for s in slices])


def momentum(counts: np.ndarray, recent: int = 4, before: int = 8) -> dict[str, np.ndarray]:
    """Growth of each topic: last `recent` slices against the `before` slices preceding them.

    Two-proportion z-test with Benjamini-Hochberg correction, so that noise in small topics is not
    presented as a trend.
    """
    a, b = counts[-recent:], counts[-recent - before:-recent]
    na, nb = a.sum(), b.sum()
    pa, pb = a.sum(0) / na, b.sum(0) / nb
    pool = (a.sum(0) + b.sum(0)) / (na + nb)
    z = (pa - pb) / np.sqrt(np.maximum(pool * (1 - pool), 1e-12) * (1 / na + 1 / nb))
    p = 2 * norm.sf(np.abs(z))
    order = np.argsort(p)
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(adjusted, 1)
    return {"recent": pa, "before": pb, "growth": (pa + 0.001) / (pb + 0.001), "z": z, "q": q}


def smooth(series: np.ndarray, alpha: float) -> np.ndarray:
    """Simple exponential smoothing; the forecast for every future slice is the last level."""
    level = series[0].astype(float)
    for v in series[1:]:
        level = alpha * v + (1 - alpha) * level
    return level
