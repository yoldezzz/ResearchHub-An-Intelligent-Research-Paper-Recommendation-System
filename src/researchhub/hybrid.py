"""Hybrid recommendation: candidate generation by several models, then score fusion."""
from dataclasses import dataclass

import numpy as np

from .models import Recommender


@dataclass
class Candidates:
    """Union of the best papers of every component, for a list of users.

    ids: (users, m) paper ids, padded with -1.
    z:   (users, m, components) scores standardised per user and component.
    """
    ids: np.ndarray
    z: np.ndarray
    names: list[str]

    def save(self, path):
        np.savez(path, ids=self.ids, z=self.z, names=np.array(self.names))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["ids"], f["z"], f["names"].tolist())


def collect(components: dict[str, Recommender], users: np.ndarray, n: int = 150, batch: int = 128) -> Candidates:
    """Each component proposes its n best unseen papers; every candidate gets every score."""
    users = np.asarray(users)
    seen_by = next(iter(components.values())).x
    m = n * len(components)
    ids = np.full((len(users), m), -1, np.int32)
    z = np.zeros((len(users), m, len(components)), np.float32)
    width = 1
    for start in range(0, len(users), batch):
        u = users[start:start + batch]
        seen = seen_by[u].tocoo()
        scores, chosen = [], np.zeros((len(u), seen_by.shape[1]), bool)
        for model in components.values():
            s = np.array(model.score(u), np.float32)
            # Scales differ (cosine, dot product, sums): compare "how far above this user's average"
            s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
            s[seen.row, seen.col] = -np.inf
            np.put_along_axis(chosen, np.argpartition(-s, n, axis=1)[:, :n], True, 1)
            scores.append(s)
        for r in range(len(u)):
            c = np.flatnonzero(chosen[r] & np.isfinite(scores[0][r]))
            ids[start + r, :len(c)] = c
            z[start + r, :len(c)] = np.stack([s[r, c] for s in scores], 1)
            width = max(width, len(c))
    return Candidates(ids[:, :width], z[:, :width], list(components))


def _top(ids, fused, k):
    fused = np.where(ids < 0, -np.inf, fused)
    top = np.argpartition(-fused, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(fused, top, 1), axis=1, kind="stable")
    return np.take_along_axis(ids, np.take_along_axis(top, order, 1), 1)


def fuse_scores(c: Candidates, weights: np.ndarray, k: int = 10) -> np.ndarray:
    """Weighted sum of standardised scores. weights: (components,) or (users, components)."""
    w = np.asarray(weights, np.float32)
    fused = c.z @ w if w.ndim == 1 else np.einsum("umc,uc->um", c.z, w)
    return _top(c.ids, fused, k)


def rank_table(c: Candidates) -> np.ndarray:
    """Rank (1 = best) of every candidate in each component."""
    z = np.where(c.ids[..., None] < 0, -np.inf, c.z)
    return (np.argsort(np.argsort(-z, axis=1, kind="stable"), axis=1, kind="stable") + 1).astype(np.float32)


def fuse_ranks(c: Candidates, ranks: np.ndarray, weights: np.ndarray, constant: float = 60, k: int = 10) -> np.ndarray:
    """Weighted reciprocal rank fusion (Cormack et al., SIGIR 2009)."""
    return _top(c.ids, (1 / (constant + ranks)) @ np.asarray(weights, np.float32), k)
