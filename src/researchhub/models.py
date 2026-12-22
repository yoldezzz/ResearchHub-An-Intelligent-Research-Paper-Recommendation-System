"""Core recommenders. All share fit(x) and score(users) -> dense (users, papers) array."""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


class Recommender:
    x: sparse.csr_matrix  # bookmarks used for fitting

    def fit(self, x: sparse.csr_matrix) -> "Recommender":
        self.x = x.tocsr()
        self._fit()
        return self

    def _fit(self):
        pass

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, users, k: int = 10, batch: int = 512) -> np.ndarray:
        """Top-k paper ids, best first. Papers already bookmarked are never returned."""
        users = np.asarray(users)
        out = np.empty((len(users), k), dtype=np.int64)
        for start in range(0, len(users), batch):
            u = users[start:start + batch]
            s = np.array(self.score(u), dtype=np.float32)
            seen = self.x[u].tocoo()
            s[seen.row, seen.col] = -np.inf
            top = np.argpartition(-s, k, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(s, top, 1), axis=1, kind="stable")
            out[start:start + batch] = np.take_along_axis(top, order, 1)
        return out


class Popularity(Recommender):
    """Non-personalised baseline: most bookmarked papers."""

    def _fit(self):
        self.pop = np.asarray(self.x.sum(0), dtype=np.float32).ravel()

    def score(self, users):
        return np.tile(self.pop, (len(users), 1))


def tfidf_features(papers, tags=None, tag_weight: float = 0.0, ngrams: int = 1, max_words: int = 400):
    """L2-normalised TF-IDF of title + abstract, optionally extended with weighted tags.

    max_words limits the few records whose "abstract" is a full article.
    """
    text = papers["title"] + " " + papers["abstract"].map(lambda a: " ".join(a.split()[:max_words]))
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.3,
                          ngram_range=(1, ngrams), token_pattern=r"(?u)\b[^\W\d][\w\-]+\b",
                          dtype=np.float32)
    f = vec.fit_transform(text)
    if tags is not None and tag_weight > 0:
        t = TfidfTransformer().fit_transform(tags).astype(np.float32)
        f = normalize(sparse.hstack([f, t * tag_weight], format="csr"))
    return f, vec


class ContentBased(Recommender):
    """User profile = sum of the feature vectors of bookmarked papers; ranking by cosine."""

    def __init__(self, features: sparse.csr_matrix):
        self.features = features

    def _fit(self):
        self.profiles = normalize(self.x @ self.features)
        self.by_term = self.features.T.tocsr()  # transposed once, not at every request

    def score(self, users):
        return (self.profiles[users] @ self.by_term).toarray()


class EmbeddingContent(Recommender):
    """Content-based filtering on dense paper embeddings.

    interests=1: the profile is the mean embedding of the researcher's papers.
    interests=n: a candidate is scored by its mean similarity to the n closest papers of the
    researcher, so someone with several unrelated interests is not reduced to one average.
    center: subtract the mean paper, because pretrained embeddings share a common direction
    that makes all papers look alike.
    """

    def __init__(self, embeddings: np.ndarray, interests: int = 1, center: bool = True):
        e = embeddings - embeddings.mean(0) if center else embeddings
        self.emb = normalize(e).astype(np.float32)
        self.interests = interests

    def _fit(self):
        self.profiles = normalize(self.x @ self.emb).astype(np.float32)

    def score(self, users):
        if self.interests == 1:
            return self.profiles[users] @ self.emb.T
        out = np.empty((len(users), len(self.emb)), np.float32)
        for row, u in enumerate(users):
            sim = self.emb[self.x.indices[self.x.indptr[u]:self.x.indptr[u + 1]]] @ self.emb.T
            n = min(self.interests, len(sim))
            out[row] = np.partition(sim, len(sim) - n, axis=0)[len(sim) - n:].mean(0)
        return out


def _top_k_rows(m: sparse.csr_matrix, k: int) -> sparse.csr_matrix:
    m = m.tocsr()
    keep = np.zeros(m.nnz, dtype=bool)
    for i in range(m.shape[0]):
        a, b = m.indptr[i], m.indptr[i + 1]
        if b - a <= k:
            keep[a:b] = True
        else:
            keep[a + np.argpartition(-m.data[a:b], k)[:k]] = True
    m.data = np.where(keep, m.data, 0)
    m.eliminate_zeros()
    return m


def _similarity(rows: sparse.csr_matrix, k: int, shrink: float) -> sparse.csr_matrix:
    """Shrunk cosine between rows. Shrinkage lowers similarities backed by few co-occurrences."""
    norms = np.sqrt(np.asarray(rows.multiply(rows).sum(1)).ravel())
    s = (rows @ rows.T).tocoo()
    s.data = s.data / (norms[s.row] * norms[s.col] + shrink)
    s.data[s.row == s.col] = 0
    return _top_k_rows(s.tocsr(), k).astype(np.float32)


class ItemKNN(Recommender):
    """'Papers bookmarked by the same researchers as your papers.'"""

    def __init__(self, k: int = 100, shrink: float = 10.0, idf: bool = False):
        self.k, self.shrink, self.idf = k, shrink, idf

    def _fit(self):
        # idf: a shared bookmark from a very active user says less about two papers
        w = TfidfTransformer(norm=None).fit_transform(self.x.T) if self.idf else self.x.T
        # row i: the papers that count paper i among their neighbours (transposed once, for speed)
        self.sim_t = _similarity(w.tocsr(), self.k, self.shrink).T.tocsr()

    def score(self, users):
        return (self.x[users] @ self.sim_t).toarray()


class UserKNN(Recommender):
    """'Papers bookmarked by researchers with a similar library.'"""

    def __init__(self, k: int = 100, shrink: float = 10.0, idf: bool = False):
        self.k, self.shrink, self.idf = k, shrink, idf

    def _fit(self):
        # idf: sharing a very popular paper says less about two users
        w = TfidfTransformer(norm=None).fit_transform(self.x) if self.idf else self.x
        self.sim = _similarity(w.tocsr(), self.k, self.shrink)

    def score(self, users):
        return (self.sim[users] @ self.x).toarray()


class ImplicitALS(Recommender):
    """Matrix factorization for implicit feedback by alternating least squares.

    Hu, Koren & Volinsky (ICDM 2008), with the unobserved weight and frequency-scaled
    regularisation of Rendle et al., "Revisiting the Performance of iALS" (RecSys 2022).
    """

    def __init__(self, factors=64, unobserved=0.1, reg=0.003, iterations=10, seed=42):
        self.factors, self.unobserved, self.reg = factors, unobserved, reg
        self.iterations, self.seed = iterations, seed

    def _solve(self, x: sparse.csr_matrix, fixed: np.ndarray) -> np.ndarray:
        """Exact ridge solution for every row of x, in batches of similar length.

        Each row needs (gram + ridge*I + V'V)^-1 V'1 with V its n x d observed factors.
        In the eigenbasis of gram the first two terms are a diagonal D, so by the Woodbury
        identity the solution is D^-1 V' (I + V D^-1 V')^-1 1: an n x n system instead of
        d x d, much cheaper because most rows have n << d.
        """
        d = self.factors
        eigval, basis = np.linalg.eigh(self.unobserved * (fixed.T @ fixed).astype(np.float64))
        eigval = np.maximum(eigval, 0)
        fixed = (fixed @ basis).astype(np.float32)
        out = np.zeros((x.shape[0], d), np.float32)
        lengths = np.diff(x.indptr)
        rows = np.flatnonzero(lengths)
        rows = rows[np.argsort(lengths[rows], kind="stable")]
        padded = np.vstack([fixed, np.zeros((1, d), np.float32)])  # last row is the padding

        def block(batch):
            n = lengths[batch]
            idx = np.full((len(batch), n.max()), len(fixed))
            idx[np.arange(n.max()) < n[:, None]] = np.concatenate(
                [x.indices[x.indptr[i]:x.indptr[i + 1]] for i in batch])
            v = padded[idx]
            ridge = self.reg * (n + self.unobserved * x.shape[1])
            vd = (v / (eigval + ridge[:, None])[:, None, :]).astype(np.float32)  # V D^-1
            a = vd @ v.transpose(0, 2, 1)
            a[:, range(n.max()), range(n.max())] += 1
            z = np.linalg.solve(a, np.ones((len(batch), n.max(), 1), np.float32))
            out[batch] = (z.transpose(0, 2, 1) @ vd)[:, 0]

        batches = [rows[i:i + 64] for i in range(0, len(rows), 64)]
        with threadpool_limits(1), ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            list(pool.map(block, batches))
        return (out @ basis.T).astype(np.float32)

    def _fit(self):
        rng = np.random.default_rng(self.seed)
        xt = self.x.T.tocsr()
        self.item = rng.normal(0, 0.1 / np.sqrt(self.factors), (self.x.shape[1], self.factors)).astype(np.float32)
        for _ in range(self.iterations):
            self.user = self._solve(self.x, self.item)
            self.item = self._solve(xt, self.user)

    def score(self, users):
        return self.user[users] @ self.item.T
