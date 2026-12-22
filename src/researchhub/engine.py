"""Serving engine: hybrid recommendations and explanations for ANY list of saved papers.

The evaluated models score researchers of the dataset. The application also needs people who
register later, so every component is recomputed from a history (a list of paper ids).
"""
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer

from . import config, models
from .topics import ACADEMIC

COMPONENTS = ("als", "user_knn", "item_knn", "tfidf", "minilm")
# True matches, but uninformative when shown to a reader
VAGUE = ACADEMIC | {"model", "models", "books", "system", "systems", "application", "applications", "theory", "world",
                    "document", "documents", "specification", "specifications", "description", "descriptions", "general",
                    "generalized", "missing", "techniques", "technique", "process", "processes", "information", "make",
                    "people", "way", "ways", "years", "good", "second", "understanding", "readers", "reader", "topics", "want",
                    "increasing", "importance", "interesting", "current", "useful", "usefulness", "additional", "order", "produce", "help", "main", "approach",
                    "approaches", "experimental", "results"}
# Score added to a paper in a chosen topic, or to the best match of the declared text (scripts/evaluate_strategies.py preferences)
PREFERENCE = 1.0
# Score removed from a paper that is very close to one marked "Not for me" (scripts/evaluate_strategies.py dislikes)
DISLIKE = 3.0
CLOSE = 0.35   # centred embedding cosine from which two papers count as similar
PEOPLE, TEXT = ("als", "user_knn", "item_knn"), ("tfidf", "minilm")


@dataclass
class Recommendation:
    paper: int
    score: float
    parts: dict[str, float]  # contribution of each component; they add up to the score


@dataclass
class State:
    """Everything computed for one history; explanations reuse it."""
    history: np.ndarray
    scores: np.ndarray                  # (components, papers), standardised
    weights: np.ndarray
    blocked: np.ndarray
    neighbours: np.ndarray
    als_solver: np.ndarray = field(repr=False, default=None)
    profile: sparse.csr_matrix = field(repr=False, default=None)
    topics: tuple = ()                  # declared by the person
    about: sparse.csr_matrix = field(repr=False, default=None)
    preference: np.ndarray = field(repr=False, default=None)
    dislike: np.ndarray = field(repr=False, default=None)     # score removed, 0 or more

    @property
    def total(self):
        hybrid = self.weights @ self.scores
        if self.preference is not None:
            hybrid = hybrid + self.preference
        return hybrid if self.dislike is None else hybrid - self.dislike


def _best(family, name):
    trials = json.loads((config.ROOT / "reports" / "tuning" / f"{family}.json").read_text())
    return max((t for t in trials if t["model"] == name), key=lambda t: t["val_ndcg@10"])["params"]


class Engine:
    def __init__(self, x: sparse.csr_matrix, cache_name: str | None = None):
        """x: known bookmarks. cache_name: keep the trained factors in data/processed under this name."""
        self.x = x.tocsr()
        self.papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
        self.titles = self.papers.title.tolist()
        self.work = self.papers.work_id.to_numpy()
        self.popularity = np.asarray(x.sum(0)).ravel().astype(int)

        self.als = models.ImplicitALS(**_best("als", "als"))
        path = config.PROCESSED / f"engine_{cache_name}.npz" if cache_name else None
        if path and path.exists() and int(np.load(path)["nnz"]) == x.nnz:
            self.als.item = np.load(path)["item"]
        else:
            self.als.fit(self.x)
            if path:
                np.savez(path, item=self.als.item, nnz=x.nnz)
        self.gram = self.als.unobserved * (self.als.item.T @ self.als.item).astype(np.float64)

        self.knn = _best("knn", "user_knn")
        self.idf = TfidfTransformer(norm=None).fit(self.x).idf_.astype(np.float32)
        self.x_idf = self.x.multiply(self.idf).tocsr().astype(np.float32)
        self.user_norm = np.sqrt(np.asarray(self.x_idf.multiply(self.x_idf).sum(1)).ravel())
        self.item_knn = models.ItemKNN(**_best("knn", "item_knn")).fit(self.x)
        self.by_paper = self.x.T.tocsr()

        p = _best("content", "content")
        self.features, self.vectorizer = models.tfidf_features(self.papers, ngrams=p["ngrams"])
        self.by_term = self.features.T.tocsr()
        self.terms = self.vectorizer.get_feature_names_out()
        p = _best("minilm", "minilm")
        self.emb = models.EmbeddingContent(np.load(config.PROCESSED / "emb_minilm.npy"), **p).emb
        self.interests = p["interests"]

        spec = json.loads((config.ROOT / "reports" / "tuning" / "hybrid_weights.json").read_text())["adaptive"]
        self.groups = spec["groups"][1:-1]
        self.group_weights = np.array([[w[c] for c in COMPONENTS] for w in spec["weights"]])

        tax = config.ROOT / "data" / "taxonomy"
        t = pd.read_csv(tax / "paper_topics.csv")
        self.topic, self.field = t.topic.to_numpy(), t.field.to_numpy()
        self.topics = json.loads((tax / "topics.json").read_text(encoding="utf-8"))
        self.citations = sparse.load_npz(config.PROCESSED / "citations.npz").tocsr()

    # ---------------------------------------------------------------- scoring
    def prepare(self, history, exclude_user: int | None = None, dismissed=(), topics=(), about="") -> State:
        """exclude_user: row of this person in the dataset, if any. dismissed: papers never to suggest.
        topics, about: what the person declared (chosen topics; keywords as text)."""
        h = np.unique(np.asarray(history, dtype=int))
        if len(h) == 0:
            raise ValueError("empty history: use a cold-start strategy")
        row = sparse.csr_matrix((np.ones(len(h), np.float32), (np.zeros(len(h), int), h)), (1, self.x.shape[1]))
        raw = np.empty((len(COMPONENTS), self.x.shape[1]), np.float32)

        v = self.als.item[h].astype(np.float64)
        a = self.gram + v.T @ v
        a.flat[::len(a) + 1] += self.als.reg * (len(h) + self.als.unobserved * self.x.shape[1])
        solver = np.linalg.solve(a, v.T).T          # row j: effect of saved paper j on the user vector
        raw[0] = self.als.item @ solver.sum(0).astype(np.float32)

        w = row.multiply(self.idf).tocsr()
        sim = np.asarray((self.x_idf @ w.T).todense()).ravel() / (
            self.user_norm * np.sqrt(w.multiply(w).sum()) + self.knn["shrink"] + 1e-9)
        if exclude_user is not None:
            sim[exclude_user] = 0
        near = np.argsort(-sim)[:self.knn["k"]]
        near = near[sim[near] > 0]
        raw[1] = np.asarray((sparse.csr_matrix(sim[near]) @ self.x[near]).todense()).ravel() if len(near) else 0

        raw[2] = (row @ self.item_knn.sim_t).toarray().ravel()
        profile = models.normalize(row @ self.features)
        raw[3] = (profile @ self.by_term).toarray().ravel()
        s = self.emb[h] @ self.emb.T
        n = min(self.interests, len(h))
        raw[4] = np.partition(s, len(h) - n, axis=0)[len(h) - n:].mean(0)

        z = (raw - raw.mean(1, keepdims=True)) / (raw.std(1, keepdims=True) + 1e-9)
        blocked = np.isin(self.work, self.work[h])  # saved papers and other editions of them
        blocked[np.asarray(dismissed, dtype=int)] = True
        state = State(h, z, self.group_weights[np.digitize(len(h), self.groups)], blocked, near, solver, profile)
        if len(dismissed):
            state.dislike = DISLIKE * self.closeness(dismissed, h)
        query, match = self.match_text(about)
        if len(topics) or match is not None:
            state.topics, state.about = tuple(topics), query
            state.preference = PREFERENCE * np.isin(self.topic, list(topics)) + (PREFERENCE * match if match is not None else 0)
        return state

    def closeness(self, dismissed, liked=()) -> np.ndarray:
        """From 0 to 1: how much closer each paper is to a dismissed paper than to every liked one."""
        near = (self.emb[np.asarray(dismissed, dtype=int)] @ self.emb.T).max(0)
        floor = np.maximum((self.emb[np.asarray(liked, dtype=int)] @ self.emb.T).max(0), CLOSE) if len(liked) else CLOSE
        return np.clip((near - floor) / (1 - CLOSE), 0, 1)

    def match_text(self, text: str):
        """Papers matching a free text, from 0 to 1. (None, None) if no useful word is known."""
        words = " ".join(w for w in re.findall(r"[^\W_]+(?:-[^\W_]+)*", text.lower()) if w not in VAGUE)
        query = self.vectorizer.transform([words])
        if not query.nnz:
            return None, None
        match = (query @ self.by_term).toarray().ravel()
        return query, match / match.max()

    def shared_words(self, query, paper: int) -> list[str]:
        words = [self.terms[i] for i in query.multiply(self.features[paper]).tocsr().indices]
        return [str(w) for w in words if not any(w != o and w in o.split() for o in words)]   # keep the phrase only

    def ranking(self, state: State, n: int = 150) -> np.ndarray:
        """Candidates proposed by the components, best hybrid score first."""
        z = np.where(state.blocked, -np.inf, state.scores)
        pool = np.unique(np.argpartition(-z, n, axis=1)[:, :n])
        pool = pool[~state.blocked[pool]]
        return pool[np.argsort(-state.total[pool], kind="stable")]

    def detail(self, state: State, paper: int) -> Recommendation:
        parts = state.weights * state.scores[:, paper]
        parts = dict(zip(COMPONENTS, map(float, parts)))
        if state.preference is not None:
            parts["preferences"] = float(state.preference[paper])
        if state.dislike is not None:
            parts["not_for_me"] = -float(state.dislike[paper])
        return Recommendation(int(paper), sum(parts.values()), parts)

    def recommend(self, state: State, k: int = 10) -> list[Recommendation]:
        return [self.detail(state, p) for p in self.ranking(state)[:k]]

    # ---------------------------------------------------------------- profile
    def interests_of(self, state: State, n: int = 5) -> dict:
        """Readable research profile: topics, fields and key terms of the saved papers."""
        t, c = np.unique(self.topic[state.history], return_counts=True)
        order = np.argsort(-c, kind="stable")[:n]
        weights = state.profile.toarray().ravel()
        return {"papers": len(state.history),
                "topics": [{"topic": int(t[i]), "name": self.topics[t[i]]["name"],
                            "field": self.topics[t[i]]["field_name"], "papers": int(c[i])} for i in order],
                "keywords": self._readable(np.argsort(-weights)[:60], 10)}

    def _readable(self, term_ids, n):
        """Drop words already covered by a chosen phrase or by their singular/plural form."""
        chosen = []
        stem = lambda w: {p[:-1] if p.endswith("s") else p for p in w.split()}
        for i in term_ids:
            if all(p in VAGUE for p in self.terms[i].split()):
                continue
            if not any(stem(self.terms[i]) & stem(c) for c in chosen):
                chosen.append(str(self.terms[i]))
            if len(chosen) == n:
                break
        return chosen
