"""One entry point for the application: every recommendation strategy, with its explanation."""
import json
from itertools import zip_longest

import numpy as np

from . import config, strategies as st
from .engine import TEXT, COMPONENTS, Engine
from .explain import explain, explain_order

DIVERSITY = 0.6        # chosen on validation: scripts/evaluate_strategies.py diversity
FOLLOWED_PLACES = 2    # places kept for followed topics, so that following a new topic is always visible
RECENT_SLICES = 4      # out of 40: the newest tenth of the papers


class Recommender:
    def __init__(self, engine: Engine):
        self.e = engine
        self.discovery = st.TopicDiscovery(engine.x, engine.topic, np.load(config.PROCESSED / "topic_centres.npy"))
        self.trends = json.loads((config.ROOT / "reports" / "strategy_trends.json").read_text(encoding="utf-8"))
        order = np.argsort(engine.papers.citeulike_id.to_numpy(), kind="stable")
        self.recent = np.zeros(len(order), bool)
        self.recent[order[-len(order) * RECENT_SLICES // self.trends["slices"]:]] = True
        self.links = np.diff(engine.citations.indptr)

    # -------------------------------------------------------------- helpers
    def paper(self, p: int) -> dict:
        t = self.e.topics[self.e.topic[p]]
        return {"id": int(p), "title": self.e.titles[p], "topic": t["name"], "topic_id": t["topic"],
                "field": t["field_name"], "saves": int(self.e.popularity[p]), "citation_links": int(self.links[p])}

    def _explained(self, state, papers):
        out = []
        for p in papers:
            r = self.e.detail(state, p)
            out.append({**self.paper(p), "score": round(r.score, 3),
                        "parts": {k: round(v, 3) for k, v in r.parts.items()},
                        "reasons": [{"rule": q.rule, "kind": q.kind, "text": q.text, "papers": q.papers}
                                    for q in explain(self.e, state, r)]})
        return out

    def _allowed(self, papers, only_topics, hide_topics):
        t = self.e.topic[papers]
        ok = ~np.isin(t, list(hide_topics))
        return papers[ok & np.isin(t, list(only_topics))] if len(only_topics) else papers[ok]

    def _full_ranking(self, state):
        """All unseen papers; needed when a filter may remove every ordinary candidate."""
        r = np.argsort(-state.total, kind="stable")
        return r[~state.blocked[r]]

    # -------------------------------------------------------------- strategies
    def for_you(self, history, k=10, diverse=False, only_topics=(), hide_topics=(), exclude_user=None, dismissed=(), topics=(), about=""):
        """Hybrid list, optionally diversified and filtered by the researcher.
        topics, about: declared preferences; they raise the score of matching papers a little."""
        s = self.e.prepare(history, exclude_user, dismissed, topics, about)
        ranked = self._full_ranking(s) if len(only_topics) or len(hide_topics) or s.preference is not None else self.e.ranking(s)
        ranked = self._allowed(ranked, only_topics, hide_topics)
        candidates = ranked
        if diverse and len(ranked) > k:
            top = ranked[:100]
            ranked = top[st.mmr(s.total[top], self.e.emb[top], k, DIVERSITY)]
        ranked = ranked[:k]
        extra = []
        if len(topics) and not len(only_topics) and k >= 5:
            ranked, extra = st.keep_places(ranked, candidates, self.e.topic, topics, FOLLOWED_PLACES)
        order = [] if diverse else explain_order([self.e.detail(s, p) for p in ranked[:5]])
        rows = self._explained(s, ranked)
        for row in rows:
            if row["id"] in extra:          # say first why it is really here
                row["reasons"].sort(key=lambda r: r["rule"] != "chosen_topic")
        return {"papers": rows, "order": order}

    def by_interest(self, history=(), keywords="", topics=(), k=10, exclude_user=None, dismissed=(), hide_topics=()):
        """4.1: only what the text says. The researcher can add keywords and topics to the profile."""
        e, score = self.e, np.zeros(self.e.x.shape[1])
        blocked, state = np.zeros(len(score), bool), None
        if len(history):
            state = e.prepare(history, exclude_user, dismissed)
            w = np.array([state.weights[COMPONENTS.index(c)] or 0.05 for c in TEXT])
            score += (w / w.sum()) @ state.scores[[COMPONENTS.index(c) for c in TEXT]]
            blocked = state.blocked
        blocked = blocked | np.isin(e.topic, list(hide_topics))
        blocked[np.asarray(dismissed, dtype=int)] = True
        q, match = e.match_text(keywords)
        if match is not None:
            score += 2 * match / match.std()
        if len(topics):
            score += 2 * np.isin(e.topic, list(topics))
        if not len(history) and match is None and not len(topics):
            raise ValueError("give at least a history, known keywords or topics")
        ranked = np.argsort(-np.where(blocked, -np.inf, score), kind="stable")[:k]
        out = self._explained(state, ranked) if state else [{**self.paper(p), "reasons": []} for p in ranked]
        for row in out:
            words = e.shared_words(q, row["id"]) if match is not None else []
            extra = [{"rule": "keywords", "kind": "model", "papers": [], "text": f"It matches your keywords or background: {', '.join(words[:4])}."}] if words else []
            if row["topic_id"] in topics:
                extra.append({"rule": "chosen_topic", "kind": "model", "papers": [], "text": f"You chose the topic {row['topic']}."})
            text_rules = [r for r in row["reasons"] if r["rule"] in ("shared_terms", "close_meaning") or r["kind"] == "supporting"]
            row["reasons"] = extra + text_rules
        return {"papers": out}

    def trending(self, history=(), k=10, per_topic=3, exclude_user=None, dismissed=(), hide_topics=()):
        """4.2: newest papers of the topics that are growing significantly."""
        rising = self.trends["rising"]
        s = self.e.prepare(history, exclude_user, dismissed) if len(history) else None
        value = s.total if s else self.e.popularity.astype(float)
        blocked = (s.blocked if s else np.zeros(len(value), bool)) | np.isin(self.e.topic, list(hide_topics))
        blocked[np.asarray(dismissed, dtype=int)] = True
        picks = []
        for t in rising:
            pool = np.flatnonzero(self.recent & (self.e.topic == t["topic"]) & ~blocked)
            picks += [(int(p), t) for p in pool[np.argsort(-value[pool], kind="stable")][:per_topic]]
        picks = sorted(picks, key=lambda c: -value[c[0]])[:k]
        rows = self._explained(s, [p for p, _ in picks]) if s else [{**self.paper(p), "reasons": []} for p, _ in picks]
        for row, (_, t) in zip(rows, picks):
            row["reasons"].insert(0, {"rule": "trend", "kind": "model", "papers": [], "text":
                f"{t['name']} is attracting more and more readers."})
        return {"topics": rising, "papers": rows}

    def discover(self, history, n_topics=3, per_topic=3, exclude_user=None, dismissed=(), hide_topics=()):
        """4.3: topics the researcher does not read yet, and the best entry papers."""
        s = self.e.prepare(history, exclude_user, dismissed)
        score = self.discovery.score(s.history)
        score[list(hide_topics)] = -np.inf
        read = np.unique(self.e.topic[s.history])
        out = []
        for t in np.argsort(-score, kind="stable")[:n_topics]:
            if not np.isfinite(score[t]):
                break
            near = read[np.argmax(self.discovery.co_reading[read, t])]
            both = self._readers(near, t)
            pool = np.flatnonzero((self.e.topic == t) & ~s.blocked)
            best = pool[np.argsort(-s.total[pool], kind="stable")][:per_topic]
            info = self.e.topics[t]
            out.append({"topic": int(t), "name": info["name"], "field": info["field_name"], "words": info["words"][:6],
                        "why": f"{both} researchers who read {self.e.topics[near]['name']}, like you, also read {info['name']}.",
                        "papers": self._explained(s, best)})
        return {"topics": out}

    def _readers(self, a, b):
        has = lambda t: np.asarray(self.e.x[:, self.e.topic == t].sum(1)).ravel() > 0
        return int((has(a) & has(b)).sum())

    def compare(self, history, k=10, exclude_user=None, dismissed=()):
        """The three required approaches side by side, for the same person."""
        s = self.e.prepare(history, exclude_user, dismissed)
        parts = {"content": ("tfidf",), "collaborative": ("als",), "hybrid": COMPONENTS}
        out = {}
        for name, used in parts.items():
            w = s.weights if name == "hybrid" else np.isin(COMPONENTS, used).astype(float)
            value = np.where(s.blocked, -np.inf, w @ s.scores)   # declared preferences are left out: only the methods differ
            out[name] = [self.paper(p) for p in np.argsort(-value, kind="stable")[:k]]
        ids = {n: {p["id"] for p in rows} for n, rows in out.items()}
        return {"lists": out, "shared_content_collaborative": len(ids["content"] & ids["collaborative"]),
                "hybrid_from_content": len(ids["hybrid"] & ids["content"]),
                "hybrid_from_collaborative": len(ids["hybrid"] & ids["collaborative"])}

    def suggest_topics(self, text, n=6):
        """Topics whose papers best match a free description of the person."""
        _, match = self.e.match_text(text)
        if match is None:
            return []
        best = [np.sort(match[self.e.topic == t])[-20:].mean() for t in range(len(self.e.topics))]
        return [int(t) for t in np.argsort(best)[::-1][:n] if best[t] > 0.3 * max(best)]

    def cold_start(self, topics=(), k=10, dismissed=(), about="", hide_topics=()):
        """4.4: nothing saved yet. Popular papers, inside the chosen topics if there are any.
        With a background or keywords, every second paper is the best match of that text instead."""
        e = self.e
        ids = (st.popular_in_topics(e.popularity, e.topic, topics, dismissed, k) if len(topics)
               else st.popular(e.popularity, dismissed, k))
        ids = ids[~np.isin(e.topic[ids], list(hide_topics))]
        query, match = e.match_text(about)
        by_text = []
        if match is not None:
            ok = (match > 0) & (np.isin(e.topic, list(topics)) if len(topics) else ~np.isin(e.topic, list(hide_topics)))
            ok[np.asarray(dismissed, dtype=int)] = False
            by_text = [int(p) for p in np.argsort(-np.where(ok, match, -1), kind="stable")[:k] if ok[p]]
            mixed = [p for pair in zip_longest(by_text, map(int, ids)) for p in pair if p is not None]
            ids = list(dict.fromkeys(mixed))[:k]
        rows = []
        for p in ids:
            row = self.paper(p)
            if p in by_text:
                rows.append({**row, "reasons": [{"rule": "about_you", "kind": "model", "papers": [], "text":
                    f"It matches your keywords or background: {', '.join(e.shared_words(query, p)[:4])}."}]})
                continue
            where = f"in {row['topic']}, a topic you chose" if len(topics) else "in the whole library"
            rows.append({**row, "reasons": [{"rule": "popular", "kind": "model", "papers": [],
                                             "text": f"Saved by {row['saves']} researchers, among the most saved {where}."}]})
        return {"papers": rows}

    def most_connected(self, k=10, topic=None):
        """Most cited, within the limits of the dataset: the direction of a citation is unknown."""
        pool = np.arange(len(self.links)) if topic is None else np.flatnonzero(self.e.topic == topic)
        return {"papers": [self.paper(p) for p in pool[np.argsort(-self.links[pool], kind="stable")][:k]]}
