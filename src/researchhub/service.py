"""One entry point for the application: every recommendation strategy, with its explanation."""
import json
import re
from itertools import zip_longest

import numpy as np

from . import config, strategies as st
from .engine import COMPONENTS, DISLIKE, TEXT, Engine
from .explain import explain, explain_order

DIVERSITY = 0.6        # chosen on validation: scripts/evaluate_strategies.py diversity
FOLLOWED_PLACES = (5, 2)  # papers out of ten from followed topics, while few papers are saved and later: evaluate_strategies.py places
ROLE_PLACES = 2        # papers out of ten that suit the occupation, while few papers are saved
FEW_SAVED = 12         # below: the first weight group of the hybrid
MAIN_SUBJECTS = 5       # most-read subjects shown on the Trending page, besides the followed ones
BEGINNERS = ("student", "curious")
ROLE_TEXT = {"overview": "An introduction or overview: a good place to start.",
             "newest": "One of the newest papers here, already saved by {saves} researchers."}
OVERVIEW = re.compile(r"\b(introduction|introductory|tutorial|survey|review|overview|primer|guide|handbook|beginner)", re.I)
RECENT_SLICES = 4      # out of 40: the newest tenth of the papers


class Recommender:
    def __init__(self, engine: Engine):
        self.e = engine
        self.discovery = st.TopicDiscovery(engine.x, engine.topic, np.load(config.PROCESSED / "topic_centres.npy"))
        self.trends = json.loads((config.ROOT / "reports" / "strategy_trends.json").read_text(encoding="utf-8"))
        order = np.argsort(engine.papers.citeulike_id.to_numpy(), kind="stable")
        self.recent = np.zeros(len(order), bool)
        self.recent[order[-len(order) * RECENT_SLICES // self.trends["slices"]:]] = True
        self.overview = np.array([bool(OVERVIEW.search(t)) and "peer review" not in t.lower() for t in engine.titles])
        self.links = np.diff(engine.citations.indptr)
        praised = json.loads((config.ROOT / "data" / "taxonomy" / "reader_picks.json").read_text(encoding="utf-8"))["picks"]
        self.praised = {int(p): group for p, group in praised.items()}      # praised with a tag in the dataset: scripts/reader_picks.py
        self.wanted = set()                                                 # liked or put on a watchlist by several people of the website

    # -------------------------------------------------------------- helpers
    def paper(self, p: int) -> dict:
        t = self.e.topics[self.e.topic[p]]
        return {"id": int(p), "title": self.e.titles[p], "topic": t["name"], "topic_id": t["topic"],
                "field": t["field_name"], "saves": int(self.e.popularity[p]), "citation_links": int(self.links[p]),
                "pick": self.praised.get(int(p)) or ("members" if int(p) in self.wanted else None)}

    def picks(self) -> list[int]:
        """Readers' picks: praised by a tag in the dataset, or wanted by several people of the website. They never change a score."""
        return sorted({*self.praised, *self.wanted})

    def _explained(self, state, papers):
        out = []
        for p in papers:
            r = self.e.detail(state, p)
            out.append({**self.paper(p), "score": round(r.score, 3),
                        "parts": {k: round(v, 3) for k, v in r.parts.items()},
                        "reasons": [{"rule": q.rule, "kind": q.kind, "text": q.text, "papers": q.papers, "data": q.data}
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
    def for_you(self, history, k=10, diverse=False, only_topics=(), hide_topics=(), exclude_user=None, dismissed=(), topics=(), about="", role=""):
        """Hybrid list, optionally diversified and filtered by the researcher.
        topics, about: declared preferences; they raise the score of matching papers a little.
        role: occupation; it chooses a few papers of the followed topics while few papers are saved."""
        s = self.e.prepare(history, exclude_user, dismissed, topics, about)
        ranked = self._full_ranking(s) if len(only_topics) or len(hide_topics) or s.preference is not None else self.e.ranking(s)
        ranked = self._allowed(ranked, only_topics, hide_topics)
        candidates = ranked
        if diverse and len(ranked) > k:
            top = ranked[:100]
            ranked = top[st.mmr(s.total[top], self.e.emb[top], k, DIVERSITY)]
        ranked = ranked[:k]
        extra, fit = [], []
        if len(topics) and not len(only_topics) and k >= 5:
            few = len(s.history) < FEW_SAVED
            if role and few:
                suits = (self.overview if role in BEGINNERS else self.recent) & np.isin(self.e.topic, list(topics))
                fit = [int(p) for p in candidates[suits[candidates]][:ROLE_PLACES]]
            ranked, extra = st.keep_places(ranked, candidates, self.e.topic, topics, FOLLOWED_PLACES[not few], first=[p for p in fit if p not in ranked])
        order = [] if diverse or extra else explain_order([self.e.detail(s, p) for p in ranked[:5]])
        rows = self._explained(s, ranked)
        for row in rows:
            if row["id"] in extra:          # say first why it is really here
                row["reasons"].sort(key=lambda r: r["rule"] != "chosen_topic")
            if row["id"] in fit:
                rule = "overview" if role in BEGINNERS else "newest"
                row["reasons"].insert(0, {"rule": rule, "kind": "model", "papers": [], "data": {"topic": row["topic"], "count": row["saves"], "words": []},
                                          "text": ROLE_TEXT[rule].format(**row)})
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
        if len(dismissed):
            score -= DISLIKE * e.closeness(dismissed, history)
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
            extra = [{"rule": "keywords", "kind": "model", "papers": [], "data": {"words": words[:4]}, "text": f"It matches your keywords: {', '.join(words[:4])}."}] if words else []
            if row["topic_id"] in topics:
                extra.append({"rule": "chosen_topic", "kind": "model", "papers": [], "data": {"topic": row["topic"]}, "text": f"You chose the topic {row['topic']}."})
            text_rules = [r for r in row["reasons"] if r["rule"] in ("shared_terms", "close_meaning") or r["kind"] == "supporting"]
            row["reasons"] = extra + text_rules
        return {"papers": out}

    def trending(self, history=(), k=10, exclude_user=None, dismissed=(), hide_topics=(), topics=()):
        """4.2: recent papers that readers save most, first in the person's own subjects, then in the
        subjects that are growing significantly, however far they are from the person's taste."""
        e, hidden = self.e, set(hide_topics)
        s = e.prepare(history, exclude_user, dismissed) if len(history) else None
        blocked = s.blocked.copy() if s else np.zeros(len(e.popularity), bool)
        blocked[np.asarray(dismissed, dtype=int)] = True
        read = np.bincount(e.topic[np.asarray(history, dtype=int)], minlength=len(e.topics))
        main = [int(t) for t in np.argsort(-read, kind="stable")[:MAIN_SUBJECTS] if read[t]]
        mine = [t for t in dict.fromkeys([*topics, *main]) if t not in hidden]
        rising = {t["topic"]: t for t in self.trends["rising"] if t["topic"] not in hidden}
        elsewhere = [t for t in rising if t not in mine and not read[t]]

        def newest(t, n):
            pool = np.flatnonzero(self.recent & (e.topic == t) & ~blocked)
            return [int(p) for p in pool[np.argsort(-e.popularity[pool], kind="stable")][:n]]

        yours = sorted((p for t in mine for p in newest(t, 2)), key=lambda p: -e.popularity[p])[:k // 2]
        # one paper per growing subject, fastest first, then a second one
        others = [p for group in zip_longest(*(newest(t, 2) for t in elsewhere)) for p in group if p is not None][:k - len(yours)]
        rows = self._explained(s, yours) if s else [{**self.paper(p), "reasons": []} for p in yours]
        rows += [{**self.paper(p), "reasons": []} for p in others]
        for i, row in enumerate(rows):
            name, row["yours"] = row["topic"], i < len(yours)
            new = {"rule": "newest", "kind": "model", "papers": [], "data": {"topic": name, "count": row["saves"]},
                   "text": f"Recently added in {name}, and already saved by {row['saves']} researchers."}
            grows = [{"rule": "trend", "kind": "model", "papers": [], "data": {"topic": name},
                      "text": f"{name} is attracting more and more readers."}] if row["topic_id"] in rising else []
            row["reasons"] = [*grows, new, *row["reasons"]]
        return {"topics": [rising[t] for t in elsewhere], "papers": rows}

    def trend_facts(self, topics=(), falling=False, n=5) -> dict:
        """Measured trends for the assistant: the given subjects, or the ones that changed most. Papers: the most saved among the newest."""
        known = {t["topic"]: {**t, "change": c} for c in ("rising", "falling") for t in self.trends[c]}
        if topics:
            chosen = sorted((known.get(t, {"topic": t, "name": self.e.topics[t]["name"], "change": "steady"}) for t in topics),
                            key=lambda t: (("falling", "rising", "steady") if falling else ("rising", "falling", "steady")).index(t["change"]))[:n + 1]
        else:
            chosen = sorted(self.trends["falling" if falling else "rising"], key=lambda t: t["growth"] if falling else -t["growth"])[:n]
            chosen = [known[t["topic"]] for t in chosen]
        pool = np.flatnonzero(self.recent & np.isin(self.e.topic, [t["topic"] for t in chosen]))
        papers = pool[np.argsort(-self.e.popularity[pool], kind="stable")][:n]
        return {"trends": [{"topic": t["topic"], "name": t["name"], "change": t["change"], "before": t.get("before_%"), "recent": t.get("recent_%"),
                            "forecast": t.get("forecast_%")} for t in chosen], "papers": [self.paper(p) for p in papers]}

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

    def cold_start(self, topics=(), k=10, dismissed=(), keywords="", hide_topics=(), role=""):
        """4.4: nothing saved yet. Popular papers, inside the chosen topics if there are any.
        Every second paper follows the keywords or, without keywords, the occupation:
        introductions and surveys for beginners, recent papers for the others."""
        e, topics = self.e, list(topics)[::-1]                            # the last chosen topic first, so that it is always visible
        allowed = ~np.isin(e.topic, list(hide_topics))
        allowed[np.asarray(dismissed, dtype=int)] = False

        keep = 1 - e.closeness(dismissed) if len(dismissed) else 1.0      # papers like the refused ones go down

        def best(value, ok, topics=topics):
            """Best papers of each topic in turn; without topics, best papers overall."""
            value = np.where(ok & allowed, value * keep, -1.0)
            ids = st.popular_in_topics(value, e.topic, topics, (), k) if len(topics) else st.popular(value, (), k)
            return [int(p) for p in ids if value[p] >= 0]

        where = "in {topic}, a topic you chose" if len(topics) else "in the whole library"
        popular = {p: "Saved by {saves} researchers, among the most saved " + where + "." for p in best(e.popularity, True)}
        query, match = e.match_text(keywords)
        half = (k + 1) // 2
        turned = topics[half:] + topics[:half]                            # with many topics, the second list starts where the first stops
        if match is not None:
            second = {p: f"It matches your keywords: {', '.join(e.shared_words(query, p)[:4])}." for p in best(match, match > 0, turned)}
        elif role in BEGINNERS:
            second = {p: ROLE_TEXT["overview"] for p in best(e.popularity, self.overview, turned)}
        elif role:
            second = {p: ROLE_TEXT["newest"] for p in best(e.popularity, self.recent, turned)}
        else:
            second = {}
        rows, reasons = [], {**popular, **second}
        rule = "about_you" if match is not None else "overview" if role in BEGINNERS else "newest"
        order = [p for pair in zip_longest(second, popular) for p in pair if p is not None]
        for p in list(dict.fromkeys(order))[:k]:
            row = self.paper(p)
            rows.append({**row, "reasons": [{"rule": rule if p in second else "popular", "kind": "model", "papers": [],
                                             "data": {"topic": row["topic"], "count": row["saves"], "words": e.shared_words(query, p)[:4] if match is not None else []},
                                             "text": reasons[p].format(**row)}]})
        return {"papers": rows}

    def most_connected(self, k=10, topic=None):
        """Most cited, within the limits of the dataset: the direction of a citation is unknown."""
        pool = np.arange(len(self.links)) if topic is None else np.flatnonzero(self.e.topic == topic)
        return {"papers": [self.paper(p) for p in pool[np.argsort(-self.links[pool], kind="stable")][:k]]}
