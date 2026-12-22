"""Explanations: fixed rules that turn measurable evidence into sentences.

Two kinds of reasons are kept apart, so that an explanation never overstates itself:
  model      evidence used by a component of the hybrid; ordered by its contribution to the score
  supporting true facts about the paper that the score does not use (topic, citation links)
"""
from dataclasses import dataclass, field

import numpy as np

from .engine import PEOPLE, PREFERENCE, TEXT, Engine, Recommendation, State

MIN_NEIGHBOURS = 2      # similar researchers who saved the paper
MIN_TOGETHER = 2        # researchers who saved both papers
MIN_SIMILARITY = 0.35   # centred embedding cosine; random pairs of papers are near 0
MIN_TERMS = 2


@dataclass
class Reason:
    rule: str
    kind: str             # "model" or "supporting"
    text: str
    strength: float       # contribution to the score, 0 for supporting reasons
    papers: list[int]     # saved papers used as evidence
    data: dict = field(default_factory=dict)   # the facts behind the sentence; the website words them for readers


def _short(title, n=90):
    return title if len(title) <= n else title[:n].rsplit(" ", 1)[0] + "..."


def _quote(engine, papers):
    return " and ".join(f'"{_short(engine.titles[p])}"' for p in papers)


def explain(engine: Engine, state: State, rec: Recommendation, supporting: bool = True) -> list[Reason]:
    p, h, parts, out = rec.paper, state.history, rec.parts, []

    n = int(engine.x[state.neighbours][:, [p]].sum()) if len(state.neighbours) else 0
    if n >= MIN_NEIGHBOURS and parts["user_knn"] > 0:
        out.append(Reason("similar_researchers", "model",
                          f"{n} of the {len(state.neighbours)} researchers most like you saved it.",
                          parts["user_knn"], [], {"count": n}))

    # Exact for matrix factorization: score = sum over saved papers of (their effect . this paper)
    effect = state.als_solver @ engine.als.item[p]
    top = [int(h[j]) for j in np.argsort(-effect)[:2] if effect[j] > 0.15 * max(effect.sum(), 1e-9)]
    if top and parts["als"] > 0:
        out.append(Reason("reading_pattern", "model",
                          f"Suggested because of {_quote(engine, top)} in your lists.",
                          parts["als"], top, {"titles": [engine.titles[t] for t in top]}))

    together = np.asarray(engine.by_paper[h] @ engine.by_paper[[p]].T.astype(np.float32).toarray()).ravel()
    j = int(np.argmax(together / np.sqrt(np.maximum(engine.popularity[h], 1))))
    if together[j] >= MIN_TOGETHER and parts["item_knn"] > 0:
        out.append(Reason("saved_together", "model",
                          f"{int(together[j])} researchers saved it together with {_quote(engine, [h[j]])}.",
                          parts["item_knn"], [int(h[j])], {"count": int(together[j]), "titles": [engine.titles[h[j]]]}))

    shared = state.profile.multiply(engine.features[p]).tocsr()
    terms = engine._readable(shared.indices[np.argsort(-shared.data)][:25], 4)
    if len(terms) >= MIN_TERMS and parts["tfidf"] > 0:
        closest = (engine.features[h] @ engine.features[p].T).toarray().ravel()
        out.append(Reason("shared_terms", "model", f"It shares key terms with your papers: {', '.join(terms)}.",
                          parts["tfidf"], [int(h[closest.argmax()])], {"words": terms}))

    sim = engine.emb[h] @ engine.emb[p]
    if sim.max() >= MIN_SIMILARITY and parts["minilm"] > 0:
        out.append(Reason("close_meaning", "model",
                          f"Its abstract is close in meaning to {_quote(engine, [h[sim.argmax()]])}.",
                          parts["minilm"], [int(h[sim.argmax()])], {"titles": [engine.titles[h[sim.argmax()]]]}))
    if engine.topic[p] in state.topics:
        out.append(Reason("chosen_topic", "model", f"You chose the topic {engine.topics[engine.topic[p]]['name']}.", PREFERENCE, [],
                          {"topic": engine.topics[engine.topic[p]]["name"]}))
    words = engine.shared_words(state.about, p) if state.about is not None else []
    if words:
        out.append(Reason("about_you", "model", f"It matches your keywords: {', '.join(words[:4])}.",
                          parts["preferences"] - PREFERENCE * (engine.topic[p] in state.topics), [], {"words": words[:4]}))
    out.sort(key=lambda r: -r.strength)

    if supporting:
        same = int((engine.topic[h] == engine.topic[p]).sum())
        name = engine.topics[engine.topic[p]]["name"]
        if same:
            out.append(Reason("topic", "supporting", f"Topic: {name}, like {same} of your {len(h)} papers.", 0, [], {"topic": name, "count": same}))
        elif (engine.field[h] == engine.field[p]).any():
            out.append(Reason("topic", "supporting",
                              f"Topic: {name}, new for you, in a field you already read.", 0, [], {"topic": name, "count": 0}))
        else:
            out.append(Reason("topic", "supporting", f"Topic: {name}, a field you have not explored yet.", 0, [], {"topic": name, "count": 0}))
        linked = np.intersect1d(engine.citations[p].indices, h)
        if len(linked):
            more = f" and {len(linked) - 1} more of your papers" if len(linked) > 1 else ""
            out.append(Reason("citation", "supporting",
                              f"A citation links it to {_quote(engine, linked[:1])}{more}.", 0, linked.tolist(), {"titles": [engine.titles[linked[0]]]}))
    return out


def explain_order(recs: list[Recommendation]) -> list[str]:
    """Why is each paper placed above the next one? Exact, because the score is a sum of parts."""
    lines = []
    for i, (a, b) in enumerate(zip(recs, recs[1:]), 1):
        gain = lambda names: sum(a.parts.get(c, 0) - b.parts.get(c, 0) for c in names)
        gap = a.score - b.score
        names = [("what similar researchers saved", gain(PEOPLE)), ("similarity of the text to your papers", gain(TEXT))]
        if gain(("preferences",)):
            names.append(("your chosen topics and keywords", gain(("preferences",))))
        if gain(("not_for_me",)):
            names.append(("distance from papers you refused", gain(("not_for_me",))))
        names.sort(key=lambda t: -t[1])
        (win, w), (other, o) = names[0], names[-1]
        if gap < 0.02 * abs(a.score):
            s = f"#{i} and #{i + 1} are almost tied ({a.score:.2f} vs {b.score:.2f})."
        elif o < 0:
            s = f"#{i} is above #{i + 1} because of {win} (+{w:.2f}), although it is weaker on {other} ({o:.2f})."
        else:
            s = f"#{i} is above #{i + 1} on {'both signals' if len(names) == 2 else 'every signal'}, mainly {win} (+{w:.2f}; {other}: +{o:.2f})."
        lines.append(s)
    return lines
