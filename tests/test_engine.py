"""Tests on the real processed data (skipped if it has not been built)."""
import re

import numpy as np
import pytest
from scipy import sparse

from researchhub import config
from researchhub.explain import explain, explain_order

pytestmark = pytest.mark.skipif(not (config.PROCESSED / "engine_eval.npz").exists(),
                                reason="run scripts/evaluate_explanations.py first")


@pytest.fixture(scope="module")
def engine():
    from researchhub.engine import Engine
    return Engine(sum(sparse.load_npz(config.PROCESSED / f"{n}.npz") for n in ("train", "val")), "eval")


@pytest.fixture(scope="module")
def cases(engine):
    out = []
    for u in (3, 77, 1200, 4000):
        s = engine.prepare(engine.x[u].indices, exclude_user=u)
        out.append((s, engine.recommend(s, 10)))
    return out


def test_scores_are_the_sum_of_their_parts_and_sorted(cases):
    for state, recs in cases:
        for r in recs:
            assert r.score == pytest.approx(sum(r.parts.values())) == pytest.approx(state.total[r.paper], abs=1e-4)
        assert [r.score for r in recs] == sorted((r.score for r in recs), reverse=True)


def test_saved_papers_and_other_editions_are_never_recommended(engine):
    work = engine.papers.groupby("work_id").paper_id.apply(list)
    first, second = work[work.map(len) == 2].iloc[0]
    state = engine.prepare([first, 10, 20])
    assert not {first, second, 10, 20} & set(engine.ranking(state).tolist())


def test_matrix_factorization_influence_is_exact(engine, cases):
    state, recs = cases[0]
    p = recs[0].paper
    user = state.als_solver.sum(0)
    assert (state.als_solver @ engine.als.item[p]).sum() == pytest.approx(float(user @ engine.als.item[p]), rel=1e-4)


def test_every_stated_fact_is_true(engine, cases):
    x = engine.x
    for state, recs in cases:
        for r in recs:
            reasons = explain(engine, state, r)
            assert any(q.kind == "model" for q in reasons)
            for q in reasons:
                assert set(q.papers) <= set(state.history.tolist())
                number = int((re.match(r"(\d+)", q.text) or [0, 0])[1])
                if q.rule == "similar_researchers":
                    assert number == x[state.neighbours].toarray()[:, r.paper].sum()
                elif q.rule == "saved_together":
                    assert number == (x[:, r.paper].multiply(x[:, q.papers[0]])).sum()
                elif q.rule == "shared_terms":
                    text = (engine.titles[r.paper] + " " + engine.papers.abstract[r.paper]).lower()
                    for term in q.text.split(": ")[1].rstrip(".").split(", "):
                        assert all(w in text for w in term.split())


def test_order_explanations(cases):
    _, recs = cases[0]
    lines = explain_order(recs[:5])
    assert len(lines) == 4 and all(l.startswith(f"#{i}") for i, l in enumerate(lines, 1))


def test_empty_history_is_refused(engine):
    with pytest.raises(ValueError):
        engine.prepare([])
