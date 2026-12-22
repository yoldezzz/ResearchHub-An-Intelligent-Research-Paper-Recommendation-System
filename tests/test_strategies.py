import numpy as np
import pytest
from scipy import sparse

from researchhub import config, strategies as st

real = pytest.mark.skipif(not (config.PROCESSED / "engine_eval.npz").exists(), reason="processed data missing")


def test_mmr_keeps_order_without_diversity_and_avoids_duplicates_with_it():
    rel, v = np.array([1.0, 0.95, 0.5]), np.array([[1, 0], [1, 0], [0, 1.0]])
    assert st.mmr(rel, v, 3, trade=1.0).tolist() == [0, 1, 2]
    assert st.mmr(rel, v, 2, trade=0.5).tolist() == [0, 2]


def test_popular_in_topics_alternates():
    got = st.popular_in_topics(np.array([9, 8, 7, 1, 2]), np.array([0, 0, 0, 1, 1]), [0, 1], blocked=[0], k=4)
    assert got.tolist() == [1, 4, 2, 3]


def test_places_go_to_followed_topics_that_are_missing():
    topic = np.array([0, 0, 0, 1, 1, 2])
    best_first = np.array([0, 1, 2, 3, 4, 5])
    ranked, extra = st.keep_places(best_first[:3], best_first, topic, [0, 1, 2], places=3)
    assert ranked.tolist() == [0, 5, 3] and extra == [5, 3]                    # one paper for each missing topic, the newest first
    assert st.keep_places(best_first[:3], best_first, topic, [1], places=2)[0].tolist() == [0, 3, 4]
    assert st.keep_places(best_first[:3], best_first, topic, [0])[0].tolist() == [0, 1, 2]
    assert st.keep_places(best_first[:3], best_first, topic, [0], first=[4])[0].tolist() == [0, 1, 4]


@real
def test_editing_the_profile_changes_the_list(service):
    h, ids = service.e.x[1200].indices[:3], lambda rows: {p["id"] for p in rows["papers"]}
    a, b = service.for_you(h, topics=[5, 7, 29]), service.for_you(h, topics=[17, 28, 55])
    assert len(ids(b) - ids(a)) >= 4 and sum(p["topic_id"] in (17, 28, 55) for p in b["papers"]) >= 5
    assert b["papers"][2]["topic_id"] in (17, 28, 55)                          # visible at the top, not only at the end
    one, two = service.for_you(h, topics=[39]), service.for_you(h, topics=[39, 26])
    assert sum(p["topic_id"] == 26 for p in two["papers"]) >= 3 and len(ids(two) - ids(one)) >= 3     # one added subject
    roles = {r: service.for_you(h, topics=[5, 7, 29], role=r) for r in ("student", "professor")}
    assert ids(roles["student"]) != ids(roles["professor"])
    for r, rule in (("student", "overview"), ("professor", "newest")):
        assert sum(p["reasons"][0]["rule"] == rule for p in roles[r]["papers"]) == 2
    many = [1, 2, 3, 4, 5, 6, 7, 8]                                            # nothing saved: the last chosen topic is shown too
    for role in ("", "student"):
        assert {p["topic_id"] for p in service.cold_start(many, role=role)["papers"]} == set(many)


def test_momentum_finds_real_growth_only():
    counts = np.full((40, 5), 100)
    counts[-4:, 0] += 60
    m = st.momentum(counts)
    assert m["q"][0] < 1e-6 and m["z"][0] > 0
    assert (m["z"][1:] < 0).all()
    flat = np.random.default_rng(0).multinomial(425, np.full(60, 1 / 60), size=40)
    assert (st.momentum(flat)["q"] < 0.05).sum() == 0


def test_discovery_suggests_the_co_read_topic():
    x = np.zeros((30, 6), np.float32)
    x[:20, [0, 1, 2]] = 1                 # topic 0 (papers 0, 1) is read together with topic 1 (paper 2)
    x[20:, [4, 5]] = 1
    d = st.TopicDiscovery(sparse.csr_matrix(x), np.array([0, 0, 1, 2, 3, 3]), np.eye(4), text_weight=0)
    s = d.score([0, 1])
    assert s.argmax() == 1 and s[0] == -np.inf


@pytest.fixture(scope="module")
def service():
    from researchhub.engine import Engine
    from researchhub.service import Recommender
    return Recommender(Engine(sum(sparse.load_npz(config.PROCESSED / f"{n}.npz") for n in ("train", "val")), "eval"))


@real
def test_every_strategy_returns_unseen_explained_papers(service):
    h = service.e.x[1200].indices
    found = service.discover(h)["topics"]
    lists = [service.for_you(h)["papers"], service.for_you(h, diverse=True)["papers"],
             service.by_interest(h, "causal inference", [21])["papers"], service.trending(h)["papers"],
             [p for t in found for p in t["papers"]]]
    for rows in lists:
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)) >= 9 and not set(ids) & set(h.tolist())
        assert all(r["reasons"] for r in rows)
    assert not {t["topic"] for t in found} & set(service.e.topic[h].tolist())
    assert all(service.recent[p["id"]] for p in lists[3])


@real
def test_filters_and_new_users(service):
    h = service.e.x[1200].indices
    assert {p["topic_id"] for p in service.for_you(h, only_topics=[37])["papers"]} == {37}
    assert 38 not in {p["topic_id"] for p in service.for_you(h, hide_topics=[38])["papers"]}
    assert {p["topic_id"] for p in service.cold_start([5, 39])["papers"]} == {5, 39}
    assert len(service.cold_start()["papers"]) == len(service.trending()["papers"]) == 10
    top = service.by_interest(keywords="recommender collaborative filtering")["papers"][0]
    assert top["topic"] == "Recommender Systems"
    with pytest.raises(ValueError):
        service.by_interest()


@real
def test_trending_separates_own_subjects_from_the_rest(service):
    ml = [int(p) for p in np.flatnonzero(service.e.topic == 39)[:3]]
    rising = {t["topic"] for t in service.trends["rising"]}
    found = service.trending(ml, 12, topics=[5])
    yours = {p["topic_id"] for p in found["papers"] if p["yours"]}
    others = {p["topic_id"] for p in found["papers"] if not p["yours"]}
    assert yours == {5, 39} and others <= rising and others and not others & yours
    followed = next(iter(rising))
    found = service.trending(ml, 12, topics=[followed], hide_topics=[39])
    assert {p["topic_id"] for p in found["papers"] if p["yours"]} == {followed}
    assert followed not in {t["topic"] for t in found["topics"]}
