import sqlite3
import sys

import pytest
from scipy import sparse

from researchhub import config
from researchhub.api.database import DIR, Database

pytestmark = pytest.mark.skipif(not (DIR / "catalog.db").exists() or not (config.PROCESSED / "engine_eval.npz").exists(),
                                reason="run scripts/build_database.py first")


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    from fastapi.testclient import TestClient
    from researchhub.api.app import create_app
    from researchhub.engine import Engine
    from researchhub.service import Recommender
    x = sum(sparse.load_npz(config.PROCESSED / f"{n}.npz") for n in ("train", "val"))
    db = Database(tmp_path_factory.mktemp("app"), DIR / "catalog.db")   # never the real accounts
    with TestClient(create_app(db, Recommender(Engine(x, "eval")))) as client:
        client.db = db
        yield client


def account(api, name):
    r = api.post("/api/auth/register", json={"username": name, "password": "correct horse", "display_name": name.title()})
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_accounts(api):
    h = account(api, "alice")
    assert api.get("/api/profile", headers=h).json()["display_name"] == "Alice"
    again = {"username": "ALICE", "password": "correct horse", "display_name": "x"}
    assert api.post("/api/auth/register", json=again).status_code == 409
    assert api.post("/api/auth/login", json={"username": "alice", "password": "wrong"}).status_code == 401
    assert api.post("/api/auth/login", json={"username": "nobody", "password": "wrong"}).status_code == 401
    assert api.post("/api/auth/login", json={"username": "alice", "password": "correct horse"}).status_code == 200
    assert api.post("/api/auth/register", json={"username": "bob", "password": "short", "display_name": "b"}).status_code == 422
    api.post("/api/auth/logout", headers=h)
    assert api.get("/api/profile", headers=h).status_code == 401


def test_secrets_are_not_stored_in_clear(api):
    h = account(api, "carol")
    raw = sqlite3.connect(api.db.app_path)
    dump = "\n".join(raw.iterdump())
    raw.close()
    assert "correct horse" not in dump and h["Authorization"].split()[1] not in dump


def test_expired_session_is_refused(api):
    h = account(api, "dave")
    with api.db.app() as c:
        c.execute("UPDATE sessions SET expires_at = 1")
    assert api.get("/api/profile", headers=h).status_code == 401


def test_private_routes_need_login(api):
    for path in ("profile", "library", "recommendations/for-you", "recommendations/interests", "recommendations/trending",
                 "recommendations/discover", "admin/dashboard", "admin/inspect/recsys"):
        assert api.get(f"/api/{path}").status_code == 401, path


def test_new_user_journey(api):
    h = account(api, "erin")
    get = lambda p, **q: api.get(f"/api/{p}", headers=h, params=q)
    assert get("recommendations/for-you").json()["mode"] == "cold_start"
    assert get("recommendations/discover").status_code == get("recommendations/interests").status_code == 409
    assert api.put("/api/interests", headers=h, json={"topics": [39, 57], "keywords": ["Tagging"]}).status_code == 200
    cold = get("recommendations/for-you").json()["papers"]
    assert {p["topic_id"] for p in cold} == {39, 57}
    assert get("recommendations/interests").status_code == 200
    for p in cold[:3]:
        assert api.put(f"/api/library/{p['id']}", headers=h, json={"is_read": True}).status_code == 200
    r = get("recommendations/for-you").json()
    ids = {p["id"] for p in r["papers"]}
    assert r["mode"] == "hybrid" and len(ids) == 10 and not ids & {p["id"] for p in cold[:3]}
    assert "order" not in r and not any("score" in p or "parts" in p for p in r["papers"])   # details are for the administrator
    assert all(p["reasons"] for p in r["papers"])
    first = r["papers"][0]["id"]
    assert api.put(f"/api/dismissed/{first}", headers=h).status_code == 204
    assert first not in {p["id"] for p in get("recommendations/for-you").json()["papers"]}
    api.put("/api/interests", headers=h, json={"hidden_topics": [57]})
    for path in ("for-you", "interests", "trending"):
        assert 57 not in {p["topic_id"] for p in get(f"recommendations/{path}").json()["papers"]}, path
    assert get("profile").json()["detected"]["papers"] == 3
    assert api.put("/api/interests", headers=h, json={"topics": [1], "hidden_topics": [1]}).status_code == 422
    api.delete(f"/api/library/{cold[0]['id']}", headers=h)
    assert len(get("library").json()) == 2


def test_users_are_isolated(api):
    a, b = account(api, "frank"), account(api, "grace")
    api.put("/api/library/5", headers=a, json={})
    assert len(api.get("/api/library", headers=a).json()) == 1
    assert api.get("/api/library", headers=b).json() == []
    api.delete("/api/library/5", headers=b)
    assert len(api.get("/api/library", headers=a).json()) == 1


def test_demo_profiles_are_private_copies(api):
    demos = api.get("/api/auth/demos").json()
    assert len(demos) == 5
    h1, h2 = ({"Authorization": "Bearer " + api.post(f"/api/auth/demo/{demos[0]['key']}").json()["token"]} for _ in range(2))
    lib = api.get("/api/library", headers=h1).json()
    api.delete(f"/api/library/{lib[0]['id']}", headers=h1)
    assert len(api.get("/api/library", headers=h2).json()) == len(lib) == len(api.get("/api/library", headers=h1).json()) + 1
    for path in ("discover", "trending"):
        assert api.get(f"/api/recommendations/{path}", headers=h1).status_code == 200, path
    assert api.post("/api/auth/demo/unknown").status_code == 404


def test_search_and_filters(api):
    get = lambda **q: api.get("/api/papers", params=q).json()
    r = get(q="collaborative filtering recomm")
    assert r["total"] > 20 and "filtering" in r["papers"][0]["title"].lower()
    assert 0 < get(q="collaborative filtering", in_title=True)["total"] < get(q="collaborative filtering")["total"]
    assert {p["topic_id"] for p in get(topic=39)["papers"]} == {39}
    assert get(tag="machine learning")["total"] > 50
    with api.db.catalog() as c:   # the test engine only knows part of the bookmarks, the catalogue knows all
        saves = [c.execute("SELECT saves FROM papers WHERE id = ?", (p["id"],)).fetchone()[0] for p in get(sort="saves")["papers"]]
    assert saves == sorted(saves, reverse=True)
    assert not {p["id"] for p in get(q="network", page=1)["papers"]} & {p["id"] for p in get(q="network", page=2)["papers"]}
    p = api.get(f"/api/papers/{r['papers'][0]['id']}").json()
    assert p["abstract"] and len(p["similar"]) == 6 and p["id"] not in {s["id"] for s in p["similar"]}


@pytest.mark.parametrize("q", ['"', "' OR 1=1 --", "NEAR(", "title:", "*", "a AND", "); DROP TABLE papers;--", "café naïve", "🙂"])
def test_hostile_search_is_harmless(api, q):
    assert api.get("/api/papers", params={"q": q}).status_code == 200
    assert api.get("/api/papers", params={"tag": q}).status_code == 200
    assert api.get("/api/papers").json()["total"] == 16980


def test_bad_ids_are_refused(api):
    h = account(api, "heidi")
    assert api.get("/api/papers/16980").status_code == api.get("/api/papers/-1").status_code == 422
    assert api.put("/api/library/99999", headers=h, json={}).status_code == 422
    assert api.put("/api/interests", headers=h, json={"topics": [60]}).status_code == 422


def test_only_the_administrator_sees_the_details(api):
    sys.path.insert(0, str(config.ROOT / "scripts"))
    from create_admin import set_admin
    reader = account(api, "ivan")
    demo = {"Authorization": "Bearer " + api.post("/api/auth/demo/recsys").json()["token"]}
    for path in ("admin/dashboard", "admin/inspect/recsys"):
        assert api.get(f"/api/{path}", headers=reader).status_code == api.get(f"/api/{path}", headers=demo).status_code == 403
    sneaky = {"username": "judy", "password": "correct horse", "display_name": "J", "is_admin": True}
    h = {"Authorization": "Bearer " + api.post("/api/auth/register", json=sneaky).json()["token"]}
    assert api.get("/api/admin/dashboard", headers=h).status_code == 403
    with pytest.raises(ValueError):
        set_admin(api.db, "ivan", "correct horse")          # a reader account is never promoted
    set_admin(api.db, "boss", "correct horse")
    login = lambda: {"Authorization": "Bearer " + api.post("/api/auth/login", json={"username": "boss", "password": "correct horse"}).json()["token"]}
    h = login()
    assert api.get("/api/profile", headers=h).json()["is_admin"]
    d = api.get("/api/admin/inspect/recsys", headers=h).json()
    assert len(d["papers"]) == 10 and len(d["order"]) == 4 and set(d["compare"]["lists"]) == {"content", "collaborative", "hybrid"}
    assert all(abs(p["score"] - sum(p["parts"].values())) < 0.01 for p in d["papers"])
    assert api.get("/api/admin/inspect/ivan", headers=h).status_code == 404
    d = api.get("/api/admin/dashboard", headers=h).json()
    assert d["usage"]["accounts"] >= 2
    assert all(0 < d["quality"][m][k] < 1 for m in ("hybrid_adaptive", "als", "content", "specter", "popularity") for k in ("precision", "recall", "ndcg", "map", "mrr"))
    assert sum(r["count"] for r in d["dataset"]["researchers_by_bookmarks"]) == 5551
    assert sum(r["count"] for r in d["dataset"]["papers_by_bookmarks"]) == 16980
    assert d["quality"]["hybrid_adaptive"]["ndcg"] > d["quality"]["als"]["ndcg"] > 0.2
    assert d["dataset"]["papers"] == 16980 and api.get("/api/health").json()["status"] == "ok"


def test_site_can_be_built_while_the_server_runs(tmp_path):
    from fastapi.testclient import TestClient
    from researchhub.api.app import create_app
    client = TestClient(create_app(site=tmp_path / "dist"))   # no "with": the models are not loaded
    assert "not built yet" in client.get("/").text
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<title>ResearchHub</title>")
    r = client.get("/")
    assert r.status_code == 200 and "ResearchHub" in r.text


def test_first_visit_asks_for_topics_and_uses_the_occupation(api):
    h = account(api, "kate")
    get = lambda p, **q: api.get(f"/api/{p}", headers=h, params=q).json()
    assert get("profile")["needs_welcome"]
    assert api.put("/api/welcome", headers=h, json={"topics": []}).status_code == 422
    assert api.put("/api/welcome", headers=h, json={"topics": [39], "role": "pirate"}).status_code == 422
    lists = {}
    for role in ("", "student", "professor"):
        assert api.put("/api/welcome", headers=h, json={"topics": [39, 57], "role": role}).status_code == 204
        lists[role] = get("recommendations/for-you")["papers"]
        assert len({p["id"] for p in lists[role]}) == 10 and {p["topic_id"] for p in lists[role]} == {39, 57}
    p = get("profile")
    assert not p["needs_welcome"] and p["interests"]["topics"] == [39, 57] and p["interests"]["role"] == "professor"
    said = {role: " ".join(q["text"] for p in rows for q in p["reasons"]) for role, rows in lists.items()}
    assert said["student"].count("good place to start") >= 3 and "newest" not in said["student"]
    assert said["professor"].count("newest") >= 3 and "good place" not in said["professor"] + said[""]
    first = lists["professor"][0]["id"]
    api.put(f"/api/dismissed/{first}", headers=h)
    api.put("/api/interests", headers=h, json={"topics": [39], "hidden_topics": [57], "keywords": ["trust"], "role": "student"})
    rows = get("recommendations/for-you")["papers"]
    assert {p["topic_id"] for p in rows} == {39} and first not in {p["id"] for p in rows}
    assert "keywords: trust" in rows[0]["reasons"][0]["text"]


def test_readers_picks_come_from_tags_and_from_members(api):
    service, get = api.app.state.service, lambda **q: api.get("/api/papers", params={"picks": True, **q}).json()
    start = get()
    assert start["total"] == len(service.praised) > 400 and all(p["pick"] in ("classic", "must_read", "liked") for p in start["papers"])
    assert {p["topic_id"] for p in get(topic=39)["papers"]} == {39}
    paper = next(p["id"] for p in api.get("/api/papers", params={"q": "wireless"}).json()["papers"] if not p["pick"])
    pick = lambda: api.get(f"/api/papers/{paper}").json()["pick"]
    people = [account(api, f"picker{i}") for i in range(3)]
    demo = {"Authorization": "Bearer " + api.post("/api/auth/demo/recsys").json()["token"]}
    for h, kind in ((people[0], "liked"), (people[0], "watchlist"), (people[1], "watchlist"), (demo, "liked")):
        api.put(f"/api/marks/{kind}/{paper}", headers=h)
    assert pick() is None                                  # two people and a demo profile are not enough
    api.put(f"/api/marks/liked/{paper}", headers=people[2])
    assert pick() == "members" and get()["total"] == start["total"] + 1
    api.delete(f"/api/marks/liked/{paper}", headers=people[2])
    assert pick() is None


def test_likes_and_watchlist_shape_the_recommendations(api):
    h = account(api, "liam")
    get = lambda p, **q: api.get(f"/api/{p}", headers=h, params=q).json()
    found = [p["id"] for p in get("papers", q="wireless sensor networks")["papers"][:4]]
    api.put(f"/api/marks/liked/{found[0]}", headers=h), api.put(f"/api/marks/liked/{found[1]}", headers=h)
    for p in found[1:]:
        assert api.put(f"/api/marks/watchlist/{p}", headers=h).status_code == 204
    r = get("recommendations/for-you")
    assert r["mode"] == "hybrid" and not {p["id"] for p in r["papers"]} & set(found)
    assert sum(p["topic"] == "Wireless Networks" for p in r["papers"]) >= 5
    lib = {p["id"]: p for p in get("library")}
    assert set(lib) == set(found) and lib[found[1]]["liked"] and lib[found[1]]["watchlist"] and not lib[found[0]]["saved"]
    api.delete(f"/api/marks/liked/{found[0]}", headers=h)
    assert len(get("library")) == 3
    assert api.put("/api/marks/other/3", headers=h).status_code == 422


def test_following_a_new_topic_is_visible_but_does_not_take_over(api):
    h = {"Authorization": "Bearer " + api.post("/api/auth/demo/recsys").json()["token"]}
    get = lambda: [p for p in api.get("/api/recommendations/for-you", headers=h, params={}).json()["papers"]]
    before = get()
    other = next(t["topic"] for t in api.get("/api/topics").json() if t["name"] == "Neural Coding")
    api.put("/api/interests", headers=h, json={"topics": [other]})
    after = get()
    count = lambda rows: sum(p["topic_id"] == other for p in rows)
    assert count(before) == 0 and count(after) == 2 and len({p["id"] for p in after}) == 10
    assert all(any(q["rule"] == "chosen_topic" for q in p["reasons"]) for p in after if p["topic_id"] == other)


def test_accounts_of_the_first_version_are_kept(tmp_path):
    old = sqlite3.connect(tmp_path / "app.db")
    old.executescript("CREATE TABLE users(id INTEGER PRIMARY KEY, username TEXT, display_name TEXT, password_hash TEXT, dataset_row INTEGER,"
                      "created_at TEXT); INSERT INTO users(username, display_name, password_hash) VALUES ('old', 'Old', 'x');")
    old.close()
    db = Database(tmp_path, DIR / "catalog.db")
    Database(tmp_path, DIR / "catalog.db")        # opening twice is harmless
    with db.app() as c:
        assert dict(c.execute("SELECT username, is_admin, onboarded, role FROM users").fetchone()) == {
            "username": "old", "is_admin": 0, "onboarded": 0, "role": ""}


def test_not_for_me_pushes_similar_papers_down_but_protects_liked_ones(api):
    service = api.app.state.service
    e = service.e
    wireless = [int(p) for p in (e.topic == next(t["topic"] for t in e.topics if t["name"] == "Wireless Networks")).nonzero()[0]]
    brain = [int(p) for p in (e.topic == next(t["topic"] for t in e.topics if t["name"] == "Brain Imaging")).nonzero()[0]]
    history = wireless[:3] + brain[:3]
    count = lambda **q: sum(p["topic"] == "Wireless Networks" for p in service.for_you(history, 10, **q)["papers"])
    refused = [p["id"] for p in service.for_you(history, 30)["papers"] if p["topic"] == "Wireless Networks"][:4]
    assert refused and count(dismissed=refused) <= count()
    near = e.closeness(refused, history)
    assert near.min() == 0 and near.max() <= 1 and near[refused].min() > 0 and near[history].max() < 1e-6
    before, after = e.prepare(history), e.prepare(history, dismissed=refused)
    assert ((after.total <= before.total + 1e-6).all()) and (after.total[near == 0] == before.total[near == 0]).all()
    r = e.detail(after, int(near.argmax()))
    assert r.parts["not_for_me"] < 0 and abs(r.score - after.total[r.paper]) < 1e-4
