import sqlite3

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
                 "recommendations/discover", "recommendations/compare"):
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
    assert r["mode"] == "hybrid" and len(ids) == 10 and not ids & {p["id"] for p in cold[:3]} and len(r["order"]) == 4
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
    for path in ("compare", "discover", "trending"):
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


def test_dashboard_reports_measured_results(api):
    d = api.get("/api/dashboard").json()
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
