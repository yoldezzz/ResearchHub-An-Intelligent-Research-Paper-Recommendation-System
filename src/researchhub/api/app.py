"""FastAPI application. Run: python -m uvicorn researchhub.api.app:app --app-dir src"""
import json
import re
import sqlite3
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints
from scipy import sparse

from .. import config
from ..assistant import FALLING, Assistant, settings
from ..engine import COMPONENTS
from . import security
from .database import Database

class Site(StaticFiles):
    """The built website. It is looked up on each request, so it can be built while the server is running."""
    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and not (self.directory / "index.html").exists():
            text = "The website is not built yet. Run: npm --prefix frontend ci, then: npm --prefix frontend run build. Then reload this page."
            return await PlainTextResponse(text, status_code=404)(scope, receive, send)
        await super().__call__(scope, receive, send)


# Real researchers of the dataset (anonymous there), used to demonstrate different profiles
DEMOS = {"recsys": (16, "Recommender systems researcher"), "neuro": (62, "Neuroscience researcher"),
         "vision": (199, "Computer vision researcher"), "genetics": (54, "Human genetics researcher"),
         "social": (268, "Online communities researcher")}
N_PAPERS, N_TOPICS = 16980, 60
PICK_READERS = 3        # different people who must like a paper, or put it on their watchlist, to make it a readers' pick
QUESTIONS = 6           # per person and minute: the free language model is shared by everybody
Username = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=30, pattern=r"^[A-Za-z0-9_.-]+$")]
Keyword = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=60)]
Role = Literal["", "student", "phd", "researcher", "professor", "doctor", "engineer", "curious"]
TopicId = Annotated[int, Field(ge=0, lt=N_TOPICS)]


class Register(BaseModel):
    username: Username
    password: Annotated[str, StringConstraints(min_length=8, max_length=128)]
    display_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]


class Login(BaseModel):
    username: str = Field(max_length=30)
    password: str = Field(max_length=128)


class LibraryEntry(BaseModel):
    is_read: bool = False


class Welcome(BaseModel):
    topics: list[TopicId] = Field(min_length=1, max_length=20)
    role: Role = ""


class Interests(BaseModel):
    topics: list[TopicId] = Field(default=[], max_length=20)
    hidden_topics: list[TopicId] = Field(default=[], max_length=40)
    keywords: list[Keyword] = Field(default=[], max_length=20)
    role: Role = ""


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
    papers_only: bool = False       # do not answer from the measured trends


def build_service():
    from ..engine import Engine
    from ..service import Recommender
    return Recommender(Engine(sparse.load_npz(config.PROCESSED / "interactions.npz"), "app"))


def count_picks(db: Database, service):
    """Papers wanted by enough members. Demo profiles and the administrator do not count."""
    with db.app() as c:
        service.wanted = {r[0] for r in c.execute(
            "SELECT m.paper_id FROM marks m JOIN users u ON u.id = m.user_id WHERE u.dataset_row IS NULL AND u.is_admin = 0 "
            "GROUP BY m.paper_id HAVING COUNT(DISTINCT m.user_id) >= ?", (PICK_READERS,))}


def create_app(db: Database | None = None, service=None, site=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        app.state.db = db or Database()
        if not app.state.db.catalog_path.exists():
            raise RuntimeError("catalog.db is missing: run python scripts/build_database.py")
        app.state.service = service or build_service()
        count_picks(app.state.db, app.state.service)
        with app.state.db.catalog() as c:
            abstracts = [r[0] for r in c.execute("SELECT abstract FROM papers ORDER BY id")]
        app.state.assistant, app.state.asked = Assistant(app.state.service.e, abstracts), defaultdict(deque)
        yield

    app = FastAPI(title="ResearchHub API", version="1.0", lifespan=lifespan,
                  description="Explainable research paper recommendations on CiteULike-a.")

    # ------------------------------------------------------------ dependencies
    def database(request: Request) -> Database:
        return request.app.state.db

    def recommender(request: Request):
        return request.app.state.service

    DB, Service = Annotated[Database, Depends(database)], Annotated[object, Depends(recommender)]

    def current_user(db: DB, authorization: Annotated[str, Header()] = "") -> dict:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            with db.app() as c:
                row = c.execute("SELECT u.id, u.username, u.display_name, u.dataset_row, u.is_admin, u.onboarded, u.role FROM sessions s JOIN users u ON u.id = s.user_id "
                                "WHERE s.token_hash = ? AND s.expires_at > ?", (security.token_hash(token), int(time.time()))).fetchone()
            if row:
                return {**dict(row), "token": token}
        raise HTTPException(401, "Please log in.", {"WWW-Authenticate": "Bearer"})

    User = Annotated[dict, Depends(current_user)]

    def admin_only(user: User):
        if not user["is_admin"]:
            raise HTTPException(403, "This page is for the administrator.")

    PaperId = Annotated[int, Field(ge=0, lt=N_PAPERS)]

    def context(db, user) -> dict:
        """Everything the strategies need to know about the person."""
        with db.app() as c:
            ids = lambda t: [r[0] for r in c.execute(f"SELECT paper_id FROM {t} WHERE user_id = ?", (user["id"],))]
            # saved, liked and watchlist papers all describe the person, and none of them is recommended again
            history, dismissed = sorted({*ids("library"), *ids("marks")}), ids("dismissed")
            prefs = c.execute("SELECT kind, value FROM interests WHERE user_id = ? ORDER BY rowid", (user["id"],)).fetchall()
        pick = lambda k: [r["value"] for r in prefs if r["kind"] == k]
        return {"history": history, "dismissed": dismissed, "topics": list(map(int, pick("topic"))),
                "hidden": list(map(int, pick("hidden_topic"))), "keywords": pick("keyword"), "about": " ".join(pick("keyword"))}

    def simple(rows):
        """Readers see the main reasons; the scores behind them are for the administrator."""
        return [{**{k: v for k, v in r.items() if k not in ("score", "parts")}, "reasons": r["reasons"][:4]} for r in rows]

    def open_session(c, user_id: int) -> str:
        token, hashed, expires = security.new_token()
        c.execute("DELETE FROM sessions WHERE expires_at < ?", (int(time.time()),))
        c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (hashed, user_id, expires))
        return token

    # ------------------------------------------------------------ accounts
    @app.post("/api/auth/register", status_code=201, tags=["accounts"])
    def register(body: Register, db: DB):
        try:
            with db.app() as c:
                uid = c.execute("INSERT INTO users(username, display_name, password_hash) VALUES (?, ?, ?)",
                                (body.username, body.display_name, security.hash_password(body.password))).lastrowid
                return {"token": open_session(c, uid), "display_name": body.display_name}
        except sqlite3.IntegrityError:
            raise HTTPException(409, "This username is already taken.")

    @app.post("/api/auth/login", tags=["accounts"])
    def login(body: Login, db: DB):
        with db.app() as c:
            row = c.execute("SELECT id, display_name, password_hash FROM users WHERE username = ?", (body.username.strip(),)).fetchone()
            ok = security.check_password(body.password, row["password_hash"] if row else security.DUMMY)
            if not (row and ok):
                raise HTTPException(401, "Wrong username or password.")
            return {"token": open_session(c, row["id"]), "display_name": row["display_name"]}

    @app.get("/api/auth/demos", tags=["accounts"])
    def demos():
        return [{"key": k, "name": name} for k, (_, name) in DEMOS.items()]

    @app.post("/api/auth/demo/{key}", tags=["accounts"])
    def demo(key: str, db: DB, service: Service):
        """A fresh private copy of a dataset researcher, so that visitors never share changes."""
        if key not in DEMOS:
            raise HTTPException(404, "Unknown demo profile.")
        row, name = DEMOS[key]
        with db.app() as c:
            c.execute("DELETE FROM users WHERE dataset_row IS NOT NULL AND id NOT IN (SELECT user_id FROM sessions WHERE expires_at > ?)",
                      (int(time.time()),))
            uid = c.execute("INSERT INTO users(username, display_name, password_hash, dataset_row) VALUES (?, ?, ?, ?)",
                            (f"demo-{key}-{security.secrets.token_hex(6)}", name, security.hash_password(security.secrets.token_hex(16)), row)).lastrowid
            c.executemany("INSERT INTO library(user_id, paper_id, is_read) VALUES (?, ?, 0)",
                          [(uid, int(p)) for p in service.e.x[row].indices])
            return {"token": open_session(c, uid), "display_name": name}

    @app.post("/api/auth/logout", status_code=204, tags=["accounts"])
    def logout(user: User, db: DB):
        with db.app() as c:
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (security.token_hash(user["token"]),))

    # ------------------------------------------------------------ profile
    @app.get("/api/profile", tags=["profile"])
    def profile(user: User, db: DB, service: Service):
        """Declared interests, and the interests detected from the saved papers."""
        ctx = context(db, user)
        detected = None
        if ctx["history"]:
            detected = service.e.interests_of(service.e.prepare(ctx["history"], user["dataset_row"]), 8)
        return {"username": user["username"], "display_name": user["display_name"], "is_demo": user["dataset_row"] is not None,
                "is_admin": bool(user["is_admin"]), "needs_welcome": not (user["onboarded"] or user["is_admin"] or user["dataset_row"] is not None),
                "saved": len(ctx["history"]), "detected": detected,
                "interests": {"topics": ctx["topics"], "hidden_topics": ctx["hidden"], "keywords": ctx["keywords"],
                              "role": user["role"]}}

    @app.put("/api/welcome", status_code=204, tags=["profile"])
    def welcome(body: Welcome, user: User, db: DB):
        """First visit: the preferred topics are required, the occupation is optional."""
        with db.app() as c:
            c.execute("UPDATE users SET onboarded = 1, role = ? WHERE id = ?", (body.role, user["id"]))
            c.execute("DELETE FROM interests WHERE user_id = ? AND kind IN ('topic', 'hidden_topic')", (user["id"],))
            c.executemany("INSERT INTO interests VALUES (?, 'topic', ?)", [(user["id"], str(t)) for t in dict.fromkeys(body.topics)])

    @app.put("/api/interests", tags=["profile"])
    def set_interests(body: Interests, user: User, db: DB):
        both = set(body.topics) & set(body.hidden_topics)
        if both:
            raise HTTPException(422, "A topic cannot be both chosen and hidden.")
        rows = [("topic", str(t)) for t in dict.fromkeys(body.topics)] + [("hidden_topic", str(t)) for t in dict.fromkeys(body.hidden_topics)]
        rows += [("keyword", k) for k in dict.fromkeys(k.lower() for k in body.keywords)]
        with db.app() as c:
            c.execute("UPDATE users SET role = ? WHERE id = ?", (body.role, user["id"]))
            c.execute("DELETE FROM interests WHERE user_id = ?", (user["id"],))
            c.executemany("INSERT INTO interests VALUES (?, ?, ?)", [(user["id"], *r) for r in rows])
        return {"saved": len(rows)}

    @app.get("/api/library", tags=["profile"])
    def library(user: User, db: DB, service: Service):
        """Every paper that is saved, liked or on the watchlist, newest first."""
        with db.app() as c:
            rows = c.execute("SELECT paper_id, 'saved' AS kind, is_read, added_at FROM library WHERE user_id = ? "
                             "UNION ALL SELECT paper_id, kind, 0, added_at FROM marks WHERE user_id = ? ORDER BY added_at DESC, paper_id",
                             (user["id"], user["id"])).fetchall()
        out = {}
        for r in rows:
            p = out.setdefault(r["paper_id"], {**service.paper(r["paper_id"]), "saved": False, "liked": False, "watchlist": False,
                                               "is_read": False, "added_at": r["added_at"]})
            p[r["kind"]] = True
            p["is_read"] |= bool(r["is_read"])
        return list(out.values())

    @app.put("/api/library/{paper_id}", tags=["profile"])
    def save(paper_id: PaperId, body: LibraryEntry, user: User, db: DB):
        with db.app() as c:
            c.execute("INSERT INTO library(user_id, paper_id, is_read) VALUES (?, ?, ?) "
                      "ON CONFLICT(user_id, paper_id) DO UPDATE SET is_read = excluded.is_read", (user["id"], paper_id, body.is_read))
            c.execute("DELETE FROM dismissed WHERE user_id = ? AND paper_id = ?", (user["id"], paper_id))
        return {"paper_id": paper_id, "is_read": body.is_read}

    @app.delete("/api/library/{paper_id}", status_code=204, tags=["profile"])
    def unsave(paper_id: PaperId, user: User, db: DB):
        with db.app() as c:
            c.execute("DELETE FROM library WHERE user_id = ? AND paper_id = ?", (user["id"], paper_id))

    @app.put("/api/marks/{kind}/{paper_id}", status_code=204, tags=["profile"])
    def mark(kind: Literal["liked", "watchlist"], paper_id: PaperId, user: User, db: DB, service: Service):
        with db.app() as c:
            c.execute("INSERT OR IGNORE INTO marks(user_id, paper_id, kind) VALUES (?, ?, ?)", (user["id"], paper_id, kind))
            c.execute("DELETE FROM dismissed WHERE user_id = ? AND paper_id = ?", (user["id"], paper_id))
        count_picks(db, service)

    @app.delete("/api/marks/{kind}/{paper_id}", status_code=204, tags=["profile"])
    def unmark(kind: Literal["liked", "watchlist"], paper_id: PaperId, user: User, db: DB, service: Service):
        with db.app() as c:
            c.execute("DELETE FROM marks WHERE user_id = ? AND paper_id = ? AND kind = ?", (user["id"], paper_id, kind))
        count_picks(db, service)

    @app.put("/api/dismissed/{paper_id}", status_code=204, tags=["profile"])
    def dismiss(paper_id: PaperId, user: User, db: DB):
        """'Not for me': never recommend this paper again, and push similar ones down."""
        with db.app() as c:
            c.execute("INSERT OR IGNORE INTO dismissed VALUES (?, ?)", (user["id"], paper_id))

    @app.delete("/api/dismissed/{paper_id}", status_code=204, tags=["profile"])
    def undismiss(paper_id: PaperId, user: User, db: DB):
        with db.app() as c:
            c.execute("DELETE FROM dismissed WHERE user_id = ? AND paper_id = ?", (user["id"], paper_id))

    # ------------------------------------------------------------ papers
    @app.get("/api/topics", tags=["papers"])
    def topics(service: Service):
        return service.e.topics

    @app.get("/api/papers", tags=["papers"])
    def search(db: DB, service: Service, q: Annotated[str, Query(max_length=200)] = "",
               topic: Annotated[int | None, Query(ge=0, lt=N_TOPICS)] = None, field: Annotated[int | None, Query(ge=0, lt=12)] = None,
               tag: Annotated[str, Query(max_length=60)] = "", in_title: bool = False, picks: bool = False,
               sort: Literal["relevance", "saves", "links", "newest"] = "relevance",
               page: Annotated[int, Query(ge=1, le=1000)] = 1, size: Annotated[int, Query(ge=1, le=50)] = 20):
        words = re.findall(r"\w+", q)
        where, args, table = [], [], "papers p"
        if words:
            # every word is quoted, so user input can never be read as FTS syntax; the last one may be unfinished
            match = " ".join(f'"{w}"' for w in words[:-1]) + f' "{words[-1]}"*'
            table = "paper_text JOIN papers p ON p.id = paper_text.rowid"
            where.append("paper_text MATCH ?")
            args.append(f"title : ({match})" if in_title else match)
        elif q.strip():
            return {"total": 0, "page": page, "papers": []}
        for column, value in (("p.topic", topic), ("p.field", field)):
            if value is not None:
                where.append(f"{column} = ?")
                args.append(value)
        if tag.strip():
            where.append("p.id IN (SELECT paper_id FROM paper_tags WHERE tag = ?)")
            args.append(re.sub(r"[\s-]+", "_", tag.strip().lower()))
        if picks:
            where.append("p.id IN (SELECT value FROM json_each(?))")
            args.append(json.dumps(service.picks()))
        order = {"saves": "p.saves DESC", "links": "p.links DESC", "newest": "p.added_order DESC",
                 "relevance": "bm25(paper_text, 5, 1, 3)" if words else "p.saves DESC"}[sort]
        sql = f"FROM {table}" + (" WHERE " + " AND ".join(where) if where else "")
        with db.catalog() as c:
            total = c.execute(f"SELECT COUNT(*) {sql}", args).fetchone()[0]
            rows = c.execute(f"SELECT p.id, substr(p.abstract, 1, 280) AS snippet {sql} ORDER BY {order}, p.id LIMIT ? OFFSET ?",
                             (*args, size, (page - 1) * size)).fetchall()
        return {"total": total, "page": page, "papers": [{**service.paper(r["id"]), "snippet": r["snippet"]} for r in rows]}

    @app.get("/api/papers/{paper_id}", tags=["papers"])
    def paper(paper_id: PaperId, db: DB, service: Service):
        e = service.e
        with db.catalog() as c:
            abstract = c.execute("SELECT abstract FROM papers WHERE id = ?", (paper_id,)).fetchone()[0]
            tags = [r[0] for r in c.execute("SELECT tag FROM paper_tags WHERE paper_id = ? ORDER BY tag LIMIT 30", (paper_id,))]
            linked = [r[0] for r in c.execute("SELECT other_id FROM citations WHERE paper_id = ?", (paper_id,))]
        similarity = e.emb @ e.emb[paper_id]
        near = [int(p) for p in (-similarity).argsort()[:12] if e.work[p] != e.work[paper_id]][:6]
        linked.sort(key=lambda p: -service.links[p])
        return {**service.paper(paper_id), "abstract": abstract, "tags": tags, "similar": [service.paper(p) for p in near],
                "linked": [service.paper(p) for p in linked[:10]]}

    @app.get("/api/connected", tags=["papers"])
    def connected(service: Service, topic: Annotated[int | None, Query(ge=0, lt=N_TOPICS)] = None):
        return service.most_connected(10, topic)

    # ------------------------------------------------------------ recommendations
    Size = Annotated[int, Query(ge=1, le=30)]

    @app.get("/api/recommendations/for-you", tags=["recommendations"])
    def for_you(user: User, db: DB, service: Service, k: Size = 10, diverse: bool = False,
                topic: Annotated[list[TopicId], Query(max_length=20)] = []):
        """Hybrid list. A person without saved papers gets the cold-start list instead."""
        ctx = context(db, user)
        if not ctx["history"]:
            return {"mode": "cold_start", **service.cold_start(topic or ctx["topics"], k, ctx["dismissed"], ctx["about"], ctx["hidden"], user["role"])}
        found = service.for_you(ctx["history"], k, diverse, topic, ctx["hidden"], user["dataset_row"], ctx["dismissed"], ctx["topics"], ctx["about"], user["role"])
        return {"mode": "hybrid", "papers": simple(found["papers"])}

    @app.get("/api/recommendations/interests", tags=["recommendations"])
    def interests(user: User, db: DB, service: Service, k: Size = 10):
        ctx = context(db, user)
        try:
            found = service.by_interest(ctx["history"], ctx["about"], ctx["topics"], k, user["dataset_row"], ctx["dismissed"], ctx["hidden"])
            return {"papers": simple(found["papers"])}
        except ValueError:
            raise HTTPException(409, "Save a paper, or add topics or keywords found in the papers, to get interest-based results.")

    @app.get("/api/recommendations/trending", tags=["recommendations"])
    def trending(user: User, db: DB, service: Service, k: Size = 12):
        ctx = context(db, user)
        found = service.trending(ctx["history"], k, user["dataset_row"], ctx["dismissed"], ctx["hidden"], ctx["topics"])
        return {"topics": [{"topic": t["topic"], "name": t["name"]} for t in found["topics"]], "papers": simple(found["papers"])}

    @app.get("/api/recommendations/discover", tags=["recommendations"])
    def discover(user: User, db: DB, service: Service):
        ctx = context(db, user)
        if not ctx["history"]:
            raise HTTPException(409, "Save at least one paper to discover topics near your interests.")
        found = service.discover(ctx["history"], 3, 3, user["dataset_row"], ctx["dismissed"], ctx["hidden"])
        return {"topics": [{**t, "papers": simple(t["papers"])} for t in found["topics"]]}

    # ------------------------------------------------------------ assistant
    @app.get("/api/ask", tags=["assistant"])
    def assistant_status(user: User):
        """Which outside service receives the questions, if any."""
        s = settings()
        return {"external": urlsplit(s["url"]).hostname if s["key"] else None}

    @app.post("/api/ask", tags=["assistant"])
    def ask(body: Question, user: User, request: Request, service: Service):
        """Answer from five papers with their numbers, or from the measured trends. Questions are not stored."""
        recent, now = request.app.state.asked[user["id"]], time.monotonic()
        while recent and recent[0] < now - 60:
            recent.popleft()
        if len(recent) >= QUESTIONS:
            raise HTTPException(429, "That's a lot of questions at once. Please wait a minute, then ask again.")
        recent.append(now)
        a = request.app.state.assistant.ask(body.question, trends=not body.papers_only)
        if a.mode == "trends":
            return {"mode": a.mode, "closest": a.closest, "general": not a.topics, **service.trend_facts(a.topics, bool(FALLING.search(body.question)))}
        return {"mode": a.mode, "lead": a.lead, "points": a.points, "passages": a.passages, "papers": [service.paper(p) for p in a.papers]}

    # ------------------------------------------------------------ administrator
    admin = APIRouter(prefix="/api/admin", tags=["administrator"], dependencies=[Depends(admin_only)])

    @admin.get("/dashboard")
    def dashboard(db: DB):
        """Measured results, read from the files written by the evaluation scripts, and how the application is used."""
        read = lambda n: json.loads((config.ROOT / "reports" / f"{n}.json").read_text(encoding="utf-8"))
        with db.app() as c:
            real = "(SELECT id FROM users WHERE dataset_row IS NULL AND is_admin = 0)"     # totals only, never who did what
            count = lambda sql: c.execute(sql).fetchone()[0]
            usage = {"accounts": count(f"SELECT COUNT(*) FROM {real}"), "saved": count(f"SELECT COUNT(*) FROM library WHERE user_id IN {real}"),
                     "liked": count(f"SELECT COUNT(*) FROM marks WHERE kind = 'liked' AND user_id IN {real}"),
                     "watchlist": count(f"SELECT COUNT(*) FROM marks WHERE kind = 'watchlist' AND user_id IN {real}"),
                     "roles": dict(c.execute(f"SELECT role, COUNT(*) FROM users WHERE role != '' AND id IN {real} GROUP BY role ORDER BY 2 DESC").fetchall()),
                     "dismissed": count(f"SELECT COUNT(*) FROM dismissed WHERE user_id IN {real}")}
        # accuracy metrics and system metrics of the same models, side by side
        quality = read("system_quality")
        accuracy = {m["model"]: m for m in read("results_step3")["models"]} | {f"hybrid_{k}": v for k, v in read("results_hybrid").items()}
        for name, row in quality.items():
            row.update({k: accuracy[name][k] for k in ("precision", "recall", "map", "mrr") if name in accuracy})
        return {"usage": usage, "dataset": read("eda_summary"), "quality": quality, "speed": read("system_speed"), "scale": read("system_scale"),
                "diversity": read("strategy_diversity"), "discovery": read("strategy_discovery"), "preferences": read("strategy_preferences"),
                "places": read("strategy_places"), "dislikes": read("strategy_dislikes"), "explanations": read("explanations"),
                "trends": read("strategy_trends"), "cold_start": read("strategy_coldstart"), "breadth": read("researcher_breadth")}

    @admin.get("/inspect/{key}")
    def inspect(key: str, service: Service, diverse: bool = False):
        """How the list of an anonymous dataset researcher is built. Real accounts cannot be inspected."""
        if key not in DEMOS:
            raise HTTPException(404, "Unknown demo profile.")
        row, name = DEMOS[key]
        history = service.e.x[row].indices
        state = service.e.prepare(history, row)
        return {"name": name, "detected": service.e.interests_of(state, 8),
                "weights": dict(zip(COMPONENTS, state.weights.round(3).tolist())),
                **service.for_you(history, 10, diverse, exclude_user=row), "compare": service.compare(history, 10, row)}

    app.include_router(admin)

    @app.get("/api/health", tags=["status"])
    def health(service: Service):
        return {"status": "ok", "papers": len(service.e.titles)}

    app.mount("/", Site(directory=site or config.ROOT / "frontend" / "dist", html=True, check_dir=False), name="site")
    return app


app = create_app()
