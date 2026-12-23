# Step 8: architecture and backend

## Component diagram

```mermaid
flowchart TB
  subgraph A["A. Frontend (React)"]
    UI["React website<br/>search, recommendations,<br/>explanations, dashboard"]
  end
  subgraph B["B. Backend (FastAPI)"]
    API["API layer<br/>validation, login"]
    ACC["Accounts service<br/>users, library, interests"]
    SEARCH["Search service<br/>full text and filters"]
    REC["Recommendation service<br/>5 strategies, comparison"]
    ASK["Assistant<br/>search, cited answer"]
    EXP["Explanation service<br/>rules, order of the top 5"]
    ENG["Hybrid engine<br/>MF, KNN, TF-IDF, MiniLM"]
  end
  subgraph C["C. Data layer"]
    APP[("app.db<br/>accounts")]
    CAT[("catalog.db<br/>papers, tags, citations")]
    ART[("Model files<br/>factors, embeddings, taxonomy")]
  end
  subgraph D["Offline pipeline"]
    PIPE["Cleaning, training,<br/>tuning, evaluation"]
  end
  UI -- "JSON over HTTP" --> API
  API --> ACC & SEARCH & REC & ASK
  ASK --> ENG
  ASK -. "question and 5 abstracts (optional)" .-> LLM["Language model service"]
  REC --> EXP --> ENG
  REC --> ENG
  ACC --> APP
  SEARCH --> CAT
  ENG --> ART
  PIPE --> CAT & ART
```

The services are modules of one Python program, not separate servers. For one laptop and one developer this is simpler to
run and to test, and the boundaries allow them to be separated later.

## Technology choices

| Choice | Reason |
|---|---|
| FastAPI | Checks inputs automatically and generates interactive documentation at `/docs` |
| SQLite | No server to install; includes full-text search (FTS5, BM25 ranking) |
| Two database files | The paper catalogue can be rebuilt at any time without touching accounts |
| Models in memory | One request needs about 50 ms; nothing is computed in advance, so a newly saved paper counts immediately |

## Main routes

| Route | Purpose |
|---|---|
| `POST /api/auth/register`, `login`, `logout` | Accounts |
| `POST /api/auth/demo/{key}` | Private copy of one of five real, anonymous dataset researchers |
| `GET /api/profile`, `PUT /api/interests` | Learned interests; chosen topics, hidden topics, keywords, occupation |
| `PUT /api/welcome` | First visit: required topics, optional occupation |
| `GET/PUT/DELETE /api/library/{id}` | Saved and read papers |
| `PUT/DELETE /api/marks/liked/{id}`, `.../watchlist/{id}` | Likes and watchlist |
| `PUT /api/dismissed/{id}` | "Not interested" |
| `GET /api/papers`, `GET /api/papers/{id}` | Search with filters (title, topic, field, tag, readers' picks) and paper page |
| `GET /api/recommendations/for-you` | Hybrid list with reasons; options for diversity and topics; cold start if nothing is saved |
| `.../interests`, `/trending`, `/discover` | Other strategies |
| `GET/POST /api/ask` | Is an outside model used; answer to a question from five papers |
| `GET /api/admin/dashboard` | Administrator: measured results from `reports/`, totals of use |
| `GET /api/admin/inspect/{key}` | Administrator: scores, weights, order and the three approaches, for a dataset researcher |

Filtering by author is not offered because the dataset has no authors.

## Security

- Passwords are hashed with scrypt and a random salt. Login tokens are random, expire after 7 days, and only their hash is stored.
- Administrator routes answer 403 to everyone else. The account is created only from the command line (`scripts/create_admin.py`).
- Every private route checks the token and uses only that person's rows. Database queries use parameters.
- Not included, needed before a public launch: HTTPS, limits on login attempts, password reset.

## Measured response times

Laptop with 7.6 GB of RAM, local requests, 12 repetitions per route:

| Request | Median |
|---|---|
| Search, paper page | 7 ms |
| Hybrid recommendations with explanations | 48 ms |
| Discover | 51 ms |

With 8 simultaneous clients the server delivers about 26 explained recommendation pages per second with 2 maths threads per
request, against about 10 with the default setting. Start-up takes about a minute the first time (training on all bookmarks),
then a few seconds.

## Tests

`tests/test_api.py` covers the journey of a new user, separation between users, expired logins, password storage,
hostile search text, invalid ids, demo profiles, administrator access, likes, watchlist, occupation and followed topics.
