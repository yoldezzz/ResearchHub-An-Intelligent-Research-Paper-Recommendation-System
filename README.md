# ResearchHub

An intelligent research paper recommendation system built on the CiteULike-a dataset.

## Setup

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py   # raw data -> data/raw
python scripts/preprocess.py      # clean + split -> data/processed
python scripts/explore.py         # figures -> reports/figures
python scripts/embed.py minilm    # also: specter (over an hour without a GPU; resumes if interrupted)
python scripts/tune.py content    # also: knn, als, minilm, specter, lightgcn (validation set)
python scripts/evaluate.py        # final test comparison -> reports/results.md
python scripts/compare_pairs.py   # significance of model differences
python scripts/hybrid_features.py val && python scripts/hybrid_features.py test
python scripts/tune_hybrid.py tune && python scripts/tune_hybrid.py test
python scripts/evaluate_system.py quality   # then: speed, scale (one at a time)
python scripts/report_step4.py              # tables and figures
python scripts/compare_topics.py kmeans && python scripts/compare_topics.py bertopic
python scripts/build_topics.py && python scripts/classify_tags.py && python scripts/topic_map.py
python scripts/evaluate_explanations.py
python scripts/evaluate_strategies.py trends   # also: diversity, coldstart, preferences, places, dislikes, discovery
python scripts/report_step7.py
python scripts/evaluate_assistant.py
python -m pytest -q
```

## Run the application

After the steps above (the website also needs [Node.js](https://nodejs.org) 20.19 or newer to be built once):

```bash
python scripts/build_database.py
npm --prefix frontend ci && npm --prefix frontend run build
python scripts/create_admin.py    # once: account that sees the scores and dashboards
python scripts/serve.py           # website: http://127.0.0.1:8000, API: /docs
```

The *Ask* page works without a key by quoting abstracts. To get written answers, see [docs/ASSISTANT.md](docs/ASSISTANT.md).

## Structure

| Path | Content |
|---|---|
| `src/researchhub/` | Reusable library: configuration, text cleaning, data loading, splitting |
| `frontend/` | Website (React) |
| `scripts/` | Reproducible command-line steps |
| `tests/` | Automated tests, including train/test leakage checks |
| `docs/` | Data notes and project roadmap |
| `reports/` | Figures and measured results |

Progress is tracked in [docs/ROADMAP.md](docs/ROADMAP.md).

## Results so far

NDCG@10 on held-out bookmarks: **adaptive hybrid 0.279**, matrix factorization 0.261, LightGCN 0.245, user KNN 0.239, item KNN 0.231,
TF-IDF with tags 0.157, MiniLM 0.123, TF-IDF 0.118, SPECTER 0.112, popularity 0.012.
Details: [core models](docs/MODELS.md), [embeddings and deep learning](docs/DEEP_MODELS.md),
[hybrid and full comparison](docs/HYBRID.md),
[topics and classification](docs/TOPICS.md),
[explanations](docs/EXPLAINABILITY.md),
[advanced strategies](docs/STRATEGIES.md),
[architecture and API](docs/ARCHITECTURE.md),
[website](docs/FRONTEND.md),
[question answering](docs/ASSISTANT.md).

## Dataset citation

H. Wang, B. Chen, W.-J. Li. *Collaborative Topic Regression with Social Regularization
for Tag Recommendation.* IJCAI 2013. <https://github.com/js05212/citeulike-a>

## Author

Yoldez Nouira, Tunis Business School. Machine Learning course project, Prof. Dr. Montassar Ben Messaoud.
