# Roadmap

Deadline: 28 December 2026. Principle: build on existing papers, libraries and pretrained models;
our contribution is the integration, the hybrid, the explanations and an honest evaluation.

| # | Step | Built on | Our own work | Target | Status |
|---|---|---|---|---|---|
| 1 | Data exploration, cleaning, split | CiteULike-a (Wang et al. 2013) | Cleaning, leakage tests | 21 Dec | Done |
| 2 | Metrics, popularity, TF-IDF, item KNN, matrix factorization | scikit-learn, `implicit`; `ranx` to cross-check our metrics | Evaluation protocol, tuning | 22 Dec | Done |
| 3 | Embeddings and one deep model | Pretrained SPECTER / MiniLM; LightGCN paper, RecBole (MIT) as code reference | Researcher profiles, comparison of embeddings | 23 Dec | Done |
| 4 | Hybrid and full comparison | Ideas from CTR and CDL papers | Hybrid model, all quality and system metrics | 23-24 Dec | Done |
| 5 | Topic hierarchy and paper classification by topic | BERTopic (compared), scikit-learn | Link topics, tags and researchers | 24 Dec | Done |
| 6 | Explanations, including the order of the top 5 | Our models' own score components | Explanation rules | 24 Dec | Done |
| 7 | Diversity, cold start, discovery, trends with forecasting, most cited | MMR re-ranking (Carbonell & Goldstein 1998), standard forecasting models | Integration and evaluation | 25 Dec | Done |
| 8 | Backend and database | FastAPI, SQLite | API design | 25 Dec | Done |
| 9 | Interface and dashboard | React, React Router, Lucide icons | Screens, user flows, charts | 26 Dec | Done |
| 10 | Q/A assistant (RAG, agent) | An existing LLM with a free API or run locally, our embeddings for retrieval | Search, checked citations, answer without a key; no agent | 27 Dec | Done |
| 11 | Report (LaTeX, English, 15-20 pages), component diagram, slides, demo, website, GitHub | - | All | 27-28 Dec | Report: first draft in `report/`; the rest planned |
| Later | Authors, venues, conference classification | OpenAlex API (free key required) | Matching by title | If time remains | Optional |

If time runs short, reduce step 10 and the optional row first. The assignment does not require them.

## Rules for reuse

- The assignment does not accept an existing recommendation API in place of our own algorithms and evaluation.
  Libraries and pretrained models are components; training, combination and evaluation stay in our code.
- Cite everything reused. Copy code only when its licence allows it: the official LightGCN and CDL
  repositories declare no licence on GitHub, so we use their papers, not their code.
- Published scores are only comparable when the split and K match ours.

## Constraints

- No GPU and about 8 GB of RAM: compact pretrained models, embeddings computed once and stored.

## Prior work

- Wang & Blei, *Collaborative Topic Modeling for Recommending Scientific Articles*, KDD 2011. <https://www.cs.columbia.edu/~blei/papers/WangBlei2011.pdf>
- Wang, Chen & Li, *Collaborative Topic Regression with Social Regularization*, IJCAI 2013 (this dataset).
- Wang, Wang & Yeung, *Collaborative Deep Learning for Recommender Systems*, KDD 2015. <https://github.com/js05212/CDL>
- He et al., *LightGCN*, SIGIR 2020. <https://arxiv.org/abs/2002.02126>
- Ferrari Dacrema et al., *Are We Really Making Much Progress?*, RecSys 2019: well-tuned simple baselines often beat neural models. <https://arxiv.org/abs/1907.06902>
- Singh et al., *SciRepEval* (SPECTER2), 2022. <https://arxiv.org/abs/2211.13308>
- Volkovs et al., *DropoutNet* (cold start, with CiteULike experiments). <https://github.com/layer6ai-labs/DropoutNet>
- Ma et al., *GATE* (content-aware, on citeulike-a). <https://github.com/allenjack/GATE>
