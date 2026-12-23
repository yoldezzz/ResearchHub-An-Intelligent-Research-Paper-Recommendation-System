"""Does the assistant find the right papers? Writes reports/assistant.json. The language model is not called.

There are no questions with known answers in the dataset. Instead, tags of several words ("community detection") are used as
queries, and the papers carrying the tag count as correct. Tags are not part of the searched text. A correct paper without the tag
counts as wrong, so the values are useful to compare methods, not as absolute quality.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, models
from researchhub.assistant import MIN_CLOSE, PAPERS, Assistant
from researchhub.engine import _best

# Questions written by hand, to choose and then check the limit under which a subject counts as absent
ABSENT = {"choose": ["How do I bake sourdough bread?", "Who won the football world cup?", "What is the best pizza in Naples?", "How can I repair a leaking tap?",
                     "Which guitar strings should a beginner buy?", "What should I wear to a wedding?", "When does the train to Paris leave?", "How do I train my puppy to sit?"],
          "check": ["What is a good recipe for couscous?", "How do I change a car tyre?", "Which phone has the best camera?", "How do I grow tomatoes on a balcony?",
                    "What time does the pharmacy open?", "Which horror films are worth watching?", "How do I remove a coffee stain?", "What is the price of gold today?"]}
PRESENT = {"choose": ["What are the main methods for detecting communities in networks?", "How do recommender systems use collaborative filtering?",
                      "Why do people tag web resources?", "How do microRNAs find their targets?", "What is known about small-world networks?",
                      "How does attention change activity in the visual cortex?", "How are protein structures predicted?", "What makes online communities succeed?"],
           "check": ["How can we find genes linked to a disease?", "What do we know about scale-free networks?", "How do support vector machines work?",
                     "How does the hippocampus store memories?", "How can search engines rank web pages?", "Why do scientists cite papers?",
                     "How do wireless sensor networks save energy?", "How are DNA sequences aligned?"]}


def main():
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")

    class Texts:            # the parts of the engine the search needs
        features, vectorizer = models.tfidf_features(papers, ngrams=_best("content", "content")["ngrams"])
        by_term, work, titles = features.T.tocsr(), papers.work_id.to_numpy(), papers.title.tolist()

    a = Assistant(Texts, papers.abstract.tolist())
    names = json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8"))
    tags = sparse.load_npz(config.PROCESSED / "tags.npz").tocsc()
    size = np.diff(tags.indptr)
    usable = [i for i in range(tags.shape[1]) if 10 <= size[i] <= 300 and len(names[i].replace("-", "_").strip("_").split("_")) >= 2]
    chosen = np.random.default_rng(config.SEED).choice(usable, min(500, len(usable)), replace=False)
    queries = [names[i].replace("_", " ").replace("-", " ") for i in chosen]
    scores = {m: [] for m in ("meaning", "words", "both")}
    for i, q, v in zip(chosen, queries, a.encode(queries)):
        right = tags.indices[tags.indptr[i]:tags.indptr[i + 1]]
        for name, ranked in a.rankings(q, v).items():
            hit = np.isin(ranked[:PAPERS], right)
            scores[name].append((hit.sum() / PAPERS, hit.any(), 1 / (hit.argmax() + 1) if hit.any() else 0))
    out = {"queries": len(queries), "examples": queries[:8], "search": {}}
    for name, rows in scores.items():
        p, any_, rr = np.mean(rows, 0)
        out["search"][name] = {"precision@5": round(p, 4), "found_one@5": round(any_, 4), "mrr@5": round(rr, 4)}
    rng, both = np.random.default_rng(config.SEED), np.array(scores["both"])[:, 0]
    for other in ("meaning", "words"):
        gap = both - np.array(scores[other])[:, 0]
        mean = gap[rng.integers(0, len(gap), (5000, len(gap)))].mean(1)
        out["search"]["both"][f"gain_over_{other}"] = [round(float(x), 4) for x in (gap.mean(), *np.quantile(mean, [0.025, 0.975]))]
    closest = lambda qs: [round(float(x), 3) for x in (a.vectors @ a.encode(qs).T).max(0)]
    out["limit"] = {"value": MIN_CLOSE} | {part: {"absent": closest(ABSENT[part]), "present": closest(PRESENT[part])} for part in ("choose", "check")}
    (config.ROOT / "reports" / "assistant.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
