"""Compare topic discovery methods. Usage: python scripts/compare_topics.py {kmeans,bertopic}"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, topics


def main(method):
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    texts = (papers.title + ". " + papers.abstract).tolist()
    emb = np.load(config.PROCESSED / "emb_minilm.npy")
    tags = sparse.load_npz(config.PROCESSED / "tags.npz")
    counts, vocab = topics.count_words(texts)
    rows = []

    def report(name, first, second, seconds):
        words, _ = topics.topic_words(counts, first, vocab)
        rows.append({"method": name, "topics": int(first.max() + 1),
                     "papers_without_topic": round(float((first < 0).mean()), 3),
                     "coherence_npmi": round(topics.coherence(words, counts, vocab), 3),
                     "tag_agreement": round(topics.tag_agreement(first, tags), 2),
                     "stability_ari": round(float(adjusted_rand_score(first, second)), 3),
                     "largest_topic": int(np.bincount(first[first >= 0]).max()), "seconds": round(seconds)})
        print(rows[-1], flush=True)
        (config.ROOT / "reports" / f"topics_{method}.json").write_text(json.dumps(rows, indent=2))

    if method == "kmeans":
        z = topics.reduce(emb)
        for k in (40, 60, 80, 100, 130):
            t = time.time()
            a, b = (topics.kmeans(z, k, s).labels_ for s in (42, 7))
            report(f"kmeans k={k}", a, b, (time.time() - t) / 2)
    else:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from umap import UMAP
        t = time.time()
        low = [UMAP(n_neighbors=15, n_components=5, min_dist=0, metric="cosine", random_state=s).fit_transform(emb)
               for s in (42, 7)]
        umap_s = (time.time() - t) / 2
        for size in (30, 60):
            t = time.time()
            labels = []
            for v in low:
                same = type("Identity", (), {"fit": lambda s, X, y=None: s, "transform": lambda s, X: X})()
                m = BERTopic(embedding_model=None, umap_model=same,
                             hdbscan_model=HDBSCAN(min_cluster_size=size, min_samples=10), calculate_probabilities=False)
                labels.append(np.array(m.fit_transform(texts, embeddings=v)[0]))
            report(f"bertopic min_size={size}", *labels, umap_s + (time.time() - t) / 2)


if __name__ == "__main__":
    main(sys.argv[1])
