"""Draw a 2-D map of all papers with the 12 fields, and measure how broad researchers' interests are."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, topics

t = pd.read_csv(config.ROOT / "data" / "taxonomy" / "paper_topics.csv")
info = json.loads((config.ROOT / "data" / "taxonomy" / "topics.json").read_text(encoding="utf-8"))
fields = {e["field"]: e["field_name"] for e in info}
known = sparse.load_npz(config.PROCESSED / "train.npz") + sparse.load_npz(config.PROCESSED / "val.npz")
one_hot = lambda c: sparse.csr_matrix((np.ones(len(t)), (np.arange(len(t)), t[c])))
per_topic, per_field = (known @ one_hot("topic")).toarray(), (known @ one_hot("field")).toarray()
stats = {"median_topics_per_researcher": float(np.median((per_topic > 0).sum(1))),
         "median_fields_per_researcher": float(np.median((per_field > 0).sum(1))),
         "median_share_of_main_field": round(float(np.median(per_field.max(1) / per_field.sum(1))), 3)}
(config.ROOT / "reports" / "researcher_breadth.json").write_text(json.dumps(stats, indent=2))
print(stats)

cache = config.PROCESSED / "map_xy.npy"
if not cache.exists():
    from umap import UMAP
    z = topics.reduce(np.load(config.PROCESSED / "emb_minilm.npy"))
    np.save(cache, UMAP(n_neighbors=30, min_dist=0.15, metric="cosine", random_state=config.SEED).fit_transform(z))
xy = np.load(cache)
fig, axes = plt.subplots(3, 4, figsize=(12, 8.4))
lo, hi = np.quantile(xy, 0.002, axis=0) - 0.4, np.quantile(xy, 0.998, axis=0) + 0.4
for f, ax in enumerate(axes.ravel()):
    m = (t.field == f).to_numpy()
    ax.scatter(*xy[~m].T, s=0.6, color="#dcdcdc", linewidths=0, rasterized=True)
    ax.scatter(*xy[m].T, s=1.6, color="#257de0", linewidths=0, rasterized=True)
    ax.set_title(f"{fields[f]} ({m.sum():,})", loc="left", fontsize=9)
    ax.set(xticks=[], yticks=[], xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    ax.spines[:].set_visible(False)
fig.suptitle("Map of the 16,980 papers: each panel highlights one field", x=0.01, ha="left", fontsize=12)
fig.tight_layout()
fig.savefig(config.FIGURES / "step5_topic_map.png", dpi=150, bbox_inches="tight")
