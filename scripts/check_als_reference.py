"""Sanity check: our matrix factorization against the `implicit` library (validation split)."""
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from implicit.als import AlternatingLeastSquares
from researchhub import config, models
from researchhub.metrics import ranking_metrics

train, val = (sparse.load_npz(config.PROCESSED / f"{n}.npz") for n in ("train", "val"))
users = np.arange(train.shape[0])
for alpha, reg in [(10, 1), (10, 10), (100, 10), (100, 100)]:
    lib = AlternatingLeastSquares(factors=64, iterations=10, alpha=alpha, regularization=reg,
                                  use_gpu=False, random_state=config.SEED, num_threads=4)
    lib.fit(train, show_progress=False)
    m = models.Recommender()
    m.x, m.score = train, lambda u: lib.user_factors[u] @ lib.item_factors.T
    print(f"implicit alpha={alpha} reg={reg}: "
          f"NDCG@10 = {ranking_metrics(m.recommend(users), val)['ndcg'].mean():.4f}", flush=True)
