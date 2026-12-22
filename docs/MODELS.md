# Step 2: core recommendation models

## Protocol

1. Tune on the validation split, selecting by NDCG@10 (`scripts/tune.py`; every trial is saved in `reports/tuning/`).
2. Refit each model with its best setting on train + validation.
3. Score once on the test split (`scripts/evaluate.py`).

All models rank the whole catalogue of 16,980 papers; papers already bookmarked are excluded.
A held-out bookmark counts as relevant. A recommended paper the researcher never bookmarked counts as
wrong even if it would have interested them, so absolute scores are pessimistic.

## Metrics at K = 10

| Metric | Question |
|---|---|
| Precision | What share of the 10 papers is relevant? |
| Recall | What share of the held-out papers was found? |
| NDCG | Are relevant papers near the top? |
| MAP | How precise is the ranking at each relevant paper? (divided by min(K, relevant papers)) |
| MRR | How early is the first relevant paper? |

Precision, recall, NDCG and MRR are tested against the `ranx` library; MAP against a hand-computed example.

## Models

| Model | Principle | Strength | Limitation |
|---|---|---|---|
| Popularity | Same most-bookmarked papers for everyone | Needs no history | Not personal |
| TF-IDF content | Profile = sum of the TF-IDF vectors of the researcher's papers; rank by cosine | Can recommend papers nobody has bookmarked; easy to explain | Stays close to known vocabulary |
| TF-IDF + tags | Same, with user tags as extra features | Human-chosen topics | Possible leakage, see DATA.md |
| Item KNN | Papers bookmarked by the same researchers as your papers | Easy to explain | Cannot recommend papers without bookmarks |
| User KNN | Papers bookmarked by the 50 or so most similar researchers | Uses community taste | New researchers have no neighbours |
| Matrix factorization | Learns hidden factors for researchers and papers | Generalises beyond direct overlap | Factors are hard to explain |

KNN models use cosine similarity. Two options were tuned: *shrinkage*, which lowers similarities based on few
shared bookmarks, and *IDF weighting*, which reduces the influence of very popular papers or very active users.

Matrix factorization is our implementation of implicit-feedback ALS. Each update is solved exactly with the
Woodbury identity, which replaces a factors x factors system by a bookmarks x bookmarks one.
`scripts/check_als_reference.py` compares it with the `implicit` library at 64 factors.

## Test results

| Model | P@10 | R@10 | NDCG@10 (95% CI) | MAP@10 | MRR@10 | Coverage |
|---|---|---|---|---|---|---|
| Collaborative: matrix factorization | 0.1569 | 0.2514 | 0.2610 (0.2538-0.2693) | 0.1806 | 0.3847 | 69.7% |
| Collaborative: user KNN | 0.1435 | 0.2279 | 0.2389 (0.2319-0.2462) | 0.1634 | 0.3599 | 52.1% |
| Collaborative: item KNN | 0.1382 | 0.2195 | 0.2305 (0.2229-0.2382) | 0.1609 | 0.3407 | 72.5% |
| Content: TF-IDF + tags | 0.0915 | 0.1597 | 0.1567 (0.1510-0.1622) | 0.0901 | 0.2659 | 56.4% |
| Content: TF-IDF | 0.0699 | 0.1291 | 0.1185 (0.1139-0.1229) | 0.0637 | 0.2034 | 57.5% |
| Popularity (baseline) | 0.0078 | 0.0124 | 0.0122 (0.0108-0.0138) | 0.0053 | 0.0273 | 0.1% |

All 5,551 researchers, K = 10. Figure: `reports/figures/06_step2_ndcg.png`.

- **Matrix factorization is the strongest.** Its NDCG lead over user KNN is significant: the 95% bootstrap interval of
  the paired difference is 0.019 to 0.026.
- **Collaborative models beat content models** here: every researcher has at least 10 bookmarks. This says nothing
  about new researchers or papers without bookmarks, where collaborative models cannot work.
- **Tags raise content NDCG from 0.118 to 0.157**, but part of that gain may be leakage (see DATA.md).
- **Popularity is very weak** (0.012): interests in this dataset are specialised.
- **Item KNN covers the most papers** (72%), user KNN the fewest of the personalised models (52%).

### Why test scores are higher than validation scores

Checked on user KNN (NDCG@10):

| Situation | NDCG@10 |
|---|---|
| Validation: hidden test papers are also recommended and count as errors | 0.142 |
| Validation, with test papers excluded | 0.180 |
| Test, model not refitted (about twice as many relevant papers per researcher) | 0.223 |
| Test, refitted on train + validation (reported) | 0.239 |
| Test, recommendations shuffled between researchers | 0.003 |

Validation and test scores must therefore not be compared with each other.

### Limitations

- The largest matrix factorization tried (400 factors) was the best, so a larger one might score higher.
- Matrix factorization was given more tuning rounds than the content models.

## Sources

- Hu, Koren & Volinsky, *Collaborative Filtering for Implicit Feedback Datasets*, ICDM 2008.
- Rendle, Krichene, Zhang & Koren, *Revisiting the Performance of iALS on Item Recommendation Benchmarks*, RecSys 2022.
- Sarwar et al., *Item-Based Collaborative Filtering Recommendation Algorithms*, WWW 2001.
- Libraries: scikit-learn, SciPy, `implicit` (reference), `ranx` (reference).
