### Hybrid versions, test set

| Version | P@10 | R@10 | NDCG@10 | MAP@10 | MRR@10 | NDCG gain over MF (95% CI) |
|---|---|---|---|---|---|---|
| Hybrid: adaptive | 0.1649 | 0.2689 | 0.2785 | 0.1927 | 0.4125 | +0.0148 to +0.0202 |
| Hybrid: full + tags* | 0.1643 | 0.2705 | 0.2780 | 0.1894 | 0.4148 | +0.0138 to +0.0203 |
| Hybrid: full | 0.1623 | 0.2655 | 0.2759 | 0.1892 | 0.4131 | +0.0114 to +0.0178 |
| Hybrid: rank fusion | 0.1632 | 0.2657 | 0.2746 | 0.1882 | 0.4071 | +0.0112 to +0.0162 |
| Collaborative models only (ablation) | 0.1605 | 0.2570 | 0.2698 | 0.1888 | 0.3995 | +0.0071 to +0.0105 |
| Hybrid: matrix factorization + TF-IDF | 0.1600 | 0.2617 | 0.2662 | 0.1786 | 0.3951 | +0.0021 to +0.0082 |

### Beyond accuracy, test set

| Model | NDCG@10 | Coverage | Diversity | Novelty (bits) | Exposure Gini |
|---|---|---|---|---|---|
| Hybrid: adaptive | 0.2785 | 68.2% | 0.909 | 8.53 | 0.679 |
| Hybrid: full + tags* | 0.2780 | 66.1% | 0.903 | 8.54 | 0.693 |
| Hybrid: full | 0.2759 | 67.0% | 0.902 | 8.55 | 0.686 |
| Hybrid: rank fusion | 0.2746 | 67.9% | 0.914 | 8.50 | 0.681 |
| Collaborative models only (ablation) | 0.2698 | 70.0% | 0.927 | 8.51 | 0.664 |
| Hybrid: matrix factorization + TF-IDF | 0.2662 | 68.5% | 0.903 | 8.65 | 0.662 |
| Matrix factorization | 0.2610 | 69.7% | 0.929 | 8.55 | 0.657 |
| LightGCN | 0.2446 | 67.1% | 0.929 | 8.45 | 0.698 |
| User KNN | 0.2389 | 52.1% | 0.929 | 7.88 | 0.821 |
| Item KNN | 0.2305 | 72.5% | 0.924 | 9.06 | 0.645 |
| TF-IDF + tags* | 0.1567 | 56.4% | 0.884 | 9.16 | 0.743 |
| MiniLM | 0.1227 | 54.0% | 0.868 | 9.19 | 0.765 |
| TF-IDF | 0.1185 | 57.5% | 0.857 | 9.25 | 0.743 |
| SPECTER | 0.1118 | 52.0% | 0.875 | 9.25 | 0.777 |
| Popularity | 0.0122 | 0.1% | 0.944 | 5.15 | 0.999 |

### Speed and memory

| Model | Fit (s) | Memory (MB) | One request, median (ms) | p95 (ms) | Researchers/s in batch |
|---|---|---|---|---|---|
| Matrix factorization | 27.6 | 36.0 | 3.2 | 3.7 | 2,104 |
| User KNN | 0.4 | 2.2 | 0.7 | 1.4 | 2,900 |
| Item KNN | 1.8 | 55.3 | 0.9 | 1.5 | 1,534 |
| TF-IDF | 0.8 | 112.8 | 4.4 | 6.4 | 284 |
| MiniLM | 0.1 | 34.6 | 15.3 | 41.1 | 59 |
| Tags only | 0.1 | 13.3 | 1.5 | 3.0 | 999 |
| Hybrid: matrix factorization + TF-IDF | 28.4 | 148.8 | 7.7 | 11.7 | 190 |
| Hybrid: full | 30.7 | 240.9 | 28.4 | 51.5 | 32 |

### Scalability

| Model | Share of data | Researchers | Papers | Bookmarks | Fit (s) | Memory (MB) | One request (ms) |
|---|---|---|---|---|---|---|---|
| Matrix factorization | 25% | 1,359 | 4,245 | 10,296 | 6.36 | 9.0 | 1.0 |
| Matrix factorization | 50% | 2,773 | 8,490 | 40,629 | 10.02 | 18.0 | 2.1 |
| Matrix factorization | 100% | 5,551 | 16,980 | 164,076 | 26.25 | 36.0 | 2.7 |
| Item KNN | 25% | 1,359 | 4,245 | 10,296 | 0.03 | 1.2 | 0.5 |
| Item KNN | 50% | 2,773 | 8,490 | 40,629 | 0.21 | 8.8 | 0.7 |
| Item KNN | 100% | 5,551 | 16,980 | 164,076 | 1.71 | 55.3 | 1.1 |
| User KNN | 25% | 1,359 | 4,245 | 10,296 | 0.01 | 0.2 | 0.5 |
| User KNN | 50% | 2,773 | 8,490 | 40,629 | 0.08 | 0.9 | 0.6 |
| User KNN | 100% | 5,551 | 16,980 | 164,076 | 0.46 | 2.2 | 0.6 |
