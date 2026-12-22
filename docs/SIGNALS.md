# Can the unused data improve the final model?

Script: `scripts/test_signals.py`. All numbers: `reports/signals.json`. **Nothing here is used by the application yet.**

The final hybrid only uses bookmarks and title + abstract. We tested what the dataset also contains: citation links, the order in which
papers were added, subject tags and opinion tags.

## Protocol

- Weights and networks are fitted on two thirds of the researchers with their validation bookmarks and scored on the other third, in turn. The current
  model is treated the same way, so its score is 0.1679 instead of 0.1691. Its search starts from weights chosen on all of validation, a small advantage.
- Candidates are those of the hybrid. A paper reachable only by a citation is therefore never added.
- Two ways to use a signal: one more term in the **weighted sum**, or an input of a **small neural network** (two hidden layers, 48 and 24 units, softmax
  loss over the 150 best candidates of the current model, average of three networks). It also sees how many papers the person saved and the popularity of the paper.
- The versions to test were fixed before the test data was used, and were scored on it once.

## Validation (NDCG@10, current model 0.1679)

| Added data | Weighted sum | Neural network |
|---|---|---|
| None | 0.1679 | 0.1698 |
| Citations | 0.1678 | 0.1709 |
| Order added | 0.1679 | 0.1713 |
| Tags | 0.1680 | 0.1734 |
| Opinion tags | 0.1674 | not tested alone |
| Tags inside the MiniLM text | 0.1680 | 0.1696 |
| Citations + order | 0.1687 | **0.1726** |
| Citations + order + tags | not tested | **0.1751** |
| Citations + order + tags + opinion tags | not tested | 0.1738 |
| Citations + order + LightGCN | not tested | 0.1722 |
| Citations + order + LightGCN trained with citation links | not tested | 0.1724 |

No weighted sum improves clearly: every 95% interval contains zero. LightGCN alone goes from 0.1443 to 0.1458 with citation links in its graph,
but adds nothing to the mix.

## Test (once)

| Model | P@10 | R@10 | NDCG@10 | MAP@10 | MRR@10 | NDCG gain (95% interval) |
|---|---|---|---|---|---|---|
| Current adaptive hybrid | 0.1649 | 0.2689 | 0.2785 | 0.1927 | 0.4125 | |
| Network, same data | 0.1688 | 0.2760 | 0.2857 | 0.1985 | 0.4203 | +0.0073 (0.0055 to 0.0091) |
| **Network + citations + order** | 0.1714 | 0.2812 | **0.2899** | 0.2005 | 0.4251 | +0.0114 (0.0091 to 0.0138) |
| Network + citations + order + tags* | 0.1729 | 0.2843 | 0.2931 | 0.2022 | 0.4312 | +0.0147 (0.0119 to 0.0176) |

\* Tags were written by the researchers we test on, so this result may be too optimistic (see DATA.md).

## Limits

- With the weighted sum, every explanation is an exact part of the score. A neural network does not have this property: explanations would need a new method and a new check.
- The split is random, not in time. The effect of the order added on future bookmarks is unknown.
- A new paper has no tags, and often no citations.
- The network was not tuned: one size and one training schedule were tried.
