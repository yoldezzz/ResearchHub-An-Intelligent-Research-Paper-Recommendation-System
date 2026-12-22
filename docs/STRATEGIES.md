# Step 7: advanced recommendation strategies

All five strategies of the assignment are implemented in `src/researchhub/service.py`, on top of the hybrid engine.
Experiments: `scripts/evaluate_strategies.py`.

## 4.5 Diversity

**Method:** Maximal Marginal Relevance. Papers are chosen one at a time: *trade* x relevance - (1 - *trade*) x similarity to the
closest paper already chosen, among the 100 best hybrid candidates.

**Choice:** the most diverse setting that keeps 95% of validation NDCG: trade = 0.6. Test results, 2,000 researchers:

| Trade | NDCG@10 | Recall@10 | Diversity | Topics in the list |
|---|---|---|---|---|
| 1.0 | 0.2864 | 0.2752 | 0.908 | 3.23 |
| 0.9 | 0.2868 | 0.2756 | 0.911 | 3.32 |
| 0.8 | 0.2871 | 0.2762 | 0.915 | 3.48 |
| 0.7 | 0.2866 | 0.2758 | 0.920 | 3.7 |
| 0.6 | 0.2843 | 0.2720 | 0.926 | 3.98 |
| 0.5 | 0.2775 | 0.2648 | 0.936 | 4.5 |
| 0.3 | 0.2330 | 0.2083 | 0.960 | 6.08 |

The chosen setting raises the number of topics from 3.23 to 3.98 while NDCG goes from 0.286 to 0.284.
MMR uses embeddings; diversity is measured with TF-IDF, so the method is not judged by its own criterion.

## 4.4 Cold start

**Method:** before any paper is saved, popular papers, taken in turn from the topics the person selects. From the first saved
paper, the normal hybrid takes over.

**Experiment:** 500 researchers were removed completely from training, then introduced as new users.

| What the new user gives | NDCG@10 | Recall@10 | At least one correct paper |
|---|---|---|---|
| Popular papers | 0.013 | 0.015 | 8% |
| Picks 3 topics | 0.039 | 0.045 | 20% |
| Saves 1 paper | 0.078 | 0.088 | 30% |
| Saves 3 papers | 0.106 | 0.143 | 44% |
| Saves 5 papers | 0.140 | 0.165 | 51% |
| 3 topics + 3 papers | 0.108 | 0.144 | 45% |
| Full history | 0.275 | 0.267 | 67% |

- Choosing topics is about three times better than popularity; one saved paper doubles it again.
- Researchers unseen in training reach 0.275 with their full history: no retraining is needed for new users.
- The application should therefore ask new users to pick topics, then to save at least 3 to 5 papers.
- The selected topics are simulated by the three main topics of the person's library, which is slightly optimistic.

### Declared preferences after sign-up

New readers must choose at least one topic. They can also give an occupation, and later like papers or put them on a watchlist.

- **Saved, liked and watchlist papers count the same.** The dataset only contains bookmarks, so different weights could not be tested.
- **Chosen topics add 1.0 to the score.** `evaluate_strategies.py preferences` tried strengths from 0 to 4 on half of the 500 new researchers.
  On the other half, NDCG@10 without and with 1.0 is 0.090 / 0.089 (1 saved paper), 0.115 / 0.116 (3), 0.133 / 0.134 (5), 0.167 / 0.165 (10).
  So chosen topics do not measurably improve accuracy once papers are saved, and 1.0 does little harm; stronger values hurt longer histories.
- **Places are kept for followed topics**, so that editing the profile visibly changes the list. Below 12 saved papers, five of the ten places are
  shared between the followed topics; from 12 on, two places. The last followed topic comes first, and added papers start at position 3.
  Below 12 saved papers this costs accuracy: NDCG@10 goes from 0.1085 to 0.0965 with 3 saved papers (95% interval of the difference
  -0.0176 to -0.0063) and from 0.1522 to 0.1392 with 10 (-0.0204 to -0.0062). It is a choice in favour of the reader's control.
  The two places used from 12 saved papers on were not measured again in this form.
- **Keywords** are matched with TF-IDF and add up to 1.0. Before anything is saved, every second paper comes from this match.
- **Occupation**, before anything is saved and without keywords: every second paper is an introduction or survey (student, curious reader)
  or a recently added paper (other occupations). Introductions are found by words in the title. Below 12 saved papers, up to two such papers
  from the followed topics stay in the list.
- **"Not for me"** removes the paper for good and takes up to 3.0 points from similar papers (MiniLM), unless they are closer to a paper the reader
  likes. `evaluate_strategies.py dislikes`, three simulated refusals, final half of the new researchers: similar papers in the next ten fall from
  4.4 to 3.6 (3 saved papers) and from 3.0 to 2.3 (10 saved). NDCG@10 goes from 0.157 to 0.162 and from 0.203 to 0.203; on the other half it
  loses 0.003 and 0.004. No significant change. The dataset has no dislikes, so refusals are recommended papers that the person never saved.
  These scores use known answers to choose the refusals and cannot be compared with the other tables.
- Keywords and occupation have **not been evaluated**: the dataset contains neither.

## 4.3 Discovery

**Method:** each unread topic is scored by co-reading (do people who read your topics also read it?) and closeness of the texts.

**Experiment:** all papers of one secondary topic are hidden from a researcher; can it be found among the unread topics? 1,251 cases,
topic links learned from other researchers, weight chosen on a separate group (70% text).

| Method | Found in top 3 | Found in top 5 | MRR |
|---|---|---|---|
| Random topic | 6% | 10% | 0.088 |
| Most read topics | 12% | 21% | 0.146 |
| Closest text only | 60% | 72% | 0.531 |
| Co-reading only | 62% | 73% | 0.530 |
| Combined | 63% | 74% | 0.548 |

Combining both signals is best, but only slightly. Nearby topics are partly easy because topic borders are soft (see TOPICS.md).

## 4.2 Trends

**Limit of the data:** there are no dates. Papers are cut into 40 equal slices in the order they were added to CiteULike. This order follows
real publication years well only for recent papers (see DATA.md), so a trend compares the newest tenth of papers with the two
tenths before it. It means growing **interest on CiteULike**, not growing publication.

**Detection:** two-proportion z-test with Benjamini-Hochberg correction (q < 0.05). 7 topics rise and 16 fall.

| Rising topic | Before | Recent | Forecast, next slice | q-value |
|---|---|---|---|---|
| Genome Sequencing & Assembly | 3.69% | 8.73% | 9.51% | 3.2e-12 |
| RNA Sequencing & Splicing | 1.98% | 5.84% | 7.08% | 8e-12 |
| Human Genetics & GWAS | 2.83% | 7.02% | 7.58% | 5.2e-11 |
| Bioinformatics Databases & Tools | 2.98% | 5.07% | 6.32% | 0.0013 |
| Bacterial Genomics | 1.15% | 2.18% | 2.39% | 0.018 |
| Gene & Metabolic Networks | 2.45% | 3.66% | 2.88% | 0.046 |
| Biomedical Ontologies | 2.24% | 3.36% | 3.28% | 0.048 |

| Falling topic (first 5) | Before | Recent | Forecast, next slice | q-value |
|---|---|---|---|---|
| Social Theory & Philosophy | 3.3% | 0.29% | 0.3% | 2.3e-10 |
| Social Tagging | 2.83% | 1.06% | 0.82% | 0.0007 |
| Online Communities | 2.62% | 1.0% | 0.84% | 0.0013 |
| Education & E-Learning | 1.95% | 0.59% | 0.46% | 0.0013 |
| Knowledge Management & Innovation | 1.53% | 0.35% | 0.18% | 0.0013 |

Part of these changes may come from new communities joining the site rather than from science itself.

**Forecasting:** one-step forecasts on the last 8 slices, using only earlier slices. Mean absolute error in percentage points:

| Method | All 60 topics | 10 fastest-changing topics |
|---|---|---|
| exponential smoothing 0.5 | 0.732 | 1.149 |
| mean of last 4 | 0.755 | 1.282 |
| exponential smoothing 0.3 | 0.770 | 1.312 |
| linear trend (last 8) | 0.780 | 1.192 |
| last value | 0.804 | 1.091 |
| Holt damped trend | 0.855 | 1.361 |
| mean of all | 1.345 | 2.439 |

Exponential smoothing is best overall; for fast-changing topics the last value is best. More complex trend models do not help on
such short, noisy series. The best method was picked on these same slices, so its advantage may be slightly overstated.

**Recommendation:** two separate lists, both ordered by number of readers among the newest papers (at most two per topic).

1. *In your subjects*: followed topics and the five most-read ones, whether or not they grow.
2. *Growing in other subjects*: the rising topics the researcher does not read, fastest first, without personalisation.

All seven rising topics are in biology, so a single list showed only biology to a computer scientist without saying why. This choice
is a design decision; its effect on readers was not measured.

## 4.1 Interest-based

Uses only what the texts say (TF-IDF and MiniLM), without other researchers. The person can add keywords and topics, and hide topics.
The accuracy of the text models alone is reported in DEEP_MODELS.md; the effect of manual keywords was not measured, because the
dataset has no such inputs.

## Most cited papers

The dataset contains citation links between its own papers, without direction. The application therefore shows the "most
connected" papers, which is close to, but not the same as, most cited.

## Sources

- Carbonell & Goldstein, *The Use of MMR, Diversity-Based Reranking*, SIGIR 1998.
- Benjamini & Hochberg, *Controlling the False Discovery Rate*, 1995.
- statsmodels library (Holt damped trend).
