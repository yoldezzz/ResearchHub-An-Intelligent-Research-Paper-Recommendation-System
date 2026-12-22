# Dataset exploration and preprocessing

All numbers are produced by `scripts/preprocess.py` and `scripts/explore.py`.

## What the dataset contains

| Quantity | Value |
|---|---|
| Researchers | 5,551 |
| Papers | 16,980 |
| Bookmarks | 204,986 (matrix 99.78% empty) |
| Bookmarks per researcher | min 10, median 22, mean 36.9, max 403 |
| Bookmarks per paper | min 1, median 9, mean 12.1, max 321 |
| Citation links | 44,661 undirected; 5,299 papers have none |
| Raw tags | 46,391, of which 27,283 are used on a single paper |

The most bookmarked 20% of papers receive 45% of all bookmarks.

**Not available:** authors, publication dates, venues, bookmark timestamps.

## Problems found and decisions

| Problem | Decision | Reason |
|---|---|---|
| `raw-data.csv` IDs start at 1, all other files at 0 | Convert to 0-based | Avoids attaching every abstract to the wrong paper |
| Mixed UTF-8 / Latin-1 lines and double-encoded characters | Decode line by line, then repair | Keeps names such as "Barabási" searchable. 52 abstracts still match the corruption pattern |
| LaTeX and HTML remains | Convert accents, strip commands and known HTML tags only | A generic `<...>` filter would delete text such as `p<a and b>c` |
| 44 abstracts that are not (fully) English | Keep and flag (`is_english`) | They have real bookmarks; collaborative filtering can still use them |
| 25 records duplicating another record of the same work | Keep and link (`work_id`) | Merging would break the published IDs; the link prevents recommending a work already read |
| 550 abstracts longer than 350 words (up to 8,733) | Keep | Some contain full article text; text models must limit their influence |
| Tag variants (`network` / `networks`) and rare tags | Merge, keep tags on 5+ papers: 6,746 remain | Rare tags cannot connect papers |
| Library tags (`to_read`, `file_import_...`) | Remove | They describe reading status, not topics |
| Opinion tags (`classic`, `seminal`, `must-read`, `interesting`) | Also used for the *Readers' pick* label | They praise a paper |
| 96 papers citing themselves | Remove the self-links | No information |

There are no missing titles or abstracts and no duplicate bookmarks. 3,571 papers have no usable tag.

## Train / validation / test split

Per-researcher random holdout with seed 42: about 70% / 10% / 20%
(143,629 / 20,447 / 40,910 bookmarks). A temporal split is impossible without timestamps.
Validation is for tuning; test is used only for final results.

- 90 papers have no training bookmark, so pure collaborative filtering cannot recommend them.
  They account for 110 test bookmarks, which stay in the evaluation.
- **Possible tag leakage:** tags were written by the researchers who bookmarked the papers, and
  the files do not say by whom. A tag may therefore reflect a held-out bookmark. Content models
  must be reported both with and without tags.

## Order as a substitute for time

`citeulike_id` gives the order in which papers were **added to CiteULike**, not their publication date. An old paper can be
added late. It therefore measures what users were saving at the time (interest), not what was being published.

Check against real publication years from Crossref (`scripts/check_time_proxy.py`; 100 random papers, 73 matched by title):

- Spearman correlation between ID and year: **0.61**.
- Last three deciles: median years 2007, 2008 and 2009, with very little spread. Recent IDs are a good time signal.
- First seven deciles: median years stay between 2000 and 2005, with many older papers. Early order says little about publication date.
- Two matches dated 2016 are later than the dataset itself, so they are wrong matches or reprints. They were kept.

Example: the tag "sequencing" rises from under 1% to about 18% of tagged papers between the oldest and newest deciles
(`reports/figures/05_topic_share_by_id_order.png`). This shows growing interest among CiteULike users, not necessarily more
publications. Trend analysis should rely on the most recent deciles and state this limit.

## Readers' picks

`scripts/reader_picks.py` finds the 449 papers (2.6%) that carry an opinion tag: 250 *classic* (`classic`, `seminal`, `landmark`...),
79 *must-read* (`must-read`, `keypaper`, `important`, `recommended`...) and 120 *favourite* (`interesting`, `awesome`, `fivestar`...).
The words were chosen by hand. Ambiguous ones are left out, such as `essential` (often essential genes), `key`, `cool` and `good`.

On the website, a paper also becomes a pick when at least 3 different members like it or put it on their watchlist. The number 3 is a
choice, not a measured optimum. Demo profiles and the administrator are not counted.

**Limits:** a tag does not say who wrote it or when, and one person is enough. Picks are a label and a search filter; they never change a
recommendation score, and their effect was not evaluated. These tags still belong to the tag text used by the content model.
A forecast of the next picks needs several weeks of real activity and is not implemented.
