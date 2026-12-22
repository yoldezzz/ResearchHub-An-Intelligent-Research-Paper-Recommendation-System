# Step 6: explainable recommendations

## Workflow (assignment section 5)

1. **Generate:** the engine (`src/researchhub/engine.py`) ranks papers with the adaptive hybrid for any list of saved papers.
2. **Identify evidence:** shared terms, similar abstracts, similar researchers, papers saved together, topic, citations.
3. **Explain:** fixed rules (`src/researchhub/explain.py`) turn evidence into sentences.
4. **Display:** reasons are shown with each paper, strongest first.

Explanations use rules, not a language model, so they cannot invent facts.

## Rules

| Rule | Condition | Sentence | Basis |
|---|---|---|---|
| Reading pattern | A saved paper gives over 15% of the matrix factorization score | "Suggested because of X in your lists." | Matrix factorization |
| Similar researchers | At least 2 of the 50 nearest researchers saved it | "7 of the 50 researchers most like you saved it." | User KNN |
| Saved together | At least 2 researchers saved both | "4 researchers saved it together with X." | Item KNN |
| Shared terms | At least 2 informative terms in common | "It shares key terms with your papers: multilevel, latent..." | TF-IDF |
| Close meaning | Embedding similarity of at least 0.35 | "Its abstract is close in meaning to X." | MiniLM |
| Chosen topic | The reader follows the topic | "You chose the topic Machine Learning." | Declared preference |
| Keywords | The paper contains keywords the reader added | "It matches your keywords: text mining." | Declared preference |
| Topic | Always | "Topic: Statistics & Econometrics, like 6 of your 13 papers." | Supporting fact |
| Citation | A citation links it to a saved paper | "A citation links it to X." | Supporting fact |

### Two wordings of the same facts

The table gives the wording shown to the administrator. Readers see the same facts in everyday language (`frontend/src/Why.jsx`): one sentence
("Because you liked X"), two short labels ("6 readers like you"), and the other reasons after a click on "Why this paper?".
The sentence is the strongest reason. If two cards above already opened with the same one, the next strongest is used, so that the page
does not repeat itself. Every reason shown remains true for that paper.

Model reasons are ordered by their contribution to the score. Topic and citation are true facts that the score does **not**
use, so they are shown separately as supporting information. The direction of a citation is unknown in the dataset.

Matrix factorization is normally hard to explain. Following Hu, Koren & Volinsky (2008), its score is split exactly into one
contribution per saved paper, which shows the papers that caused a recommendation.

## Why the top 5 are in that order

The hybrid score is a sum of five parts, so the gap between two papers can be split exactly into "what similar researchers
saved" and "similarity of the text". Example from researcher 1200:

> #2 is above #3 because of what similar researchers saved (+3.44), although it is weaker on similarity of the text to your papers (-0.37).

Papers whose scores differ by less than 2% are described as almost tied.

## Evaluation (`scripts/evaluate_explanations.py`)

800 random researchers, 8,000 recommendations:

| Check | Result |
|---|---|
| Engine NDCG@10, against the evaluated hybrid on the same researchers | 0.2838 / 0.2837 |
| Recommendations with at least one model reason | 99.9% |
| Recommendations with at least two | 99.7% |
| Average number of model reasons | 4.45 of 5 |

**Fidelity (deletion test, 250 researchers).** The saved papers named in the explanation of the first recommendation were
removed from the history, and the score of that recommendation was computed again.

| Removed | Mean change of the score |
|---|---|
| Papers named in the explanation | -2.03 |
| Same number of other saved papers | +0.26 |

The drop was larger for the named papers in all 250 cases (Wilcoxon p < 0.001). The explanations name papers that really
drive the recommendation. This is expected from their design; the test confirms that the implementation does it.

## Limitations

- Fidelity shows that explanations match the model, not that users find them useful. That would need a user study.
- Thresholds were set by judgement, not tuned.
- Author-based explanations are impossible: the dataset has no authors.

## Source

- Hu, Koren & Volinsky, *Collaborative Filtering for Implicit Feedback Datasets*, ICDM 2008, section 5.
