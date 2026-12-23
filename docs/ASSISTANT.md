# Step 10: question answering (RAG)

Code: `src/researchhub/assistant.py`. Page: *Ask*. Measures: `scripts/evaluate_assistant.py`, `reports/assistant.json`.

## How it works

1. **Search, on this computer.** The question is compared with the 16,980 papers by meaning (MiniLM) and by words (TF-IDF on title and abstract).
   The two rankings are joined by reciprocal rank fusion, and the best five papers are kept.
2. **Subject absent?** If the closest paper has a cosine below 0.5, the page says so and the language model is not called.
3. **Answer.** An existing language model reads the five abstracts and writes one short answer sentence, then two to four labelled points, with the numbers of the papers.
4. **Check.** Numbers that match no given paper are removed, then every sentence without a number is removed.

**Questions about trends** ("Which topics are trending?", "Is computer vision growing?") are recognised by their wording and answered from the measured
trends (STRATEGIES.md, 4.2), without a language model. A subject that is not named exactly is replaced by the closest one, and the page says so. "Search the papers"
answers from the abstracts instead. Recognition uses fixed patterns, so unusual wording can be missed.

**Without an API key**, or if the service fails, is over its limit or cites nothing, the page shows up to three sentences copied from the
abstracts instead. The recommendation model is unchanged.

## Set up the language model (optional)

Create a free key at <https://console.groq.com/keys>, copy `.env.example` to `.env` and write the key there. `.env` is never committed.
Default: `openai/gpt-oss-120b` on Groq, free up to 10 requests per minute and 100 per day (official page, read on 23 December 2026).
Another service with the same interface can be set with `LLM_URL` and `LLM_MODEL`.

## Privacy

Only the question and five public abstracts are sent. The name, account and lists are not. The page says this when a key is set. The application does not
store questions. Groq says it does not keep them by default, but may log them for up to 30 days to solve failures or abuse.

## Search quality

The dataset has no questions with known answers. We used 500 tags of several words as queries; papers carrying the tag count as correct.

| Search | Precision@5 | At least one correct | MRR@5 |
|---|---|---|---|
| Meaning (MiniLM) | 0.239 | 58% | 0.403 |
| Words (TF-IDF) | 0.275 | 62% | 0.441 |
| **Both** | **0.282** | **64%** | **0.459** |

Precision gain of both: +0.042 over meaning (95% interval 0.026 to 0.059), +0.007 over words (-0.008 to 0.022, not significant). A correct paper that lacks
the tag counts as wrong, so these values compare methods and are not absolute quality.

The limit of 0.5 was chosen on 16 questions written by hand (absent subjects at most 0.42, present ones at least 0.64). It separates 16 other questions
correctly (0.37 and 0.59). This is a small test with clearly different subjects.

## Limits

- **The written answers were not evaluated.** The check proves that a cited paper was given to the model, not that it supports the sentence.
- Only titles and abstracts are read, and the collection is old.
- Each question is independent: there is no conversation. The assistant does not choose between tools, so it is RAG and not an agent.
- At most 6 questions per person and minute. The first question takes longer, because MiniLM is loaded then.

## Sources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS 2020.
- Cormack, Clarke, Büttcher, *Reciprocal Rank Fusion*, SIGIR 2009.
- Groq documentation: [models](https://console.groq.com/docs/models), [limits](https://console.groq.com/docs/rate-limits), [data](https://console.groq.com/docs/your-data).
