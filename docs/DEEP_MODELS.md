# Step 3: embeddings and deep learning

Same protocol as Step 2 (see MODELS.md): settings chosen on validation, one final score on test.

## Models

| Model | Type | What we train |
|---|---|---|
| MiniLM (`all-MiniLM-L6-v2`) | Pretrained general transformer, 384 numbers per paper | Nothing; used as it is |
| SPECTER (`allenai-specter`) | Pretrained transformer for scientific papers, trained with citations, 768 numbers | Nothing; used as it is |
| LightGCN | Graph neural network on the researcher-paper graph | All researcher and paper vectors |

Each paper is encoded once from its title and abstract, cut at 256 tokens to stay feasible without a GPU.

### Researcher profiles

- **Average:** the mean of the vectors of the researcher's papers.
- **Several interests:** a candidate is scored by its mean similarity to the researcher's *n* closest papers.
- **Centring:** the mean paper vector is subtracted, because pretrained vectors share a common direction.

Validation NDCG@10:

| | Average | Average, centred | 5 closest papers | 5 closest, centred |
|---|---|---|---|---|
| MiniLM | 0.068 | 0.074 | 0.078 | 0.081 |
| SPECTER | 0.047 | 0.069 | 0.059 | 0.075 |

Both ideas help both models, and centring helps SPECTER the most.

### LightGCN

Two layers, trained with a sampled softmax loss (the original BPR loss needs many more epochs), early stopping on
validation. Best of six configurations: 256 dimensions, temperature 0.1, 30 epochs. Going from 64 to 128 dimensions
raised validation NDCG from 0.135 to 0.143; 256 gave only 0.144.

## Test results

| Model | P@10 | R@10 | NDCG@10 (95% CI) | MAP@10 | MRR@10 | Coverage |
|---|---|---|---|---|---|---|
| Collaborative: matrix factorization | 0.1569 | 0.2514 | 0.2610 (0.2538-0.2693) | 0.1806 | 0.3847 | 69.7% |
| Deep collaborative: LightGCN | 0.1469 | 0.2372 | 0.2446 (0.2377-0.2516) | 0.1630 | 0.3711 | 67.1% |
| Collaborative: user KNN | 0.1435 | 0.2279 | 0.2389 (0.2319-0.2462) | 0.1634 | 0.3599 | 52.1% |
| Collaborative: item KNN | 0.1382 | 0.2195 | 0.2305 (0.2229-0.2382) | 0.1609 | 0.3407 | 72.5% |
| Content: TF-IDF + tags | 0.0915 | 0.1597 | 0.1567 (0.1510-0.1622) | 0.0901 | 0.2659 | 56.4% |
| Content: MiniLM embeddings | 0.0721 | 0.1345 | 0.1227 (0.1180-0.1276) | 0.0673 | 0.2057 | 54.0% |
| Content: TF-IDF | 0.0699 | 0.1291 | 0.1185 (0.1139-0.1229) | 0.0637 | 0.2034 | 57.5% |
| Content: SPECTER embeddings | 0.0659 | 0.1216 | 0.1118 (0.1071-0.1166) | 0.0609 | 0.1895 | 52.0% |
| Popularity (baseline) | 0.0078 | 0.0124 | 0.0122 (0.0108-0.0138) | 0.0053 | 0.0273 | 0.1% |

Figure: `reports/figures/results_step3_ndcg.png`. Paired comparisons: `scripts/compare_pairs.py`.

- **Matrix factorization remains the best model.** Its lead over LightGCN is significant (95% interval 0.013 to 0.020).
- **LightGCN is second**, slightly but significantly ahead of user KNN (+0.006, interval 0.002 to 0.010).
- **Embeddings and TF-IDF are close.** MiniLM leads TF-IDF text by 0.004 (interval 0.0003 to 0.008): barely significant
  and negligible in practice.
- **SPECTER is the weakest of the three text models** (0.112), although it was trained on scientific papers. A possible
  explanation is that it was trained to recognise citation links, not shared readership. We did not test this.
- **Text finds different papers.** 2,062 of the 3,879 correct papers found by TF-IDF (53%), and 2,096 of 4,003 found by
  MiniLM (52%), are missed by matrix factorization. This is the main argument for a hybrid.

## Limitations

- Matrix factorization was tuned on more configurations than LightGCN, which was only tried with two layers.
- The 256-token cut removes the end of long abstracts, which may penalise the embedding models.
- Neither text model was fine-tuned on our data; that would need a GPU.
- 8-bit compression of SPECTER was tried for speed and rejected: vectors kept only 0.86 cosine similarity to the originals.

## Sources

- Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019 (sentence-transformers library).
- Wang et al., *MiniLM*, NeurIPS 2020.
- Cohan et al., *SPECTER: Document-level Representation Learning using Citation-informed Transformers*, ACL 2020.
- He et al., *LightGCN*, SIGIR 2020. <https://arxiv.org/abs/2002.02126>
- Wu et al., *On the Effectiveness of Sampled Softmax Loss for Item Recommendation*, 2022.
