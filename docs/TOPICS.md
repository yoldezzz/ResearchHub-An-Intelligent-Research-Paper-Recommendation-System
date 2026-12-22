# Step 5: topics, taxonomy and classification

## Method

1. MiniLM paper embeddings are centred and compressed to 50 dimensions (PCA).
2. KMeans groups the papers into 60 topics.
3. Class-based TF-IDF, the method introduced by BERTopic, finds each topic's characteristic words.
4. Ward clustering of the topic centres gives 12 broad fields (best silhouette among 6, 8, 10, 12 and 14 fields: 0.162).
5. Topic and field names were written by hand from the words and tags. The method itself only outputs keywords.

## Choice of the topic method

| Method | Topics | Papers without topic | Coherence (NPMI) | Tag agreement | Stability (ARI) |
|---|---|---|---|---|---|
| kmeans k=40 | 40 | 0% | 0.290 | 5.35 | 0.82 |
| kmeans k=60 | 60 | 0% | 0.309 | 6.25 | 0.74 |
| kmeans k=80 | 80 | 0% | 0.301 | 6.90 | 0.64 |
| kmeans k=100 | 100 | 0% | 0.307 | 7.28 | 0.64 |
| kmeans k=130 | 130 | 0% | 0.302 | 7.91 | 0.56 |
| bertopic min_size=30 | 117 | 26% | 0.310 | 8.23 | 0.59 |
| bertopic min_size=60 | 64 | 24% | 0.308 | 4.91 | 0.48 |

- *Coherence*: do the topic's words really occur together? *Tag agreement*: how many times more similar are the user tags of
  two papers in one topic than of two random papers? Tags are not used to build topics, so this is an independent check.
  *Stability*: agreement between two runs with different random seeds.
- KMeans with 60 topics was chosen: coherence equal to BERTopic, good stability, and every paper gets a topic, which the
  application needs. BERTopic leaves about a quarter of the papers out.
- With 117 topics BERTopic has a higher tag agreement (8.23), but only on the 75% of papers it keeps.

## Taxonomy

| Field | Papers | Topics |
|---|---|---|
| **Software & Computer Systems** | 1,694 | Programming Languages, Wireless Networks, Parallel Computing & Hardware, Software Architecture, Distributed & Peer-to-Peer Systems, Software Development |
| **Social Science, Education & HCI** | 2,880 | Human-Computer Interaction, Social Theory & Philosophy, Online Communities, Technology, Media & Culture, Education & E-Learning, Psychology & Cognition, Knowledge Management & Innovation, Scholarly Publishing & Citations, Language & Linguistics, Clinical Trials & Health |
| **Machine Learning & Statistics** | 1,598 | Computer Vision, Machine Learning, Optimization, Statistics & Econometrics, Bayesian Methods, Clustering & Data Mining |
| **Systems Biology & Proteins** | 1,584 | Protein Structure & Docking, Gene & Metabolic Networks, Systems & Synthetic Biology, Protein Interactions, Molecular Dynamics |
| **Genomes & Evolution** | 1,719 | Molecular Evolution, Genome Sequencing & Assembly, Sequence Alignment, Phylogenetics, Microbial Communities, Bacterial Genomics |
| **Neuroscience** | 1,148 | Neural Coding, Reward & Decision Making, Visual Perception, Brain Imaging |
| **Networks & Complex Systems** | 832 | Network Science, Cooperation & Game Theory, Complex Systems & Agents |
| **Web, Search & Text** | 1,818 | Information Retrieval, Natural Language Processing, Social Tagging, Semantic Web, Biomedical Text Mining, Recommender Systems |
| **Gene Regulation & Disease** | 2,278 | MicroRNA, Human Genetics & GWAS, Gene Expression & Microarrays, Epigenetics & Chromatin, RNA Sequencing & Splicing, Transcription Factor Binding, Cancer, Stem Cells & Aging, Yeast Genetics |
| **Physics & Optics** | 471 | Optics & Microscopy, Quantum Physics |
| **Biological Databases & Ontologies** | 537 | Bioinformatics Databases & Tools, Biomedical Ontologies |
| **Ecology & Climate** | 421 | Ecology & Biodiversity, Climate Change |

Files: `data/taxonomy/topics.json` (names, words, tags) and `data/taxonomy/paper_topics.csv` (topic, field and second closest
topic of each paper). Map: `reports/figures/step5_topic_map.png`.

Researchers' interests are focused but not single-topic: the median researcher has saved papers from
6 topics in 3 fields, with 69% of the papers in their main field.

## Classification of papers

Task: predict which of the 50 most common topical tags researchers gave to a paper, from its title and abstract only.
Logistic regression, one classifier per tag; 9,386 papers for training, 1,341 for the threshold, 2,682 unseen papers for testing.

| Features | Micro F1 | Macro F1 | Mean average precision |
|---|---|---|---|
| tfidf | 0.551 | 0.539 | 0.527 |
| minilm | 0.524 | 0.516 | 0.518 |
| average of both | 0.569 | 0.558 | 0.550 |
| always the most common tag | 0.095 | - | 0.040 |

- Combining words and embeddings is better than either alone, as in the hybrid recommender.
- Easiest tags: microrna, mirna, yeast, ngs. Hardest: community, systems_biology, machine_learning, which are broad.
- Use: suggesting tags for the 3,571 papers that have none.

## Limitations

- Topics have soft borders (stability 0.74): a paper between two topics may change side, so the second closest topic is kept.
- The hierarchy follows text similarity, not an official classification. Some fields mix areas, for example "Social Science,
  Education & HCI" also contains Clinical Trials & Health.
- Tags are incomplete: a correct prediction counts as an error if nobody used that tag, so real quality is probably higher.
- This is a taxonomy, not a formal ontology: it has "is part of" links only.
- Conferences cannot be classified because the dataset has no venue information.

## Sources

- Grootendorst, *BERTopic: Neural topic modeling with a class-based TF-IDF procedure*, 2022. <https://arxiv.org/abs/2203.05794>
- McInnes et al., *UMAP*, 2018. Roeder et al., *Exploring the Space of Topic Coherence Measures*, WSDM 2015.
