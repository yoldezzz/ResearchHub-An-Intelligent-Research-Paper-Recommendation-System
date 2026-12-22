"""Build the taxonomy: 60 topics grouped into 12 fields. Writes data/taxonomy/*.

Names were written by hand after reading each topic's words and tags. Each name is tied to one
characteristic word, so a different clustering result stops the script instead of mislabelling.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, topics

OUT = config.ROOT / "data" / "taxonomy"
TAXONOMY = {  # field: {topic id: (name, word that must be among the topic's top words)}
    "Software & Computer Systems": {
        7: ("Software Development", "software"), 10: ("Wireless Networks", "wireless"),
        14: ("Programming Languages", "programming"), 23: ("Distributed & Peer-to-Peer Systems", "peer-to-peer"),
        44: ("Parallel Computing & Hardware", "hardware"), 51: ("Software Architecture", "architecture")},
    "Social Science, Education & HCI": {
        3: ("Online Communities", "online"), 6: ("Psychology & Cognition", "cognitive"),
        11: ("Knowledge Management & Innovation", "knowledge"), 22: ("Social Theory & Philosophy", "political"),
        25: ("Human-Computer Interaction", "usability"), 29: ("Scholarly Publishing & Citations", "citation"),
        30: ("Education & E-Learning", "students"), 49: ("Language & Linguistics", "linguistic"),
        53: ("Clinical Trials & Health", "patients"), 54: ("Technology, Media & Culture", "media")},
    "Machine Learning & Statistics": {
        13: ("Computer Vision", "image"), 17: ("Bayesian Methods", "bayesian"),
        21: ("Clustering & Data Mining", "clustering"), 33: ("Optimization", "optimization"),
        38: ("Statistics & Econometrics", "regression"), 55: ("Machine Learning", "classification")},
    "Systems Biology & Proteins": {
        2: ("Gene & Metabolic Networks", "regulatory"), 8: ("Systems & Synthetic Biology", "biological"),
        9: ("Protein Structure & Docking", "docking"), 27: ("Molecular Dynamics", "dynamics"),
        50: ("Protein Interactions", "interactions")},
    "Genomes & Evolution": {
        15: ("Molecular Evolution", "selection"), 16: ("Microbial Communities", "microbial"),
        18: ("Genome Sequencing & Assembly", "assembly"), 34: ("Phylogenetics", "phylogenetic"),
        41: ("Bacterial Genomics", "bacterial"), 43: ("Sequence Alignment", "alignment")},
    "Neuroscience": {
        19: ("Visual Perception", "visual"), 26: ("Neural Coding", "spike"),
        36: ("Reward & Decision Making", "reward"), 37: ("Brain Imaging", "fmri")},
    "Networks & Complex Systems": {
        12: ("Cooperation & Game Theory", "cooperation"), 32: ("Network Science", "graph"),
        47: ("Complex Systems & Agents", "agents")},
    "Web, Search & Text": {
        1: ("Information Retrieval", "retrieval"), 28: ("Natural Language Processing", "extraction"),
        39: ("Recommender Systems", "recommender"), 42: ("Semantic Web", "rdf"),
        57: ("Social Tagging", "tagging"), 59: ("Biomedical Text Mining", "medline")},
    "Gene Regulation & Disease": {
        0: ("Cancer, Stem Cells & Aging", "tumor"), 4: ("RNA Sequencing & Splicing", "splicing"),
        35: ("Human Genetics & GWAS", "variants"), 40: ("Epigenetics & Chromatin", "chromatin"),
        45: ("Yeast Genetics", "yeast"), 46: ("Gene Expression & Microarrays", "microarray"),
        48: ("Transcription Factor Binding", "motif"), 56: ("MicroRNA", "mirna")},
    "Physics & Optics": {
        5: ("Quantum Physics", "entanglement"), 31: ("Optics & Microscopy", "optical")},
    "Biological Databases & Ontologies": {
        20: ("Biomedical Ontologies", "ontologies"), 58: ("Bioinformatics Databases & Tools", "database")},
    "Ecology & Climate": {
        24: ("Climate Change", "climate"), 52: ("Ecology & Biodiversity", "species")}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    z = topics.reduce(np.load(config.PROCESSED / "emb_minilm.npy"))
    labels = topics.kmeans(z, 60).labels_
    counts, vocab = topics.count_words((papers.title + ". " + papers.abstract).tolist())
    words, _ = topics.topic_words(counts, labels, vocab)
    centres = np.stack([z[labels == k].mean(0) for k in range(60)])
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    groups = AgglomerativeClustering(len(TAXONOMY)).fit_predict(centres)

    assert sorted(k for t in TAXONOMY.values() for k in t) == list(range(60))
    for field, members in TAXONOMY.items():
        if len({groups[k] for k in members}) != 1:
            raise SystemExit(f"clustering changed: '{field}' is no longer one group")
        for k, (name, word) in members.items():
            if word not in words[k]:
                raise SystemExit(f"clustering changed: topic {k} is no longer '{name}' ({words[k]})")

    tags = sparse.load_npz(config.PROCESSED / "tags.npz")
    tag_names = json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8"))
    base = np.asarray(tags.mean(0)).ravel()
    fields = list(TAXONOMY)
    entries = []
    for f, members in enumerate(TAXONOMY.values()):
        for k, (name, _) in members.items():
            share = np.asarray(tags[labels == k].mean(0)).ravel()
            top = np.argsort(-share * np.log(np.maximum(share, 1e-9) / base))[:8]
            entries.append({"topic": k, "name": name, "field": f, "field_name": fields[f],
                            "papers": int((labels == k).sum()), "words": words[k], "tags": [tag_names[i] for i in top]})
    (OUT / "topics.json").write_text(json.dumps(sorted(entries, key=lambda e: e["topic"]), indent=1), encoding="utf-8")

    sim = z @ centres.T  # a paper can be near several topics: keep the second one too
    sim[np.arange(len(z)), labels] = -np.inf
    field_of = np.array([e["field"] for e in sorted(entries, key=lambda e: e["topic"])])
    pd.DataFrame({"paper_id": papers.paper_id, "topic": labels, "field": field_of[labels],
                  "second_topic": sim.argmax(1)}).to_csv(OUT / "paper_topics.csv", index=False)
    np.save(config.PROCESSED / "topic_centres.npy", centres)
    print(pd.Series(field_of[labels]).map(dict(enumerate(fields))).value_counts().to_string())


if __name__ == "__main__":
    main()
