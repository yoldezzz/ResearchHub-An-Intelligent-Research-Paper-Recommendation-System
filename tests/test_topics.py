import json

import numpy as np
import pandas as pd
from scipy import sparse

from researchhub import config, topics

DIR = config.ROOT / "data" / "taxonomy"


def test_tag_agreement_detects_good_topics():
    tags = sparse.csr_matrix(np.repeat(np.eye(4, dtype=np.float32), 25, axis=0))
    good, rng = np.repeat(np.arange(4), 25), np.random.default_rng(0)
    assert topics.tag_agreement(good, tags) > 3.9
    assert topics.tag_agreement(rng.permutation(good), tags) < 1.5


def test_topic_words_are_characteristic():
    texts = ["neuron cortex spike"] * 20 + ["galaxy telescope orbit"] * 20 + ["protein enzyme cell"] * 20 \
        + ["poem novel verse"] * 20 + ["bridge concrete steel"] * 20 + ["violin sonata opera"] * 20
    counts, vocab = topics.count_words(texts)
    words, _ = topics.topic_words(counts, np.repeat(np.arange(6), 20), vocab, n=3)
    assert "neuron" in " ".join(words[0]) and "galaxy" in " ".join(words[1])


def test_saved_taxonomy_is_complete():
    info = json.loads((DIR / "topics.json").read_text(encoding="utf-8"))
    t = pd.read_csv(DIR / "paper_topics.csv")
    assert len(t) == 16980 and t.paper_id.is_unique and not t.isna().any().any()
    assert len(info) == 60 and len({e["name"] for e in info}) == 60 and len({e["field"] for e in info}) == 12
    field = {e["topic"]: e["field"] for e in info}
    assert (t.topic.map(field) == t.field).all() and (t.topic != t.second_topic).all()
    assert (t.topic.value_counts().sort_index().to_numpy() == [e["papers"] for e in info]).all()
