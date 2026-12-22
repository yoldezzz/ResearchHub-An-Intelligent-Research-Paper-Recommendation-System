"""Topic discovery helpers: clustering, topic words (c-TF-IDF) and quality measures."""
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.preprocessing import normalize

# Words that describe how papers are written, not what they are about
ACADEMIC = {"paper", "results", "result", "study", "studies", "based", "using", "used", "use", "new", "approach",
            "method", "methods", "show", "shows", "present", "propose", "proposed", "article", "research", "work",
            "different", "provide", "book", "author", "authors", "chapter", "also", "one", "two", "three", "many",
            "however", "important", "available", "abstract", "http", "www", "org", "com", "discuss", "describe",
            "et", "al", "review", "large", "number", "high", "non", "journal", "vol", "pp", "edition", "press",
            "recent", "findings", "including", "introduction", "problem", "problems", "analysis", "data", "time"}


def count_words(texts, min_df=10):
    vec = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | ACADEMIC), ngram_range=(1, 2), min_df=min_df,
                          max_df=0.2, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b", dtype=np.float32)
    return vec.fit_transform(texts), vec.get_feature_names_out()


def reduce(embeddings, dim=50, seed=42):
    """Centre, compress and re-normalise, so that KMeans distances behave like cosine."""
    return normalize(PCA(dim, random_state=seed).fit_transform(embeddings)).astype(np.float32)


def kmeans(z, k, seed=42):
    return KMeans(k, n_init=3, random_state=seed).fit(z)


def topic_words(counts, labels, vocab, n=10):
    """Most characteristic words per topic with class-based TF-IDF (Grootendorst, BERTopic 2022)."""
    k = labels.max() + 1
    ok = labels >= 0
    member = sparse.csr_matrix((np.ones(ok.sum(), np.float32), (labels[ok], np.flatnonzero(ok))), (k, len(labels)))
    tf = (member @ counts).toarray()
    idf = np.log(1 + tf.sum() / k / np.maximum(tf.sum(0), 1))
    weight = tf / np.maximum(tf.sum(1, keepdims=True), 1) * idf
    return [[str(vocab[i]) for i in np.argsort(-row)[:n]] for row in weight], weight


def coherence(words, counts, vocab):
    """Mean NPMI of the topic words: do they really occur together in papers? (-1 to 1)"""
    index = {w: i for i, w in enumerate(vocab)}
    b = (counts > 0).astype(np.float32).tocsc()
    scores = []
    for ws in words:
        m = b[:, [index[w] for w in ws]]
        joint = (m.T @ m).toarray() / b.shape[0]
        p = np.diag(joint)
        i, j = np.triu_indices(len(ws), 1)
        pij = np.maximum(joint[i, j], 1e-12)
        scores.append(np.where(joint[i, j] > 0, np.log(pij / (p[i] * p[j])) / -np.log(pij), -1).mean())
    return float(np.mean(scores))


def tag_agreement(labels, tags):
    """How much more similar are the user tags of two papers in one topic than of two random papers?

    Tags are not used to build the topics, so this is an independent check.
    """
    t = normalize(tags.astype(np.float32))
    has = (np.diff(tags.indptr) > 0) & (labels >= 0)
    t, labels = t[has], labels[has]
    n = len(labels)
    member = sparse.csr_matrix((np.ones(n, np.float32), (labels, np.arange(n))))
    size = np.asarray(member.sum(1)).ravel()
    s = member @ t
    same = np.asarray(s.multiply(s).sum(1)).ravel() - size
    within = same.sum() / (size * (size - 1)).sum()
    every = t.sum(0)
    overall = (float(np.asarray(every).ravel() @ np.asarray(every).ravel()) - n) / (n * (n - 1))
    return float(within / overall)
