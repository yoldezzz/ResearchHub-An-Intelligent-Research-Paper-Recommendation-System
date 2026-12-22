"""Loading of the raw CiteULike-a files, tag consolidation, and splitting."""
import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import config
from .text import clean_text, decode_line, is_admin_tag, looks_english, normalize_tag


def _id_lists(path: Path) -> list[list[int]]:
    """Each line is '<count> <id> <id> ...'."""
    rows = []
    with open(path) as f:
        for line in f:
            n, *ids = map(int, line.split())
            if n != len(ids):
                raise ValueError(f"{path.name}: declared {n} ids, found {len(ids)}")
            rows.append(ids)
    return rows


def _matrix(rows: list[list[int]], n_cols: int) -> sparse.csr_matrix:
    indptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    indices = np.fromiter((i for r in rows for i in r), dtype=np.int32)
    m = sparse.csr_matrix((np.ones(len(indices), np.float32), indices, indptr),
                          shape=(len(rows), n_cols))
    m.sort_indices()
    return m


def load_raw_papers(raw: Path = config.RAW) -> pd.DataFrame:
    text = "".join(decode_line(l) for l in (raw / "raw-data.csv").read_bytes().splitlines(True))
    return pd.read_csv(io.StringIO(text))


def load_papers(raw: Path = config.RAW) -> pd.DataFrame:
    df = load_raw_papers(raw)
    out = pd.DataFrame({
        "paper_id": df["doc.id"] - 1,  # raw file is 1-based, every .dat file is 0-based
        "citeulike_id": df["citeulike.id"].astype("int64"),
        "title": df["raw.title"].map(clean_text),
        "abstract": df["raw.abstract"].map(clean_text),
    })
    out["n_words"] = out["abstract"].str.split().str.len()
    out["is_english"] = out["abstract"].map(looks_english)
    out["work_id"] = _work_ids(out)
    return out


def _work_ids(papers: pd.DataFrame) -> pd.Series:
    """Group records of the same work (e.g. two editions of one book).

    Requires an identical abstract AND one title containing the other, because a few
    different papers were given the same abstract by mistake.
    """
    work = papers["paper_id"].copy()
    tokens = papers["title"].map(lambda t: set(re.findall(r"\w+", t.lower())))
    for _, group in papers[papers["abstract"].duplicated(keep=False)].groupby("abstract"):
        first, *rest = group.index
        for i in rest:
            if tokens[i] <= tokens[first] or tokens[first] <= tokens[i]:
                work[i] = work[first]
    return work


def load_interactions(n_papers: int, raw: Path = config.RAW) -> sparse.csr_matrix:
    return _matrix(_id_lists(raw / "users.dat"), n_papers)


def load_citations(raw: Path = config.RAW) -> sparse.csr_matrix:
    """Undirected graph (the source file is symmetric), self-loops removed."""
    rows = _id_lists(raw / "citations.dat")
    m = _matrix(rows, len(rows)).tolil()
    m.setdiag(0)
    m = m.tocsr()
    m.eliminate_zeros()
    return m


def load_tags(raw: Path = config.RAW, min_papers: int = config.MIN_TAG_PAPERS):
    """Return (paper x tag matrix, tag names) after merging variants and pruning rare tags."""
    names = [normalize_tag(decode_line(l)) for l in (raw / "tags.dat").read_bytes().splitlines()]
    rows = _id_lists(raw / "item-tag.dat")
    freq = Counter(names[t] for r in rows for t in r)

    def canonical(t: str) -> str:
        """Merge singular/plural pairs into whichever form is more frequent."""
        single = t[:-1] if t.endswith("s") and not t.endswith(("ss", "us", "is")) else t
        plural = single + "s"
        if single in freq and plural in freq and len(single) > 3:
            return max((single, plural), key=lambda x: freq[x])
        return t

    papers = [{canonical(names[t]) for t in r if names[t] and not is_admin_tag(names[t])}
              for r in rows]
    counts = Counter(t for p in papers for t in p)
    kept = sorted((t for t, c in counts.items() if c >= min_papers), key=lambda t: (-counts[t], t))
    index = {t: i for i, t in enumerate(kept)}
    return _matrix([sorted(index[t] for t in p if t in index) for p in papers], len(kept)), kept


def split_per_user(x: sparse.csr_matrix, val=config.VAL_FRACTION, test=config.TEST_FRACTION,
                   seed=config.SEED):
    """Random per-user holdout: disjoint train / validation / test matrices.

    CiteULike-a has no timestamps, so a temporal split is impossible.
    """
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for u in range(x.shape[0]):
        items = rng.permutation(x.indices[x.indptr[u]:x.indptr[u + 1]])
        n_test = max(1, round(len(items) * test))
        n_val = max(1, round(len(items) * val))
        parts[0].append(items[n_test + n_val:])
        parts[1].append(items[n_test:n_test + n_val])
        parts[2].append(items[:n_test])
    return tuple(_matrix(p, x.shape[1]) for p in parts)
