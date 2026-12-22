"""Build data/app/catalog.db from the processed files. Accounts (app.db) are never touched."""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config
from researchhub.api.database import CATALOG_SCHEMA, DIR


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    load = lambda n: sparse.load_npz(config.PROCESSED / f"{n}.npz").tocsr()
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    t = pd.read_csv(config.ROOT / "data" / "taxonomy" / "paper_topics.csv")
    names = json.loads((config.PROCESSED / "tag_names.json").read_text(encoding="utf-8"))
    tags, cites = load("tags"), load("citations")
    saves = np.asarray(load("interactions").sum(0)).ravel().astype(int)
    order = papers.citeulike_id.rank().astype(int)
    tag_text = [" ".join(names[j] for j in tags[i].indices).replace("_", " ") for i in range(len(papers))]
    tmp = DIR / "catalog.tmp"
    tmp.unlink(missing_ok=True)
    c = sqlite3.connect(tmp)
    with c:
        c.executescript(CATALOG_SCHEMA)
        c.executemany("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?)", zip(
            range(len(papers)), papers.title, papers.abstract, t.topic.tolist(), t.field.tolist(), saves.tolist(),
            np.diff(cites.indptr).tolist(), order.tolist()))
        coo = tags.tocoo()
        c.executemany("INSERT INTO paper_tags VALUES (?,?)", ((int(i), names[j]) for i, j in zip(coo.row, coo.col)))
        coo = cites.tocoo()
        c.executemany("INSERT INTO citations VALUES (?,?)", zip(coo.row.tolist(), coo.col.tolist()))
        c.executemany("INSERT INTO paper_text(rowid, title, abstract, tags) VALUES (?,?,?,?)",
                      zip(range(len(papers)), papers.title, papers.abstract, tag_text))
    print({n: c.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in ("papers", "paper_tags", "citations")})
    c.close()
    tmp.replace(DIR / "catalog.db")


if __name__ == "__main__":
    main()
