"""Clean the raw dataset and write the model-ready files to data/processed."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config, data


def main():
    out = config.PROCESSED
    out.mkdir(parents=True, exist_ok=True)
    papers = data.load_papers()
    x = data.load_interactions(len(papers))
    tags, names = data.load_tags()
    train, val, test = data.split_per_user(x)

    papers.to_parquet(out / "papers.parquet", index=False)
    for name, m in dict(interactions=x, train=train, val=val, test=test,
                        tags=tags, citations=data.load_citations()).items():
        sparse.save_npz(out / f"{name}.npz", m)
    (out / "tag_names.json").write_text(json.dumps(names), encoding="utf-8")

    pop = np.asarray(train.sum(0)).ravel()
    summary = {
        "train": int(train.nnz), "val": int(val.nnz), "test": int(test.nnz),
        "papers_without_train_bookmark": int((pop == 0).sum()),
        "test_pairs_on_papers_without_train_bookmark": int((pop[test.indices] == 0).sum()),
        "tags_kept": len(names),
        "papers_without_kept_tag": int((np.diff(tags.indptr) == 0).sum()),
        "non_english_abstracts": int((~papers.is_english).sum()),
        "empty_abstracts": int((papers.n_words == 0).sum()),
        "duplicate_records_linked": int((papers.work_id != papers.paper_id).sum()),
        "seed": config.SEED,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
