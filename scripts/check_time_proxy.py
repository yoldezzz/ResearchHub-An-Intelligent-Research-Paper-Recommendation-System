"""Does the CiteULike ID order reflect time? Compare it with real publication years.

Looks up a random sample of titles in Crossref (free, no key), keeps only close title
matches, and writes reports/time_proxy_check.json.
"""
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config

norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()


def lookup(title):
    q = urlencode({"query.bibliographic": title[:250], "rows": 3, "select": "title,issued"})
    request = Request("https://api.crossref.org/works?" + q, headers={"User-Agent": "research-script/1.0"})
    for wait in (1, 5):  # one request per second, slower after a refusal
        time.sleep(wait)
        try:
            with urlopen(request, timeout=20) as r:
                items = json.load(r)["message"]["items"]
            break
        except Exception as e:
            error = f"{type(e).__name__} {getattr(e, 'code', '')}"
    else:
        return error
    years = [i["issued"]["date-parts"][0][0] for i in items
             if i.get("title") and SequenceMatcher(None, norm(i["title"][0]), norm(title)).ratio() > 0.92]
    years = [y for y in years if y]
    return min(years) if years else None  # earliest version of the work


def main(per_decile=10):
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    papers["decile"] = pd.qcut(papers.citeulike_id, 10, labels=False) + 1
    s = papers.groupby("decile").sample(per_decile, random_state=config.SEED)
    cache_path = config.PROCESSED / "crossref_years.json"  # answers are kept, so a rerun resumes
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for n, (pid, title) in enumerate(zip(s.paper_id, s.title), 1):
        if str(pid) not in cache:
            answer = lookup(title)
            print(n, answer, flush=True)
            if not isinstance(answer, str):
                cache[str(pid)] = answer
                cache_path.write_text(json.dumps(cache))
    found = [cache.get(str(pid), "error") for pid in s.paper_id]
    errors = sum(isinstance(y, str) for y in found)
    s["year"] = [y if isinstance(y, int) else np.nan for y in found]
    ok = s.dropna(subset=["year"])
    rho, p = spearmanr(ok.citeulike_id, ok.year)
    table = ok.groupby("decile").year.describe()[["count", "25%", "50%", "75%", "max"]].astype(int)
    result = {"sampled": len(s), "matched": len(ok), "request_errors": errors,
              "spearman_id_vs_year": round(float(rho), 3), "p_value": float(p),
              "by_decile": table.reset_index().to_dict("records")}
    (config.ROOT / "reports" / "time_proxy_check.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "by_decile"})
    print(table.to_string())


if __name__ == "__main__":
    main()
