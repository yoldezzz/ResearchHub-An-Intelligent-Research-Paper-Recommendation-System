"""Papers that CiteULike readers praised with a tag ("classic", "must-read"...). Writes data/taxonomy/reader_picks.json.
The tags do not say who wrote them or when, so they are a general opinion, never a personal one."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config
from researchhub.data import _id_lists

# Checked by hand on the titles. Compared without case, hyphens and underscores. A paper gets the first group that matches.
# Left out: essential (essential genes), great (GREAT is a tool, great apes), key (key--evolution), foundations, classical, seminar
# (subjects or events), cool, good, nice, best (too vague), toread and read (a reading status, not an opinion).
WORDS = {
    "classic": "classic classics classicpaper classicpapers seminal seminalpaper seminalpapers landmark landmarkpaper",
    "must_read": "mustread recommended recommendedreading highlyrecommended keypaper keypapers important importantpaper importantpapers veryimportant",
    "liked": "interesting interestingpaper interestingpapers veryinteresting awesome excellent favourite favourites favorite favorites favorito fivestar",
}


def main():
    group = {w: g for g, words in WORDS.items() for w in words.split()}
    names = [t.strip().lower() for t in (config.RAW / "tags.dat").read_text(encoding="utf-8", errors="replace").split("\n")]
    kind = {i: group[w] for i, t in enumerate(names) if (w := re.sub(r"[-_\s]", "", t)) in group}
    picks, used = {}, Counter()
    for paper, tags in enumerate(_id_lists(config.RAW / "item-tag.dat")):
        found = [t for t in tags if t in kind]
        used.update(names[t] for t in found)
        if found:
            picks[paper] = min((kind[t] for t in found), key=list(WORDS).index)
    out = {"papers": len(picks), "groups": Counter(picks.values()), "tags": dict(used.most_common()), "picks": picks}
    (config.ROOT / "data" / "taxonomy" / "reader_picks.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "picks"}, indent=1))


if __name__ == "__main__":
    main()
