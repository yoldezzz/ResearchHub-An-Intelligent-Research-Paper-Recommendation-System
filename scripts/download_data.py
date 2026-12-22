"""Download CiteULike-a (Wang, Chen & Li, IJCAI 2013) into data/raw."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub.config import RAW

BASE = "https://raw.githubusercontent.com/js05212/citeulike-a/master/"
FILES = ["README.md", "citations.dat", "item-tag.dat", "mult.dat", "raw-data.csv",
         "tags.dat", "users.dat", "vocabulary.dat"]


def fetch(name):
    if not (RAW / name).exists():
        tmp = RAW / (name + ".part")
        urlretrieve(BASE + name, tmp)
        tmp.replace(RAW / name)
    return name


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for name in pool.map(fetch, FILES):
            print("ok", name)
