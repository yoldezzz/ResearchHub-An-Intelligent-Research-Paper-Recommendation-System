"""Encode every paper with a pretrained model and store the vectors in data/processed.

Usage: python scripts/embed.py {minilm,specter} [--limit N]
Finished chunks are saved, so an interrupted run resumes where it stopped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from researchhub import config

# (Hugging Face name, separator between title and abstract, maximum tokens)
MODELS = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", ". ", 256),
          "specter": ("sentence-transformers/allenai-specter", "[SEP]", 256)}
CHUNK = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    name, sep, max_tokens = MODELS[args.model]
    papers = pd.read_parquet(config.PROCESSED / "papers.parquet")
    texts = (papers.title + sep + papers.abstract).tolist()
    model = SentenceTransformer(name, device="cpu")
    model.max_seq_length = max_tokens
    encode = lambda t: model.encode(t, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    if args.limit:  # speed test on a random sample, nothing is saved
        sample = np.random.default_rng(0).choice(len(texts), args.limit, replace=False)
        encode(texts[:8])
        t = time.time()
        encode([texts[i] for i in sample])
        rate = args.limit / (time.time() - t)
        print(f"{args.model}: {rate:.1f} papers/s, full run about {len(texts) / rate / 60:.0f} min")
        return

    parts = config.PROCESSED / f"emb_{args.model}_parts"
    parts.mkdir(exist_ok=True)
    for start in range(0, len(texts), CHUNK):
        part = parts / f"{start:06d}.npy"
        if not part.exists():
            t = time.time()
            vectors = encode(texts[start:start + CHUNK]).astype(np.float32)
            tmp = part.with_suffix(".tmp.npy")
            np.save(tmp, vectors)
            tmp.replace(part)
            print(f"{start + len(vectors)}/{len(texts)} ({time.time() - t:.0f}s)", flush=True)
    files = [parts / f"{s:06d}.npy" for s in range(0, len(texts), CHUNK)]
    emb = np.concatenate([np.load(f) for f in files])
    assert emb.shape[0] == len(texts) and np.isfinite(emb).all()
    np.save(config.PROCESSED / f"emb_{args.model}.npy", emb)
    print("saved", emb.shape)


if __name__ == "__main__":
    main()
