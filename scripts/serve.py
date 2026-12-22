"""Start ResearchHub on http://127.0.0.1:8000 (API documentation: /docs). Stop with Ctrl+C."""
import os
import sys
from pathlib import Path

# Two maths threads per request: with more, simultaneous requests slow each other down.
# This must be set before NumPy is loaded.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("researchhub.api.app:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
