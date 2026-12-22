"""Start ResearchHub on http://127.0.0.1:8000 (API documentation: /docs). Stop with Ctrl+C."""
import os
import socket
import sys
from pathlib import Path

# Two maths threads per request: with more, simultaneous requests slow each other down.
# This must be set before NumPy is loaded.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"Port {port} is already in use, probably by ResearchHub in another terminal. Stop it there with Ctrl+C, then try again.")
    import uvicorn
    print(f"Loading the models. Open http://127.0.0.1:{port} when you see 'Application startup complete'.", flush=True)
    uvicorn.run("researchhub.api.app:app", host="127.0.0.1", port=port)
