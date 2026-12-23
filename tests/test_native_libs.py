import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPENMP_VARIABLES = {"OMP_NUM_THREADS", "KMP_DUPLICATE_LIB_OK"}

SCRIPT = """
import docuquery
import faiss
import numpy as np
import torch

rng = np.random.default_rng(0)
rows = rng.random((2000, 384), dtype="float32")
queries = rng.random((64, 384), dtype="float32")
expected = np.argsort(-(queries @ rows.T), axis=1)[:, :5]

index = faiss.IndexFlatIP(384)
index.add(rows)
layer = torch.nn.TransformerEncoderLayer(384, 12, batch_first=True).eval()
with torch.no_grad():
    for _ in range(5):
        layer(torch.rand(32, 128, 384))
        assert (index.search(queries, 5)[1] == expected).all()
"""


def test_faiss_and_torch_run_in_one_process() -> None:
    """Guards against the macOS OpenMP crash; a subprocess so a segfault cannot kill pytest."""
    env = {key: value for key, value in os.environ.items() if key not in OPENMP_VARIABLES}

    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
