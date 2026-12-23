"""DocuQuery: grounded document question answering."""

import os
import sys

__version__ = "0.1.0"

if sys.platform == "darwin":
    # The macOS wheels of FAISS and PyTorch each bundle their own OpenMP runtime, which crashes
    # a process that uses both. Allowing the duplicate (as scikit-learn also does) and keeping
    # OpenMP single-threaded avoids that. Both must be set before either library is imported,
    # which importing any docuquery module guarantees. Linux is left alone.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
