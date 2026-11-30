"""The OpenPic background worker package (docs/CONVENTIONS.md sections 7 and 9).

Importing this module does no work: the worker reads its configuration at
start-up, never at import time, so a host without a configured environment can
still import the package. The entry point is re-exported as ``main`` so the
``python -m openpic_worker`` module stays a two-line shim.
"""

from openpic_worker.boot import main as main

__version__ = "0.1.0"

__all__ = ["__version__", "main"]
