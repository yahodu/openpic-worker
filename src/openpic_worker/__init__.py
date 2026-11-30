"""The OpenPic background worker package (docs/CONVENTIONS.md sections 7 and 9).

Importing this module does no work: the worker reads its configuration at
start-up, never at import time, so a host without a configured environment can
still import the package.
"""

__version__ = "0.1.0"
