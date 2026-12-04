"""The model cache: one file per model under the configured writable mount.

Contract: `docs/CONVENTIONS.md` §9 (the container has exactly two writable mounts,
the bounded spool and the model cache) and `docs/API Contract.md` §17.2 (the active
``faceModels`` row names its ``modelKey``).

A model is fetched once per process and then reused, which is why a batch of fifty
items costs one download rather than fifty. The directory survives the process, so a
restart finds the file and fetches nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

__all__ = ["ModelCache", "ModelDownloader"]

#: The names a model key may not reduce to: none of them is a cache file.
_UNSAFE_NAMES = frozenset({"", ".", ".."})


class ModelDownloader(Protocol):
    """The one operation the cache needs: fetch one model body to its file."""

    async def download(self, model_key: str, destination: Path) -> None:
        """Fetch one model and write it to ``destination``.

        Args:
            model_key: The model being fetched.
            destination: The cache file the bytes are written to.

        """
        ...


class ModelCache:
    """The model store under ``MODEL_CACHE_DIR``: one file per model, fetched once."""

    def __init__(self, *, cache_dir: Path, downloader: ModelDownloader) -> None:
        """Bind the writable mount and the downloader.

        Args:
            cache_dir: The mounted cache directory (``MODEL_CACHE_DIR``).
            downloader: The adapter that fetches a missing model.

        """
        self._cache_dir = cache_dir
        self._downloader = downloader

    async def ensure(self, model_key: str) -> Path:
        """Return the file a model is cached at, downloading it on a miss.

        Determinism contract: the path is a pure function of the configured directory
        and the model key, so a restarted process finds the same file. It fetches
        only on a miss, and the fetch is the one thing it awaits.

        Args:
            model_key: The model to resolve.

        Returns:
            The absolute path of the cached model.

        """
        directory = self._cache_dir.resolve()
        path = directory / _file_name(model_key)
        if path.is_file():
            return path
        directory.mkdir(parents=True, exist_ok=True)
        await self._downloader.download(model_key, path)
        return path


def _file_name(model_key: str) -> str:
    """Return the cache file name of a model key, refusing a path-shaped key.

    Args:
        model_key: The model key a registry row carries.

    Returns:
        The file name inside the cache directory.

    Raises:
        ValueError: When the key names no file of its own, so no key can escape the
            cache directory.

    """
    name = Path(model_key).name
    if name in _UNSAFE_NAMES or name != model_key:
        message = f"a model key must be one file name inside the cache: {model_key!r}"
        raise ValueError(message)
    return name
