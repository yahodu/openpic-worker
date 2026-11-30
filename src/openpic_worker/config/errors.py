"""The boot-time configuration error (docs/CONVENTIONS.md §6.5 and §7)."""

from __future__ import annotations


class ConfigError(Exception):
    """A boot-time configuration failure that names keys and never values.

    Every offending dotted key is carried on ``keys`` so one boot names all of
    them (conventions §7), and the message is built only from those keys and
    value-free reasons, so no secret can reach a log line or a traceback
    (conventions §6.5).
    """

    def __init__(self, problems: list[tuple[str, str]]) -> None:
        """Build the error from ``(key, reason)`` pairs.

        Args:
            problems: Every offending key with its value-free reason.

        """
        self.keys = tuple(key for key, _ in problems)
        super().__init__("; ".join(f"{key} {reason}" for key, reason in problems))
