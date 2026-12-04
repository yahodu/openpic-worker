"""A recording stand-in for the Modal SDK, so no spec imports the vendor package.

Contract: `docs/CONVENTIONS.md` §3 (unit specs need no backing service and no
vendor runtime) and §7 (a backing service sits behind a port). The compute port
carries an injectable SDK for exactly this reason: the adapter's image, app and
volume construction is a pure value given a recording SDK, so the conformance
suite can assert what the adapter asks the provider to build without installing
Modal and without a network call.

The fake records **what was called, with which arguments**, and never what the
call returned. Every attribute chain is a fresh namespace, so
``sdk.Image.from_registry("…")`` and ``sdk.secret.Secret.from_name("…")`` are
both recorded as one call; a spec asserts on the arguments, never on the SDK's
own object graph, so a legitimate change to how the adapter composes the image
does not break the spec as long as the pinned value still reaches the provider.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FakeModalSdk", "SdkCall"]


@dataclass(frozen=True)
class SdkCall:
    """One call the adapter made on the SDK, as the fake recorded it.

    Attributes:
        path: The dotted attribute chain that was called, e.g. ``Image.from_registry``.
        args: The positional arguments, as given.
        kwargs: The keyword arguments, as given.

    """

    path: str
    args: tuple[object, ...]
    kwargs: dict[str, object]

    def mentions(self, value: object) -> bool:
        """Report whether one argument — positional or keyword — is ``value``.

        Args:
            value: The argument the caller is looking for.

        Returns:
            True when the call carried that value in any position.

        """
        return value in self.args or value in self.kwargs.values()


class FakeModalSdk:
    """A recording SDK stub: every attribute chain is callable and memorable.

    Attributes:
        calls: The recorded calls, in the order the adapter made them.

    """

    def __init__(self) -> None:
        """Build an empty recorder."""
        self.calls: list[SdkCall] = []

    def __getattr__(self, attribute: str) -> _SdkNamespace:
        """Start an attribute chain at ``attribute``.

        Args:
            attribute: The first attribute the adapter reads.

        Returns:
            A namespace that records the call made on the chain.

        Raises:
            AttributeError: For a private or dunder name, so the fake never
                pretends to implement an interpreter protocol.

        """
        if attribute.startswith("_"):
            raise AttributeError(attribute)
        return _SdkNamespace(self, (attribute,))


class _SdkNamespace:
    """One prefix of an SDK attribute chain, callable and further traversable."""

    def __init__(self, sdk: FakeModalSdk, path: tuple[str, ...]) -> None:
        """Bind the chain prefix to its recorder.

        Args:
            sdk: The recorder the eventual call is appended to.
            path: The attributes read so far.

        """
        self._sdk = sdk
        self._path = path

    def __getattr__(self, attribute: str) -> _SdkNamespace:
        """Extend the chain by one attribute.

        Args:
            attribute: The attribute read on this namespace.

        Returns:
            A namespace one link deeper.

        Raises:
            AttributeError: For a private or dunder name.

        """
        if attribute.startswith("_"):
            raise AttributeError(attribute)
        return _SdkNamespace(self._sdk, (*self._path, attribute))

    def __call__(self, *args: object, **kwargs: object) -> _SdkNamespace:
        """Record the call and return a namespace for what the call builds.

        Args:
            *args: The positional arguments the adapter passed.
            **kwargs: The keyword arguments the adapter passed.

        Returns:
            This namespace, so a chained call on the result is recorded too.

        """
        self._sdk.calls.append(SdkCall(".".join(self._path), args, dict(kwargs)))
        return self
