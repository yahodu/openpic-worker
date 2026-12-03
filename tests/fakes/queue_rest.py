"""An in-memory Redis list behind the Upstash REST shape, for the queue specs.

Contract: `docs/API Contract.md` §10.4 — the queue is transport only, and the
broker answers a POSTed command array. The compose stack runs
``hiett/serverless-redis-http``, which accepts the command as a JSON array in the
request body and answers ``{"result": …}``; this fake speaks the same two verbs
the adapter uses and keeps the list semantics that matter:

- ``LPUSH key value …`` inserts each value at the head, one after the other, and
  reports the list length after the push;
- ``RPOP key`` removes and returns the tail, and ``RPOP key count`` removes and
  returns up to ``count`` elements from the tail, in pop order — the oldest
  message first, which is what makes the queue FIFO;
- ``RPOP`` on a key that does not exist answers ``null``, and a key that the last
  pop emptied is removed, exactly as Redis does.

It is a fake rather than a mock: it has behaviour, so a spec can assert what a
later claim *returns* instead of only which commands were sent. ``inject_head``
and ``inject_tail`` write a raw string that never passed through the adapter,
which is how a poison payload is planted.
"""

from __future__ import annotations

import json
from typing import cast

import httpx

__all__ = ["FakeBroker"]

#: The two verbs the adapter speaks.
LPUSH = "LPUSH"
RPOP = "RPOP"

#: The status a real shim answers with; it is always 200 for an executed command.
_OK = 200


class FakeBroker:
    """An in-memory list per queue key, answering one POSTed command array at a time."""

    def __init__(self) -> None:
        """Start with every queue empty and no command recorded."""
        self.queues: dict[str, list[str]] = {}
        self.commands: list[list[str]] = []
        self.requests: list[httpx.Request] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one command array, recording it and its request.

        Args:
            request: The POSTed request; its body is the command array.

        Returns:
            The shim's answer, ``{"result": …}`` or ``{"error": …}``.

        """
        command = [str(part) for part in cast("list[object]", json.loads(request.content))]
        self.commands.append(command)
        self.requests.append(request)

        verb = command[0].upper()

        if verb == LPUSH:
            return self._lpush(command[1], command[2:])

        if verb == RPOP:
            return self._rpop(command[1], command[2] if len(command) > 2 else None)

        return httpx.Response(_OK, json={"error": f"the fake does not answer {verb}"})

    def contents(self, key: str) -> list[str]:
        """Return the queue's elements head first, which is newest first.

        Args:
            key: The queue key.

        Returns:
            The raw payloads, so a spec can assert the exact restored order.

        """
        return list(self.queues.get(key, []))

    def depth(self, key: str) -> int:
        """Return how many payloads the key holds.

        Args:
            key: The queue key.

        Returns:
            The list length; zero for an absent key.

        """
        return len(self.queues.get(key, []))

    def verbs(self) -> list[str]:
        """Return the recorded commands' verbs, in order.

        Returns:
            One verb per recorded command, so a spec can state the sequence.

        """
        return [command[0] for command in self.commands]

    def inject_head(self, key: str, *raw: str) -> None:
        """Write raw payloads at the head, as ``LPUSH`` would.

        Args:
            key: The queue key.
            *raw: The payloads never validated by an adapter, oldest first.

        """
        for payload in raw:
            self.queues.setdefault(key, []).insert(0, payload)

    def inject_tail(self, key: str, *raw: str) -> None:
        """Write raw payloads at the tail, so they are the next ones popped.

        Args:
            key: The queue key.
            *raw: The payloads never validated by an adapter, in written order.

        """
        self.queues.setdefault(key, []).extend(raw)

    def _lpush(self, key: str, values: list[str]) -> httpx.Response:
        """Insert each value at the head and report the list length.

        Args:
            key: The queue key.
            values: The values, in the order ``LPUSH`` receives them.

        Returns:
            The shim's answer carrying the length after the push.

        """
        for value in values:
            self.queues.setdefault(key, []).insert(0, value)

        return httpx.Response(_OK, json={"result": len(self.queues[key])})

    def _rpop(self, key: str, count: str | None) -> httpx.Response:
        """Remove elements from the tail and report them in pop order.

        Args:
            key: The queue key.
            count: The requested element count, or ``None`` for the single form.

        Returns:
            ``null`` for an absent key, the single element for the ``RPOP key``
            form, and a list for the ``RPOP key count`` form.

        """
        queue = self.queues.get(key)

        if queue is None:
            return httpx.Response(_OK, json={"result": None})

        wanted = len(queue) if count is None else max(0, int(count))
        popped = self._pop_tail(queue, wanted)

        if not queue:
            del self.queues[key]

        if count is None:
            return httpx.Response(_OK, json={"result": popped[0] if popped else None})

        return httpx.Response(_OK, json={"result": popped})

    @staticmethod
    def _pop_tail(queue: list[str], wanted: int) -> list[str]:
        """Remove up to ``wanted`` elements from the tail, oldest first.

        Args:
            queue: The list to mutate.
            wanted: The number of elements to remove.

        Returns:
            The removed elements in pop order.

        """
        return [queue.pop() for _ in range(min(wanted, len(queue)))]
