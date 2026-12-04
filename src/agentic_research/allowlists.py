"""Per-task allowlists (ADR-0007): the tools a task may call, the URLs it may fetch.

A `agentic_research.agent.Task` may carry two optional allowlists. Both only
ever *narrow* what a run may do; ``None`` means "no per-task limit".

* ``allowed_tools``: tool names (`normalize_tool_allowlist`). A tool call
  naming any other tool is refused by the loop before the executor sees it.
  ``final_answer`` is not a tool call (answering and giving up are always
  possible), so it cannot be listed. An empty allowlist allows no tool calls.
* ``allowed_urls``: URL entries for ``fetch_url`` (`normalize_url_allowlist`),
  stored in `normalize_url` form. A ``fetch_url`` call whose ``url`` is not
  allowed by an entry (`url_allowed`) is refused by the loop before the
  executor sees it. A call that passes still goes through every check of the
  tool itself (fixture map, ``ARP_ALLOW_LIVE_FETCH``, the host/port
  allowlist), so a task entry cannot make a URL fetchable that the tool would
  refuse: the task list narrows, it never widens.

URL entries match in one of two ways:

* **Exact**: the normalized URL equals the entry (path and query included).
* **Prefix**: an entry whose path ends with ``/`` and that has no query
  matches URLs with the same scheme, host and port whose path starts with
  the entry's path (any query). The boundary is the ``/``, so
  ``https://example.org/docs/`` does not match ``/docs-private``. The rest
  of the path after the entry's path must be plain: no ``%`` (so no encoded
  character of any kind, ``%2e`` and double-encoded ``%252e`` included), no
  ``;`` (path parameters such as ``..;``), no backslash, and no ``.`` or
  ``..`` segment, because a server may resolve ``/docs/../admin``,
  ``/docs/..;/admin`` or a decoded ``/docs/%2e%2e/admin`` outside the prefix.
  A URL that needs any of these must be listed as an exact entry. An
  entry's own path may hold percent-encodings (matched literally, as
  listed), but a URL path with a ``.`` or ``..`` segment anywhere never
  matches a prefix entry.

``https://example.org/`` is the whole origin (that scheme, host and port).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Final
from urllib.parse import urlsplit

from agentic_research.tools.fetch import normalize_url
from agentic_research.tools.registry import RESERVED_TOOL_NAMES, TOOL_NAME_PATTERN

__all__ = [
    "MAX_ALLOWLIST_ENTRIES",
    "normalize_tool_allowlist",
    "normalize_url_allowlist",
    "url_allowed",
]

#: Most entries one allowlist may hold.
MAX_ALLOWLIST_ENTRIES: Final = 256


def _entries(values: Iterable[object], what: str) -> list[object]:
    if isinstance(values, str | bytes | Mapping):
        raise ValueError(f"{what} must be a list of strings")
    items = list(values)
    if len(items) > MAX_ALLOWLIST_ENTRIES:
        raise ValueError(f"{what} has more than {MAX_ALLOWLIST_ENTRIES} entries")
    return items


def normalize_tool_allowlist(names: Iterable[object]) -> tuple[str, ...]:
    """``names`` checked, deduplicated and sorted; `ValueError` if one is invalid."""
    out: set[str] = set()
    for name in _entries(names, "allowed_tools"):
        if not isinstance(name, str) or not TOOL_NAME_PATTERN.fullmatch(name):
            raise ValueError(f"allowed tool {name!r} is not a valid tool name")
        if name in RESERVED_TOOL_NAMES:
            raise ValueError(
                f"{name!r} is not a tool call (answering is always allowed); do not list it"
            )
        out.add(name)
    return tuple(sorted(out))


def normalize_url_allowlist(entries: Iterable[object]) -> tuple[str, ...]:
    """``entries`` in `normalize_url` form, deduplicated and sorted.

    `ValueError` names the first entry `normalize_url` refuses.
    """
    out: set[str] = set()
    for entry in _entries(entries, "allowed_urls"):
        if not isinstance(entry, str):
            raise ValueError(f"allowed URL {entry!r} is not a string")
        try:
            out.add(normalize_url(entry))
        except ValueError as exc:
            raise ValueError(f"allowed URL {entry[:200]!r}: {exc}") from None
    return tuple(sorted(out))


#: Characters the path after a prefix entry may not contain: ``%`` (any
#: percent-encoding, which a server may decode once or more), ``;`` (path
#: parameters, which some servers strip before resolving ``..``) and a
#: backslash (which some servers treat as ``/``).
_PREFIX_REST_FORBIDDEN: Final = frozenset("%;\\")


def _prefix_match(prefix: str, path: str) -> bool:
    """Whether the URL ``path`` falls under the prefix entry's path ``prefix``."""
    if not path.startswith(prefix):
        return False
    if any(char in _PREFIX_REST_FORBIDDEN for char in path[len(prefix) :]):
        return False
    return all(segment not in (".", "..") for segment in path.split("/"))


def url_allowed(entries: Iterable[str], url: str) -> bool:
    """Whether the normalized ``url`` is allowed by one of the normalized ``entries``."""
    parts = urlsplit(url)
    for entry in entries:
        if url == entry:
            return True
        allowed = urlsplit(entry)
        if allowed.query or not allowed.path.endswith("/"):
            continue  # an exact entry
        if (parts.scheme, parts.netloc) != (allowed.scheme, allowed.netloc):
            continue
        if _prefix_match(allowed.path, parts.path):
            return True
    return False
