"""Defensive sensitive-data filter for CoreNGN memory ingestion.

The daemon is the authority: this module inspects and sanitises payload text
*before* it can be persisted (facts, episodes, native documents, graph links).
It is ingestion-only — recall output and data already stored are out of scope.

Guarantees:
- ``inspect`` never returns matched text, only category names.
- ``redact`` replaces every match with ``[REDACTED:<name>]`` (overlapping
  matches are merged first, so markers can never be re-matched).
- ``sanitize`` traverses structured values (dict/list/tuple) without
  flattening them, preserves types, and reports identity/key ambiguity so
  callers can reject instead of silently merging records.
- Invalid configuration fails closed at construction time, and error messages
  never embed payload samples or custom regex sources.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "ENV_FILE",
    "ENV_MODE",
    "ENV_PACKS",
    "MODE_OFF",
    "MODE_REDACT",
    "MODE_REJECT",
    "REASON_KEY_AMBIGUOUS",
    "REASON_SENSITIVE",
    "REDACTED_PREFIX",
    "SanitizedValue",
    "SensitiveDataFilter",
    "SensitiveVerdict",
]

ENV_MODE = "CORENGN_SENSITIVE_FILTER"  # off (default) | reject | redact
ENV_PACKS = "CORENGN_SENSITIVE_PACKS"  # comma list of extra packs, e.g. "iban,us-ssn"
ENV_FILE = "CORENGN_SENSITIVE_PATTERNS_FILE"  # JSON: [{"name": "...", "regex": "..."}]

MODE_OFF = "off"
MODE_REJECT = "reject"
MODE_REDACT = "redact"
_VALID_MODES = (MODE_OFF, MODE_REJECT, MODE_REDACT)

REASON_SENSITIVE = "sensitive_data_rejected"
REASON_KEY_AMBIGUOUS = "sensitive_key_ambiguous"
REDACTED_PREFIX = "[REDACTED:"


def _replace_credential(match: re.Match[str]) -> str:
    """JSON form keeps the quoted key; bare form redacts the whole unit."""
    if match.group("key") is not None:
        return match.group("key") + f'"{REDACTED_PREFIX}credential assignment]"'
    return f"{REDACTED_PREFIX}credential assignment]"


# Per-pattern replacement callables. A callable receives the match and may
# preserve structure (e.g. quoted JSON keys); patterns without one redact
# the whole span to a single marker.
_REPLACEMENTS: dict[str, Callable[[re.Match[str]], str]] = {
    "credential assignment": _replace_credential,
}

# Locale-neutral defaults, always active when the filter is on.
# Patterns deliberately match the *whole* sensitive unit (key + value, full
# private-key block) so redaction never leaves a secret fragment behind.
_CRED_VALUE = r"(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^,;}\]\s]+)"
_CRED_KEYWORD = r"(?:password|passwd|pwd|secret|api[_-]?key|token)"
_DEFAULT_PATTERNS: dict[str, str] = {
    "email address": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    # Keys may be bare (`password:`), quoted (JSON: `"password": "v"`) or
    # compound identifiers (`db_password`). Quoted keys keep the key and
    # redact the value (so JSON stays parseable); bare keys redact the whole
    # unit. The value may be quoted and contain spaces.
    "credential assignment": (
        r"(?i)(?<![\w\"'])(?:"
        # JSON form: quoted key -> keep the key, redact the value only.
        r"(?P<key>\"[\w-]*" + _CRED_KEYWORD + r"\"\s*[:=]\s*)" + _CRED_VALUE +
        r"|"
        # Bare form: redact the whole unit (key word + value).
        r"(?P<bare>[\w-]*" + _CRED_KEYWORD + r"\s*[:=]\s*" + _CRED_VALUE + ")"
        r")"
    ),
    "connection string": (
        r"(?i)\b(?:server|data source|host)\s*=.*?\b(?:password|pwd)\s*=\s*"
        r"(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^,;}\]\s]+)"
    ),
    # Full block when a terminator exists; otherwise everything after the
    # BEGIN marker is treated as key material (fail closed).
    "private key block": (
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----|[\s\S]*)"
    ),
    "JWT": r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
    "cloud access key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "long opaque token": r"\b[A-Za-z0-9_-]{40,}\b",
}

# Opt-in packs: national identifiers differ per country, so they are not
# hard-coded as defaults.
_PACKS: dict[str, dict[str, str]] = {
    "iban": {"IBAN": r"\b[A-Za-z]{2}\d{2}[A-Za-z0-9]{11,30}\b"},
    "it": {"Italian fiscal code": r"\b[A-Za-z]{6}\d{2}[A-Za-z]\d{2}[A-Za-z]\d{3}[A-Za-z]\b"},
    "us-ssn": {"US SSN": r"\b\d{3}-\d{2}-\d{4}\b"},
}


@dataclass(frozen=True)
class SensitiveVerdict:
    """Category names found in a text. Matched text is never carried."""

    categories: tuple[str, ...] = ()

    @property
    def matched(self) -> bool:
        return bool(self.categories)

    def __bool__(self) -> bool:  # pragma: no cover - trivial
        return self.matched


@dataclass(frozen=True)
class SanitizedValue:
    """Result of sanitising one (possibly structured) value.

    ``rejected`` is True when the value must not be persisted: either it is a
    routing identity carrying a sensitive match, or a mapping key would be
    redacted into an ambiguous / colliding identity. ``categories`` always
    lists category names only.
    """

    value: Any = None
    categories: tuple[str, ...] = ()
    rejected: bool = False
    reason: str | None = None


class SensitiveDataFilter:
    """Configurable, fail-closed sensitive-data guard.

    Modes:
    - ``off`` (default): filter never engages; behaviour unchanged.
    - ``reject``: ``inspect``/``sanitize`` report every match and
      ``sanitize`` marks the value rejected; ``redact`` is a no-op so no
      code path can produce a "sanitized" string to persist.
    - ``redact``: sensitive units are replaced with ``[REDACTED:<name>]``
      before persistence; routing identities are still rejected.
    """

    def __init__(
        self,
        mode: str,
        patterns: dict[str, re.Pattern[str]],
        replacements: dict[str, Callable[[re.Match[str]], str]] | None = None,
    ):
        self.mode = mode
        self.patterns = patterns
        self.replacements = dict(replacements or {})

    @classmethod
    def from_env(cls) -> SensitiveDataFilter:
        """Build the filter from the environment, failing closed on errors."""
        mode = os.environ.get(ENV_MODE, MODE_OFF).strip().lower()
        if mode not in _VALID_MODES:
            raise ValueError(f"{ENV_MODE} must be one of {', '.join(_VALID_MODES)}")
        raw = dict(_DEFAULT_PATTERNS)
        for pack in filter(None, (p.strip() for p in os.environ.get(ENV_PACKS, "").split(","))):
            if pack not in _PACKS:
                raise ValueError(f"unknown sensitive pack {pack!r}")
            raw.update(_PACKS[pack])
        file_path = os.environ.get(ENV_FILE, "").strip()
        if file_path:
            raw.update(cls._load_custom_patterns(Path(file_path)))
        patterns = {name: cls._compile(name, source) for name, source in raw.items()}
        replacements = {name: tpl for name, tpl in _REPLACEMENTS.items() if name in patterns}
        return cls(mode, patterns, replacements)

    @staticmethod
    def _compile(name: str, source: str) -> re.Pattern[str]:
        try:
            return re.compile(source)
        except re.error as exc:
            raise ValueError(f"invalid regex for sensitive pattern {name!r}") from exc

    @staticmethod
    def _load_custom_patterns(path: Path) -> dict[str, str]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{ENV_FILE} is not readable valid JSON") from exc
        if not isinstance(payload, list):
            raise ValueError(f"{ENV_FILE} must contain a JSON list")
        patterns: dict[str, str] = {}
        for item in payload:
            if not isinstance(item, dict):
                raise ValueError(f"{ENV_FILE} entries must be objects")
            name = item.get("name")
            regex = item.get("regex")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{ENV_FILE} entries need a non-empty 'name'")
            if not isinstance(regex, str) or not regex:
                raise ValueError(f"{ENV_FILE} entry {name!r} needs a 'regex' string")
            patterns[name.strip()] = regex
        return patterns

    @property
    def enabled(self) -> bool:
        return self.mode != MODE_OFF

    def inspect(self, text: str) -> SensitiveVerdict:
        """Return category names present in ``text`` (never the matches)."""
        if not self.enabled or not text:
            return SensitiveVerdict()
        return SensitiveVerdict(tuple(name for _, _, name, _ in self._spans_in(text)))

    def redact(self, text: str) -> str:
        """Replace every sensitive unit with ``[REDACTED:<name>]``.

        Only rewrites in ``redact`` mode; in ``reject`` mode this is a
        no-op (fail closed). Overlapping spans are merged before
        substitution, so replacement markers can never be re-matched.
        """
        if not self.enabled or self.mode == MODE_REJECT or not text:
            return text
        spans = self._spans_in(text)
        if not spans:
            return text
        return self._replace(text, spans)

    def sanitize(
        self,
        value: Any,
        *,
        identity: bool = False,
        key_names: tuple[str, ...] = (),
    ) -> SanitizedValue:
        """Sanitise a scalar or structured value without flattening it.

        - ``identity=True`` marks a routing identity (bank id, repo, branch,
          document id, fact key): any match rejects the value outright in
          both modes, because redacting an identity would change or merge
          records.
        - Mapping keys are redacted like values, but a key whose redacted
          form collides with a sibling key (``key_names``) or with another
          redacted key of the same mapping is rejected with
          ``REASON_KEY_AMBIGUOUS``: two keys collapsing to one marker would
          merge distinct records. Collision detection runs at every nesting
          level, and the categories of redacted keys are always preserved
          in ``categories`` (including on rejection).
        - Structured values are traversed recursively; types are preserved
          (list stays list, tuple stays tuple, dict stays dict).
        """
        if not self.enabled:
            return SanitizedValue(value=value)
        return self._sanitize(value, identity=identity, key_names=key_names)

    def _sanitize(self, value: Any, *, identity: bool, key_names: tuple[str, ...]) -> SanitizedValue:
        if isinstance(value, str):
            return self._sanitize_string(value, identity=identity, key_names=key_names)
        if isinstance(value, dict):
            new: dict[Any, Any] = {}
            cats: list[str] = []
            redacted_keys: list[str] = []
            siblings = tuple(value.keys())
            for key, item in value.items():
                key_result = self._sanitize(key, identity=False, key_names=siblings)
                if key_result.rejected:
                    return SanitizedValue(
                        value=value,
                        categories=tuple(dict.fromkeys([*key_result.categories, *cats])),
                        rejected=True,
                        reason=key_result.reason,
                    )
                new_key = key_result.value
                if isinstance(new_key, str) and new_key.startswith(REDACTED_PREFIX):
                    redacted_keys.append(new_key)
                cats.extend(key_result.categories)
                item_result = self._sanitize(item, identity=False, key_names=())
                if item_result.rejected:
                    return SanitizedValue(
                        value=value,
                        categories=tuple(dict.fromkeys([*item_result.categories, *cats])),
                        rejected=True,
                        reason=item_result.reason,
                    )
                new[new_key] = item_result.value
                cats.extend(item_result.categories)
            if self._keys_collide(redacted_keys, siblings):
                return SanitizedValue(
                    value=value,
                    categories=tuple(dict.fromkeys(cats)),
                    rejected=True,
                    reason=REASON_KEY_AMBIGUOUS,
                )
            return SanitizedValue(value=new, categories=tuple(dict.fromkeys(cats)))
        if isinstance(value, (list, tuple)):
            items: list[Any] = []
            cats = []
            for item in value:
                item_result = self._sanitize(item, identity=False, key_names=())
                if item_result.rejected:
                    return SanitizedValue(
                        value=value,
                        categories=tuple(dict.fromkeys([*item_result.categories, *cats])),
                        rejected=True,
                        reason=item_result.reason,
                    )
                items.append(item_result.value)
                cats.extend(item_result.categories)
            return SanitizedValue(
                value=tuple(items) if isinstance(value, tuple) else items,
                categories=tuple(dict.fromkeys(cats)),
            )
        return SanitizedValue(value=value)

    def _sanitize_string(
        self, value: str, *, identity: bool, key_names: tuple[str, ...]
    ) -> SanitizedValue:
        spans = self._spans_in(value) if value else []
        if not spans:
            return SanitizedValue(value=value)
        categories = tuple(dict.fromkeys(name for _, _, name, _ in spans))
        if identity or self.mode == MODE_REJECT:
            return SanitizedValue(value=value, categories=categories, rejected=True, reason=REASON_SENSITIVE)
        redacted = self._replace(value, spans)
        if redacted.startswith(REDACTED_PREFIX) and self._keys_collide([redacted], key_names):
            return SanitizedValue(value=value, categories=categories, rejected=True, reason=REASON_KEY_AMBIGUOUS)
        return SanitizedValue(value=redacted, categories=categories)

    @staticmethod
    def _keys_collide(redacted_keys: list[str], key_names: tuple[str, ...]) -> bool:
        """True when redacted keys collide with each other or with a sibling."""
        if not redacted_keys:
            return False
        if len(set(redacted_keys)) != len(redacted_keys):
            return True
        return any(key in redacted_keys for key in key_names)

    def _spans_in(self, text: str) -> list[tuple[int, int, str, re.Match[str] | None]]:
        spans: list[tuple[int, int, str, re.Match[str] | None]] = []
        for name, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                spans.append((match.start(), match.end(), name, match))
        spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        return spans

    def _replace(self, text: str, spans: list[tuple[int, int, str, re.Match[str] | None]]) -> str:
        merged: list[tuple[int, int, list[str], re.Match[str] | None]] = []
        for start, end, name, match in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end), [*merged[-1][2], name], merged[-1][3])
            else:
                merged.append((start, end, [name], match))
        out: list[str] = []
        cursor = 0
        for start, end, names, match in merged:
            out.append(text[cursor:start])
            out.append(self._replacement_for(text[start:end], names, match))
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    def _replacement_for(self, matched: str, names: list[str], match: re.Match[str] | None) -> str:
        """Replacement for one merged span: template if available, else marker."""
        for name in names:
            template = self.replacements.get(name)
            if template is None or match is None:
                continue
            try:
                return template(match)
            except (re.error, IndexError, LookupError):
                break
        return f'{REDACTED_PREFIX}{"+".join(dict.fromkeys(names))}]'


def build_default_filter() -> SensitiveDataFilter:
    """Convenience constructor: defaults only, mode from the environment."""
    return SensitiveDataFilter.from_env()
