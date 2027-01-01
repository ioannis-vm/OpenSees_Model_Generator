"""Engineering-oriented, name-based differences for validated model documents."""

from __future__ import annotations

from collections import Counter
from typing import Any

_COLLECTION_KEYS = {
    'reference_grids': 'axis',
    'nodes': 'name',
    'sections': 'name',
    'beams': 'name',
    'shell_sections': 'name',
    'shells': 'name',
    'solid_materials': 'name',
    'bricks': 'name',
    'supports': 'node',
    'load_patterns': 'name',
    'cases': 'name',
    'combinations': 'name',
    'mass_sources': 'name',
    'modal_cases': 'name',
    'sequence_cases': 'name',
    'response_spectrum_cases': 'name',
}
_LOAD_KEYS = {
    'loads': 'node',
    'member_loads': 'member',
    'masses': 'node',
}


def _fields(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Return changed fields with absent and explicit null values distinguished."""
    result = {}
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            result[name] = {'added': after[name]}
        elif name not in after:
            result[name] = {'removed': before[name]}
        elif before[name] != after[name]:
            result[name] = {'before': before[name], 'after': after[name]}
    return result


def _group_loads(
    loads: list[dict[str, Any]], target_key: str
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for load in loads:
        # Preserve duplicate assignments and their original order: summation
        # would hide individual assignment edits and can introduce rounding.
        groups.setdefault(load[target_key], []).append(load)
    return groups


def _load_changes(
    before: list[dict[str, Any]], after: list[dict[str, Any]], target_key: str
) -> dict[str, Any]:
    old = _group_loads(before, target_key)
    new = _group_loads(after, target_key)
    old_sequence = [load[target_key] for load in before]
    new_sequence = [load[target_key] for load in after]
    return {
        'added': {key: new[key] for key in sorted(new.keys() - old.keys())},
        'removed': {key: old[key] for key in sorted(old.keys() - new.keys())},
        'changed': {
            key: {'before': old[key], 'after': new[key]}
            for key in sorted(old.keys() & new.keys())
            if old[key] != new[key]
        },
        'order_changed': (
            Counter(old_sequence) == Counter(new_sequence)
            and old_sequence != new_sequence
        ),
    }


def _case_changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    fields = _fields(
        {key: value for key, value in before.items() if key not in _LOAD_KEYS},
        {key: value for key, value in after.items() if key not in _LOAD_KEYS},
    )
    for collection, target_key in _LOAD_KEYS.items():
        old = before.get(collection, [])
        new = after.get(collection, [])
        if old != new:
            fields[collection] = _load_changes(old, new, target_key)
    return fields


def _named_changes(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    name_key: str,
    *,
    is_case: bool = False,
) -> dict[str, Any]:
    old = {item[name_key]: item for item in before}
    new = {item[name_key]: item for item in after}
    changes = _case_changes if is_case else _fields
    old_sequence = list(old)
    new_sequence = list(new)
    return {
        'added': {key: new[key] for key in sorted(new.keys() - old.keys())},
        'removed': {key: old[key] for key in sorted(old.keys() - new.keys())},
        'changed': {
            key: changes(old[key], new[key])
            for key in sorted(old.keys() & new.keys())
            if old[key] != new[key]
        },
        'order_changed': (old.keys() == new.keys() and old_sequence != new_sequence),
    }


def semantic_diff(
    before: dict[str, Any],
    after: dict[str, Any],
    before_fingerprint: str,
    after_fingerprint: str,
) -> dict[str, Any]:
    """Diff exact validated documents, preserving entity identity and order.

    Names and support/load target references define collection keys. Renames
    appear as removal/addition; no inferred identity, merging, or engineering
    interpretation is attempted.
    """
    return {
        'before_fingerprint': before_fingerprint,
        'after_fingerprint': after_fingerprint,
        'identical': before_fingerprint == after_fingerprint,
        'scalar_changes': _fields(
            {
                key: value
                for key, value in before.items()
                if key not in _COLLECTION_KEYS
            },
            {
                key: value
                for key, value in after.items()
                if key not in _COLLECTION_KEYS
            },
        ),
        'collections': {
            name: _named_changes(
                before.get(name, []),
                after.get(name, []),
                key,
                is_case=name in {'cases', 'load_patterns', 'mass_sources'},
            )
            for name, key in _COLLECTION_KEYS.items()
        },
    }
