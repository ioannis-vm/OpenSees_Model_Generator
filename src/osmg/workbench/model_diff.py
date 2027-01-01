"""Export two canonical model snapshots to a portable, model-only diff report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from osmg.app.model_document import canonical_model_document
from osmg.app.project_store import diff_documents
from osmg.workbench.model_diff_template import PAGE

if TYPE_CHECKING:
    from osmg.app.schemas import ModelInput

_COLLECTION_LABELS = {
    'nodes': 'Nodes',
    'beams': 'Members',
    'sections': 'Sections',
    'reference_grids': 'Reference grids / levels',
    'sequence_cases': 'Static sequences',
    'shell_sections': 'Shell sections',
    'shells': 'Shell elements',
    'solid_materials': 'Solid materials',
    'bricks': 'Brick elements',
    'supports': 'Supports',
    'load_patterns': 'Load patterns',
    'cases': 'Load cases',
    'mass_sources': 'Mass sources',
    'modal_cases': 'Modal cases',
    'response_spectrum_cases': 'Response spectrum cases',
    'combinations': 'Load combinations',
}
_LOAD_LABELS = {'loads': 'Nodal loads', 'member_loads': 'Member loads'}
_MISSING = object()
_NDM_2D = 2


def _text(value: object) -> str:
    return (
        '—'
        if value is _MISSING
        else json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    )


def _row(
    category: str,
    identity: str,
    field: str,
    status: str,
    before: object = _MISSING,
    after: object = _MISSING,
) -> dict[str, str]:
    return {
        'category': category,
        'identity': identity,
        'field': field,
        'status': status,
        'before': _text(before),
        'after': _text(after),
    }


def _field_row(
    category: str, identity: str, field: str, change: dict[str, Any]
) -> dict[str, str]:
    if 'added' in change:
        return _row(category, identity, field, 'added', after=change['added'])
    if 'removed' in change:
        return _row(category, identity, field, 'removed', before=change['removed'])
    return _row(
        category, identity, field, 'changed', change['before'], change['after']
    )


def _assignment_rows(
    parent: str, category: str, field: str, changes: dict[str, Any]
) -> list[dict[str, str]]:
    """Flatten a grouped semantic assignment diff, retaining target identity."""
    rows = [
        _row(category, f'{parent} → {target}', field, 'added', after=values)
        for target, values in changes['added'].items()
    ]
    rows.extend(
        _row(category, f'{parent} → {target}', field, 'removed', before=values)
        for target, values in changes['removed'].items()
    )
    rows.extend(
        _field_row(category, f'{parent} → {target}', field, values)
        for target, values in changes['changed'].items()
    )
    if changes['order_changed']:
        order_field = (
            'assignment order' if field == 'assignments' else f'{field} order'
        )
        rows.append(_row(category, parent, order_field, 'reordered'))
    return rows


def _engineering_rows(report: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten the revision engine's exact semantic differences for display."""
    rows = [
        _field_row('Model information', 'Model', field, change)
        for field, change in report['scalar_changes'].items()
    ]
    for collection, changes in report['collections'].items():
        category = _COLLECTION_LABELS.get(collection, collection)
        rows.extend(
            _row(category, name, 'entity', 'added', after=record)
            for name, record in changes['added'].items()
        )
        rows.extend(
            _row(category, name, 'entity', 'removed', before=record)
            for name, record in changes['removed'].items()
        )
        for name, fields in changes['changed'].items():
            for field, change in fields.items():
                if (
                    collection in {'cases', 'load_patterns'}
                    and field in _LOAD_LABELS
                ):
                    assignment_category = _LOAD_LABELS[field]
                    if collection == 'load_patterns':
                        assignment_category = (
                            f'Pattern {assignment_category.lower()}'
                        )
                    rows.extend(
                        _assignment_rows(
                            name, assignment_category, 'assignments', change
                        )
                    )
                elif {
                    'added',
                    'removed',
                    'changed',
                    'order_changed',
                } <= change.keys():
                    # A future named collection may carry its own grouped
                    # assignment diff; use the engine's identities and values.
                    rows.extend(_assignment_rows(name, category, field, change))
                else:
                    rows.append(_field_row(category, name, field, change))
        if changes['order_changed']:
            rows.append(_row(category, 'Collection', 'entity order', 'reordered'))
    return rows


def _xyz(coordinates: list[float]) -> list[float]:
    # OSMG's 2D display convention maps model x,y to visual x,z.
    if len(coordinates) == _NDM_2D:
        return [coordinates[0], 0.0, coordinates[1]]
    return list(coordinates)


def _affected_members(
    old_beams: dict[str, Any],
    new_beams: dict[str, Any],
    beam_diff: dict[str, Any],
    section_diff: dict[str, Any],
    moved: set[str],
) -> dict[str, list[str]]:
    affected: dict[str, list[str]] = {}
    for name in sorted(
        (old_beams.keys() & new_beams.keys()) - beam_diff['changed'].keys()
    ):
        member = new_beams[name]
        reasons = []
        if {member['start'], member['end']} & moved:
            reasons.append('endpoint moved')
        if member['section'] in section_diff['changed']:
            reasons.append('references changed section')
        if reasons:
            affected[name] = reasons
    return affected


def _status(
    name: str, changes: dict[str, Any], edited: set[str], *, prior: bool
) -> str | None:
    if name in changes['removed']:
        return 'removed'
    if name in changes['added']:
        return 'added'
    if name in edited:
        return 'before' if prior else 'after'
    return None if prior else 'unchanged'


_SHELL_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
_BRICK_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def _native_segments(
    collection: str,
    before: dict[str, Any],
    after: dict[str, Any],
    collections: dict[str, Any],
    moved: set[str],
    old_nodes: dict[str, Any],
    new_nodes: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    changes = collections[collection]
    shell = collection == 'shells'
    property_key = 'section' if shell else 'material'
    property_collection = 'shell_sections' if shell else 'solid_materials'
    element_type = 'ShellMITC4' if shell else 'stdBrick'
    edges = _SHELL_EDGES if shell else _BRICK_EDGES
    old_elements = {item['name']: item for item in before[collection]}
    new_elements = {item['name']: item for item in after[collection]}
    affected: dict[str, list[str]] = {}
    for name in sorted(
        (old_elements.keys() & new_elements.keys()) - changes['changed'].keys()
    ):
        member = new_elements[name]
        reasons = []
        if set(member['nodes']) & moved:
            reasons.append('connected node moved')
        if member[property_key] in collections[property_collection]['changed']:
            reasons.append(f'references changed {property_key}')
        if reasons:
            affected[name] = reasons
    changed = set(changes['changed']) | set(affected)
    segments = []
    for version, elements, lookup in (
        ('before', old_elements, old_nodes),
        ('after', new_elements, new_nodes),
    ):
        for name, member in elements.items():
            status = _status(name, changes, changed, prior=version == 'before')
            if status is None:
                continue
            for i, j in edges:
                start, end = member['nodes'][i], member['nodes'][j]
                segments.append(
                    {
                        'name': name,
                        'element_type': element_type,
                        'status': status,
                        'version': version,
                        'property_kind': property_key,
                        'property_name': member[property_key],
                        'start': start,
                        'end': end,
                        'points': [
                            _xyz(lookup[start]['coordinates']),
                            _xyz(lookup[end]['coordinates']),
                        ],
                        'reason': ', '.join(affected.get(name, [])),
                    }
                )
    return segments, [
        {'name': name, 'element_type': element_type, 'reasons': reasons}
        for name, reasons in affected.items()
    ]


def _geometry(
    before: dict[str, Any], after: dict[str, Any], report: dict[str, Any]
) -> dict[str, Any]:
    """Map semantic entity status to old/new render primitives.

    Incident member geometry and changed section references derive from the
    *reported* node/section changes, never from a second comparison algorithm.
    """
    collections = report['collections']
    node_diff = collections['nodes']
    beam_diff = collections['beams']
    section_diff = collections['sections']
    old_nodes = {item['name']: item for item in before['nodes']}
    new_nodes = {item['name']: item for item in after['nodes']}
    old_beams = {item['name']: item for item in before['beams']}
    new_beams = {item['name']: item for item in after['beams']}
    moved = {
        name
        for name, fields in node_diff['changed'].items()
        if 'coordinates' in fields
    }
    affected = _affected_members(
        old_beams, new_beams, beam_diff, section_diff, moved
    )
    segments = []
    nodes = []
    changed = set(beam_diff['changed']) | set(affected)
    changed_nodes = set(node_diff['changed'])
    for version, lookup, members in (
        ('before', old_nodes, old_beams),
        ('after', new_nodes, new_beams),
    ):
        prior = version == 'before'
        for name, member in members.items():
            status = _status(name, beam_diff, changed, prior=prior)
            if status is None:
                continue  # unchanged geometry emitted only once
            reasons = affected.get(name, [])
            segments.append(
                {
                    'name': name,
                    'status': status,
                    'version': version,
                    'section': member['section'],
                    'element_type': 'Frame',
                    'property_kind': 'section',
                    'property_name': member['section'],
                    'start': member['start'],
                    'end': member['end'],
                    'points': [
                        _xyz(lookup[member['start']]['coordinates']),
                        _xyz(lookup[member['end']]['coordinates']),
                    ],
                    'reason': ', '.join(reasons),
                }
            )
        for name, node in lookup.items():
            status = _status(name, node_diff, changed_nodes, prior=prior)
            if status is None:
                continue
            nodes.append(
                {
                    'name': name,
                    'status': status,
                    'version': version,
                    'point': _xyz(node['coordinates']),
                    'model_coordinates': node['coordinates'],
                }
            )
    native_affected = []
    for collection in ('shells', 'bricks'):
        native_segments, extra_affected = _native_segments(
            collection, before, after, collections, moved, old_nodes, new_nodes
        )
        segments.extend(native_segments)
        native_affected.extend(extra_affected)
    return {
        'segments': segments,
        'nodes': nodes,
        'moves': [
            {
                'name': name,
                'points': [
                    _xyz(old_nodes[name]['coordinates']),
                    _xyz(new_nodes[name]['coordinates']),
                ],
            }
            for name in sorted(moved)
        ],
        'affected_members': [
            *(
                {'name': name, 'reasons': affected[name]}
                for name in sorted(affected)
            ),
            *native_affected,
        ],
    }


def build_model_diff(
    before: ModelInput | dict[str, Any], after: ModelInput | dict[str, Any]
) -> dict[str, Any]:
    """Return model-only visual report data using the revision diff contract."""
    old = canonical_model_document(before)
    new = canonical_model_document(after)
    report = diff_documents(old, new)
    compatible = (
        old['dimensionality'] == new['dimensionality']
        and old['units'] == new['units']
    )
    reason = ''
    if not compatible:
        reason = (
            'Overlay disabled: the declared unit convention or model dimensionality '
            'differs. The exact engineering change table remains available. '
            'No coordinate conversion or physical equivalence is inferred.'
        )
    summary = {
        status: sum(
            len(collection[status]) for collection in report['collections'].values()
        )
        for status in ('added', 'removed', 'changed')
    }
    return {
        'before': {key: old[key] for key in ('name', 'dimensionality', 'units')},
        'after': {key: new[key] for key in ('name', 'dimensionality', 'units')},
        'fingerprints': [report['before_fingerprint'], report['after_fingerprint']],
        'identical': report['identical'],
        'compatible': compatible,
        'incompatibility': reason,
        'summary': summary,
        'rows': _engineering_rows(report),
        'geometry': _geometry(old, new, report) if compatible else None,
    }


def export_model_diff(
    before: ModelInput | dict[str, Any],
    after: ModelInput | dict[str, Any],
    path: str | Path,
) -> Path:
    """Write an offline HTML comparison, without execution or result data."""
    payload = build_model_diff(before, after)
    # User-defined names must stay inert in the application/json script tag.
    data = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace('__DIFF_DATA__', data, 1), encoding='utf-8')
    return output


def main() -> None:
    """Compare two model JSON files with the same reader as the headless CLI."""
    from osmg.app.cli import read_model_project  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.before.resolve(), args.after.resolve()}:
        parser.error('Output must not overwrite either input snapshot.')
    result = export_model_diff(
        read_model_project(args.before), read_model_project(args.after), args.output
    )
    print(result)


if __name__ == '__main__':
    main()
