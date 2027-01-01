"""Verify that model comparison consumes semantic changes and renders both versions."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from osmg.app.project_store import diff_documents
from osmg.workbench.model_diff import build_model_diff, export_model_diff

if TYPE_CHECKING:
    from pathlib import Path


def _models() -> tuple[dict[str, Any], dict[str, Any]]:
    section = {
        'e_mod': 200e9,
        'g_mod': 77e9,
        'area': 0.02,
        'inertia': 0.0004,
        'i_y': 0.0003,
        'j_mod': 0.0001,
    }
    locations = {
        'A0': [0, 0, 0],
        'B0': [4, 0, 0],
        'C0': [8, 0, 0],
        'A1': [0, 0, 3],
        'B1': [4, 0, 3],
        'C1': [8, 0, 3],
        'D0': [0, 3, 0],
        'E0': [4, 3, 0],
        'D1': [0, 3, 3],
        'E1': [4, 3, 3],
    }
    connections = {
        'Column-A': ('A0', 'A1', 'Column'),
        'Column-B': ('B0', 'B1', 'Column'),
        'Column-C': ('C0', 'C1', 'Column'),
        'Column-D': ('D0', 'D1', 'Column'),
        'Column-E': ('E0', 'E1', 'Column'),
        'Beam-AB': ('A1', 'B1', 'Girder'),
        'Beam-BC': ('B1', 'C1', 'Girder'),
        'Beam-DE': ('D1', 'E1', 'Secondary'),
        'Beam-AD': ('A1', 'D1', 'Girder'),
        'Beam-BE': ('B1', 'E1', 'Girder'),
    }
    before: dict[str, Any] = {
        'name': 'Frame concept A',
        'dimensionality': '3D Frame',
        'units': 'N, m, s',
        'nodes': [
            {'name': name, 'coordinates': point} for name, point in locations.items()
        ],
        'sections': [
            {'name': 'Column', **section},
            {'name': 'Girder', **section},
            {'name': 'Secondary', **section},
        ],
        'beams': [
            {'name': name, 'start': start, 'end': end, 'section': kind}
            for name, (start, end, kind) in connections.items()
        ],
        'supports': [
            {'node': name, 'dofs': [True] * 6}
            for name in ('A0', 'B0', 'C0', 'D0', 'E0')
        ],
        'cases': [
            {
                'name': 'Gravity',
                'loads': [{'node': 'B1', 'values': [0, 0, -10000, 0, 0, 0]}],
                'member_loads': [
                    {
                        'member': 'Beam-AB',
                        'coordinate_system': 'global',
                        'values': [0, 0, -3000],
                    }
                ],
            },
        ],
        'combinations': [{'name': 'Service', 'factors': {'Gravity': 1.0}}],
    }
    after = deepcopy(before)
    after['name'] = 'Frame concept B'
    after['nodes'] = [n for n in after['nodes'] if n['name'] != 'C1']
    next(n for n in after['nodes'] if n['name'] == 'B1')['coordinates'] = [4, 0, 3.8]
    after['nodes'].append({'name': 'C2', 'coordinates': [8, 0, 4.5]})
    after['beams'] = [
        b for b in after['beams'] if b['name'] not in {'Column-C', 'Beam-BC'}
    ]
    after['beams'].extend(
        [
            {
                'name': 'Column-C-new',
                'start': 'C0',
                'end': 'C2',
                'section': 'Column',
            },
            {'name': 'Beam-BC-new', 'start': 'B1', 'end': 'C2', 'section': 'Girder'},
            {'name': 'Brace-AB', 'start': 'A0', 'end': 'B1', 'section': 'Girder'},
        ]
    )
    next(b for b in after['beams'] if b['name'] == 'Beam-AB')['section'] = (
        'Secondary'
    )
    next(s for s in after['sections'] if s['name'] == 'Secondary')['inertia'] = (
        0.0006
    )
    next(s for s in after['supports'] if s['node'] == 'B0')['dofs'] = [
        True,
        True,
        True,
        False,
        True,
        True,
    ]
    after['cases'][0]['loads'][0]['values'][2] = -18000
    after['cases'][0]['member_loads'][0]['values'][2] = -4500
    after['cases'].append(
        {'name': 'Wind', 'loads': [{'node': 'C2', 'values': [5000, 0, 0, 0, 0, 0]}]}
    )
    after['combinations'][0]['factors']['Wind'] = 0.7
    return before, after


def test_visual_report_uses_semantic_geometry_and_engineering_rows(
    tmp_path: Path,
) -> None:
    before, after = _models()
    report = build_model_diff(before, after)
    semantic = diff_documents(before, after)
    assert report['fingerprints'] == [
        semantic['before_fingerprint'],
        semantic['after_fingerprint'],
    ]
    assert report['compatible']
    assert not report['identical']
    geometry = report['geometry']
    assert geometry['moves'] == [{'name': 'B1', 'points': [[4, 0, 3], [4, 0, 3.8]]}]
    segment_status = {
        (item['name'], item['status']) for item in geometry['segments']
    }
    assert ('Beam-BC', 'removed') in segment_status
    assert ('Beam-BC-new', 'added') in segment_status
    assert ('Column-B', 'before') in segment_status
    assert ('Column-B', 'after') in segment_status
    assert ('Beam-DE', 'before') in segment_status  # changed section reference
    assert ('Column-A', 'unchanged') in segment_status
    assert {'name': 'Column-B', 'reasons': ['endpoint moved']} in geometry[
        'affected_members'
    ]
    assert {
        'name': 'Beam-DE',
        'reasons': ['references changed section'],
    } in geometry['affected_members']
    rows = {
        (row['category'], row['identity'], row['field']): row
        for row in report['rows']
    }
    assert rows['Nodes', 'B1', 'coordinates']['after'] == '[4.0, 0.0, 3.8]'
    assert rows['Sections', 'Secondary', 'inertia']['after'] == '0.0006'
    assert rows['Supports', 'B0', 'dofs']['status'] == 'changed'
    assert '-18000.0' in rows['Nodal loads', 'Gravity → B1', 'assignments']['after']
    assert (
        '-4500.0'
        in rows['Member loads', 'Gravity → Beam-AB', 'assignments']['after']
    )
    assert (
        rows['Load combinations', 'Service', 'factors']['after']
        == '{"Gravity": 1.0, "Wind": 0.7}'
    )
    path = export_model_diff(before, after, tmp_path / 'comparison.html')
    content = path.read_text(encoding='utf-8')
    data = content.split('id="modelDiffData" type="application/json">', 1)[1].split(
        '</script>', 1
    )[0]
    assert json.loads(data) == report
    assert 'https://' not in content
    assert '<script src=' not in content


def test_execution_selection_excluded_and_incompatible_overlay_refused() -> None:
    before, _ = _models()
    old_request = {**before, 'case_name': 'Gravity', 'steps': 1}
    new_request = {**before, 'case_name': 'Gravity', 'steps': 7}
    report = build_model_diff(old_request, new_request)
    assert report['identical']
    assert report['rows'] == []
    changed_units = {**before, 'units': 'kip, ft, s'}
    report = build_model_diff(before, changed_units)
    assert not report['compatible']
    assert report['geometry'] is None
    assert 'Overlay disabled' in report['incompatibility']
    assert report['rows'][0]['field'] == 'units'


def test_2d_coordinates_xz_and_inert_script_payload(tmp_path: Path) -> None:
    before = {
        'name': '2D frame',
        'dimensionality': '2D Frame',
        'units': 'N,m; </script><script>alert(1)</script>',
        'nodes': [
            {'name': 'A', 'coordinates': [0, 0]},
            {'name': 'B', 'coordinates': [2, 3]},
        ],
        'sections': [{'name': 'S', 'e_mod': 1e6, 'area': 0.1, 'inertia': 0.01}],
        'beams': [{'name': 'Member', 'start': 'A', 'end': 'B', 'section': 'S'}],
        'supports': [{'node': 'A', 'dofs': [True, True, True]}],
        'cases': [{'name': 'Static', 'loads': []}],
    }
    after = deepcopy(before)
    after['nodes'][1]['coordinates'] = [2, 4]
    report = build_model_diff(before, after)
    assert report['geometry']['moves'] == [
        {'name': 'B', 'points': [[2, 0, 3], [2, 0, 4]]}
    ]
    html = export_model_diff(before, after, tmp_path / '2d.html').read_text(
        encoding='utf-8'
    )
    assert '</script><script>alert(1)' not in html
    assert '\\u003c/script>' in html


def test_pattern_assignment_diff_rows_keep_pattern_and_target_identity() -> None:
    before, after = _models()
    before['load_patterns'] = [
        {
            'name': 'G',
            'loads': [
                {'node': 'A1', 'values': [0, 0, -1000, 0, 0, 0]},
                {'node': 'B1', 'values': [0, 0, -2000, 0, 0, 0]},
            ],
            'member_loads': [
                {
                    'member': 'Beam-AB',
                    'coordinate_system': 'global',
                    'values': [0, 0, -3],
                },
            ],
        },
        {
            'name': 'W',
            'loads': [
                {'node': 'A1', 'values': [100, 0, 0, 0, 0, 0]},
                {'node': 'B1', 'values': [200, 0, 0, 0, 0, 0]},
            ],
        },
    ]
    after['load_patterns'] = [
        {
            'name': 'G',
            'loads': [
                {'node': 'A1', 'values': [0, 0, -1500, 0, 0, 0]},
                {'node': 'C2', 'values': [0, 0, -2500, 0, 0, 0]},
            ],
            'member_loads': [
                {
                    'member': 'Beam-AB',
                    'coordinate_system': 'global',
                    'values': [0, 0, -4],
                },
            ],
        },
        {'name': 'W', 'loads': list(reversed(before['load_patterns'][1]['loads']))},
    ]
    before['cases'] = [
        {'name': 'Gravity', 'pattern_factors': {'G': 1.0}},
        {'name': 'Wind', 'pattern_factors': {'W': 1.0}},
    ]
    after['cases'] = [
        {'name': 'Gravity', 'pattern_factors': {'G': 1.1}},
        {'name': 'Wind', 'pattern_factors': {'W': 1.0}},
    ]
    rows = {
        (row['category'], row['identity'], row['field']): row
        for row in build_model_diff(before, after)['rows']
    }
    changed = rows['Pattern nodal loads', 'G → A1', 'assignments']
    assert changed['status'] == 'changed'
    assert '-1000.0' in changed['before']
    assert '-1500.0' in changed['after']
    assert (
        rows['Pattern nodal loads', 'G → B1', 'assignments']['status'] == 'removed'
    )
    assert rows['Pattern nodal loads', 'G → C2', 'assignments']['status'] == 'added'
    assert (
        rows['Pattern nodal loads', 'W', 'assignment order']['status'] == 'reordered'
    )
    member = rows['Pattern member loads', 'G → Beam-AB', 'assignments']
    assert member['status'] == 'changed'
    assert '"values": [0.0, 0.0, -4.0]' in member['after']
    assert rows['Load cases', 'Gravity', 'pattern_factors']['after'] == '{"G": 1.1}'


def _native_models(kind: str) -> tuple[dict[str, Any], dict[str, Any]]:
    solid = kind == 'bricks'
    coords = [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]]
    if solid:
        coords += [[x, y, 3] for x, y, _ in coords]
    elements = ['Remain', 'Remove', 'Move', 'Property']
    nodes = []
    items = []
    key = 'material' if solid else 'section'
    props = 'solid_materials' if solid else 'shell_sections'
    material = {'name': 'S', 'e_mod': 2000, 'poisson': 0.25}
    if not solid:
        material['thickness'] = 0.2
    for index, name in enumerate(elements):
        names = [f'{name}-N{i}' for i in range(len(coords))]
        nodes.extend(
            {'name': n, 'coordinates': [x + index * 5, y, z]}
            for n, (x, y, z) in zip(names, coords, strict=True)
        )
        items.append({'name': name, 'nodes': names, key: 'S'})
    items[-1][key] = 'ChangeMe'
    before = {
        'name': 'Native model',
        'dimensionality': '3D Solid' if solid else '3D Frame',
        'units': 'N-m',
        'nodes': nodes,
        kind: items,
        props: [material, {**material, 'name': 'ChangeMe'}],
    }
    after = deepcopy(before)
    after[kind][1]['name'] = 'Add'
    for node in after['nodes']:
        if node['name'].startswith('Move-'):
            node['coordinates'][0] += 0.5
    after[props][1]['poisson'] = 0.1
    return before, after


def test_native_shell_perimeter_and_semantic_diff(tmp_path: Path) -> None:
    before, after = _native_models('shells')
    report = build_model_diff(before, after)
    geometry = report['geometry']
    assert len(geometry['segments']) == 7 * 4
    for name, status in [
        ('Remain', 'unchanged'),
        ('Remove', 'removed'),
        ('Add', 'added'),
        ('Move', 'before'),
        ('Move', 'after'),
        ('Property', 'before'),
        ('Property', 'after'),
    ]:
        edges = [
            edge
            for edge in geometry['segments']
            if edge['name'] == name and edge['status'] == status
        ]
        assert len(edges) == 4
        assert all(edge['element_type'] == 'ShellMITC4' for edge in edges)
        prefix = 'Remove' if name == 'Add' else name
        assert {(edge['start'], edge['end']) for edge in edges} == {
            (f'{prefix}-N0', f'{prefix}-N1'),
            (f'{prefix}-N1', f'{prefix}-N2'),
            (f'{prefix}-N2', f'{prefix}-N3'),
            (f'{prefix}-N3', f'{prefix}-N0'),
        }
    assert geometry['affected_members'] == [
        {
            'name': 'Move',
            'element_type': 'ShellMITC4',
            'reasons': ['connected node moved'],
        },
        {
            'name': 'Property',
            'element_type': 'ShellMITC4',
            'reasons': ['references changed section'],
        },
    ]
    rows = {
        (row['category'], row['identity'], row['field']) for row in report['rows']
    }
    assert ('Shell sections', 'ChangeMe', 'poisson') in rows
    assert ('Shell elements', 'Add', 'entity') in rows
    html = export_model_diff(before, after, tmp_path / 'shell.html').read_text()
    payload = html.split('id="modelDiffData" type="application/json">', 1)[1].split(
        '</script>', 1
    )[0]
    assert json.loads(payload) == report
    assert 'https://' not in html
    assert '<script src=' not in html


def test_native_brick_edges_and_semantic_diff() -> None:
    before, after = _native_models('bricks')
    report = build_model_diff(before, after)
    geometry = report['geometry']
    assert len(geometry['segments']) == 7 * 12
    for status in ('before', 'after'):
        edges = [
            edge
            for edge in geometry['segments']
            if edge['name'] == 'Move' and edge['status'] == status
        ]
        assert len(edges) == 12
        assert all(
            edge['element_type'] == 'stdBrick'
            and edge['property_kind'] == 'material'
            for edge in edges
        )
        assert {(edge['start'], edge['end']) for edge in edges} == {
            (f'Move-N{i}', f'Move-N{j}')
            for i, j in [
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
            ]
        }
        # Translation affects every endpoint, not just the first edge.
        node_lookup = {
            n['name']: n['coordinates']
            for n in (before if status == 'before' else after)['nodes']
        }
        assert all(
            edge['points'] == [node_lookup[edge['start']], node_lookup[edge['end']]]
            for edge in edges
        )
    assert geometry['affected_members'] == [
        {
            'name': 'Move',
            'element_type': 'stdBrick',
            'reasons': ['connected node moved'],
        },
        {
            'name': 'Property',
            'element_type': 'stdBrick',
            'reasons': ['references changed material'],
        },
    ]
    rows = {
        (row['category'], row['identity'], row['field']) for row in report['rows']
    }
    assert ('Solid materials', 'ChangeMe', 'poisson') in rows
    assert ('Brick elements', 'Remove', 'entity') in rows
    incompatible = build_model_diff(before, _native_models('shells')[0])
    assert not incompatible['compatible']
    assert incompatible['geometry'] is None


def test_native_direct_property_assignment_and_order_change() -> None:
    before, _ = _native_models('shells')
    after = deepcopy(before)
    after['shells'][0]['section'] = 'ChangeMe'
    after['shells'][1]['nodes'] = (
        after['shells'][1]['nodes'][1:] + after['shells'][1]['nodes'][:1]
    )
    geometry = build_model_diff(before, after)['geometry']
    assert not geometry['affected_members']
    changed = [edge for edge in geometry['segments'] if edge['name'] == 'Remain']
    assert len(changed) == 8
    assert {
        edge['property_name'] for edge in changed if edge['status'] == 'before'
    } == {'S'}
    assert {
        edge['property_name'] for edge in changed if edge['status'] == 'after'
    } == {'ChangeMe'}
    assert (
        len([edge for edge in geometry['segments'] if edge['name'] == 'Remove']) == 8
    )
