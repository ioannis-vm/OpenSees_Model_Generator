"""Catalog property, unit conversion, and native anisotropic beam checks."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
from typing import TYPE_CHECKING

import pytest

from osmg.app.section_catalog import elastic_section, list_shapes, query_shape
from osmg.tests.test_app_cli import _run, _success, _write

if TYPE_CHECKING:
    from pathlib import Path


def test_packaged_shape_lookup() -> None:
    """The known subset is exact and returns native tabulated values."""
    names = list_shapes()
    assert len(names) == 283
    assert len(names) == len(set(names))
    assert all(name.startswith('W') for name in names)
    assert list_shapes('w14')
    properties = query_shape('w14x90')
    assert properties.name == 'W14X90'
    assert properties.area_in2 == 26.5
    assert properties.major_inertia_in4 == 999
    assert properties.minor_inertia_in4 == 362
    assert properties.torsion_constant_in4 == 4.06
    assert properties.weight_lbf_per_ft == 90
    assert all(
        query_shape(name).major_inertia_in4
        >= query_shape(name).minor_inertia_in4
        > 0
        for name in names
    )
    with pytest.raises(ValueError, match='Unknown catalog W-shape'):
        query_shape('W14X91')


@pytest.mark.parametrize(
    ('units', 'length', 'weight'),
    [
        ('lb-in', 1, 90 / 12),
        ('lb-ft', 1 / 12, 90),
        ('kip-in', 1, 90 / 12000),
        ('kip-ft', 1 / 12, 90 / 1000),
        ('N-m', 0.0254, 90 * 4.4482216152605 / 0.3048),
        ('kN-m', 0.0254, 90 * 4.4482216152605 / 0.3048 / 1000),
    ],
)
def test_explicit_conversion(units: str, length: float, weight: float) -> None:
    """Conversions have correct dimensions; E/G stay in supplied model units."""
    section = elastic_section(
        'W14X90', units=units, e_mod=7, g_mod=3, major_axis='local_z'
    )
    assert section.e_mod == 7
    assert section.g_mod == 3
    assert section.area == pytest.approx(26.5 * length**2)
    assert section.inertia == pytest.approx(999 * length**4)
    assert section.i_y == pytest.approx(362 * length**4)
    assert section.j_mod == pytest.approx(4.06 * length**4)
    assert section.weight_per_length == pytest.approx(weight)
    swapped = elastic_section(
        'W14X90', units=units, e_mod=7, g_mod=3, major_axis='local_y', name='S'
    )
    assert swapped.name == 'S'
    assert swapped.inertia == section.i_y
    assert swapped.i_y == section.inertia


@pytest.mark.parametrize(
    'args',
    [
        ('query', 'W14X91'),
        ('elastic-section', 'W14X90'),
        (
            'elastic-section',
            'W14X90',
            '--units',
            'guess',
            '--e-mod',
            '1',
            '--g-mod',
            '1',
            '--major-axis',
            'local_z',
        ),
        (
            'elastic-section',
            'W14X90',
            '--units',
            'N-m',
            '--e-mod',
            'nan',
            '--g-mod',
            '1',
            '--major-axis',
            'local_z',
        ),
        (
            'elastic-section',
            'W14X90',
            '--units',
            'N-m',
            '--e-mod',
            '1',
            '--g-mod',
            '-1',
            '--major-axis',
            'local_z',
        ),
    ],
)
def test_cli_rejects_invalid_inputs(args: tuple[str, ...]) -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.section_catalog', *args],
        capture_output=True,
        check=False,
        encoding='utf-8',
        timeout=20,
    )
    assert result.returncode == 2
    assert not result.stdout
    assert 'error' in json.loads(result.stderr)


@pytest.mark.parametrize('major_axis', ['local_y', 'local_z'])
def test_native_catalog_section_anisotropic_beam(
    tmp_path: Path, major_axis: str
) -> None:
    """Feed actual CLI section JSON into native 3D beam and verify both bending axes."""
    e_mod = 200e9
    g_mod = 77e9
    section_result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            '-m',
            'osmg.app.section_catalog',
            'elastic-section',
            'W14X90',
            '--units',
            'N-m',
            '--e-mod',
            str(e_mod),
            '--g-mod',
            str(g_mod),
            '--major-axis',
            major_axis,
        ],
        capture_output=True,
        check=False,
        encoding='utf-8',
        timeout=20,
    )
    assert section_result.returncode == 0, section_result.stderr
    section = json.loads(section_result.stdout)
    length = 3.0
    load = 10000.0
    model = {
        'name': 'Catalog cantilever',
        'dimensionality': '3D Frame',
        'units': 'N-m',
        'nodes': [
            {'name': 'Base', 'coordinates': [0.0, 0.0, 0.0]},
            {'name': 'Tip', 'coordinates': [length, 0.0, 0.0]},
        ],
        'sections': [section],
        'beams': [
            {'name': 'B', 'start': 'Base', 'end': 'Tip', 'section': section['name']}
        ],
        'supports': [{'node': 'Base', 'dofs': [True] * 6}],
        'cases': [
            {
                'name': 'Biaxial',
                'loads': [
                    {'node': 'Tip', 'values': [0.0, load, load, 0.0, 0.0, 0.0]}
                ],
            }
        ],
    }
    result = _success(
        _run('solve', _write(tmp_path / 'catalog.json', model), '--steps', 1)
    )
    disp = result['steps'][-1]['displacements']['Tip']
    # Default +global X local y = +global Z, local z = -global Y.
    # Force global Y bends about native local y; global Z about native local z.
    major, minor = 999 * 0.0254**4, 362 * 0.0254**4
    iy, iz = (major, minor) if major_axis == 'local_y' else (minor, major)
    assert disp[1] == pytest.approx(load * length**3 / (3 * e_mod * iy))
    assert disp[2] == pytest.approx(load * length**3 / (3 * e_mod * iz))
    # No auto weight/gravity load despite the catalog's positive weight.
    assert result['steps'][-1]['reactions']['Base'][:3] == pytest.approx(
        [0.0, -load, -load], abs=1e-7
    )
