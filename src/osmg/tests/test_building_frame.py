"""Tests for the bounded 3D grid recipe and canonical headless analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError

from osmg.app.building import (
    BuildingInput,
    GridLine,
    Level,
    building_frame,
    node_name,
)

if TYPE_CHECKING:
    from pathlib import Path


def _recipe() -> dict[str, object]:
    section = {
        'e_mod': 200e9,
        'g_mod': 77e9,
        'area': 0.025,
        'inertia': 0.0006,
        'i_y': 0.0004,
        'j_mod': 0.00012,
        # Metadata only. The emitted model must not secretly create weight.
        'weight_per_length': 300.0,
    }
    return {
        'name': 'Verified two-story frame',
        'units': 'N, m, s',
        'x_grid': [
            {'name': 'A', 'coordinate': 0.0},
            {'name': 'B', 'coordinate': 6.0},
            {'name': 'C', 'coordinate': 14.0},
        ],
        'y_grid': [
            {'name': '1', 'coordinate': 0.0},
            {'name': '2', 'coordinate': 5.0},
            {'name': '3', 'coordinate': 11.0},
        ],
        'levels': [
            {'name': 'Base', 'elevation': 0.0},
            {'name': 'L1', 'elevation': 3.5},
            {'name': 'Roof', 'elevation': 7.0},
        ],
        'sections': [
            {'name': 'Column', **section},
            {'name': 'Beam', **section},
            {'name': 'RoofBeam', **section},
        ],
        'columns': 'Column',
        'beams_x': 'Beam',
        'beams_y': 'Beam',
        'story_sections': [{'level': 'Roof', 'beams_x': 'RoofBeam'}],
        'base_dofs': [True] * 6,
        'cases': [
            {
                'name': 'Gravity',
                'floor_forces': [
                    {
                        'level': 'L1',
                        'basis': 'per_area',
                        'values': [0.0, 0.0, -5000.0],
                    },
                    {
                        'level': 'Roof',
                        'basis': 'per_area',
                        'values': [0.0, 0.0, -3000.0],
                    },
                ],
            },
            {
                'name': 'LateralX',
                'floor_forces': [
                    {
                        'level': 'L1',
                        'basis': 'total_equal',
                        'values': [20000.0, 0.0, 0.0],
                    },
                    {
                        'level': 'Roof',
                        'basis': 'total_tributary_area',
                        'values': [40000.0, 0.0, 0.0],
                    },
                ],
                'point_loads': [
                    {
                        'level': 'Roof',
                        'x': 'A',
                        'y': '1',
                        'values': [1000.0, 0.0, 0.0, 0.0, 300.0, 0.0],
                    },
                ],
            },
            {'name': 'Unloaded', 'floor_forces': []},
        ],
        'case_name': 'Gravity',
        'steps': 2,
    }


def test_geometry_and_declared_load_distributions() -> None:
    request = building_frame(BuildingInput.model_validate(_recipe()))
    assert request.dimensionality == '3D Frame'
    assert request.units == 'N, m, s'
    assert len(request.nodes) == 27
    assert len(request.beams) == 42
    assert len(request.supports) == 9
    assert all(
        s.node.startswith('N.Base.') and all(s.dofs) for s in request.supports
    )
    assert len({b.name for b in request.beams}) == 42
    sections = {beam.name: beam.section for beam in request.beams}
    assert sections['BX.Roof.A.1'] == 'RoofBeam'
    assert sections['BY.Roof.A.1'] == 'Beam'
    assert sections['C.L1.A.1'] == 'Column'
    gravity, lateral, unloaded = request.cases
    assert unloaded.loads == []
    assert len(gravity.loads) == len(lateral.loads) == 18
    gravity_loads = {load.node: load.values for load in gravity.loads}
    lateral_loads = {load.node: load.values for load in lateral.loads}
    # The nonuniform interior node has tributary widths 7 m and 5.5 m.
    np.testing.assert_allclose(
        gravity_loads[node_name('L1', 'B', '2')], [0, 0, -5000 * 7 * 5.5, 0, 0, 0]
    )
    # Corner tributary area = 3m * 2.5m; roof total is spread by area.
    corner = lateral_loads[node_name('Roof', 'A', '1')]
    assert corner[0] == pytest.approx(40000 * 7.5 / 154 + 1000)
    assert corner[4] == pytest.approx(300)
    assert lateral_loads[node_name('L1', 'C', '3')][0] == pytest.approx(20000 / 9)
    np.testing.assert_allclose(
        np.sum(list(gravity_loads.values()), axis=0), [0, 0, -1_232_000, 0, 0, 0]
    )
    np.testing.assert_allclose(
        np.sum(list(lateral_loads.values()), axis=0), [61_000, 0, 0, 0, 300, 0]
    )


def test_recipe_rejects_bad_coordinates_references_and_limits() -> None:
    spec = BuildingInput.model_validate(_recipe())
    bad_grid = spec.model_copy(
        update={
            'x_grid': [
                GridLine(name='A', coordinate=1.0),
                GridLine(name='B', coordinate=1.0),
            ]
        }
    )
    with pytest.raises(ValueError, match='strictly increasing'):
        building_frame(bad_grid)
    duplicate_level = spec.model_copy(
        update={
            'levels': [
                Level(name='Base', elevation=0.0),
                Level(name='Base', elevation=3.0),
            ]
        }
    )
    with pytest.raises(ValueError, match='unique'):
        building_frame(duplicate_level)
    with pytest.raises(ValueError, match='Unknown frame section'):
        building_frame(spec.model_copy(update={'columns': 'NoSuchSection'}))
    with pytest.raises(ValueError, match='restraint'):
        building_frame(spec.model_copy(update={'base_dofs': [False] * 6}))
    oversized = spec.model_copy(
        update={
            'levels': [Level(name=f'L{i}', elevation=float(i)) for i in range(150)]
        }
    )
    with pytest.raises(ValueError, match='Expanded grid'):
        building_frame(oversized)
    bad_point_case = spec.cases[1].model_copy(
        update={
            'point_loads': [
                spec.cases[1].point_loads[0].model_copy(update={'x': 'Missing'})
            ]
        }
    )
    with pytest.raises(ValueError, match='unknown grid intersection'):
        building_frame(
            spec.model_copy(update={'cases': [spec.cases[0], bad_point_case]})
        )
    base_floor = spec.cases[0].floor_forces[0].model_copy(update={'level': 'Base'})
    bad_floor_case = spec.cases[0].model_copy(update={'floor_forces': [base_floor]})
    with pytest.raises(ValueError, match='elevated levels'):
        building_frame(spec.model_copy(update={'cases': [bad_floor_case]}))
    invalid = _recipe()
    invalid['units'] = ''
    with pytest.raises(ValidationError):
        BuildingInput.model_validate(invalid)


def test_real_headless_spatial_solve_equilibrium(tmp_path: Path) -> None:
    """Use the existing native worker to verify all six equilibrium equations."""
    pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    request = building_frame(BuildingInput.model_validate(_recipe()))
    coords = {node.name: np.array(node.coordinates) for node in request.nodes}

    def resultant(vectors: dict[str, list[float]]) -> np.ndarray:
        total = np.zeros(6)
        for name, values in vectors.items():
            f = np.array(values[:3])
            total[:3] += f
            total[3:] += np.array(values[3:]) + np.cross(coords[name], f)
        return total

    for case in request.cases[:2]:
        current = request.model_copy(update={'case_name': case.name})
        result = solve(current, tmp_path / case.name)
        assert result.case_name == case.name
        assert len(result.steps) == 2
        applied = resultant({load.node: load.values for load in case.loads})
        reactions = resultant(
            {
                support.node: result.steps[-1].reactions[support.node]
                for support in request.supports
            }
        )
        for block in (slice(0, 3), slice(3, 6)):
            tolerance = max(1.0, float(np.max(np.abs(applied[block])))) * 1e-7
            np.testing.assert_allclose(
                (applied + reactions)[block], 0.0, atol=tolerance, rtol=0.0
            )
        assert (
            result.steps[-1].displacements[node_name('Roof', 'B', '2')][
                0 if case.name == 'LateralX' else 2
            ]
            != 0.0
        )
