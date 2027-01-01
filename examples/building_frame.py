"""Build and analyze a named multi-story spatial frame without an editor.

Run: python examples/building_frame.py [--request path.json]
All loads are illustrative engineering inputs, not code-prescribed values.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from osmg.app.building import BuildingInput, building_frame
from osmg.app.worker import solve

if TYPE_CHECKING:
    from osmg.app.schemas import AnalyzeRequest, AnalyzeResponse


def example_recipe() -> BuildingInput:
    """Two nonuniform bays in each direction and two occupied levels."""
    return BuildingInput.model_validate(
        {
            'name': 'Two-story explicit-load frame',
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
                {
                    'name': 'Column',
                    'e_mod': 200e9,
                    'g_mod': 77e9,
                    'area': 0.035,
                    'inertia': 0.0008,
                    'i_y': 0.0008,
                    'j_mod': 0.00015,
                },
                {
                    'name': 'FloorBeam',
                    'e_mod': 200e9,
                    'g_mod': 77e9,
                    'area': 0.025,
                    'inertia': 0.0006,
                    'i_y': 0.0003,
                    'j_mod': 0.00012,
                },
                {
                    'name': 'RoofBeam',
                    'e_mod': 200e9,
                    'g_mod': 77e9,
                    'area': 0.02,
                    'inertia': 0.0004,
                    'i_y': 0.0002,
                    'j_mod': 0.0001,
                },
            ],
            'columns': 'Column',
            'beams_x': 'FloorBeam',
            'beams_y': 'FloorBeam',
            'story_sections': [
                {'level': 'Roof', 'beams_x': 'RoofBeam', 'beams_y': 'RoofBeam'},
            ],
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
                },
            ],
            'case_name': 'Gravity',
            'steps': 2,
        }
    )


def _resultant(
    request: AnalyzeRequest, values: dict[str, list[float]]
) -> np.ndarray:
    positions = {node.name: np.array(node.coordinates) for node in request.nodes}
    total = np.zeros(6)
    for name, vector in values.items():
        force = np.array(vector[:3])
        total[:3] += force
        total[3:] += np.array(vector[3:]) + np.cross(positions[name], force)
    return total


def check_equilibrium(request: AnalyzeRequest, result: AnalyzeResponse) -> None:
    """Check all six global force/moment equilibrium equations at full load."""
    case = next(case for case in request.cases if case.name == request.case_name)
    applied = _resultant(request, {load.node: load.values for load in case.loads})
    reactions = _resultant(
        request,
        {
            support.node: result.steps[-1].reactions[support.node]
            for support in request.supports
        },
    )
    residual = applied + reactions
    for block in (slice(0, 3), slice(3, 6)):
        scale = max(1.0, float(np.max(np.abs(applied[block]))))
        np.testing.assert_allclose(residual[block], 0.0, rtol=0.0, atol=scale * 1e-7)
    print(f'{request.case_name}: applied [F,M] = {applied.tolist()}')
    print(f'{request.case_name}: reaction [F,M] = {reactions.tolist()}')
    print(
        f'{request.case_name}: max force residual = {np.max(np.abs(residual[:3])):.6g} N; '
        f'max moment residual = {np.max(np.abs(residual[3:])):.6g} N m'
    )


def main() -> None:
    """Optionally export the canonical JSON, then solve each case headlessly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--request', type=Path, help='Write canonical AnalyzeRequest JSON'
    )
    args = parser.parse_args()
    request = building_frame(example_recipe())
    if args.request is not None:
        args.request.write_text(request.model_dump_json(indent=2), encoding='utf-8')
    print(
        f'{len(request.nodes)} nodes, {len(request.beams)} members, {request.units}'
    )
    with TemporaryDirectory(prefix='osmg-building-example-') as directory:
        for case in request.cases:
            current = request.model_copy(update={'case_name': case.name})
            result = solve(current, Path(directory) / case.name)
            check_equilibrium(current, result)


if __name__ == '__main__':
    main()
