"""Native per-member geometric transformations and explicit limits."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Never

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from osmg.analysis.frame_results import uniform_member_actions
from osmg.app.cli_errors import CommandError
from osmg.app.combination_cli import combine_request
from osmg.app.model_document import model_sha256
from osmg.app.project_store import diff_documents
from osmg.app.schemas import AnalyzeRequest, ModelInput
from osmg.app.worker import _build

if TYPE_CHECKING:
    from pathlib import Path


def _column_request(
    *, dimension: int = 2, transf_type: str = 'Linear', angle: float = 0.0
) -> dict[str, Any]:
    coords = (
        [[0.0, 0.0], [0.0, 4.0]]
        if dimension == 2
        else [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    )
    load = [2.0, -60.0, 0.0] if dimension == 2 else [-60.0, 2.0, 3.0, 0.0, 0.0, 0.0]
    ndf = 3 if dimension == 2 else 6
    return {
        'name': 'Compressed member',
        'dimensionality': f'{dimension}D Frame',
        'units': 'consistent',
        'nodes': [
            {'name': n, 'coordinates': c}
            for n, c in zip(('Base', 'Tip'), coords, strict=True)
        ],
        'sections': [
            {
                'name': 'S',
                'e_mod': 2000.0,
                'area': 100.0,
                'inertia': 2.0,
                'i_y': 1.0,
                'g_mod': 800.0,
                'j_mod': 5.0,
            }
        ],
        'beams': [
            {
                'name': 'Member',
                'start': 'Base',
                'end': 'Tip',
                'section': 'S',
                'transf_type': transf_type,
                'angle': angle,
            }
        ],
        'supports': [{'node': 'Base', 'dofs': [True] * ndf}],
        'cases': [{'name': 'Combined', 'loads': [{'node': 'Tip', 'values': load}]}],
        'case_name': 'Combined',
        'steps': 10,
    }


def test_transformation_model_validation_and_revision_diff() -> None:
    direct = _column_request()
    legacy = deepcopy(direct)
    del legacy['beams'][0]['transf_type']
    del legacy['beams'][0]['angle']
    old = AnalyzeRequest.model_validate(legacy)
    assert old.beams[0].transf_type == 'Linear'
    assert old.beams[0].angle == 0.0
    assert model_sha256(old) == model_sha256(direct)

    changed = _column_request(transf_type='PDelta')
    difference = diff_documents(old, changed)
    assert difference['collections']['beams']['changed']['Member'][
        'transf_type'
    ] == {
        'before': 'Linear',
        'after': 'PDelta',
    }
    assert model_sha256(old) != model_sha256(changed)
    for invalid, message in (
        (_column_request(angle=0.5), 'only supported in 3D'),
        (_column_request(transf_type='not-a-native-type'), 'Input should be'),
        (_column_request(dimension=3, angle=float('inf')), 'finite number'),
    ):
        with pytest.raises(ValidationError, match=message):
            AnalyzeRequest.model_validate(invalid)


def test_non_linear_uniform_loads_and_linear_superposition_rejected() -> None:
    data = _column_request(transf_type='PDelta')
    data['cases'][0]['member_loads'] = [
        {'member': 'Member', 'coordinate_system': 'global', 'values': [0.0, -1.0]}
    ]
    with pytest.raises(ValidationError, match='Uniform member loads require Linear'):
        AnalyzeRequest.model_validate(data)
    data = _column_request(transf_type='Corotational')
    data['combinations'] = [{'name': 'Combination', 'factors': {'Combined': 1.0}}]
    request = AnalyzeRequest.model_validate(data)

    def must_not_solve(_request: AnalyzeRequest) -> Never:
        pytest.fail(
            'Nonlinear member must be rejected before independent case solves.'
        )

    with pytest.raises(CommandError) as exc:
        combine_request(
            request, assume_linear_elastic=True, solve_case=must_not_solve
        )
    assert exc.value.kind == 'nonlinear_transformation_unsupported'
    builder = _build(request)
    with pytest.raises(ValueError, match='Uniform member loads require Linear'):
        builder.member_udl('Combined', 'Member', 0.0, -1.0)
    beam = next(iter(builder.members['Member'].elements.values()))
    assert beam.geomtransf.transf_type == 'Corotational'
    with pytest.raises(ValueError, match='standard linear elastic beams'):
        uniform_member_actions(
            pd.Series(dtype=float),
            beam,
            uniform_load=(0.0, 0.0),
            load_coordinates='local',
            stations=(0.0, 1.0),
            member_has_only_uniform_loads=True,
        )


def test_named_pattern_uniform_load_on_nonlinear_member_rejected() -> None:
    if 'load_patterns' not in ModelInput.model_fields:
        pytest.skip('Named pattern schema not yet integrated in this checkout.')
    data = _column_request(transf_type='PDelta')
    data['load_patterns'] = [
        {
            'name': 'Distributed',
            'member_loads': [
                {
                    'member': 'Member',
                    'coordinate_system': 'global',
                    'values': [0.0, -1.0],
                }
            ],
        }
    ]
    with pytest.raises(ValidationError, match='Uniform member loads require Linear'):
        AnalyzeRequest.model_validate(data)


def test_native_pdelta_compressed_column_lateral_response(tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    linear = solve(
        AnalyzeRequest.model_validate(_column_request()), tmp_path / 'linear'
    )
    pdelta = solve(
        AnalyzeRequest.model_validate(_column_request(transf_type='PDelta')),
        tmp_path / 'pdelta',
    )
    # One elastic cantilever with the native PDelta chord transformation.
    # H = (3EI/L³ - P/L)*delta for this one-element configuration.
    ei, length, lateral, compression = 4000.0, 4.0, 2.0, 60.0
    delta_linear = lateral * length**3 / (3 * ei)
    delta_pdelta = lateral / (3 * ei / length**3 - compression / length)
    assert linear.steps[-1].displacements['Tip'][0] == pytest.approx(delta_linear)
    assert pdelta.steps[-1].displacements['Tip'][0] == pytest.approx(delta_pdelta)
    assert (
        pdelta.steps[-1].displacements['Tip'][0]
        > linear.steps[-1].displacements['Tip'][0]
    )
    # Base moment increases with the chord translation under compressive force.
    assert pdelta.steps[-1].reactions['Base'][2] == pytest.approx(
        lateral * length + compression * delta_pdelta
    )
    assert len(pdelta.steps[-1].member_forces['Member'].i) == 3


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('transf_type', ['PDelta', 'Corotational'])
def test_response_matches_independent_native_domain(
    tmp_path: Path, dimension: int, transf_type: str
) -> None:
    ops = pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    request = AnalyzeRequest.model_validate(
        _column_request(dimension=dimension, transf_type=transf_type)
    )
    outcome = solve(request, tmp_path / 'transformed')
    result = outcome.steps[-1]
    ndf = 3 if dimension == 2 else 6
    try:
        ops.wipe()
        ops.model('basic', '-ndm', dimension, '-ndf', ndf)
        ops.node(1, *request.nodes[0].coordinates)
        ops.node(2, *request.nodes[1].coordinates)
        ops.fix(1, *([1] * ndf))
        if dimension == 2:
            ops.geomTransf(transf_type, 1)
            ops.element('elasticBeamColumn', 1, 1, 2, 100.0, 2000.0, 2.0, 1)
        else:
            # A horizontal +X member uses local y=global +Z, z=global -Y.
            ops.geomTransf(transf_type, 1, 0.0, -1.0, 0.0)
            ops.element(
                'elasticBeamColumn',
                1,
                1,
                2,
                100.0,
                2000.0,
                800.0,
                5.0,
                1.0,
                2.0,
                1,
            )
        ops.timeSeries('Linear', 1)
        ops.pattern('Plain', 1, 1)
        ops.load(2, *request.cases[0].loads[0].values)  # noqa: PD011
        ops.constraints('Transformation')
        ops.numberer('RCM')
        ops.system('Umfpack')
        ops.test('EnergyIncr', 1e-8, 20, 0)
        ops.algorithm('KrylovNewton')
        ops.integrator('LoadControl', 0.1)
        ops.analysis('Static')
        assert ops.analyze(10) == 0
        ops.reactions()
        native_displacement = ops.nodeDisp(2)
        native_reaction = ops.nodeReaction(1)
        native_force = ops.eleResponse(1, 'localForce')
    finally:
        ops.wipe()
    assert np.allclose(
        result.displacements['Tip'], native_displacement, rtol=1e-6, atol=1e-8
    )
    assert np.allclose(
        result.reactions['Base'], native_reaction, rtol=1e-6, atol=1e-8
    )
    components = (
        ('Fx', 'Fy', 'Mz')
        if dimension == 2
        else ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
    )
    actions = result.member_forces['Member']
    assert np.allclose(
        [getattr(actions, end)[c] for end in ('i', 'j') for c in components],
        native_force,
        rtol=1e-6,
        atol=1e-8,
    )


def test_three_dimensional_rotation_changes_native_bending_axis(
    tmp_path: Path,
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    data = _column_request(dimension=3)
    data['cases'][0]['loads'][0]['values'] = [0.0, 0.0, 3.0, 0.0, 0.0, 0.0]
    reference = solve(AnalyzeRequest.model_validate(data), tmp_path / 'default_axes')
    rotated_data = deepcopy(data)
    rotated_data['beams'][0]['angle'] = float(np.pi / 2)
    rotated_request = AnalyzeRequest.model_validate(rotated_data)
    rotated = solve(rotated_request, tmp_path / 'rotated_axes')
    # Default local y is global Z; rotate 90 degrees about x to bend
    # about local y instead of local z, swapping Iz=2 and Iy=1.
    assert reference.steps[-1].displacements['Tip'][2] == pytest.approx(
        3 * 4**3 / (3 * 2000 * 2)
    )
    assert rotated.steps[-1].displacements['Tip'][2] == pytest.approx(
        3 * 4**3 / (3 * 2000 * 1)
    )
    assert model_sha256(rotated_request) != model_sha256(data)


def test_direct_native_solver_rejects_bypassed_udl(tmp_path: Path) -> None:
    ops = pytest.importorskip('openseespy.opensees')
    from osmg.analysis.common import UDL  # noqa: PLC0415
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    request = AnalyzeRequest.model_validate(_column_request(transf_type='PDelta'))
    builder = _build(request)
    case = builder.load_cases.static['Combined']
    # A low-level caller bypassing the model builder still fails explicitly.
    assembly = builder.members['Member']
    case.load_registry.component_udl[assembly.uid] = UDL((0.0, -1.0))
    analysis = Analysis(
        builder.model, AnalysisSettings(result_directory=str(tmp_path))
    )
    with pytest.raises(ValueError, match='Uniform member loads require Linear'):
        analysis.run_static(case)
    assert ops.getNodeTags() == []


def test_pattern_case_applies_pdelta_loads_simultaneously(tmp_path: Path) -> None:
    if 'load_patterns' not in ModelInput.model_fields:
        pytest.skip('Named pattern schema not yet integrated in this checkout.')
    pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    inline_data = _column_request(transf_type='PDelta')
    inline = solve(AnalyzeRequest.model_validate(inline_data), tmp_path / 'inline')
    pattern_data = deepcopy(inline_data)
    pattern_data['load_patterns'] = [
        {'name': 'Gravity', 'loads': [{'node': 'Tip', 'values': [0.0, -40.0, 0.0]}]},
        {'name': 'Lateral', 'loads': [{'node': 'Tip', 'values': [1.0, 0.0, 0.0]}]},
    ]
    pattern_data['cases'] = [
        {'name': 'Combined', 'pattern_factors': {'Gravity': 1.5, 'Lateral': 2.0}}
    ]
    patterns = solve(
        AnalyzeRequest.model_validate(pattern_data), tmp_path / 'patterns'
    )
    # Two factored loading patterns form the same proportional simultaneous
    # case, not an analysis of a separately preloaded gravity configuration.
    for direct, factored in zip(inline.steps, patterns.steps, strict=True):
        assert np.allclose(
            direct.displacements['Tip'], factored.displacements['Tip']
        )
        assert np.allclose(direct.reactions['Base'], factored.reactions['Base'])
        assert direct.member_forces['Member'] == factored.member_forces['Member']
