"""Real OpenSees continuation regressions and fail-fast validation."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

pytest.importorskip('openseespy.opensees')

from osmg.analysis.solver import AnalysisSettings, ops
from osmg.analysis.static_sequence import (
    StaticSequenceError,
    StaticStage,
    run_static_sequence,
)
from osmg.analysis.supports import FixedSupport
from osmg.preprocessing.builder import ModelBuilder


def _column(
    dimension: int, transform: Literal['Linear', 'PDelta', 'Corotational']
) -> ModelBuilder:
    if dimension == 2:
        builder = ModelBuilder('Column', '2D Frame', units='consistent')
        builder.node('Base', 0.0, 0.0)
        builder.node('Tip', 0.0, 4.0)
        gravity = (0.0, -40.0, 0.0)
        lateral = (1.0, 0.0, 0.0)
    else:
        builder = ModelBuilder('Column', '3D Frame', units='consistent')
        builder.node('Base', 0.0, 0.0, 0.0)
        builder.node('Tip', 0.0, 0.0, 4.0)
        gravity = (0.0, 0.0, -40.0, 0.0, 0.0, 0.0)
        lateral = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    builder.elastic_section(
        'S',
        e_mod=2000.0,
        area=100.0,
        inertia=2.0,
        i_y=1.0,
        g_mod=800.0,
        j_mod=5.0,
    )
    builder.beam('Column', 'Base', 'Tip', 'S', transf_type=transform)
    builder.fix('Base')
    builder.static_case('Gravity')
    builder.static_case('Lateral')
    builder.nodal_load('Gravity', 'Tip', *gravity)
    builder.nodal_load('Lateral', 'Tip', *lateral)
    return builder


def _native_continuation(
    dimension: int, transform: str
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Independent native commands with explicitly frozen previous load."""
    ndf = 3 if dimension == 2 else 6
    values = []
    try:
        ops.wipe()
        ops.model('basic', '-ndm', dimension, '-ndf', ndf)
        if dimension == 2:
            ops.node(1, 0.0, 0.0)
            ops.node(2, 0.0, 4.0)
            ops.geomTransf(transform, 1)
            ops.element('elasticBeamColumn', 1, 1, 2, 100.0, 2000.0, 2.0, 1)
            loads = ((0.0, -60.0, 0.0), (2.0, 0.0, 0.0))
        else:
            ops.node(1, 0.0, 0.0, 0.0)
            ops.node(2, 0.0, 0.0, 4.0)
            ops.geomTransf(transform, 1, 1.0, 0.0, 0.0)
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
            loads = (
                (0.0, 0.0, -60.0, 0.0, 0.0, 0.0),
                (2.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        ops.fix(1, *([1] * ndf))
        for tag, (load, steps) in enumerate(
            zip(loads, (3, 4), strict=True), start=1
        ):
            if tag == 2:
                ops.loadConst('-time', 0.0)
                ops.wipeAnalysis()
            ops.timeSeries('Linear', tag)
            ops.pattern('Plain', tag, tag)
            ops.load(2, *load)
            ops.system('Umfpack')
            ops.numberer('RCM')
            ops.constraints('Transformation')
            ops.test('EnergyIncr', 1e-8, 20, 0)
            ops.algorithm('KrylovNewton')
            ops.integrator('LoadControl', 1 / steps)
            ops.analysis('Static')
            displacement = []
            reactions = []
            actions = []
            for _ in range(steps):
                assert ops.analyze(1) == 0
                ops.reactions()
                displacement.append([*ops.nodeDisp(1), *ops.nodeDisp(2)])
                reactions.append([*ops.nodeReaction(1), *ops.nodeReaction(2)])
                actions.append(ops.eleResponse(1, 'localForce'))
            values.append(
                tuple(np.array(rows) for rows in (displacement, reactions, actions))
            )
        return values
    finally:
        ops.wipe()


@pytest.mark.parametrize('dimension', [2, 3])
@pytest.mark.parametrize('transform', ['PDelta', 'Corotational'])
def test_sequential_gravity_then_lateral_matches_native(
    dimension: int, transform: Literal['PDelta', 'Corotational']
) -> None:
    builder = _column(dimension, transform)
    outcomes = run_static_sequence(
        builder.load_cases,
        (
            StaticStage('Gravity', steps=3, load_scale=1.5),
            StaticStage('Lateral', steps=4, load_scale=2.0),
        ),
    )
    assert outcomes.succeeded
    assert outcomes.analysis_settings['test'] == ['EnergyIncr', 1e-8, 20, 0]
    assert outcomes.solver_version == str(ops.version())
    assert ops.getNodeTags() == []
    expected = _native_continuation(dimension, transform)
    for (name, result), (displacement, reactions, actions) in zip(
        outcomes.stages.items(), expected, strict=True
    ):
        assert result.status == 'succeeded'
        assert result.completed_steps == result.stage.steps == len(displacement)
        assert np.allclose(result.displacements, displacement)
        assert np.allclose(result.reactions, reactions)
        assert np.allclose(result.member_end_actions, actions)
        assert np.allclose(
            result.displacements.index,
            np.arange(1, result.stage.steps + 1) / result.stage.steps,
        )
        assert result.displacements.columns.names == ['node', 'dof']
        assert result.member_end_actions.columns.names == [
            'element',
            'end',
            'component',
        ]
        assert result.held_cases == (() if name == 'Gravity' else ('Gravity',))
    assert outcomes.final_stage is outcomes.stages['Lateral']
    tip_uid = builder.nodes['Tip'].uid
    base_uid = builder.nodes['Base'].uid
    assert outcomes.stages['Gravity'].displacements.iloc[-1][
        tip_uid, dimension
    ] == pytest.approx(-60 * 4 / (2000 * 100))
    assert outcomes.final_stage.reactions.iloc[-1][
        base_uid, dimension
    ] == pytest.approx(60, rel=1e-5)
    if dimension == 2 and transform == 'PDelta':
        # The stage-2 first increment sees the FULL earlier compression.
        ei, length, compression = 4000.0, 4.0, 60.0
        stiffness = 3 * ei / length**3 - compression / length
        assert outcomes.final_stage.displacements.iloc[0][
            tip_uid, 1
        ] == pytest.approx(0.5 / stiffness)
        assert outcomes.final_stage.displacements.iloc[-1][
            tip_uid, 1
        ] == pytest.approx(2 / stiffness)


def test_linear_uniform_load_stage_then_nodal_stage() -> None:
    builder = ModelBuilder('Beam', '2D Frame', units='consistent')
    builder.node('Base', 0.0, 0.0)
    builder.node('Tip', 4.0, 0.0)
    builder.elastic_section('S', e_mod=2000.0, area=100.0, inertia=2.0)
    builder.beam('Member', 'Base', 'Tip', 'S')
    builder.fix('Base')
    builder.static_case('UDL')
    builder.static_case('Tip force')
    builder.static_case('Release tip force')
    builder.member_udl('UDL', 'Member', 0.0, -3.0)
    builder.nodal_load('Tip force', 'Tip', 0.0, -2.0, 0.0)
    builder.nodal_load('Release tip force', 'Tip', 0.0, -2.0, 0.0)
    result = run_static_sequence(
        builder.load_cases,
        (
            StaticStage('UDL', 2),
            StaticStage('Tip force', 3),
            StaticStage('Release tip force', 2, -1.0),
        ),
    )
    tip_uid = builder.nodes['Tip'].uid
    base_uid = builder.nodes['Base'].uid
    expected = -3 * 4**4 / (8 * 4000.0) - 2 * 4**3 / (3 * 4000.0)
    assert result.stages['Tip force'].displacements.iloc[-1][
        tip_uid, 2
    ] == pytest.approx(expected)
    assert result.stages['Tip force'].reactions.iloc[-1][
        base_uid, 2
    ] == pytest.approx(14)
    assert result.stages['Tip force'].reactions.iloc[-1][
        base_uid, 3
    ] == pytest.approx(32)
    assert np.allclose(
        result.final_stage.displacements.iloc[-1],
        result.stages['UDL'].displacements.iloc[-1],
    )
    assert np.allclose(
        result.final_stage.reactions.iloc[-1],
        result.stages['UDL'].reactions.iloc[-1],
    )
    assert np.allclose(
        result.final_stage.member_end_actions.iloc[-1],
        result.stages['UDL'].member_end_actions.iloc[-1],
    )


def test_stage_validation_rejects_inconsistent_reference_and_settings() -> None:
    builder = _column(2, 'PDelta')
    stages = (StaticStage('Gravity'), StaticStage('Lateral'))
    with pytest.raises(ValueError, match='positive integer'):
        StaticStage('Gravity', 0)
    with pytest.raises(ValueError, match='finite signed number'):
        StaticStage('Gravity', load_scale=float('nan'))
    with pytest.raises(ValueError, match='distinct'):
        run_static_sequence(builder.load_cases, (stages[0], stages[0]))
    with pytest.raises(ValueError, match='existing named static'):
        run_static_sequence(builder.load_cases, (StaticStage('Missing'),))
    assert 'Missing' not in builder.load_cases.static
    for settings in (
        AnalysisSettings(restrict_dof=(True, False, False)),
        AnalysisSettings(ignore_by_tag={'Column'}),
        AnalysisSettings(constraints=('Plain',)),
        AnalysisSettings(result_directory='ignored'),
    ):
        with pytest.raises(ValueError, match='Sequential static'):
            run_static_sequence(builder.load_cases, stages, settings=settings)
    lateral = builder.load_cases.static['Lateral']
    base_uid = builder.nodes['Base'].uid
    lateral.fixed_supports[base_uid] = FixedSupport((True, True, False))
    with pytest.raises(ValueError, match='identical supports'):
        run_static_sequence(builder.load_cases, stages)
    lateral.fixed_supports[base_uid] = FixedSupport((True, True, True))
    lateral.model = _column(2, 'PDelta').model
    with pytest.raises(ValueError, match='identical registry model'):
        run_static_sequence(builder.load_cases, stages)
    lateral.model = builder.model
    lateral.rigid_diaphragm[base_uid] = (builder.nodes['Tip'].uid,)
    with pytest.raises(ValueError, match='no elastic supports or diaphragms'):
        run_static_sequence(builder.load_cases, stages)
    assert ops.getNodeTags() == []


def test_nonempty_native_domain_rejected_without_destroying_other_analysis() -> None:
    builder = _column(2, 'Linear')
    try:
        ops.wipe()
        ops.model('basic', '-ndm', 2, '-ndf', 3)
        ops.node(123, 2.0, 3.0)
        with pytest.raises(RuntimeError, match='empty OpenSees domain'):
            run_static_sequence(builder.load_cases, (StaticStage('Gravity'),))
        assert ops.getNodeTags() == [123]
    finally:
        ops.wipe()


def test_real_unstable_first_stage_fails_and_wipes_domain() -> None:
    builder = _column(2, 'Linear')
    # Deliberate unrestrained mechanism under a lateral load.
    base_uid = builder.nodes['Base'].uid
    for case in builder.load_cases.static.values():
        case.fixed_supports[base_uid] = FixedSupport((True, True, False))
    with pytest.raises(StaticSequenceError) as exc:
        run_static_sequence(
            builder.load_cases, (StaticStage('Lateral'), StaticStage('Gravity'))
        )
    outcome = exc.value.results
    assert exc.value.failed_stage == 'Lateral'
    assert outcome.stages['Lateral'].status == 'failed'
    assert outcome.stages['Lateral'].completed_steps == 0
    assert outcome.stages['Gravity'].status == 'not_run'
    assert not outcome.succeeded
    assert ops.getNodeTags() == []


def test_injected_later_failure_preserves_only_validated_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _column(2, 'PDelta')
    builder.static_case('After')
    original = ops.analyze
    calls = 0

    def fail_fourth(steps: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 4:
            return -3
        return original(steps)

    # Native gravity and first two lateral increments actually converge.
    # Inject one failed return to exercise deterministic partial-result policy.
    monkeypatch.setattr(ops, 'analyze', fail_fourth)
    with pytest.raises(StaticSequenceError) as exc:
        run_static_sequence(
            builder.load_cases,
            (
                StaticStage('Gravity'),
                StaticStage('Lateral', 4),
                StaticStage('After'),
            ),
        )
    outcomes = exc.value.results
    assert outcomes.stages['Gravity'].status == 'succeeded'
    assert outcomes.stages['Gravity'].completed_steps == 1
    assert outcomes.stages['Lateral'].status == 'failed'
    assert outcomes.stages['Lateral'].completed_steps == 2
    assert outcomes.stages['After'].status == 'not_run'
    with pytest.raises(RuntimeError, match='No complete final stage'):
        _ = outcomes.final_stage
    assert ops.getNodeTags() == []


def test_non_linear_member_load_and_offsets_fail_before_native_domain() -> None:
    from osmg.analysis.common import UDL  # noqa: PLC0415

    builder = _column(2, 'PDelta')
    assembly = builder.members['Column']
    builder.load_cases.static['Gravity'].load_registry.component_udl[
        assembly.uid
    ] = UDL((0.0, -1.0))
    with pytest.raises(ValueError, match='Uniform member loads require Linear'):
        run_static_sequence(builder.load_cases, (StaticStage('Gravity'),))
    builder.load_cases.static['Gravity'].load_registry.component_udl.clear()
    beam = next(iter(assembly.elements.values()))
    beam.geomtransf.offset_i = np.array([0.1, 0.0])
    with pytest.raises(ValueError, match='zero member offsets'):
        run_static_sequence(builder.load_cases, (StaticStage('Gravity'),))
    assert ops.getNodeTags() == []
