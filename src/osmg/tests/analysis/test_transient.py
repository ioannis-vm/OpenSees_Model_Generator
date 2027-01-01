"""Verification of transient response and explicit termination conditions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from osmg.analysis import solver
from osmg.analysis.common import PointMass
from osmg.analysis.recorders import NodeRecorder
from osmg.analysis.solver import (
    Analysis,
    AnalysisSettings,
    TransientDriftCheckSetup,
    ops,
)
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model2D
from osmg.creators.component import BeamColumnCreator
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection

if TYPE_CHECKING:
    from pathlib import Path

LENGTH = 1.0
E_MOD = 1000.0
INERTIA = 1.0
MASS = 100.0
STIFFNESS = 3.0 * E_MOD * INERTIA / LENGTH**3
GM_STEP = 0.10
GROUND_ACCEL = np.array([0.0, 1.5, -0.4, 0.8, 0.0])
NONUNIFORM_TIMES = np.array([0.0, 0.07, 0.19, 0.26, 0.40])


def _sdof(
    tmp_path: Path, record_times: np.ndarray | None = None
) -> tuple[Analysis, int, int]:
    """Build an undamped horizontal SDOF on a cantilever.

    The tip vertical translation is restrained, horizontal mass is MASS,
    and the massless free tip rotation condenses to k=3EI/L**3.
    All inputs use consistent model units, and ground acceleration uses
    acceleration units directly (no implicit g multiplier).
    """
    model = Model2D(name='Linear SDOF', dimensionality='2D Frame')
    base = Node(model.uid_generator, (0.0, 0.0))
    tip = Node(model.uid_generator, (0.0, LENGTH))
    model.nodes.add(base)
    model.nodes.add(tip)
    section = ElasticSection(
        model.uid_generator,
        'Elastic section',
        e_mod=E_MOD,
        area=1.0,
        i_y=INERTIA,
        i_x=INERTIA,
        g_mod=400.0,
        j_mod=1.0,
        sec_w=0.0,
    )
    BeamColumnCreator(model, 'elastic').generate_plain_component_assembly(
        tags={'column'},
        node_i=base,
        node_j=tip,
        n_sub=1,
        eo_i=np.zeros(2),
        eo_j=np.zeros(2),
        section=section,
        transf_type='Linear',
    )
    analysis = Analysis(
        model=model,
        settings=AnalysisSettings(
            result_directory=str(tmp_path),
            disable_default_recorders=True,
        ),
    )
    analysis.recorders['tip_disp'] = NodeRecorder(
        uid_generator=model.uid_generator,
        file_name='tip_disp.txt',
        recorder_type='Node',
        nodes=(tip.uid,),
        dofs=(1,),
        response_type='disp',
        number_of_significant_digits=12,
        output_time=True,
    )
    analysis.recorders['tip_vel'] = NodeRecorder(
        uid_generator=model.uid_generator,
        file_name='tip_vel.txt',
        recorder_type='Node',
        nodes=(tip.uid,),
        dofs=(1,),
        response_type='vel',
        number_of_significant_digits=12,
        output_time=True,
    )
    analysis.initialize_logger()
    analysis.opensees_define_model()
    analysis.opensees_define_node_restraints(
        {
            base.uid: FixedSupport((True, True, True)),
            tip.uid: FixedSupport((False, True, False)),
        },
        {},
    )
    analysis.opensees_define_mass({tip.uid: PointMass((MASS, 0.0, 0.0))})
    analysis.opensees_define_transient_time_series_and_pattern(
        direction=1,
        ag_vec=GROUND_ACCEL,
        dt=GM_STEP if record_times is None else None,
        factor=1.0,
        time_series_tag=1,
        pattern_tag=1,
        times=record_times,
    )
    analysis.opensees_define_recorders()
    return analysis, base.uid, tip.uid


def _newmark_solution(
    times: np.ndarray,
    record_times: np.ndarray | None = None,
    damping_ratio: float = 0.0,
) -> np.ndarray:
    """Independent average-acceleration solution of m*u''+c*u'+k*u=-m*ag.

    The acceleration record is linearly interpolated in time. The discrete
    Newmark scheme has beta=1/4 and gamma=1/2, with zero initial relative
    displacement, velocity, acceleration. c=2*zeta*sqrt(k*m).
    """
    u = v = a = 0.0
    damping = 2.0 * damping_ratio * np.sqrt(MASS * STIFFNESS)
    previous = 0.0
    expected = []
    gm_times = (
        np.arange(len(GROUND_ACCEL)) * GM_STEP
        if record_times is None
        else record_times
    )
    for t in times:
        dt = float(t - previous)
        ag = np.interp(t, gm_times, GROUND_ACCEL)
        u_pred = u + dt * v + dt**2 * a / 4.0
        v_pred = v + dt * a / 2.0
        a = (-MASS * ag - STIFFNESS * u_pred - damping * v_pred) / (
            MASS + STIFFNESS * dt**2 / 4.0 + damping * dt / 2.0
        )
        u = u_pred + dt**2 * a / 4.0
        v = v_pred + dt * a / 2.0
        expected.append((u, v))
        previous = float(t)
    return np.array(expected)


@pytest.mark.parametrize(
    'record_times',
    [None, NONUNIFORM_TIMES],
    ids=['uniform-record', 'nonuniform-record'],
)
def test_native_sdof_transient_nonuniform_final_step_and_resume(
    tmp_path: Path, record_times: np.ndarray | None
) -> None:
    analysis, _, _ = _sdof(tmp_path, record_times)
    try:
        first = analysis.run_transient(
            analysis_time_increment=0.037, finish_time=0.113, print_progress=False
        )
        assert first == 'converged_to_last_time_step'
        assert ops.getTime() == pytest.approx(0.113, abs=1e-12)
        second = analysis.run_transient(
            analysis_time_increment=0.029, finish_time=0.217, print_progress=False
        )
        assert second == 'converged_to_last_time_step'
        assert ops.getTime() == pytest.approx(0.217, abs=1e-12)
        # Reaching the same target again must not introduce an extra step.
        assert (
            analysis.run_transient(
                analysis_time_increment=0.029,
                finish_time=0.217,
                print_progress=False,
            )
            == 'converged_to_last_time_step'
        )
    finally:
        ops.wipe()

    displacement = analysis.recorders['tip_disp'].get_data()
    velocity = analysis.recorders['tip_vel'].get_data()
    times = np.array([0.037, 0.074, 0.111, 0.113, 0.142, 0.171, 0.200, 0.217])
    np.testing.assert_allclose(displacement.index, times, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(velocity.index, times, atol=1e-12, rtol=0.0)
    response = np.column_stack(
        [displacement.iloc[:, 0].to_numpy(), velocity.iloc[:, 0].to_numpy()]
    )
    np.testing.assert_allclose(
        response, _newmark_solution(times, record_times), rtol=1e-7, atol=1e-10
    )


def test_native_two_node_drift_stop(tmp_path: Path) -> None:
    analysis, base, tip = _sdof(tmp_path)
    limit = 1e-5
    try:
        status = analysis.run_transient(
            analysis_time_increment=0.02,
            finish_time=0.217,
            print_progress=False,
            transient_drift_check_setup=TransientDriftCheckSetup(
                [base, tip], drift_limit=limit, elevation_dof=2
            ),
        )
        assert status == 'drift'
        assert ops.getTime() < 0.217
        assert abs(ops.nodeDisp(tip, 1) - ops.nodeDisp(base, 1)) / LENGTH > limit
    finally:
        ops.wipe()


def test_invalid_transient_inputs_before_steps(tmp_path: Path) -> None:
    analysis, base, tip = _sdof(tmp_path)
    try:
        with pytest.raises(ValueError, match='time increment'):
            analysis.run_transient(
                analysis_time_increment=0.0, finish_time=0.1, print_progress=False
            )
        with pytest.raises(ValueError, match='Finish time precedes'):
            analysis.run_transient(
                analysis_time_increment=0.01, finish_time=-0.1, print_progress=False
            )
        with pytest.raises(ValueError, match='Time limit'):
            analysis.run_transient(
                analysis_time_increment=0.01,
                finish_time=0.1,
                time_limit=float('nan'),
                print_progress=False,
            )
        for setup, error in [
            (TransientDriftCheckSetup([tip], 0.01, 2), 'two distinct'),
            (TransientDriftCheckSetup([base, tip], 0.0, 2), 'drift limit'),
            (TransientDriftCheckSetup([base, tip], 0.01, 3), 'elevation DOF'),
            (TransientDriftCheckSetup([base, tip], 0.01, 1), 'elevations'),
            (TransientDriftCheckSetup([base, 9999], 0.01, 2), 'unknown node'),
        ]:
            with pytest.raises(ValueError, match=error):
                analysis.run_transient(
                    analysis_time_increment=0.02,
                    finish_time=0.1,
                    print_progress=False,
                    transient_drift_check_setup=setup,
                )
            assert ops.getTime() == pytest.approx(0.0)
    finally:
        ops.wipe()


def test_transient_failure_and_interrupt_are_not_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, _, _ = _sdof(tmp_path)
    try:
        monkeypatch.setattr(ops, 'analyze', lambda *_: -3)
        status = analysis.run_transient(
            analysis_time_increment=0.01, finish_time=0.05, print_progress=False
        )
        assert status == 'no_convergance'  # Legacy public status spelling.
        assert ops.getTime() == pytest.approx(0.0)

        def interrupt(*_: object) -> int:
            raise KeyboardInterrupt

        monkeypatch.setattr(ops, 'analyze', interrupt)
        status = analysis.run_transient(
            analysis_time_increment=0.01, finish_time=0.05, print_progress=False
        )
        assert status == 'interrupted'
    finally:
        ops.wipe()


def test_native_singular_dynamic_analysis_returns_failure(tmp_path: Path) -> None:
    analysis, _, _ = _sdof(tmp_path)
    # Removing the beam leaves an unconstrained massless rotational DOF,
    # so the effective dynamic tangent is genuinely singular.
    try:
        for element_uid in ops.getEleTags():
            ops.remove('element', element_uid)
        status = analysis.run_transient(
            analysis_time_increment=0.01,
            finish_time=0.05,
            print_progress=False,
        )
        assert status == 'no_convergance'
        assert ops.getTime() == pytest.approx(0.0)
    finally:
        ops.wipe()


@pytest.mark.parametrize(
    ('dt', 'times', 'message'),
    [
        (0.0, None, 'positive dt'),
        (0.1, NONUNIFORM_TIMES, 'not both'),
        (None, np.array([0.0, 0.1]), 'match acceleration'),
        (None, np.array([0.0, 0.1, 0.1, 0.3, 0.4]), 'increase strictly'),
    ],
)
def test_invalid_acceleration_record_time_definition(
    dt: float | None, times: np.ndarray | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Analysis.opensees_define_transient_time_series_and_pattern(
            direction=1,
            ag_vec=GROUND_ACCEL,
            dt=dt,
            factor=1.0,
            time_series_tag=1,
            pattern_tag=1,
            times=times,
        )


def test_transient_time_limit_checked_before_next_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    analysis, _, _ = _sdof(tmp_path)
    # A deterministic elapsed time over 3.6 milliseconds (10^-6 hours).
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(solver, 'perf_counter', lambda: next(clock))
    try:
        status = analysis.run_transient(
            analysis_time_increment=0.01,
            finish_time=0.1,
            print_progress=False,
            time_limit=1e-6,
        )
        assert status == 'time_limit'
        assert ops.getTime() == pytest.approx(0.0)
    finally:
        ops.wipe()


@pytest.mark.parametrize('damping', ['stiffness', 'modal'])
def test_transient_analysis_reset_preserves_damping(
    tmp_path: Path, damping: str
) -> None:
    analysis, _, _ = _sdof(tmp_path)
    ratio = 0.05
    try:
        if damping == 'stiffness':
            period = 2.0 * np.pi * np.sqrt(MASS / STIFFNESS)
            analysis.opensees_define_viscous_damping_stiffness(period, ratio)
        else:
            # Use the full eigensolver for this one finite frequency;
            # the domain's modal damping must survive wipeAnalysis().
            ops.eigen('-fullGenLapack', 1)
            ops.modalDampingQ(ratio)
        status = analysis.run_transient(
            analysis_time_increment=0.037, finish_time=0.113, print_progress=False
        )
        assert status == 'converged_to_last_time_step'
    finally:
        ops.wipe()
    displacement = analysis.recorders['tip_disp'].get_data()
    velocity = analysis.recorders['tip_vel'].get_data()
    response = np.column_stack(
        [displacement.iloc[:, 0].to_numpy(), velocity.iloc[:, 0].to_numpy()]
    )
    np.testing.assert_allclose(
        response,
        _newmark_solution(displacement.index.to_numpy(), damping_ratio=ratio),
        rtol=1e-7,
        atol=1e-10,
    )
