"""Verification of independent named static cases and their result manifests."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from osmg.analysis.common import PointLoad
from osmg.analysis.frame_results import frame_end_actions
from osmg.analysis.load_case import LoadCaseRegistry
from osmg.analysis.recorders import ElementRecorder
from osmg.analysis.solver import AnalysisRegistry, AnalysisSettings, ops
from osmg.analysis.supports import FixedSupport
from osmg.analysis.workflow import (
    NodeResultRequest,
    StaticBatchError,
    StaticCaseOptions,
)
from osmg.core.model import Model2D
from osmg.creators.component import BeamColumnCreator
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection

if TYPE_CHECKING:
    from pathlib import Path


def _cantilever() -> tuple[LoadCaseRegistry, Node, Node]:
    model = Model2D(name='Elastic cantilever', dimensionality='2D Frame')
    base = Node(model.uid_generator, (0.0, 0.0))
    tip = Node(model.uid_generator, (0.0, 3.0))
    model.nodes.add(base)
    model.nodes.add(tip)
    section = ElasticSection(
        model.uid_generator,
        'Test',
        e_mod=200e9,
        area=0.01,
        i_y=1e-4,
        i_x=1e-4,
        g_mod=80e9,
        j_mod=2e-4,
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
    cases = LoadCaseRegistry(model)
    for name, load in (
        ('DEAD', (0.0, -1000.0, 0.0)),
        ('WIND', (3000.0, 0.0, 0.0)),
    ):
        case = cases.static[name]
        case.fixed_supports[base.uid] = FixedSupport((True, True, True))
        case.load_registry.nodal_loads[tip.uid] = PointLoad(load)
    # It must never be invoked by the static batch.
    _ = cases.modal['MODAL']
    return cases, base, tip


def test_named_static_cases_and_envelope(tmp_path: Path) -> None:
    cases, base, tip = _cantilever()
    registry = AnalysisRegistry(cases)
    settings = AnalysisSettings()
    results = registry.run_static_batch(
        {
            'DEAD': StaticCaseOptions(settings=settings),
            'WIND': StaticCaseOptions(num_steps=3, settings=settings),
        },
        results_directory=tmp_path,
        node_results=(
            NodeResultRequest('tip', (tip.uid,), (1, 2)),
            NodeResultRequest(
                'base_reaction', (base.uid,), (1, 2), response='reaction'
            ),
        ),
        unit_system='N-m',
    )

    table = results.final_table('tip')
    assert list(table.index) == ['DEAD', 'WIND']
    assert set(table.columns) == {(tip.uid, 1), (tip.uid, 2)}
    # Analytical solutions for an elastic prismatic cantilever.
    axial = 1000.0 * 3.0 / (200e9 * 0.01)
    lateral = 3000.0 * 3.0**3 / (3.0 * 200e9 * 1e-4)
    np.testing.assert_allclose(
        table.to_numpy(),
        [[0.0, -axial], [lateral, 0.0]],
        atol=1e-12,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        results.final_table('base_reaction').to_numpy(),
        [[0.0, 1000.0], [-3000.0, 0.0]],
        atol=1e-6,
    )
    envelope = results.envelope('tip')
    assert envelope.loc[(tip.uid, 1), 'max_case'] == 'WIND'
    assert envelope.loc[(tip.uid, 2), 'min_case'] == 'DEAD'
    assert envelope.loc[(tip.uid, 1), 'max'] == pytest.approx(lateral)
    assert envelope.loc[(tip.uid, 2), 'min'] == pytest.approx(-axial)
    assert set(registry.analysis_objects) == {'DEAD', 'WIND'}
    assert settings.result_directory is None
    assert cases.result_setup.directory == str(tmp_path)

    for name, steps in [('DEAD', 1), ('WIND', 3)]:
        outcome = results.cases[name]
        assert outcome.status == 'succeeded'
        assert outcome.directory == tmp_path / f'Static_{name}'
        assert outcome.analysis is not None
        assert len(outcome.analysis.recorders['tip'].get_data()) == steps
        manifest = json.loads(outcome.manifest_path.read_text(encoding='utf-8'))
        assert manifest['status'] == 'succeeded'
        assert manifest['case_name'] == name
        assert manifest['analysis_settings']['num_steps'] == steps
        assert manifest['unit_system'] == 'N-m'
        assert manifest['model']['name'] == 'Elastic cantilever'
        assert (outcome.directory / manifest['recorders']['tip']['file']).is_file()

    assert not (tmp_path / 'Modal_MODAL').exists()
    assert not ops.getNodeTags()


def test_default_static_only_and_explicit_subset(tmp_path: Path) -> None:
    cases, _, tip = _cantilever()
    registry = AnalysisRegistry(cases)
    results = registry.run_static_batch(results_directory=tmp_path)
    assert results.requested_cases == ('DEAD', 'WIND')
    assert list(results.final_table(case_names=('DEAD',)).index) == ['DEAD']
    assert results.final_table().loc['WIND', (tip.uid, 1)] == pytest.approx(0.00135)
    with pytest.raises(FileExistsError, match='already exists'):
        registry.run_static_batch(results_directory=tmp_path)
    with pytest.raises(ValueError, match='not registered'):
        registry.run_static_batch(
            {'MODAL': StaticCaseOptions()},
            results_directory=tmp_path / 'new',
        )
    assert 'MODAL' not in cases.static


def test_static_failure_marks_manifest_and_discards_partial_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, _, tip = _cantilever()
    registry = AnalysisRegistry(cases)
    real_analyze = ops.analyze
    calls = 0

    def analyze(num_steps: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Simulate failure after a converged partial-load step.
            assert real_analyze(1) == 0
            return -3
        return real_analyze(num_steps)

    monkeypatch.setattr(ops, 'analyze', analyze)
    results = registry.run_static_batch(
        {
            'DEAD': StaticCaseOptions(num_steps=2),
            'WIND': StaticCaseOptions(),
        },
        results_directory=tmp_path,
        node_results=(NodeResultRequest('tip', (tip.uid,), (1, 2)),),
        continue_on_failure=True,
    )
    assert results.cases['DEAD'].status == 'failed'
    assert set(registry.analysis_objects) == {'WIND'}
    failed_manifest = json.loads(
        results.cases['DEAD'].manifest_path.read_text(encoding='utf-8')
    )
    assert failed_manifest['status'] == 'failed'
    assert 'return code -3' in failed_manifest['error']
    with pytest.raises(ValueError, match='no successful static result'):
        results.final_table('tip')
    assert results.final_table('tip', ('WIND',)).iloc[0, 0] == pytest.approx(0.00135)
    assert not ops.getNodeTags()


def test_static_failure_raises_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, _, _ = _cantilever()
    registry = AnalysisRegistry(cases)
    monkeypatch.setattr(ops, 'analyze', lambda _: -3)
    with pytest.raises(StaticBatchError, match='return code -3') as caught:
        registry.run_static_batch(results_directory=tmp_path)
    assert caught.value.results.cases['DEAD'].status == 'failed'
    assert 'WIND' not in caught.value.results.cases
    assert not registry.analysis_objects
    assert not ops.getNodeTags()


def test_invalid_input_is_rejected_before_running(tmp_path: Path) -> None:
    cases, _, tip = _cantilever()
    registry = AnalysisRegistry(cases)
    with pytest.raises(ValueError, match='positive integer'):
        registry.run_static_batch(
            {'DEAD': StaticCaseOptions(num_steps=0)}, results_directory=tmp_path
        )
    with pytest.raises(ValueError, match='DOFs'):
        registry.run_static_batch(
            node_results=(NodeResultRequest('bad', (tip.uid,), (4,)),),
            results_directory=tmp_path,
        )
    assert not list(tmp_path.iterdir())


def test_native_unstable_case_fails_and_next_case_succeeds(tmp_path: Path) -> None:
    cases, _, tip = _cantilever()
    # No node restraints: a real singular OpenSees model.
    broken = cases.static['BROKEN']
    broken.load_registry.nodal_loads[tip.uid] = PointLoad((0.0, -1000.0, 0.0))
    registry = AnalysisRegistry(cases)
    results = registry.run_static_batch(
        {'BROKEN': StaticCaseOptions(), 'WIND': StaticCaseOptions()},
        results_directory=tmp_path,
        node_results=(NodeResultRequest('tip', (tip.uid,), (1, 2)),),
        continue_on_failure=True,
    )
    assert results.cases['BROKEN'].status == 'failed'
    assert results.cases['BROKEN'].error is not None
    assert results.cases['WIND'].status == 'succeeded'
    assert results.final_table('tip', ('WIND',)).iloc[0, 0] == pytest.approx(0.00135)
    assert not ops.getNodeTags()


def test_explicit_node_recorders_without_defaults(tmp_path: Path) -> None:
    cases, _, tip = _cantilever()
    results = AnalysisRegistry(cases).run_static_batch(
        {
            'WIND': StaticCaseOptions(
                settings=AnalysisSettings(disable_default_recorders=True)
            )
        },
        results_directory=tmp_path,
        node_results=(NodeResultRequest('tip', (tip.uid,), (1,)),),
    )
    assert results.final_table('tip').iloc[0, 0] == pytest.approx(0.00135)
    manifest = json.loads(
        results.cases['WIND'].manifest_path.read_text(encoding='utf-8')
    )
    assert manifest['recorders']['tip']['nodes'] == [tip.uid]
    assert manifest['recorders']['tip']['dofs'] == [1]
    assert manifest['recorders']['tip']['response'] == 'disp'
    assert manifest['final_load_factor'] == pytest.approx(1.0)
    assert set(manifest['recorders']) == {'tip'}


def test_native_frame_end_actions_in_manifest(tmp_path: Path) -> None:
    cases, _, _ = _cantilever()
    registry = AnalysisRegistry(cases)
    result = registry.run_static_batch(
        {
            'WIND': StaticCaseOptions(
                num_steps=3,
                settings=AnalysisSettings(disable_default_recorders=True),
                record_frame_end_actions=True,
            ),
        },
        results_directory=tmp_path,
        unit_system='N-m',
    )
    outcome = result.cases['WIND']
    assert outcome.status == 'succeeded'
    assert outcome.analysis is not None
    recorder = outcome.analysis.recorders['frame_end_actions']
    assert isinstance(recorder, ElementRecorder)
    data = frame_end_actions(recorder)
    uid = recorder.elements[0]
    final = data.iloc[-1]
    assert final.loc[uid, 'i', 'Fy'] == pytest.approx(3000.0)
    assert final.loc[uid, 'i', 'Mz'] == pytest.approx(9000.0)
    assert final.loc[uid, 'j', 'Fy'] == pytest.approx(-3000.0)
    manifest = json.loads(outcome.manifest_path.read_text(encoding='utf-8'))
    assert manifest['analysis_settings']['record_frame_end_actions'] is True
    recorded = manifest['recorders']['frame_end_actions']
    assert recorded['element_arguments'] == ['localForce']
    assert recorded['response_components'][str(uid)] == [
        'i_Fx',
        'i_Fy',
        'i_Mz',
        'j_Fx',
        'j_Fy',
        'j_Mz',
    ]
