"""Native regression tests for explicit signed static load superposition."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest

from osmg.analysis.combinations import combine_linear_static_cases
from osmg.analysis.recorders import NodeRecorder
from osmg.analysis.solver import AnalysisRegistry
from osmg.analysis.supports import FixedSupport
from osmg.analysis.workflow import (
    NodeResultRequest,
    StaticAnalysisResults,
    StaticCaseOptions,
)
from osmg.preprocessing.builder import ModelBuilder

if TYPE_CHECKING:
    from pathlib import Path

AXIAL = 1000.0 * 3.0 / (200e9 * 0.01)
LATERAL = 3000.0 * 3.0**3 / (3.0 * 200e9 * 1e-4)
DEFINITIONS = {
    'User A': {'WIND': -0.5, 'DEAD': 1.2},
    'User B': {'DEAD': -0.9, 'WIND': 1.6},
    'Wind only': {'WIND': 1.0},
}


@pytest.fixture
def native_cases(
    tmp_path: Path,
) -> tuple[ModelBuilder, StaticAnalysisResults, int, int]:
    """Two independent native elastic cantilever analyses in N-m units."""
    builder = ModelBuilder('Linear cantilever', '2D Frame', units='N-m')
    base = builder.node('Base', 0.0, 0.0)
    tip = builder.node('Tip', 0.0, 3.0)
    builder.elastic_section('Column', e_mod=200e9, area=0.01, inertia=1e-4)
    builder.beam('Column', base, tip, 'Column')
    builder.fix(base)
    builder.static_case('DEAD')
    builder.static_case('WIND')
    builder.nodal_load('DEAD', tip, 0.0, -1000.0, 0.0)
    builder.nodal_load('WIND', tip, 3000.0, 0.0, 0.0)
    results = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'DEAD': StaticCaseOptions(), 'WIND': StaticCaseOptions(num_steps=3)},
        results_directory=tmp_path / 'independent',
        node_results=(
            NodeResultRequest('tip', (tip.uid,), (1, 2)),
            NodeResultRequest(
                'base_reaction', (base.uid,), (1, 2), response='reaction'
            ),
        ),
        unit_system='N-m',
    )
    return builder, results, base.uid, tip.uid


def test_signed_combinations_native_response_and_envelope(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
) -> None:
    builder, results, base, tip = native_cases
    combined = combine_linear_static_cases(
        results, DEFINITIONS, recorder_name='tip', assume_linear_elastic=True
    )
    assert combined.table.index.name == 'combination'
    assert list(combined.table.index) == list(DEFINITIONS)
    assert list(combined.table.columns) == [(tip, 1), (tip, 2)]
    np.testing.assert_allclose(
        combined.table.to_numpy(),
        [
            [-0.5 * LATERAL, -1.2 * AXIAL],
            [1.6 * LATERAL, 0.9 * AXIAL],
            [LATERAL, 0.0],
        ],
        rtol=1e-8,
        atol=1e-12,
    )
    assert combined.factors.loc['User A', 'WIND'] == pytest.approx(-0.5)
    assert combined.factors.loc['Wind only', 'DEAD'] == pytest.approx(0.0)

    envelope = combined.envelope()
    assert envelope.loc[(tip, 1), 'min_combination'] == 'User A'
    assert envelope.loc[(tip, 1), 'max_combination'] == 'User B'
    assert envelope.loc[(tip, 2), 'min_combination'] == 'User A'
    assert envelope.loc[(tip, 2), 'max_combination'] == 'User B'
    assert envelope.loc[(tip, 1), 'min'] == pytest.approx(-0.5 * LATERAL)
    assert envelope.loc[(tip, 2), 'max'] == pytest.approx(0.9 * AXIAL)

    reactions = combine_linear_static_cases(
        results,
        DEFINITIONS,
        recorder_name='base_reaction',
        assume_linear_elastic=True,
    )
    np.testing.assert_allclose(
        reactions.table.to_numpy(),
        [[1500.0, 1200.0], [-4800.0, -900.0], [-3000.0, 0.0]],
        atol=1e-6,
    )

    # Confirm superposition against a separate native solve of the
    # simultaneous User A loads, not only analytical equations.
    builder.static_case('DIRECT')
    builder.nodal_load('DIRECT', 'Tip', -1500.0, -1200.0, 0.0)
    direct = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'DIRECT': StaticCaseOptions(num_steps=2)},
        results_directory=tmp_path / 'direct',
        node_results=(
            NodeResultRequest('tip', (tip,), (1, 2)),
            NodeResultRequest('base_reaction', (base,), (1, 2), response='reaction'),
        ),
        unit_system='N-m',
    )
    np.testing.assert_allclose(
        direct.final_table('tip').iloc[0].to_numpy(),
        combined.table.loc['User A'].to_numpy(),
        rtol=1e-8,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        direct.final_table('base_reaction').iloc[0].to_numpy(),
        reactions.table.loc['User A'].to_numpy(),
        atol=1e-6,
    )

    # Agent-friendly JSON serialization remains label-addressable.
    payload = json.loads(json.dumps(combined.to_dict(), allow_nan=False))
    assert payload['analysis_type'] == 'linear_static_superposition'
    assert payload['response'] == 'disp'
    assert payload['unit_system'] == 'N-m'
    assert payload['assume_linear_elastic']
    assert payload['factors']['User A']['WIND'] == pytest.approx(-0.5)
    assert set(payload['source_manifests']) == {'DEAD', 'WIND'}
    record = next(
        item
        for item in payload['values']
        if item['combination'] == 'User A'
        and item['node'] == tip
        and item['dof'] == 1
    )
    assert record['value'] == pytest.approx(-0.5 * LATERAL)
    assert len(payload['envelope']) == 2


def _alternative_wind(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
    dofs: tuple[int, ...],
    response: Literal['disp', 'reaction'] = 'disp',
) -> StaticAnalysisResults:
    """Run a second native wind analysis with its own explicitly ordered DOFs."""
    builder, original, _, tip = native_cases
    wind = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'WIND': StaticCaseOptions()},
        results_directory=tmp_path / 'alternate',
        node_results=(NodeResultRequest('tip', (tip,), dofs, response=response),),
        unit_system='N-m',
    )
    return StaticAnalysisResults(
        directory=tmp_path,
        requested_cases=('DEAD', 'WIND'),
        cases={'DEAD': original.cases['DEAD'], 'WIND': wind.cases['WIND']},
    )


def test_differently_ordered_native_recorder_labels_align_by_identity(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
) -> None:
    results = _alternative_wind(native_cases, tmp_path, (2, 1))
    # Canonical labels are from the first factor term, DEAD here.
    combined = combine_linear_static_cases(
        results,
        {'Both': {'DEAD': 1.0, 'WIND': -1.0}},
        recorder_name='tip',
        assume_linear_elastic=True,
    )
    _, _, _, tip = native_cases
    assert list(combined.table.columns) == [(tip, 1), (tip, 2)]
    np.testing.assert_allclose(
        combined.table.iloc[0].to_numpy(),
        [-LATERAL, -AXIAL],
        atol=1e-12,
        rtol=1e-8,
    )


@pytest.mark.parametrize('dofs', [(1,), (1, 2, 3)])
def test_native_recorder_subsets_and_supersets_do_not_align(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
    dofs: tuple[int, ...],
) -> None:
    results = _alternative_wind(native_cases, tmp_path, dofs)
    with pytest.raises(ValueError, match='incompatible recorder labels'):
        combine_linear_static_cases(
            results,
            {'Both': {'DEAD': 1.0, 'WIND': 1.0}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )


@pytest.mark.parametrize('problem', ['duplicate', 'invalid_id', 'invalid_names'])
def test_invalid_recorder_labels_are_rejected(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    problem: str,
) -> None:
    _, results, _, tip = native_cases
    outcome = results.cases['WIND']
    assert outcome.analysis is not None
    recorder = outcome.analysis.recorders['tip']
    data = recorder.get_data().copy()
    if problem == 'duplicate':
        labels = [(tip, 1), (tip, 1)]
    elif problem == 'invalid_id':
        labels = [(tip, 1), ('unknown', 2)]
    else:
        labels = [(tip, 1), (tip, 2)]
    names = ['node', 'direction'] if problem == 'invalid_names' else ['node', 'dof']
    data.columns = pd.MultiIndex.from_tuples(labels, names=names)
    recorder.set_data(data)
    with pytest.raises(ValueError, match='labels'):
        combine_linear_static_cases(
            results,
            {'Both': {'DEAD': 1.0, 'WIND': 1.0}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_factors_are_rejected(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    value: float,
) -> None:
    _, results, _, _ = native_cases
    with pytest.raises(ValueError, match='finite'):
        combine_linear_static_cases(
            results,
            {'User': {'DEAD': value}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )


@pytest.mark.parametrize('value', [True, '1.2', 1 + 2j])
def test_nonreal_factors_are_rejected(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    value: object,
) -> None:
    _, results, _, _ = native_cases
    with pytest.raises(TypeError, match='real number'):
        combine_linear_static_cases(
            results,
            {'User': {'DEAD': value}},  # type: ignore[dict-item]
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_combination_labels_and_explicit_linear_elastic_contract(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    with pytest.raises(ValueError, match='linear-elastic'):
        combine_linear_static_cases(
            results, DEFINITIONS, recorder_name='tip', assume_linear_elastic=False
        )

    for definitions, error in [
        ({}, 'at least one'),
        ({'': {'DEAD': 1.0}}, 'Invalid load combination name'),
        ({'User': {}}, 'no case factors'),
        ({'User': {'DEAD': 0.0}}, 'nonzero factor'),
        ({'User': {'dead': 1.0}}, 'unknown static case'),
        ({'User': {'DEAD': 1.0, 'UNKNOWN': 0.0}}, 'unknown static case'),
    ]:
        with pytest.raises(ValueError, match=error):
            combine_linear_static_cases(
                results,
                definitions,
                recorder_name='tip',
                assume_linear_elastic=True,
            )


def test_failed_case_cannot_contribute_even_with_zero_factor(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
) -> None:
    builder, results, _, tip = native_cases
    broken = builder.static_case('BROKEN')
    broken.fixed_supports.clear()
    builder.nodal_load('BROKEN', 'Tip', 1000.0, 0.0, 0.0)
    failed = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'BROKEN': StaticCaseOptions()},
        results_directory=tmp_path / 'broken',
        node_results=(NodeResultRequest('tip', (tip,), (1, 2)),),
        unit_system='N-m',
        continue_on_failure=True,
    )
    assert failed.cases['BROKEN'].status == 'failed'
    mixed = StaticAnalysisResults(
        directory=tmp_path,
        requested_cases=('DEAD', 'BROKEN'),
        cases={'DEAD': results.cases['DEAD'], 'BROKEN': failed.cases['BROKEN']},
    )
    with pytest.raises(ValueError, match='no successful static result'):
        combine_linear_static_cases(
            mixed,
            {'User': {'DEAD': 1.0, 'BROKEN': 0.0}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_successful_cases_with_different_supports_are_not_combined(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
) -> None:
    builder, results, _, tip = native_cases
    guided = builder.static_case('GUIDED')
    guided.fixed_supports[tip] = FixedSupport((False, True, False))
    builder.nodal_load('GUIDED', 'Tip', 3000.0, 0.0, 0.0)
    guided_results = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'GUIDED': StaticCaseOptions()},
        results_directory=tmp_path / 'guided',
        node_results=(NodeResultRequest('tip', (tip,), (1, 2)),),
        unit_system='N-m',
    )
    mixed = StaticAnalysisResults(
        directory=tmp_path,
        requested_cases=('DEAD', 'GUIDED'),
        cases={
            'DEAD': results.cases['DEAD'],
            'GUIDED': guided_results.cases['GUIDED'],
        },
    )
    with pytest.raises(ValueError, match='incompatible model, units, support'):
        combine_linear_static_cases(
            mixed,
            {'User': {'DEAD': 1.0, 'GUIDED': 1.0}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_finite_factors_cannot_produce_nonfinite_demands(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    with pytest.raises(ValueError, match='nonfinite response'):
        combine_linear_static_cases(
            results,
            {'User': {'DEAD': 1e308}},
            recorder_name='base_reaction',
            assume_linear_elastic=True,
        )


def test_case_mapping_cannot_alias_a_different_named_result(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    results.cases['DEAD'] = results.cases['WIND']
    with pytest.raises(ValueError, match='mismatched result name'):
        combine_linear_static_cases(
            results,
            DEFINITIONS,
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_incompatible_unit_provenance_is_rejected(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    manifest_path = results.cases['WIND'].manifest_path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['unit_system'] = 'kip-in'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='incompatible model, units, support'):
        combine_linear_static_cases(
            results,
            DEFINITIONS,
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_mismatched_recorder_response_provenance_is_rejected(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    analysis = results.cases['WIND'].analysis
    assert analysis is not None
    # Same labels do not make displacement and reaction values compatible.
    recorder = analysis.recorders['tip']
    assert isinstance(recorder, NodeRecorder)
    recorder.response_type = 'reaction'
    with pytest.raises(ValueError, match='incompatible recorder response'):
        combine_linear_static_cases(
            results,
            DEFINITIONS,
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_native_cases_with_same_labels_but_distinct_response_types(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
    tmp_path: Path,
) -> None:
    results = _alternative_wind(native_cases, tmp_path, (1, 2), response='reaction')
    with pytest.raises(ValueError, match='different response type'):
        combine_linear_static_cases(
            results,
            DEFINITIONS,
            recorder_name='tip',
            assume_linear_elastic=True,
        )


def test_invalid_factor_mapping_structure(
    native_cases: tuple[ModelBuilder, StaticAnalysisResults, int, int],
) -> None:
    _, results, _, _ = native_cases
    with pytest.raises(TypeError, match='must map combination names'):
        combine_linear_static_cases(
            results,
            ['DEAD', 'WIND'],  # type: ignore[arg-type]
            assume_linear_elastic=True,
        )
    with pytest.raises(TypeError, match='must map case names'):
        combine_linear_static_cases(
            results,
            {'User': [('DEAD', 1.0)]},  # type: ignore[dict-item]
            assume_linear_elastic=True,
        )
