"""Explicit multi-case execution, real isolated workers, and batch failures."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
from pathlib import Path
from typing import Any

import pytest

EXAMPLE = (
    Path(__file__).resolve().parents[3] / 'examples' / 'studio_cantilever.osmg.json'
)


def _document() -> dict[str, Any]:
    return json.loads(EXAMPLE.read_text(encoding='utf-8'))


def _write(path: Path, document: dict[str, Any]) -> Path:
    path.write_text(json.dumps(document), encoding='utf-8')
    return path


def _run(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.cli', *(str(arg) for arg in args)],
        check=False,
        capture_output=True,
        encoding='utf-8',
        timeout=150,
    )


def _success(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _error(result: subprocess.CompletedProcess[str], status: int, kind: str) -> None:
    assert result.returncode == status, result.stderr
    assert not result.stdout
    assert json.loads(result.stderr)['error']['kind'] == kind


def test_parallel_native_cases(tmp_path: Path) -> None:
    """Cases use identical model content but independent native loads and runs."""
    document = _document()
    # Model selection explicitly overrides stale execution preferences, which
    # are not part of the model revision.
    document['analysis'] = {'caseName': 'REMOVED', 'steps': -10}
    source = _write(tmp_path / 'snapshot.json', document)
    model = _success(_run('validate-model', source))
    batch = _success(
        _run(
            'run-cases',
            source,
            '--case',
            'GRAVITY',
            '--case',
            'WIND',
            '--steps',
            2,
            '--jobs',
            2,
        )
    )
    assert batch['format'] == 'osmg-studio-case-batch'
    assert batch['version'] == 1
    assert batch['status'] == 'succeeded'
    assert batch['model_sha256'] == model['model_sha256']
    assert batch['requested'] == {
        'cases': ['GRAVITY', 'WIND'],
        'steps': 2,
        'jobs': 2,
    }
    assert batch['succeeded_count'] == 2
    assert batch['failed_count'] == 0
    gravity, wind = batch['cases']
    assert gravity['case_name'] == 'GRAVITY'
    assert wind['case_name'] == 'WIND'
    assert gravity['run_id'] != wind['run_id']
    assert gravity['input_sha256'] != wind['input_sha256']
    for case in batch['cases']:
        result = case['result']
        assert result['provenance']['completed_steps'] == 2
        assert result['provenance']['input_sha256'] == case['input_sha256']
        assert result['provenance']['run_id'] == case['run_id']
        assert result['unit_system'] == document['project']['units']
    gravity_tip = gravity['result']['steps'][-1]['displacements']['N2']
    wind_tip = wind['result']['steps'][-1]['displacements']['N2']
    assert gravity_tip[0] == pytest.approx(0.0, abs=1e-12)
    assert gravity_tip[1] == pytest.approx(-3.75e-6)
    assert wind_tip[0] == pytest.approx(0.0225)
    assert wind['result']['steps'][-1]['reactions']['N1'][0] == pytest.approx(
        -20000.0
    )
    assert set(tmp_path.iterdir()) == {source}
    assert json.loads(source.read_text(encoding='utf-8')) == document


def test_native_partial_batch_publishes_explicit_artifact(tmp_path: Path) -> None:
    """An overflow-inducing case cannot masquerade as complete native demands."""
    document = _document()
    # The input remains finite. Its base moment exceeds floating-point range,
    # which the worker must not publish as a converged finite result.
    document['project']['cases'].append(
        {'name': 'EXTREME', 'loads': [{'node': 'N2', 'values': [1e308, 0.0, 0.0]}]}
    )
    source = _write(tmp_path / 'snapshot.json', document)
    output = tmp_path / 'batch.json'
    proc = _run('run-cases', source, '--all', '--jobs', 2, '--output', output)
    assert proc.returncode == 4, (proc.stdout, proc.stderr)
    summary = json.loads(proc.stdout)
    assert summary['status'] == 'partial'
    assert summary['succeeded_count'] == 2
    assert summary['failed_count'] == 1
    assert summary['output'] == str(output)
    assert all('result' not in case for case in summary['cases'])
    batch = json.loads(output.read_text(encoding='utf-8'))
    assert batch['status'] == 'partial'
    assert [case['case_name'] for case in batch['cases']] == [
        'WIND',
        'GRAVITY',
        'EXTREME',
    ]
    wind, gravity, extreme = batch['cases']
    assert wind['status'] == gravity['status'] == 'succeeded'
    assert wind['result']['steps'][-1]['displacements']['N2'][0] == pytest.approx(
        0.0225
    )
    assert extreme['status'] == 'failed'
    assert extreme['error']['kind'] == 'solve_failed'
    assert 'result' not in extreme
    _error(
        _run('run-cases', source, '--all', '--output', output), 3, 'output_exists'
    )
    assert json.loads(output.read_text(encoding='utf-8')) == batch


def test_failed_batch_has_no_synthetic_results(tmp_path: Path) -> None:
    """If a real mechanism prevents convergence, no case result is fabricated."""
    document = _document()
    document['project']['supports'][0]['dofs'] = [True, False, False]
    source = _write(tmp_path / 'unstable.json', document)
    proc = _run('run-cases', source, '--case', 'WIND')
    assert proc.returncode == 4, proc.stderr
    batch = json.loads(proc.stdout)
    assert batch['status'] == 'failed'
    assert batch['succeeded_count'] == 0
    assert batch['failed_count'] == 1
    assert batch['cases'][0]['status'] == 'failed'
    assert 'result' not in batch['cases'][0]
    assert set(tmp_path.iterdir()) == {source}


@pytest.mark.parametrize(
    ('options', 'kind'),
    [
        ([], 'usage_error'),
        (['--case', 'UNKNOWN'], 'invalid_project'),
        (['--case', 'WIND', '--case', 'WIND'], 'invalid_project'),
        (['--case', 'WIND', '--all'], 'usage_error'),
        (['--case', 'WIND', '--jobs', '3'], 'usage_error'),
        (['--case', 'WIND', '--steps', '0'], 'invalid_project'),
    ],
)
def test_invalid_batch_selection(
    options: list[str], kind: str, tmp_path: Path
) -> None:
    """No selection is implicit or guessed, and invalid input cannot publish."""
    source = _write(tmp_path / 'snapshot.json', _document())
    output = tmp_path / 'batch.json'
    _error(_run('run-cases', source, *options, '--output', output), 2, kind)
    assert not output.exists()


def test_batch_aggregate_limit_prevents_solving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bound aggregate response size before starting any native process."""
    from osmg.app import case_batch_cli  # noqa: PLC0415

    monkeypatch.setattr(case_batch_cli, 'MAX_BATCH_NODE_STEPS', 1)

    def must_not_solve(_request: object) -> None:
        pytest.fail('An invalid batch launched a worker.')

    with pytest.raises(ValueError, match='node-steps'):
        case_batch_cli.run_cases(
            _document()['project'], all_cases=True, solve_case=must_not_solve
        )


def test_batch_refuses_to_replace_input(tmp_path: Path) -> None:
    source = _write(tmp_path / 'snapshot.json', _document())
    before = source.read_bytes()
    _error(
        _run('run-cases', source, '--all', '--output', source, '--overwrite'),
        3,
        'output_is_input',
    )
    assert source.read_bytes() == before


def test_batch_supports_reusable_pattern_cases() -> None:
    """Entire pattern-based cases run natively, rather than adding case results."""
    example = EXAMPLE.with_name('studio_load_patterns.osmg.json')
    model = _success(_run('validate-model', example))
    batch = _success(
        _run(
            'run-cases',
            example,
            '--case',
            'Wind',
            '--case',
            'Concurrent',
            '--steps',
            2,
            '--jobs',
            2,
        )
    )
    assert batch['model_sha256'] == model['model_sha256']
    assert batch['succeeded_count'] == 2
    wind, concurrent = batch['cases']
    assert wind['case_name'] == 'Wind'
    assert concurrent['case_name'] == 'Concurrent'
    wind_step = wind['result']['steps'][-1]
    concurrent_step = concurrent['result']['steps'][-1]
    # Point load + full-length member load on the 3m cantilever.
    assert wind_step['displacements']['N2'][0] == pytest.approx(
        0.0225 + 1000.0 * 3.0**4 / (8.0 * 200e9 * 4e-5)
    )
    assert wind_step['reactions']['N1'][0] == pytest.approx(-23000.0)
    assert concurrent_step['displacements']['N2'][0] == pytest.approx(
        0.5 * wind_step['displacements']['N2'][0]
    )
    assert concurrent_step['displacements']['N2'][1] == pytest.approx(-5.85e-6)
    assert concurrent_step['reactions']['N1'][0] == pytest.approx(-11500.0)
    assert concurrent_step['reactions']['N1'][1] == pytest.approx(9600.0)
    assert wind['run_id'] != concurrent['run_id']


def test_batch_preserves_simultaneous_pdelta_pattern_case(tmp_path: Path) -> None:
    """Run independent native PDelta cases without adding their nonlinear results."""
    model = {
        'name': 'Compressed cantilever',
        'dimensionality': '2D Frame',
        'units': 'consistent',
        'nodes': [
            {'name': 'Base', 'coordinates': [0.0, 0.0]},
            {'name': 'Tip', 'coordinates': [0.0, 4.0]},
        ],
        'sections': [{'name': 'S', 'e_mod': 2000.0, 'area': 100.0, 'inertia': 2.0}],
        'beams': [
            {
                'name': 'Member',
                'start': 'Base',
                'end': 'Tip',
                'section': 'S',
                'transf_type': 'PDelta',
            }
        ],
        'supports': [{'node': 'Base', 'dofs': [True, True, True]}],
        'load_patterns': [
            {
                'name': 'Gravity',
                'loads': [{'node': 'Tip', 'values': [0.0, -40.0, 0.0]}],
            },
            {
                'name': 'Lateral',
                'loads': [{'node': 'Tip', 'values': [1.0, 0.0, 0.0]}],
            },
        ],
        'cases': [
            {'name': 'LateralOnly', 'pattern_factors': {'Lateral': 2.0}},
            {
                'name': 'Concurrent',
                'pattern_factors': {'Gravity': 1.5, 'Lateral': 2.0},
            },
        ],
    }
    source = _write(tmp_path / 'pdelta.json', model)
    batch = _success(_run('run-cases', source, '--all', '--steps', 10, '--jobs', 2))
    lateral, concurrent = batch['cases']
    assert lateral['case_name'] == 'LateralOnly'
    assert concurrent['case_name'] == 'Concurrent'
    # H = (3EI/L³ - P/L)*delta for this one-element native chord formulation.
    ei, length, force, compression = 4000.0, 4.0, 2.0, 60.0
    delta_lateral = force * length**3 / (3.0 * ei)
    delta_concurrent = force / (3.0 * ei / length**3 - compression / length)
    no_preload = lateral['result']['steps'][-1]
    simultaneous = concurrent['result']['steps'][-1]
    assert no_preload['displacements']['Tip'][0] == pytest.approx(delta_lateral)
    assert simultaneous['displacements']['Tip'][0] == pytest.approx(delta_concurrent)
    assert simultaneous['reactions']['Base'][2] == pytest.approx(
        force * length + compression * delta_concurrent
    )
    assert delta_concurrent > delta_lateral
    assert lateral['run_id'] != concurrent['run_id']
