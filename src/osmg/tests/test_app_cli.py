"""Headless Studio subprocess integration and snapshot isolation tests."""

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


def _cmd(*args: object) -> list[str]:
    return [sys.executable, '-m', 'osmg.app.cli', *(str(arg) for arg in args)]


def _run(
    *args: object, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        _cmd(*args),
        input=stdin,
        check=False,
        capture_output=True,
        encoding='utf-8',
        timeout=120,
    )


def _success(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _error(
    result: subprocess.CompletedProcess[str], exit_status: int, kind: str
) -> None:
    assert result.returncode == exit_status, result.stderr
    assert not result.stdout
    assert json.loads(result.stderr)['error']['kind'] == kind


def test_schema_and_all_project_forms(tmp_path: Path) -> None:
    """The actual command exposes the current native schema and migration."""
    schema = _success(_run('schema'))
    assert len(schema['oneOf']) == 3
    assert 'NodeInput' in schema['$defs']
    assert 'steps' in _success(_run('schema', '--kind', 'request'))['properties']
    assert 'steps' in _success(_run('schema', '--kind', 'result'))['properties']
    document = _document()
    versioned = _success(
        _run('validate', _write(tmp_path / 'wrapper.json', document))
    )
    legacy = _success(_run('validate', '-', stdin=json.dumps(document['project'])))
    direct = {
        **document['project'],
        'case_name': document['analysis']['caseName'],
        'steps': document['analysis']['steps'],
    }
    direct_result = _success(_run('validate', '-', stdin=json.dumps(direct)))
    assert versioned == legacy == direct_result
    assert versioned['case_name'] == 'WIND'
    assert versioned['steps'] == 4
    assert versioned['unit_system'] == 'N-m'
    overridden = _success(
        _run(
            'validate',
            '-',
            '--case',
            'GRAVITY',
            '--steps',
            2,
            stdin=json.dumps(document),
        )
    )
    assert overridden['case_name'] == 'GRAVITY'
    assert overridden['steps'] == 2
    assert overridden['input_sha256'] != versioned['input_sha256']
    assert overridden['model_sha256'] == versioned['model_sha256']


def test_native_cli_result_and_checked_provenance(tmp_path: Path) -> None:
    """Cantilever displacement, equilibrium and local member action come from OpenSees."""
    document = _document()
    source = _write(tmp_path / 'project.json', document)
    validated = _success(_run('validate', source, '--steps', 2))
    solved = _success(_run('solve', source, '--steps', 2))
    assert solved['case_name'] == 'WIND'
    assert solved['unit_system'] == 'N-m'
    assert len(solved['steps']) == 2
    assert solved['provenance']['input_sha256'] == validated['input_sha256']
    assert solved['provenance']['completed_steps'] == 2
    assert solved['steps'][0]['displacements']['N2'][0] == pytest.approx(0.01125)
    assert solved['steps'][1]['displacements']['N2'][0] == pytest.approx(0.0225)
    assert solved['steps'][1]['reactions']['N1'][0] == pytest.approx(-20000.0)
    end_actions = solved['steps'][1]['member_forces']['B1']
    assert set(end_actions) == {'i', 'j'}
    assert abs(end_actions['i']['Mz']) == pytest.approx(60000.0)
    assert abs(end_actions['j']['Mz']) == pytest.approx(0.0, abs=1e-6)
    assert json.loads(source.read_text(encoding='utf-8')) == document


def test_parallel_native_cli_snapshots(tmp_path: Path) -> None:
    """Independent agents can solve snapshots concurrently without shared solver state."""
    first = _document()
    second = _document()
    second['project']['cases'][0]['loads'][0]['values'][0] = -10000.0
    sources = [
        _write(tmp_path / 'project-one.json', first),
        _write(tmp_path / 'project-two.json', second),
    ]
    outputs = [tmp_path / 'result-one.json', tmp_path / 'result-two.json']
    processes = [
        subprocess.Popen(  # noqa: S603
            _cmd('solve', source, '--output', output, '--steps', count),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
        )
        for source, output, count in zip(sources, outputs, (3, 2), strict=True)
    ]
    try:
        summaries = []
        for process in processes:
            stdout, stderr = process.communicate(timeout=120)
            assert process.returncode == 0, stderr
            summaries.append(json.loads(stdout))
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()
    results = [json.loads(path.read_text(encoding='utf-8')) for path in outputs]
    assert results[0]['steps'][-1]['displacements']['N2'][0] == pytest.approx(0.0225)
    assert results[1]['steps'][-1]['displacements']['N2'][0] == pytest.approx(
        -0.01125
    )
    assert len(results[0]['steps']) == 3
    assert len(results[1]['steps']) == 2
    assert results[0]['provenance']['run_id'] != results[1]['provenance']['run_id']
    assert summaries[0]['input_sha256'] != summaries[1]['input_sha256']
    assert summaries[0]['model_sha256'] != summaries[1]['model_sha256']
    for result, summary in zip(results, summaries, strict=True):
        assert result['provenance']['input_sha256'] == summary['input_sha256']
    _error(_run('solve', sources[0], '--output', outputs[0]), 3, 'output_exists')
    assert json.loads(outputs[0].read_text(encoding='utf-8')) == results[0]
    assert not list(tmp_path.glob('.osmg-result-*.tmp'))


@pytest.mark.parametrize('version', [2, True, '1'])
def test_reject_unknown_or_wrong_version(version: object) -> None:
    document = _document()
    document['version'] = version
    _error(_run('validate', '-', stdin=json.dumps(document)), 2, 'invalid_project')


def test_structured_errors_and_non_destructive_output(tmp_path: Path) -> None:
    """Invalid data, arguments or file paths never become successful solves."""
    _error(_run('validate', '-', stdin='{"name":"a","name":"b"}'), 2, 'invalid_json')
    _error(_run('validate', '-', stdin='{"value": NaN}'), 2, 'invalid_json')
    _error(_run('validate', tmp_path / 'missing.json'), 3, 'input_io_error')
    _error(_run('solve'), 2, 'usage_error')
    document = _document()
    document['project']['beams'][0]['end'] = 'unknown'
    source = _write(tmp_path / 'invalid.json', document)
    output = tmp_path / 'existing.json'
    output.write_text('existing', encoding='utf-8')
    _error(
        _run('solve', source, '--output', output, '--overwrite'),
        2,
        'invalid_project',
    )
    assert output.read_text(encoding='utf-8') == 'existing'
    valid = _write(tmp_path / 'valid.json', _document())
    _error(
        _run('solve', valid, '--output', valid, '--overwrite'), 3, 'output_is_input'
    )
    _error(_run('validate', valid, '--steps', 0), 2, 'invalid_project')
    _error(_run('validate', valid, '--case', 'UNKNOWN'), 2, 'invalid_project')


def test_native_solver_failure_is_structured(tmp_path: Path) -> None:
    """An unstable model cannot publish a result or look like success."""
    document = _document()
    document['project']['supports'][0]['dofs'] = [True, False, False]
    source = _write(tmp_path / 'mechanism.json', document)
    _success(_run('validate', source))
    output = tmp_path / 'failed.json'
    _error(_run('solve', source, '--output', output), 4, 'solve_failed')
    assert not output.exists()


def test_parallel_publication_cannot_clobber(tmp_path: Path) -> None:
    """Two agents targeting the same filename can publish at most one result."""
    source = _write(tmp_path / 'project.json', _document())
    output = tmp_path / 'shared-result.json'
    processes = [
        subprocess.Popen(  # noqa: S603
            _cmd('solve', source, '--case', case, '--output', output),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding='utf-8',
        )
        for case in ('WIND', 'GRAVITY')
    ]
    try:
        outcomes = [process.communicate(timeout=120) for process in processes]
        assert sorted(process.returncode for process in processes) == [0, 3]
        winner = next(
            i for i, process in enumerate(processes) if process.returncode == 0
        )
        summary = json.loads(outcomes[winner][0])
        assert (
            json.loads(outcomes[1 - winner][1])['error']['kind'] == 'output_exists'
        )
        result = json.loads(output.read_text(encoding='utf-8'))
        assert result['provenance']['input_sha256'] == summary['input_sha256']
        assert result['case_name'] == summary['case_name']
        assert not list(tmp_path.glob('.osmg-result-*.tmp'))
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.communicate()


def test_model_reader_ignores_execution_selection(tmp_path: Path) -> None:
    """A saved model remains versionable when analysis settings are stale."""
    from osmg.app.cli import read_model_project  # noqa: PLC0415
    from osmg.app.model_document import model_sha256  # noqa: PLC0415

    document = _document()
    source = _write(tmp_path / 'project.json', document)
    original = read_model_project(source)
    document['analysis'] = {'caseName': 'REMOVED_CASE', 'steps': -99}
    _write(source, document)
    edited = read_model_project(source)
    assert edited == original
    assert model_sha256(edited) == model_sha256(original)
    assert 'case_name' not in edited
    assert 'steps' not in edited
    _error(_run('validate', source), 2, 'invalid_project')


def test_validate_model_accepts_drafts_without_execution() -> None:
    """Empty and incomplete but consistent revisionable models need no case selection."""
    schema = _success(_run('schema', '--kind', 'model'))
    assert 'case_name' not in schema['properties']
    assert 'steps' not in schema['properties']
    assert 'nodes' in schema['properties']
    empty = {'name': 'New model', 'dimensionality': '2D Frame', 'units': 'N-m'}
    empty_result = _success(_run('validate-model', '-', stdin=json.dumps(empty)))
    assert empty_result['status'] == 'model_valid'
    assert empty_result['validation_scope'] == 'model_definitions'
    assert not empty_result['counts']['nodes']
    assert not empty_result['counts']['cases']
    for name in (
        'load_patterns',
        'mass_sources',
        'modal_cases',
        'response_spectrum_cases',
        'sequence_cases',
        'reference_grids',
        'shell_sections',
        'shells',
        'solid_materials',
        'bricks',
        'sequence_stages',
        'nodal_mass_assignments',
        'inline_case_nodal_loads',
        'inline_case_member_loads',
        'pattern_nodal_loads',
        'pattern_member_loads',
        'nodal_loads',
        'member_loads',
    ):
        assert empty_result['counts'][name] == 0
    assert 'input_sha256' not in empty_result
    _error(_run('validate', '-', stdin=json.dumps(empty)), 2, 'invalid_project')

    draft = {**empty, 'nodes': [{'name': 'N1', 'coordinates': [0.0, 0.0]}]}
    wrapper = {
        'format': 'osmg-studio',
        'version': 1,
        'project': draft,
        'analysis': {'caseName': 'STALE', 'steps': -1},
    }
    model_result = _success(_run('validate-model', '-', stdin=json.dumps(wrapper)))
    assert model_result['counts']['nodes'] == 1
    assert model_result['counts']['beams'] == 0
    assert model_result['model_sha256'] != empty_result['model_sha256']
    wrapper['analysis'] = {'caseName': 'ANY', 'steps': 200}
    assert model_result == _success(
        _run('validate-model', '-', stdin=json.dumps(wrapper))
    )
    _error(_run('validate', '-', stdin=json.dumps(wrapper)), 2, 'invalid_project')


def test_validate_model_rejects_invalid_references() -> None:
    """Draft validity never permits dangling member, load, or support references."""
    project = _document()['project']
    project['beams'][0]['end'] = 'missing'
    _error(
        _run('validate-model', '-', stdin=json.dumps(project)), 2, 'invalid_project'
    )
    project = _document()['project']
    project['supports'] = []
    result = _success(_run('validate-model', '-', stdin=json.dumps(project)))
    assert result['counts']['supports'] == 0
    _error(_run('validate', '-', stdin=json.dumps(project)), 2, 'invalid_project')


def test_validate_model_reports_stored_pattern_and_mass_assignments() -> None:
    """Count each stored definition/assignment once, not each effective case load."""
    project = json.loads(
        EXAMPLE.with_name('studio_load_patterns.osmg.json').read_text(
            encoding='utf-8'
        )
    )['project']
    # D and W are reused in multiple existing cases. Add a legacy inline case
    # and independent mass sources to distinguish every stored record type.
    project['cases'].append(
        {
            'name': 'Inline',
            'loads': [{'node': 'N2', 'values': [10.0, 0.0, 0.0]}],
            'member_loads': [
                {
                    'member': 'B1',
                    'coordinate_system': 'global',
                    'values': [0.0, -10.0],
                }
            ],
        }
    )
    project['mass_sources'] = [
        {'name': 'M1', 'masses': [{'node': 'N2', 'values': [2.0, 1.0, 0.0]}]},
        {
            'name': 'M2',
            'masses': [
                {'node': 'N2', 'values': [3.0, 2.0, 0.0]},
                {'node': 'N1', 'values': [0.0, 0.0, 0.0]},
            ],
        },
    ]
    project['modal_cases'] = [
        {'name': 'Modes1', 'mass_source': 'M1', 'num_modes': 1},
        {'name': 'Modes2', 'mass_source': 'M2', 'num_modes': 1},
    ]
    project['response_spectrum_cases'] = [
        {
            'name': 'RS1',
            'modal_case': 'Modes1',
            'excitation_dof': 1,
            'periods': [0.0, 10.0],
            'accelerations': [4.0, 4.0],
        },
    ]
    project['sequence_cases'] = [
        {
            'name': 'Gravity then wind',
            'stages': [
                {'case_name': 'Gravity', 'load_scale': 1},
                {'case_name': 'Wind', 'load_scale': -2},
            ],
        }
    ]
    result = _success(_run('validate-model', '-', stdin=json.dumps(project)))
    assert result['status'] == 'model_valid'
    assert result['counts'] == {
        'nodes': 2,
        'sections': 1,
        'beams': 1,
        'supports': 1,
        'load_patterns': 2,
        'cases': 4,
        'combinations': 1,
        'mass_sources': 2,
        'modal_cases': 2,
        'response_spectrum_cases': 1,
        'sequence_cases': 1,
        'reference_grids': 0,
        'shell_sections': 0,
        'shells': 0,
        'solid_materials': 0,
        'bricks': 0,
        'sequence_stages': 2,
        'inline_case_nodal_loads': 1,
        'inline_case_member_loads': 1,
        'pattern_nodal_loads': 2,
        'pattern_member_loads': 2,
        'nodal_loads': 3,
        'member_loads': 3,
        'nodal_mass_assignments': 3,
    }
