"""Model-only revision identity, transactional races and native snapshot solves."""

from __future__ import annotations

import json
import sqlite3
import subprocess  # noqa: S404
import sys
import time
from copy import deepcopy
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest
from pydantic import ValidationError

from osmg.app.model_document import canonical_model_document, model_sha256
from osmg.app.project_store import (
    ProjectExistsError,
    ProjectNotFoundError,
    ProjectStore,
    RevisionConflictError,
    diff_documents,
)
from osmg.app.schemas import AnalyzeRequest, analyze_input_sha256


@pytest.fixture
def model() -> dict[str, Any]:
    """A solve-ready cantilever with independent gravity and axial cases."""
    return {
        'name': 'Cantilever',
        'dimensionality': '2D Frame',
        'units': 'kN, m, s',
        'nodes': [
            {'name': 'Base', 'coordinates': [0.0, 0.0]},
            {'name': 'Tip', 'coordinates': [3.0, 0.0]},
        ],
        'sections': [{'name': 'S', 'e_mod': 200e6, 'area': 0.02, 'inertia': 8e-5}],
        'beams': [{'name': 'Beam', 'start': 'Base', 'end': 'Tip', 'section': 'S'}],
        'supports': [{'node': 'Base', 'dofs': [True, True, True]}],
        'cases': [
            {'name': 'Gravity', 'loads': [{'node': 'Tip', 'values': [0, -10, 0]}]},
            {'name': 'Wind', 'loads': [{'node': 'Tip', 'values': [2, 0, 0]}]},
        ],
    }


def test_model_only_identity_and_exact_revert(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    store = ProjectStore(tmp_path / 'history.sqlite')
    first_request = AnalyzeRequest.model_validate(
        {**model, 'case_name': 'Gravity', 'steps': 1}
    )
    other_request = AnalyzeRequest.model_validate(
        {**model, 'case_name': 'Wind', 'steps': 4}
    )
    assert analyze_input_sha256(first_request) != analyze_input_sha256(other_request)
    assert (
        model_sha256(first_request)
        == model_sha256(other_request)
        == model_sha256(model)
    )
    assert diff_documents(first_request, other_request)['identical']
    initial = store.create(
        first_request, message='Initial model', project_id='frame'
    )
    assert initial.document == canonical_model_document(model)
    assert 'case_name' not in initial.document
    assert 'steps' not in initial.document
    assert initial.parent_revision is None
    assert initial.parent_fingerprint is None
    assert initial.fingerprint == initial.model_sha256 == model_sha256(model)
    # Reading returns detached copies, not editable history.
    initial.document['nodes'][1]['coordinates'][0] = 999.0
    assert (
        store.read('frame', revision=1).document['nodes'][1]['coordinates'][0] == 3.0
    )

    edited = deepcopy(model)
    edited['cases'][0]['loads'][0]['values'][1] = -20
    updated = store.commit(
        'frame',
        edited,
        expected_revision=1,
        expected_fingerprint=initial.fingerprint,
        message='Increase gravity',
    )
    assert updated.revision == 2
    assert updated.parent_revision == 1
    assert updated.parent_fingerprint == initial.fingerprint
    assert updated.fingerprint != initial.fingerprint
    assert store.read('frame').revision == 2
    assert store.read('frame', revision=1).document_json == initial.document_json
    assert store.diff('frame', 1, 2)['collections']['cases']['changed']['Gravity'][
        'loads'
    ]['changed']['Tip'] == {
        'before': [{'node': 'Tip', 'values': [0.0, -10.0, 0.0]}],
        'after': [{'node': 'Tip', 'values': [0.0, -20.0, 0.0]}],
    }
    restored = store.revert(
        'frame',
        1,
        expected_revision=2,
        expected_fingerprint=updated.fingerprint,
        message='Restore original gravity',
    )
    assert restored.revision == 3
    assert restored.parent_revision == 2
    assert restored.parent_fingerprint == updated.fingerprint
    assert restored.reverted_from_revision == 1
    assert restored.fingerprint == initial.fingerprint
    assert restored.document_json == initial.document_json
    assert store.diff('frame', 1, 3)['identical']
    assert [entry.message for entry in store.history('frame')] == [
        'Initial model',
        'Increase gravity',
        'Restore original gravity',
    ]
    # Equal content hash after revert cannot let a stale writer overwrite HEAD.
    with pytest.raises(RevisionConflictError) as exc:
        store.commit(
            'frame',
            edited,
            expected_revision=1,
            expected_fingerprint=initial.fingerprint,
            message='Stale attempt',
        )
    assert exc.value.current_revision == 3
    with pytest.raises(RevisionConflictError):
        store.commit(
            'frame',
            edited,
            expected_revision=3,
            expected_fingerprint=updated.fingerprint,
            message='Wrong hash',
        )
    with pytest.raises(RevisionConflictError):
        store.revert(
            'frame',
            2,
            expected_revision=2,
            expected_fingerprint=updated.fingerprint,
            message='Stale revert',
        )
    assert len(store.history('frame')) == 3


def test_validation_and_append_only_sql(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    path = tmp_path / 'history.sqlite'
    store = ProjectStore(path)
    with pytest.raises(ValueError, match='commit message'):
        store.create(model, message='   ', project_id='frame')
    bad = deepcopy(model)
    bad['beams'][0]['end'] = 'Missing'
    with pytest.raises(ValidationError, match='Unknown beam end node'):
        store.create(bad, message='Invalid', project_id='frame')
    first = store.create(model, message='Valid', project_id='frame')
    with pytest.raises(ProjectExistsError):
        store.create(model, message='Duplicate', project_id='frame')
    with pytest.raises(ProjectNotFoundError):
        store.read('frame', revision=2)
    with pytest.raises(ProjectNotFoundError):
        store.read('other')
    with pytest.raises(ValidationError):
        store.commit(
            'frame',
            bad,
            expected_revision=1,
            expected_fingerprint=first.fingerprint,
            message='Invalid edit',
        )
    assert len(store.history('frame')) == 1
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            connection.execute("UPDATE revisions SET message='tampered'")
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            connection.execute('DELETE FROM revisions')
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            connection.execute(
                'INSERT OR REPLACE INTO revisions SELECT * FROM revisions'
            )
    assert store.read('frame').message == 'Valid'


def test_engineering_diff_named_collections_and_duplicate_loads(
    model: dict[str, Any],
) -> None:
    before = deepcopy(model)
    before['cases'][0]['loads'].append({'node': 'Tip', 'values': [1, 0, 0]})
    before['cases'][0]['member_loads'] = [
        {'member': 'Beam', 'coordinate_system': 'global', 'values': [0, -2]}
    ]
    before['combinations'] = [{'name': 'D+W', 'factors': {'Gravity': 1, 'Wind': 1}}]
    after = deepcopy(before)
    after['units'] = 'N, mm, s'
    after['nodes'][1]['coordinates'][0] = 4.0
    after['nodes'].append({'name': 'Extra', 'coordinates': [6.0, 0.0]})
    after['sections'][0]['inertia'] = 1e-4
    after['beams'][0]['end'] = 'Extra'
    after['supports'].append({'node': 'Tip', 'dofs': [False, True, False]})
    after['cases'][0]['loads'][0]['values'][1] = -11
    after['cases'][0]['member_loads'][0]['values'][1] = -3
    after['cases'].pop(1)
    after['combinations'][0]['factors'] = {'Gravity': 1.2}
    report = diff_documents(before, after)
    assert not report['identical']
    assert report['scalar_changes']['units'] == {
        'before': 'kN, m, s',
        'after': 'N, mm, s',
    }
    collections = report['collections']
    assert collections['nodes']['added']['Extra']['coordinates'] == [6.0, 0.0]
    assert collections['nodes']['changed']['Tip']['coordinates']['after'] == [
        4.0,
        0.0,
    ]
    assert collections['sections']['changed']['S']['inertia']['after'] == 1e-4
    assert collections['beams']['changed']['Beam']['end']['after'] == 'Extra'
    assert 'Tip' in collections['supports']['added']
    assert 'Wind' in collections['cases']['removed']
    loads = collections['cases']['changed']['Gravity']['loads']['changed']['Tip']
    assert len(loads['before']) == len(loads['after']) == 2
    assert loads['after'][1] == loads['before'][1]
    assert collections['cases']['changed']['Gravity']['member_loads']['changed'][
        'Beam'
    ]['after'][0]['values'] == [0.0, -3.0]
    assert collections['combinations']['changed']['D+W']['factors']['after'] == {
        'Gravity': 1.2
    }
    reordered = deepcopy(before)
    reordered['nodes'].reverse()
    assert diff_documents(before, reordered)['collections']['nodes']['order_changed']


# Both independent Python processes read the same immutable head, publish a
# readiness marker and wait for one barrier release before attempting CAS.
_COMPETING_WRITER = """
import json, pathlib, sys, time
from osmg.app.project_store import ProjectStore, RevisionConflictError
db, marker, release, edit = sys.argv[1:]
store = ProjectStore(db)
head = store.read('frame')
doc = head.document
doc['cases'][0]['loads'][0]['values'][1] = float(edit)
pathlib.Path(marker).write_text(str(head.revision), encoding='utf-8')
deadline = time.monotonic() + 20
while not pathlib.Path(release).exists():
    if time.monotonic() > deadline:
        raise RuntimeError('barrier timed out')
    time.sleep(0.02)
try:
    result = store.commit('frame', doc, expected_revision=head.revision,
                          expected_fingerprint=head.fingerprint, message=edit)
except RevisionConflictError as exc:
    print(json.dumps({'conflict': exc.current_revision}))
    sys.exit(3)
print(json.dumps({'revision':result.revision,'edit':edit}))
"""


def test_real_competing_processes_cannot_lose_updates(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    db = tmp_path / 'history.sqlite'
    store = ProjectStore(db)
    store.create(model, project_id='frame', message='Initial')
    go = tmp_path / 'release'
    markers = [tmp_path / 'ready1', tmp_path / 'ready2']
    processes = [
        subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                '-c',
                _COMPETING_WRITER,
                str(db),
                str(marker),
                str(go),
                edit,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for marker, edit in zip(markers, ('-20', '-30'), strict=True)
    ]
    try:
        deadline = time.monotonic() + 20
        while not all(marker.exists() for marker in markers):
            if time.monotonic() >= deadline or any(
                proc.poll() is not None for proc in processes
            ):
                pytest.fail(
                    'Both independent processes must read the head before release.'
                )
            time.sleep(0.02)
        assert all(marker.read_text(encoding='utf-8') == '1' for marker in markers)
        go.touch()
        responses = [proc.communicate(timeout=30) for proc in processes]
        assert sorted(proc.returncode for proc in processes) == [0, 3], responses
        outputs = [json.loads(stdout) for stdout, _ in responses]
        winner = next(result for result in outputs if 'revision' in result)
        loser = next(result for result in outputs if 'conflict' in result)
        assert winner['revision'] == 2
        assert loser['conflict'] == 2
        assert len(store.history('frame')) == 2
        assert store.read('frame').document['cases'][0]['loads'][0]['values'][
            1
        ] == float(winner['edit'])
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.project_store', *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_cli_model_only_documents_and_conflict_json(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    db = tmp_path / 'history.sqlite'
    source = tmp_path / 'source.json'
    source.write_text(
        json.dumps(
            {
                'format': 'osmg-studio',
                'version': 1,
                'project': model,
                'analysis': {'caseName': 'stale selection', 'steps': 999999},
            }
        ),
        encoding='utf-8',
    )
    created = _cli(
        '--db',
        str(db),
        'create',
        str(source),
        '--project-id',
        'frame',
        '-m',
        'Initial',
    )
    assert created.returncode == 0, created.stderr
    initial = json.loads(created.stdout)
    raw = _cli(
        '--db', str(db), 'read', 'frame', '--revision', '1', '--document-only'
    )
    assert raw.returncode == 0
    exported = json.loads(raw.stdout)
    assert exported == canonical_model_document(model)
    assert 'case_name' not in exported
    assert 'steps' not in exported
    # Execution changes have no effect on semantic difference or revision hash.
    second = tmp_path / 'request.json'
    second.write_text(
        json.dumps({**model, 'case_name': 'Wind', 'steps': 3}), encoding='utf-8'
    )
    compared = _cli('diff-models', str(source), str(second))
    assert compared.returncode == 0, compared.stderr
    assert json.loads(compared.stdout)['identical']
    commit_args = (
        '--db',
        str(db),
        'commit',
        'frame',
        str(second),
        '--expected-revision',
        '1',
        '--expected-hash',
        initial['fingerprint'],
        '-m',
        'Same model',
    )
    committed = _cli(*commit_args)
    assert committed.returncode == 0, committed.stderr
    assert json.loads(committed.stdout)['fingerprint'] == initial['fingerprint']
    stale = _cli(*commit_args)
    assert stale.returncode == 3
    assert not stale.stdout
    assert json.loads(stale.stderr)['error']['kind'] == 'revision_conflict'
    reverted = _cli(
        '--db',
        str(db),
        'revert',
        'frame',
        '1',
        '--expected-revision',
        '2',
        '--expected-hash',
        initial['fingerprint'],
        '-m',
        'Restore',
    )
    assert reverted.returncode == 0, reverted.stderr
    history = _cli('--db', str(db), 'history', 'frame')
    assert history.returncode == 0
    assert len(json.loads(history.stdout)['revisions']) == 3


def test_two_immutable_snapshots_solve_independently(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.app.worker import solve  # noqa: PLC0415

    store = ProjectStore(tmp_path / 'history.sqlite')
    first = store.create(model, message='Initial', project_id='frame')
    edited = deepcopy(model)
    edited['cases'][0]['loads'][0]['values'][1] = -20
    second = store.commit(
        'frame',
        edited,
        expected_revision=1,
        expected_fingerprint=first.fingerprint,
        message='Increase load',
    )
    # Read old revision AFTER the newer model is committed and solve independently.
    old = solve(
        store.read('frame', revision=1).to_request(case_name='Gravity', steps=2),
        tmp_path / 'old',
    )
    new = solve(
        store.read('frame').to_request(case_name='Gravity', steps=3),
        tmp_path / 'new',
    )
    assert old.steps[-1].displacements['Tip'][1] == pytest.approx(
        -10 * 3**3 / (3 * 200e6 * 8e-5)
    )
    assert new.steps[-1].displacements['Tip'][1] == pytest.approx(
        -20 * 3**3 / (3 * 200e6 * 8e-5)
    )
    assert old.steps[-1].reactions['Base'][1] == pytest.approx(10)
    assert new.steps[-1].reactions['Base'][1] == pytest.approx(20)
    assert store.read('frame', revision=1).fingerprint == first.fingerprint
    assert store.read('frame').fingerprint == second.fingerprint
    assert len(store.history('frame')) == 2


def test_reference_valid_draft_can_be_versioned_but_not_solved(
    tmp_path: Path, model: dict[str, Any]
) -> None:
    store = ProjectStore(tmp_path / 'history.sqlite')
    draft = {'name': 'Cantilever', 'dimensionality': '2D Frame', 'units': 'kN, m, s'}
    initial = store.create(draft, message='Create empty model', project_id='draft')
    assert initial.document['nodes'] == []
    assert initial.document['cases'] == []
    with pytest.raises(ValidationError):
        initial.to_request(case_name='Gravity')
    complete = store.commit(
        'draft',
        model,
        expected_revision=1,
        expected_fingerprint=initial.fingerprint,
        message='Define cantilever',
    )
    assert complete.to_request(case_name='Gravity').case_name == 'Gravity'
    assert store.diff('draft', 1, 2)['collections']['nodes']['added'].keys() == {
        'Base',
        'Tip',
    }
    reverted = store.revert(
        'draft',
        1,
        expected_revision=2,
        expected_fingerprint=complete.fingerprint,
        message='Remove framing for redesign',
    )
    assert reverted.document == initial.document
    with pytest.raises(ValidationError):
        reverted.to_request(case_name='Gravity')
