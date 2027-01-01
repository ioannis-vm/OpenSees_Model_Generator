"""Local, immutable project revisions with transactional compare-and-swap.

This store accepts validated model documents, including reference-valid drafts.
It excludes case selection, step count and derived analysis results. A validated
snapshot does not imply solve readiness, stability, convergence or engineering
adequacy. SQLite coordinates independent processes on one local filesystem. Every update requires the exact observed head revision AND hash;
there is deliberately no automatic merge or deletion.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import ValidationError

from osmg.app.model_document import canonical_model_json
from osmg.app.project_diff import semantic_diff
from osmg.app.schemas import AnalyzeRequest, ModelInput

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

_APPLICATION_ID = 0x4F534D47  # OSMG
_DATABASE_VERSION = 1
_MAX_MESSAGE_LENGTH = 1000
_MAX_REVISION = (1 << 63) - 1
_PROJECT_ID = re.compile(r'[A-Za-z0-9_-]{1,128}\Z')
_HASH = re.compile(r'[0-9a-f]{64}\Z')


class ProjectStoreError(Exception):
    """Base error for revision-store operations."""


class ProjectNotFoundError(ProjectStoreError):
    """Project or requested immutable revision is absent."""


class ProjectExistsError(ProjectStoreError):
    """Project ID already identifies an existing project."""


class StoreIntegrityError(ProjectStoreError):
    """The database format or snapshot integrity is invalid."""


class RevisionConflictError(ProjectStoreError):
    """Competing or stale commit: the current head does not match expectations."""

    def __init__(
        self,
        *,
        project_id: str,
        expected_revision: int,
        expected_fingerprint: str,
        current_revision: int,
        current_fingerprint: str,
    ) -> None:
        """Capture the exact expected and current revision metadata."""
        super().__init__(
            f'Project {project_id!r} head is revision {current_revision}; '
            f'expected revision {expected_revision}. Re-read before committing.'
        )
        self.project_id = project_id
        self.expected_revision = expected_revision
        self.expected_fingerprint = expected_fingerprint
        self.current_revision = current_revision
        self.current_fingerprint = current_fingerprint


@dataclass(frozen=True)
class RevisionInfo:
    """Metadata describing one revision; fingerprint is the model-only SHA-256."""

    project_id: str
    revision: int
    fingerprint: str
    parent_revision: int | None
    parent_fingerprint: str | None
    created_at: str
    message: str
    reverted_from_revision: int | None

    @property
    def model_sha256(self) -> str:
        """Return the model-only content hash (alias of fingerprint)."""
        return self.fingerprint


@dataclass(frozen=True)
class ProjectSnapshot(RevisionInfo):
    """One immutable snapshot, with a fresh mutable copy available on demand.

    Fingerprint identifies the exact stored canonical document, independent
    of any later schema migration. The to_request method validates against
    the installed AnalyzeRequest schema without modifying the snapshot.
    """

    document_json: str

    @property
    def document(self) -> dict[str, Any]:
        """Return a fresh copy of the exact historical document."""
        return json.loads(self.document_json)

    def to_request(self, *, case_name: str, steps: int = 1) -> AnalyzeRequest:
        """Choose execution parameters explicitly for an independent solve."""
        return AnalyzeRequest.model_validate(
            {**self.document, 'case_name': case_name, 'steps': steps}
        )

    def as_json(self) -> dict[str, Any]:
        """Return metadata plus a standalone, model-only document."""
        values = asdict(self)
        del values['document_json']
        return {**values, 'document': self.document}


def _canonicalize(document: ModelInput | dict[str, Any]) -> tuple[str, str]:
    canonical = canonical_model_json(document)
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return canonical, digest


def _validate_project_id(value: str) -> str:
    if not isinstance(value, str) or not _PROJECT_ID.fullmatch(value):
        msg = 'Project ID must contain 1-128 ASCII letters, digits, hyphens or underscores.'
        raise ValueError(msg)
    return value


def _validate_revision(value: int) -> None:
    if type(value) is not int or not 1 <= value <= _MAX_REVISION:
        msg = 'Revision must be a positive SQLite integer.'
        raise ValueError(msg)


def _validate_fingerprint(value: str) -> None:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        msg = 'Fingerprint must be the lowercase 64-digit SHA-256 value.'
        raise ValueError(msg)


def _validate_message(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_MESSAGE_LENGTH
    ):
        msg = 'Provide a nonempty commit message of at most 1000 characters.'
        raise ValueError(msg)
    return value.strip()


def _info(row: sqlite3.Row) -> RevisionInfo:
    return RevisionInfo(
        row['project_id'],
        row['revision'],
        row['fingerprint'],
        row['parent_revision'],
        row['parent_fingerprint'],
        row['created_at'],
        row['message'],
        row['reverted_from_revision'],
    )


def _snapshot(row: sqlite3.Row) -> ProjectSnapshot:
    document_json = row['document_json']
    if (
        hashlib.sha256(document_json.encode('utf-8')).hexdigest()
        != row['fingerprint']
    ):
        msg = 'Snapshot content does not match its stored fingerprint.'
        raise StoreIntegrityError(msg)
    return ProjectSnapshot(**asdict(_info(row)), document_json=document_json)


class ProjectStore:
    """Share one local SQLite file among independent OSMG agents or processes.

    A write uses BEGIN IMMEDIATE before inspecting the current head and
    inserting a new revision. Readers observe a complete committed snapshot.
    Historical revisions cannot be updated or deleted through this API or
    routine SQL updates. This is a local coordination mechanism, not a
    permission boundary against users with full filesystem/database access.
    """

    def __init__(self, database: str | Path) -> None:
        """Open a local store; initialize it if the database is new.

        Raises:
            ValueError: An in-memory path is not permitted.
        """
        self.database = Path(database)
        if str(database) == ':memory:':
            msg = 'A persistent database path is required; :memory: is unsupported.'
            raise ValueError(msg)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            application_id = connection.execute('PRAGMA application_id').fetchone()[
                0
            ]
            version = connection.execute('PRAGMA user_version').fetchone()[0]
            if application_id == _APPLICATION_ID and version == _DATABASE_VERSION:
                return
            objects = connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if application_id != 0 or version != 0 or objects:
                msg = 'Existing SQLite database is not a supported OSMG revision store.'
                raise StoreIntegrityError(msg)
            connection.execute('CREATE TABLE projects (project_id TEXT PRIMARY KEY)')
            connection.execute(
                """
                CREATE TABLE revisions (
                    project_id TEXT NOT NULL REFERENCES projects(project_id),
                    revision INTEGER NOT NULL CHECK (revision >= 1),
                    fingerprint TEXT NOT NULL,
                    parent_revision INTEGER,
                    parent_fingerprint TEXT,
                    created_at TEXT NOT NULL,
                    message TEXT NOT NULL,
                    reverted_from_revision INTEGER,
                    document_json TEXT NOT NULL,
                    PRIMARY KEY (project_id, revision),
                    FOREIGN KEY (project_id, parent_revision) REFERENCES revisions(project_id, revision),
                    FOREIGN KEY (project_id, reverted_from_revision) REFERENCES revisions(project_id, revision),
                    CHECK ((revision=1 AND parent_revision IS NULL AND parent_fingerprint IS NULL)
                        OR (revision>1 AND parent_revision=revision-1 AND parent_fingerprint IS NOT NULL))
                )
                """
            )
            connection.execute(
                """
                CREATE TRIGGER immutable_revision_update
                BEFORE UPDATE ON revisions BEGIN
                    SELECT RAISE(ABORT, 'Historical revisions are immutable');
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER immutable_revision_delete
                BEFORE DELETE ON revisions BEGIN
                    SELECT RAISE(ABORT, 'Historical revisions are immutable');
                END
                """
            )
            connection.execute(
                """
                CREATE TRIGGER immutable_revision_insert
                BEFORE INSERT ON revisions
                WHEN EXISTS (
                    SELECT 1 FROM revisions
                    WHERE project_id=NEW.project_id AND revision=NEW.revision
                ) BEGIN
                    SELECT RAISE(ABORT, 'Historical revisions are immutable');
                END
                """
            )
            connection.execute(f'PRAGMA application_id = {_APPLICATION_ID}')
            connection.execute(f'PRAGMA user_version = {_DATABASE_VERSION}')

    @staticmethod
    def _head(connection: sqlite3.Connection, project_id: str) -> sqlite3.Row:
        row = connection.execute(
            """
            SELECT * FROM revisions WHERE project_id = ?
            ORDER BY revision DESC LIMIT 1
            """,
            (project_id,),
        ).fetchone()
        if row is None:
            msg = f'Project {project_id!r} was not found.'
            raise ProjectNotFoundError(msg)
        return row

    @staticmethod
    def _insert(
        connection: sqlite3.Connection,
        *,
        project_id: str,
        revision: int,
        canonical: str,
        fingerprint: str,
        parent_fingerprint: str | None,
        message: str,
        reverted_from_revision: int | None = None,
    ) -> ProjectSnapshot:
        timestamp = datetime.now(UTC).isoformat()
        parent_revision = revision - 1 if revision > 1 else None
        connection.execute(
            """
            INSERT INTO revisions (
                project_id, revision, fingerprint, parent_revision, parent_fingerprint,
                created_at, message, reverted_from_revision, document_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                revision,
                fingerprint,
                parent_revision,
                parent_fingerprint,
                timestamp,
                message,
                reverted_from_revision,
                canonical,
            ),
        )
        return ProjectSnapshot(
            project_id,
            revision,
            fingerprint,
            parent_revision,
            parent_fingerprint,
            timestamp,
            message,
            reverted_from_revision,
            canonical,
        )

    def create(
        self,
        document: ModelInput | dict[str, Any],
        *,
        project_id: str | None = None,
        message: str,
    ) -> ProjectSnapshot:
        """Create a new project with immutable revision 1.

        Raises:
            ProjectExistsError: A requested project ID already exists.
        """
        project_id = _validate_project_id(
            uuid4().hex if project_id is None else project_id
        )
        message = _validate_message(message)
        canonical, fingerprint = _canonicalize(document)
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            if connection.execute(
                'SELECT 1 FROM projects WHERE project_id = ?', (project_id,)
            ).fetchone():
                msg = f'Project {project_id!r} already exists.'
                raise ProjectExistsError(msg)
            connection.execute(
                'INSERT INTO projects(project_id) VALUES (?)', (project_id,)
            )
            return self._insert(
                connection,
                project_id=project_id,
                revision=1,
                canonical=canonical,
                fingerprint=fingerprint,
                parent_fingerprint=None,
                message=message,
            )

    @staticmethod
    def _exact(
        connection: sqlite3.Connection, project_id: str, revision: int
    ) -> ProjectSnapshot:
        row = connection.execute(
            'SELECT * FROM revisions WHERE project_id = ? AND revision = ?',
            (project_id, revision),
        ).fetchone()
        if row is None:
            msg = f'Project {project_id!r} revision {revision} was not found.'
            raise ProjectNotFoundError(msg)
        return _snapshot(row)

    def _checked_head(
        self,
        connection: sqlite3.Connection,
        project_id: str,
        *,
        expected_revision: int,
        expected_fingerprint: str,
    ) -> ProjectSnapshot:
        head = _snapshot(self._head(connection, project_id))
        if (
            head.revision != expected_revision
            or head.fingerprint != expected_fingerprint
        ):
            raise RevisionConflictError(
                project_id=project_id,
                expected_revision=expected_revision,
                expected_fingerprint=expected_fingerprint,
                current_revision=head.revision,
                current_fingerprint=head.fingerprint,
            )
        return head

    def read(
        self, project_id: str, *, revision: int | None = None
    ) -> ProjectSnapshot:
        """Read the current head or an exact historical revision.

        A missing project or revision raises ProjectNotFoundError.
        """
        project_id = _validate_project_id(project_id)
        with closing(self._connect()) as connection:
            if revision is None:
                return _snapshot(self._head(connection, project_id))
            _validate_revision(revision)
            return self._exact(connection, project_id, revision)

    def commit(
        self,
        project_id: str,
        document: ModelInput | dict[str, Any],
        *,
        expected_revision: int,
        expected_fingerprint: str,
        message: str,
    ) -> ProjectSnapshot:
        """Append a revision only if both expected head tokens still match.

        RevisionConflictError indicates the head changed since the caller read it.
        """
        project_id = _validate_project_id(project_id)
        _validate_revision(expected_revision)
        _validate_fingerprint(expected_fingerprint)
        message = _validate_message(message)
        canonical, fingerprint = _canonicalize(document)
        with closing(self._connect()) as connection, connection:
            # Compare and insert MUST share this single write transaction.
            # A second writer waits, sees the new head, and fails its CAS.
            connection.execute('BEGIN IMMEDIATE')
            head = self._checked_head(
                connection,
                project_id,
                expected_revision=expected_revision,
                expected_fingerprint=expected_fingerprint,
            )
            return self._insert(
                connection,
                project_id=project_id,
                revision=head.revision + 1,
                canonical=canonical,
                fingerprint=fingerprint,
                parent_fingerprint=head.fingerprint,
                message=message,
            )

    def revert(
        self,
        project_id: str,
        target_revision: int,
        *,
        expected_revision: int,
        expected_fingerprint: str,
        message: str,
    ) -> ProjectSnapshot:
        """Revert to an exact historical document by APPENDING a new revision.

        The previous head remains readable, and the revert records both the
        previous head and the target revision. No destructive reset occurs.

        RevisionConflictError indicates the head changed since the caller read it.
        """
        project_id = _validate_project_id(project_id)
        _validate_revision(expected_revision)
        _validate_revision(target_revision)
        _validate_fingerprint(expected_fingerprint)
        message = _validate_message(message)
        with closing(self._connect()) as connection, connection:
            connection.execute('BEGIN IMMEDIATE')
            head = self._checked_head(
                connection,
                project_id,
                expected_revision=expected_revision,
                expected_fingerprint=expected_fingerprint,
            )
            target = self._exact(connection, project_id, target_revision)
            return self._insert(
                connection,
                project_id=project_id,
                revision=head.revision + 1,
                canonical=target.document_json,
                fingerprint=target.fingerprint,
                parent_fingerprint=head.fingerprint,
                message=message,
                reverted_from_revision=target.revision,
            )

    def diff(
        self,
        project_id: str,
        before_revision: int,
        after_revision: int,
    ) -> dict[str, Any]:
        """Compare two exact immutable versions of the same project."""
        before = self.read(project_id, revision=before_revision)
        after = self.read(project_id, revision=after_revision)
        diff = semantic_diff(
            before.document, after.document, before.fingerprint, after.fingerprint
        )
        return {
            'project_id': project_id,
            'before_revision': before_revision,
            'after_revision': after_revision,
            **diff,
        }

    def list_projects(self) -> tuple[RevisionInfo, ...]:
        """Return current head metadata of every project, ordered by project ID."""
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT r.project_id, r.revision, r.fingerprint, r.parent_revision,
                       r.parent_fingerprint, r.created_at, r.message, r.reverted_from_revision
                FROM revisions AS r
                WHERE r.revision = (
                    SELECT MAX(h.revision) FROM revisions AS h
                    WHERE h.project_id = r.project_id
                ) ORDER BY r.project_id
                """
            ).fetchall()
            return tuple(_info(row) for row in rows)

    def history(self, project_id: str) -> tuple[RevisionInfo, ...]:
        """Return chronological revision metadata, without copying documents.

        Raises:
            ProjectNotFoundError: The project does not exist.
        """
        project_id = _validate_project_id(project_id)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT project_id, revision, fingerprint, parent_revision, parent_fingerprint,
                       created_at, message, reverted_from_revision
                FROM revisions WHERE project_id = ? ORDER BY revision
                """,
                (project_id,),
            ).fetchall()
            if not rows:
                msg = f'Project {project_id!r} was not found.'
                raise ProjectNotFoundError(msg)
            return tuple(_info(row) for row in rows)


def diff_documents(
    before: ModelInput | dict[str, Any],
    after: ModelInput | dict[str, Any],
) -> dict[str, Any]:
    """Compare two standalone validated model documents by engineering names."""
    before_json, before_hash = _canonicalize(before)
    after_json, after_hash = _canonicalize(after)
    return semantic_diff(
        json.loads(before_json), json.loads(after_json), before_hash, after_hash
    )


def _parser() -> argparse.ArgumentParser:
    # Reuse the headless CLI's JSON error handling and project-file parser.
    from osmg.app.cli import JsonArgumentParser  # noqa: PLC0415

    parser = JsonArgumentParser(description=__doc__)
    parser.add_argument('--database', '--db', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser(
        'create', help='create a project from a validated model document'
    )
    create.add_argument('document', type=Path)
    create.add_argument('--project-id')
    create.add_argument('--message', '-m', required=True)
    read = commands.add_parser(
        'read', help='read a particular revision or the latest'
    )
    read.add_argument('project_id')
    read.add_argument('--revision', type=int)
    read.add_argument('--document-only', action='store_true')
    commit = commands.add_parser(
        'commit', help='compare-and-swap a complete project document'
    )
    commit.add_argument('project_id')
    commit.add_argument('document', type=Path)
    commit.add_argument('--expected-revision', type=int, required=True)
    commit.add_argument('--expected-hash', '--expected-fingerprint', required=True)
    commit.add_argument('--message', '-m', required=True)
    revert = commands.add_parser(
        'revert', help='append a historical document as a new revision'
    )
    revert.add_argument('project_id')
    revert.add_argument('target_revision', type=int)
    revert.add_argument('--expected-revision', type=int, required=True)
    revert.add_argument('--expected-hash', '--expected-fingerprint', required=True)
    revert.add_argument('--message', '-m', required=True)
    diff = commands.add_parser('diff', help='compare two immutable revisions')
    diff.add_argument('project_id')
    diff.add_argument('before_revision', type=int)
    diff.add_argument('after_revision', type=int)
    diff_models = commands.add_parser(
        'diff-models', help='compare two standalone model documents'
    )
    diff_models.add_argument('before', type=Path)
    diff_models.add_argument('after', type=Path)
    history = commands.add_parser('history', help='list immutable revision metadata')
    history.add_argument('project_id')
    return parser


def _dispatch(args: argparse.Namespace) -> dict[str, Any]:
    from osmg.app.cli import read_model_project  # noqa: PLC0415

    if args.command == 'diff-models':
        return diff_documents(
            read_model_project(args.before), read_model_project(args.after)
        )
    if args.database is None:
        msg = '--database is required for revision-store commands.'
        raise ValueError(msg)
    if args.command != 'create' and not args.database.is_file():
        msg = 'Revision-store database was not found.'
        raise ProjectNotFoundError(msg)
    store = ProjectStore(args.database)
    if args.command == 'create':
        snapshot = store.create(
            read_model_project(args.document),
            project_id=args.project_id,
            message=args.message,
        )
        return snapshot.as_json()
    if args.command == 'read':
        snapshot = store.read(args.project_id, revision=args.revision)
        return snapshot.document if args.document_only else snapshot.as_json()
    if args.command == 'commit':
        return store.commit(
            args.project_id,
            read_model_project(args.document),
            expected_revision=args.expected_revision,
            expected_fingerprint=args.expected_hash,
            message=args.message,
        ).as_json()
    if args.command == 'revert':
        return store.revert(
            args.project_id,
            args.target_revision,
            expected_revision=args.expected_revision,
            expected_fingerprint=args.expected_hash,
            message=args.message,
        ).as_json()
    if args.command == 'diff':
        return store.diff(args.project_id, args.before_revision, args.after_revision)
    return {
        'project_id': args.project_id,
        'revisions': [asdict(item) for item in store.history(args.project_id)],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run a local JSON command; write structured conflicts to stderr."""
    from osmg.app.cli_errors import CommandError  # noqa: PLC0415

    try:
        result = _dispatch(_parser().parse_args(argv))
    except RevisionConflictError as exc:
        error = {
            'kind': 'revision_conflict',
            'message': str(exc),
            'project_id': exc.project_id,
            'expected_revision': exc.expected_revision,
            'expected_fingerprint': exc.expected_fingerprint,
            'current_revision': exc.current_revision,
            'current_fingerprint': exc.current_fingerprint,
        }
        status = 3
    except CommandError as exc:
        error = {'kind': exc.kind, 'message': str(exc), 'details': exc.details}
        status = 2
    except (ValidationError, TypeError, ValueError, ProjectExistsError) as exc:
        error = {'kind': 'invalid_input', 'message': str(exc)}
        status = 2
    except ProjectNotFoundError as exc:
        error = {'kind': 'not_found', 'message': str(exc)}
        status = 4
    except (sqlite3.Error, OSError, StoreIntegrityError) as exc:
        error = {'kind': 'store_error', 'message': str(exc)}
        status = 5
    else:
        print(json.dumps(result, allow_nan=False))
        return 0
    print(json.dumps({'error': error}, allow_nan=False), file=sys.stderr)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
