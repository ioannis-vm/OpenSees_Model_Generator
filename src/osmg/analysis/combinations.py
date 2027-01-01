"""Signed, user-defined superposition of independent linear static load cases.

This module does not implement any code-specific loading conventions or
design checks. Its caller supplies factors and explicitly confirms the
linear-elastic assumptions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from osmg.analysis.recorders import NodeRecorder
from osmg.core.common import NDF

if TYPE_CHECKING:
    from pathlib import Path

    from osmg.analysis.workflow import StaticAnalysisResults, StaticCaseResult
    from osmg.core.model import Model


@dataclass(frozen=True)
class LinearStaticCombinationResults:
    """Named factored final-step values and the factors used to obtain them.

    The table index is the combination name, and columns are (node, DOF).
    Factors are dimensionless; values retain the source recorder's units.
    """

    table: pd.DataFrame
    factors: pd.DataFrame
    recorder_name: str
    response: str
    unit_system: str | None
    source_manifests: dict[str, Path]

    def envelope(self) -> pd.DataFrame:
        """Return signed minima/maxima and governing combinations per demand.

        Ties select the first combination in definition order. This envelope
        is over factored static combinations, not over individual load cases,
        time steps, or response spectrum modes.
        """
        return pd.DataFrame(
            {
                'min': self.table.min(),
                'min_combination': self.table.idxmin(),
                'max': self.table.max(),
                'max_combination': self.table.idxmax(),
            }
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize factors and long-form demand/envelope records to JSON-ready data."""
        return {
            'analysis_type': 'linear_static_superposition',
            'recorder_name': self.recorder_name,
            'response': self.response,
            'unit_system': self.unit_system,
            'assume_linear_elastic': True,
            'source_manifests': {
                name: str(path) for name, path in self.source_manifests.items()
            },
            'factors': self.factors.to_dict(orient='index'),
            'values': [
                {
                    'combination': name,
                    'node': int(node),
                    'dof': int(dof),
                    'value': float(value),
                }
                for name, row in self.table.iterrows()
                for (node, dof), value in row.items()
            ],
            'envelope': [
                {
                    'node': int(node),
                    'dof': int(dof),
                    'min': float(row['min']),
                    'min_combination': row['min_combination'],
                    'max': float(row['max']),
                    'max_combination': row['max_combination'],
                }
                for (node, dof), row in self.envelope().iterrows()
            ],
        }


@dataclass(frozen=True)
class _SourceResponse:
    row: pd.Series
    model: Model
    basis: dict[str, object]
    response: str
    unit_system: str | None


def _valid_name(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value == value.strip()
        and value.isprintable()
    )


def _real_factor(value: object, combination_name: str, case_name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        msg = f'Factor for case {case_name!r} in {combination_name!r} must be a real number.'
        raise TypeError(msg)
    try:
        factor = float(value)
    except OverflowError as exc:
        msg = (
            f'Factor for case {case_name!r} in {combination_name!r} is out of range.'
        )
        raise ValueError(msg) from exc
    if not np.isfinite(factor):
        msg = (
            f'Factor for case {case_name!r} in {combination_name!r} must be finite.'
        )
        raise ValueError(msg)
    return factor


def _factor_table(
    results: StaticAnalysisResults,
    combinations: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Validate the user's named sparse factor matrix.

    Raises:
      ValueError: Invalid combination or case labels or factors.
      TypeError: A combination does not contain a mapping of case factors.
    """
    if not combinations:
        msg = 'Define at least one named load combination.'
        raise ValueError(msg)
    case_names: dict[str, None] = {}
    coefficients: dict[str, dict[str, float]] = {}
    for name, terms in combinations.items():
        if not _valid_name(name):
            msg = f'Invalid load combination name: {name!r}.'
            raise ValueError(msg)
        if not isinstance(terms, Mapping):
            msg = f'Combination {name!r} must map case names to factors.'
            raise TypeError(msg)
        if not terms:
            msg = f'Combination {name!r} has no case factors.'
            raise ValueError(msg)
        row = {}
        for case_name, value in terms.items():
            if (
                not _valid_name(case_name)
                or case_name not in results.requested_cases
            ):
                msg = f'Combination {name!r} refers to an unknown static case {case_name!r}.'
                raise ValueError(msg)
            factor = _real_factor(value, name, case_name)
            case_names[case_name] = None
            row[case_name] = factor
        if not any(row.values()):
            msg = f'Combination {name!r} must include at least one nonzero factor.'
            raise ValueError(msg)
        coefficients[name] = row

    # Omitted terms are explicit zeros, never inferred loading conventions.
    return (
        pd.DataFrame.from_dict(coefficients, orient='index')
        .reindex(columns=list(case_names))
        .fillna(0.0)
        .rename_axis(index='combination', columns='case')
    )


def _read_manifest(case: StaticCaseResult) -> dict[str, Any]:
    try:
        manifest = json.loads(case.manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        msg = f'Case {case.name!r} has no readable static result manifest.'
        raise ValueError(msg) from exc
    expected = {
        'schema_version': 1,
        'case_name': case.name,
        'analysis_type': 'Static',
        'status': 'succeeded',
        'final_load_factor': 1,
    }
    if not isinstance(manifest, dict) or any(
        manifest.get(key) != value for key, value in expected.items()
    ):
        msg = f'Case {case.name!r} has no successful full-load static manifest.'
        raise ValueError(msg)
    return manifest


def _manifest_basis(
    manifest: dict[str, Any], name: str
) -> tuple[dict[str, object], str | None]:
    """Extract the structural basis, excluding case loads and solver step count.

    Raises:
      ValueError: Incomplete or invalid structural provenance.
    """
    try:
        model = manifest['model']
        unit_system = manifest['unit_system']
        settings = manifest['analysis_settings']
        loads = manifest['load_case_inputs']
        basis = {
            'model': {
                key: model[key]
                for key in ('name', 'dimensionality', 'topology_sha256')
            },
            'units': unit_system,
            'settings': {
                key: settings[key]
                for key in ('constraints', 'restrict_dof', 'ignore_by_tag')
            },
            'supports_and_constraints': {
                key: loads[key]
                for key in ('fixed_supports', 'elastic_supports', 'rigid_diaphragm')
            },
        }
    except (KeyError, TypeError) as exc:
        msg = f'Case {name!r} has incomplete structural provenance.'
        raise ValueError(msg) from exc
    dimensionality = model['dimensionality']
    fingerprint = model['topology_sha256']
    sha256_hex_length = 64
    if (
        not isinstance(dimensionality, str)
        or dimensionality not in NDF
        or not isinstance(fingerprint, str)
        or len(fingerprint) != sha256_hex_length
        or any(digit not in '0123456789abcdef' for digit in fingerprint)
    ):
        msg = f'Case {name!r} has invalid model provenance.'
        raise ValueError(msg)
    if unit_system is not None and not isinstance(unit_system, str):
        msg = f'Case {name!r} has invalid unit provenance.'
        raise ValueError(msg)
    return basis, unit_system


def _valid_integer(value: object, minimum: int) -> bool:
    return (
        isinstance(value, Integral)
        and not isinstance(value, (bool, np.bool_))
        and value >= minimum
    )


def _validate_labels(labels: pd.Index, context: str, ndf: int) -> None:
    if (
        not isinstance(labels, pd.MultiIndex)
        or list(labels.names) != ['node', 'dof']
        or not labels.is_unique
        or labels.empty
    ):
        msg = f'{context} must contain unique (node, dof) labels.'
        raise ValueError(msg)

    for node, dof in labels:
        if not _valid_integer(node, 0) or not _valid_integer(dof, 1) or dof > ndf:
            msg = f'{context} has invalid node/DOF labels: {(node, dof)!r}.'
            raise ValueError(msg)


def _case_recorder(
    results: StaticAnalysisResults, name: str, recorder_name: str
) -> tuple[StaticCaseResult, Model, NodeRecorder]:
    case = results.cases.get(name)
    if case is None or case.status != 'succeeded' or case.analysis is None:
        msg = f'Case {name!r} has no successful static result.'
        raise ValueError(msg)
    if case.name != name:
        msg = f'Case {name!r} has mismatched result name {case.name!r}.'
        raise ValueError(msg)

    recorder = case.analysis.recorders.get(recorder_name)
    if recorder is None:
        msg = f'Case {name!r} has no recorder {recorder_name!r}.'
        raise ValueError(msg)
    if not isinstance(recorder, NodeRecorder):
        msg = f'Recorder {recorder_name!r} in case {name!r} is not a node recorder.'
        raise TypeError(msg)
    return case, case.analysis.model, recorder


def _read_source_response(
    results: StaticAnalysisResults, name: str, recorder_name: str
) -> _SourceResponse:
    case, model, recorder = _case_recorder(results, name, recorder_name)

    manifest = _read_manifest(case)
    basis, units = _manifest_basis(manifest, name)
    try:
        record_info = manifest['recorders'][recorder_name]
        expected = pd.MultiIndex.from_product(
            [record_info['nodes'], record_info['dofs']], names=['node', 'dof']
        )
        response = record_info['response']
    except (KeyError, TypeError, ValueError) as exc:
        msg = f'Case {name!r} has incomplete recorder provenance.'
        raise ValueError(msg) from exc

    if (
        not isinstance(response, str)
        or response not in {'disp', 'reaction'}
        or response != recorder.response_type
    ):
        msg = f'Case {name!r} has incompatible recorder response provenance.'
        raise ValueError(msg)

    ndf = NDF[manifest['model']['dimensionality']]
    _validate_labels(expected, f'Case {name!r} recorder manifest', ndf)
    # Reject duplicates before the existing table builder asks Pandas
    # to reindex, allowing a clear engineering error instead of InvalidIndexError.
    _validate_labels(
        recorder.get_data().columns, f'Case {name!r} recorder result', ndf
    )
    # The existing workflow also validates the finite, converged full-load step.
    values = results.final_table(recorder_name, (name,)).iloc[0]
    _validate_labels(values.index, f'Case {name!r} final recorder result', ndf)
    if set(values.index) != set(expected):
        msg = f'Case {name!r} recorder labels do not match its manifest.'
        raise ValueError(msg)
    return _SourceResponse(values, model, basis, response, units)


def combine_linear_static_cases(
    results: StaticAnalysisResults,
    combinations: Mapping[str, Mapping[str, float]],
    *,
    assume_linear_elastic: bool,
    recorder_name: str = 'default_node',
) -> LinearStaticCombinationResults:
    """Combine signed final-step node responses using explicit case factors.

    Example::

        combined = combine_linear_static_cases(
            results,
            {'User-1': {'DEAD': 1.2, 'WIND': -0.75}},
            recorder_name='tip',
            assume_linear_elastic=True,
        )
        table = combined.table
        envelope = combined.envelope()

    Every explicitly named case (including a zero-factor term) must have
    succeeded. Omitted terms are zero. Case names are matched exactly, with
    no positional matching or implicit matching by a partial name.

    The caller must affirm that all source cases represent independent loads
    on the same *linear-elastic*, small-displacement model, with identical
    stiffness, boundary conditions, units, and undeformed reference state.
    This is not applicable to nonlinear/material-history or P-Delta analyses,
    accumulated/initial-condition-dependent loads, or combinations of modal,
    response spectrum, or transient responses. It does not check code
    requirements or prescribe load factors. The workflow manifests and
    recorder labels are checked for consistency; the topology fingerprint
    does not certify section/material stiffness or actual model linearity.

    Raises:
      ValueError: If the contract, factors, source analyses, provenance, or
        exact recorder label sets are invalid or incompatible.
      TypeError: If a factor is not real or a recorder is not a node recorder.
    """
    if assume_linear_elastic is not True:
        msg = (
            'Explicit confirmation of independent linear-elastic cases is required.'
        )
        raise ValueError(msg)
    if not isinstance(combinations, Mapping):
        msg = 'Combinations must map combination names to case-factor mappings.'
        raise TypeError(msg)
    factors = _factor_table(results, combinations)
    sources = [
        _read_source_response(results, name, recorder_name)
        for name in factors.columns
    ]
    reference = sources[0]
    columns = reference.row.index
    rows = []
    for name, source in zip(factors.columns, sources, strict=True):
        if source.model is not reference.model or source.basis != reference.basis:
            msg = f'Case {name!r} has incompatible model, units, support, or constraint provenance.'
            raise ValueError(msg)
        if source.response != reference.response:
            msg = f'Case {name!r} records a different response type.'
            raise ValueError(msg)
        if set(source.row.index) != set(columns):
            msg = f'Case {name!r} has incompatible recorder labels.'
            raise ValueError(msg)
        # Same unique labels, possibly different order. Never take an
        # intersection or assign values by position.
        rows.append(source.row.reindex(columns))

    table = combine_labeled_responses(
        factors, dict(zip(factors.columns, rows, strict=True))
    )
    return LinearStaticCombinationResults(
        table=table,
        factors=factors,
        recorder_name=recorder_name,
        response=reference.response,
        unit_system=reference.unit_system,
        source_manifests={
            name: results.cases[name].manifest_path for name in factors.columns
        },
    )


def combine_labeled_responses(
    factors: pd.DataFrame, responses: Mapping[str, pd.Series]
) -> pd.DataFrame:
    """Superpose validated response vectors with exactly the same unique labels.

    This arithmetic primitive does not establish model compatibility or
    linearity. Callers must validate source provenance and physical assumptions.
    Factors are rows of a validated user-defined combination matrix.

    Raises:
        ValueError: Factors, case names, unique labels or values are invalid.
    """
    if (
        factors.empty
        or not factors.index.is_unique
        or not factors.columns.is_unique
        or set(factors.columns) != set(responses)
        or not np.isfinite(factors.to_numpy(dtype=float)).all()
    ):
        msg = 'Invalid combination factors or source case labels.'
        raise ValueError(msg)
    columns = responses[factors.columns[0]].index
    if columns.empty or not columns.is_unique:
        msg = 'Source response labels must be nonempty and unique.'
        raise ValueError(msg)
    rows = []
    for name in factors.columns:
        row = responses[name]
        if (
            not row.index.is_unique
            or set(row.index) != set(columns)
            or list(row.index.names) != list(columns.names)
            or not np.isfinite(row.to_numpy(dtype=float)).all()
        ):
            msg = (
                f'Case {name!r} has incompatible or invalid response labels/values.'
            )
            raise ValueError(msg)
        rows.append(row.reindex(columns))
    case_values = pd.DataFrame(rows, index=factors.columns, columns=columns)
    with np.errstate(over='ignore', invalid='ignore'):
        table = factors.dot(case_values)
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        msg = 'Load combination produced nonfinite response values.'
        raise ValueError(msg)
    return table
