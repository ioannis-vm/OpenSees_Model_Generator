"""Headless native modal and SRSS workflow against analytical axial models."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError

from osmg.app.modal_workflow import (
    ModalRunRequest,
    RelativeRequest,
    run_modal_workflow,
)
from osmg.app.model_document import model_sha256
from osmg.app.project_store import diff_documents
from osmg.app.schemas import ModelInput

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def model() -> dict[str, Any]:
    return {
        'name': 'Three masses',
        'dimensionality': '2D Frame',
        'units': 'kN, m, s',
        'nodes': [{'name': f'N{i}', 'coordinates': [i, 0]} for i in range(4)],
        'sections': [{'name': 'S', 'e_mod': 100, 'area': 1, 'inertia': 1}],
        'beams': [
            {'name': f'B{i}', 'start': f'N{i - 1}', 'end': f'N{i}', 'section': 'S'}
            for i in range(1, 4)
        ],
        'supports': [
            {'node': f'N{i}', 'dofs': [i == 0, True, True]} for i in range(4)
        ],
        'mass_sources': [
            {
                'name': 'Explicit',
                'masses': [
                    {'node': f'N{i}', 'values': [2, 0, 0]} for i in range(1, 4)
                ],
            }
        ],
        'modal_cases': [
            {'name': 'Modes', 'mass_source': 'Explicit', 'num_modes': 2}
        ],
        'response_spectrum_cases': [
            {
                'name': 'RSX',
                'modal_case': 'Modes',
                'excitation_dof': 1,
                'periods': [0, 10],
                'accelerations': [4, 4],
            }
        ],
    }


def test_native_two_mode_srss(model: dict[str, Any], tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    validated = ModelInput.model_validate(model)
    source = ModalRunRequest(
        model=validated,
        kind='spectrum',
        case_name='RSX',
        relative=[RelativeRequest(node_i='N1', node_j='N2', dof=1)],
    )
    result = run_modal_workflow(source)
    assert result['model_sha256'] == model_sha256(validated)
    eigenvalues, modes = np.linalg.eigh(
        50.0 * np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 1]])
    )
    expected = modes[:, :2] * modes[:, :2].sum(axis=0) * 4.0 / eigenvalues[:2]
    for idx, mode in enumerate(result['modes']):
        assert mode['period'] == pytest.approx(2 * np.pi / np.sqrt(eigenvalues[idx]))
        assert mode['directions']['1']['effective_mass_fraction'] == pytest.approx(
            modes[:, idx].sum() ** 2 / 3
        )
    spectrum = result['spectrum']
    assert spectrum['method'] == 'SRSS'
    np.testing.assert_allclose(
        [spectrum['srss_displacements'][f'N{i}'][0] for i in range(1, 4)],
        np.linalg.norm(expected, axis=1),
    )
    assert spectrum['srss_relative_displacements'][0]['value'] == pytest.approx(
        np.linalg.norm(expected[1] - expected[0])
    )
    # CLI path returns clean JSON, and an independent native run gets its own ID.
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    process = subprocess.run(  # noqa: S603
        [
            sys.executable,
            '-m',
            'osmg.app.modal_workflow',
            str(path),
            '--modal',
            'Modes',
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    native = json.loads(process.stdout)
    assert native['kind'] == 'modal'
    assert native['run_id'] != result['run_id']
    assert native['model_sha256'] == result['model_sha256']
    assert native['modes'][0]['period'] == pytest.approx(
        result['modes'][0]['period']
    )
    assert 'spectrum' not in native


def test_model_only_revision_and_validation(model: dict[str, Any]) -> None:
    validated = ModelInput.model_validate(model)
    changed = deepcopy(model)
    changed['mass_sources'][0]['masses'][0]['values'][0] = 3
    diff = diff_documents(validated, changed)
    mass_change = diff['collections']['mass_sources']['changed']['Explicit'][
        'masses'
    ]
    assert set(mass_change['changed']) == {'N1'}
    assert mass_change['changed']['N1'] == {
        'before': [{'node': 'N1', 'values': [2.0, 0.0, 0.0]}],
        'after': [{'node': 'N1', 'values': [3.0, 0.0, 0.0]}],
    }
    assert model_sha256(validated) != model_sha256(changed)
    for field, value in [('mass_source', 'Missing'), ('num_modes', 0)]:
        invalid = deepcopy(model)
        invalid['modal_cases'][0][field] = value
        with pytest.raises(ValidationError):
            ModelInput.model_validate(invalid)
    for field, value in [
        ('excitation_dof', 3),
        ('periods', [2, 1]),
        ('accelerations', [-1, 2]),
        ('modal_case', 'Missing'),
    ]:
        invalid = deepcopy(model)
        invalid['response_spectrum_cases'][0][field] = value
        with pytest.raises(ValidationError):
            ModelInput.model_validate(invalid)
    invalid = deepcopy(model)
    invalid['mass_sources'][0]['masses'][0]['values'] = [-1, 0, 0]
    with pytest.raises(ValidationError):
        ModelInput.model_validate(invalid)


def test_run_rejects_unsupported_assumptions(model: dict[str, Any]) -> None:
    nonlinear = deepcopy(model)
    nonlinear['beams'][0]['transf_type'] = 'PDelta'
    with pytest.raises(ValueError, match='Linear transformations'):
        run_modal_workflow(
            ModalRunRequest(
                model=ModelInput.model_validate(nonlinear),
                kind='modal',
                case_name='Modes',
            )
        )
    restrained = deepcopy(model)
    restrained['mass_sources'][0]['masses'][0]['values'] = [2, 2, 0]
    with pytest.raises(ValueError, match='restrained DOFs'):
        run_modal_workflow(
            ModalRunRequest(
                model=ModelInput.model_validate(restrained),
                kind='modal',
                case_name='Modes',
            )
        )
    zero = deepcopy(model)
    zero['mass_sources'][0]['masses'] = []
    with pytest.raises(ValueError, match='positive free'):
        run_modal_workflow(
            ModalRunRequest(
                model=ModelInput.model_validate(zero),
                kind='modal',
                case_name='Modes',
            )
        )
    out_of_range = deepcopy(model)
    out_of_range['response_spectrum_cases'][0]['periods'] = [0, 0.001]
    with pytest.raises(RuntimeError, match='outside the supplied'):
        run_modal_workflow(
            ModalRunRequest(
                model=ModelInput.model_validate(out_of_range),
                kind='spectrum',
                case_name='RSX',
            )
        )
