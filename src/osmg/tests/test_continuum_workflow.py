"""The direct recording option and bounded output contract."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from pydantic import ValidationError

from osmg.app.case_batch_cli import _validate_batch_size
from osmg.app.native_mesh import NativeMeshRequest, create_native_mesh
from osmg.app.schemas import AnalyzeRequest
from osmg.tests.test_app_native_elements import _patch
from osmg.tests.test_native_mesh import _request

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_native_point_only_static_workflow(kind: str, tmp_path: Path) -> None:
    """Point recording opts into the ordered force refresh without node recorders."""
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import (  # noqa: PLC0415
        AnalysisRegistry,
        AnalysisSettings,
    )
    from osmg.analysis.workflow import StaticCaseOptions  # noqa: PLC0415
    from osmg.app.worker import _build  # noqa: PLC0415

    request = AnalyzeRequest.model_validate(_patch(kind))
    builder = _build(request)
    options = StaticCaseOptions(
        num_steps=2,
        settings=AnalysisSettings(disable_default_recorders=True),
        record_element_point_responses=True,
    )
    batch = AnalysisRegistry(builder.load_cases).run_static_batch(
        {'Axial': options}, results_directory=tmp_path / 'case'
    )
    outcome = batch.cases['Axial']
    assert outcome.analysis is not None
    quantity, deformation, count, width, component = (
        ('shell_resultants', 'shell_deformations', 4, 8, 'N22')
        if kind == 'shell'
        else ('brick_stresses', 'brick_strains', 8, 6, 'sigmaZZ')
    )
    recorders = outcome.analysis.recorders
    assert list(recorders) == ['element_nodal_actions', quantity, deformation]
    actual = recorders[quantity].get_data()
    assert actual.shape == (2, count * width)
    expected = np.stack([np.full(count, 0.5), np.ones(count)])
    labels = [f'point{i}_{component}' for i in range(1, count + 1)]
    uid = next(iter(builder.members['Panel'].elements))
    np.testing.assert_allclose(actual[uid][labels].to_numpy(), expected)
    manifest = json.loads(outcome.manifest_path.read_text(encoding='utf-8'))
    assert manifest['analysis_settings']['record_element_nodal_actions'] is True
    assert manifest['analysis_settings']['record_element_point_responses'] is True
    assert manifest['recorders'][quantity]['element_arguments'] == ['stresses']


def test_continuum_output_limit() -> None:
    """Validate the native scalar response budget before any solver is launched."""
    raw = _request('brick')
    raw['mesh']['subdivisions'] = [8, 8, 4]
    generated = create_native_mesh(NativeMeshRequest.model_validate(raw)).model
    model = generated.model_dump(mode='json')
    model['supports'] = [{'node': generated.nodes[0].name, 'dofs': [True] * 3}]
    model['cases'] = [{'name': 'Axial', 'loads': []}]
    request = {**model, 'case_name': 'Axial', 'steps': 48}
    assert len(AnalyzeRequest.model_validate(request).bricks) == 256
    with pytest.raises(ValidationError, match='continuum integration-point values'):
        AnalyzeRequest.model_validate({**request, 'steps': 49})
    _validate_batch_size(model, 97)
    with pytest.raises(ValueError, match='continuum point values'):
        _validate_batch_size(model, 98)
