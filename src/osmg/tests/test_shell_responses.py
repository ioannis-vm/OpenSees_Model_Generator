"""Analytical prescribed-displacement patches for native section resultants."""

from __future__ import annotations

from itertools import repeat
from typing import TYPE_CHECKING

import numpy as np
import pytest

from osmg.app.shell_responses import (
    SHELL_GAUSS_POINTS,
    shell_point_responses,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    'case',
    ['extension', 'shear', 'bend', 'twist', 'transverse', 'nonuniform'],
)
@pytest.mark.parametrize('rotated', [False, True])
def test_native_shell_section_recorders(
    tmp_path: Path, case: str, *, rotated: bool
) -> None:
    """Verify local components, point order and file recorder refresh ordering."""
    ops = pytest.importorskip('openseespy.opensees')
    ops.wipe()
    try:
        ops.model('basic', '-ndm', 3, '-ndf', 6)
        coords = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]

        # Rigidly rotate local x,y,z onto global y,z,x.
        def rotate(values: tuple[float, ...]) -> tuple[float, ...]:
            if rotated:
                return (values[2], values[0], values[1])
            return values

        for i, (x, y) in enumerate(coords, 1):
            ops.node(i, *rotate((x, y, 0.0)))
        e_mod, nu, thickness = 2000.0, 0.2, 0.3
        ops.section('ElasticMembranePlateSection', 1, e_mod, nu, thickness, 0.0)
        ops.element('ShellMITC4', 1, 1, 2, 3, 4, 1)
        ops.timeSeries('Linear', 1)
        ops.pattern('Plain', 1, 1)
        for i, (x, y) in enumerate(coords, 1):
            translations, rotations = {
                'extension': ((0.01 * x, 0.0, 0.0), (0.0, 0.0, 0.0)),
                'shear': ((0.01 * y, 0.01 * x, 0.0), (0.0, 0.0, 0.0)),
                'bend': ((0.0, 0.0, -0.005 * x**2), (0.0, 0.01 * x, 0.0)),
                'twist': ((0.0, 0.0, -0.01 * x * y), (-0.01 * x, 0.01 * y, 0.0)),
                'transverse': ((0.0, 0.0, 0.01 * x + 0.02 * y), (0.0, 0.0, 0.0)),
                'nonuniform': ((0.01 * x * y, 0.0, 0.0), (0.0, 0.0, 0.0)),
            }[case]
            for dof, value in enumerate(rotate(translations) + rotate(rotations), 1):
                ops.sp(i, dof, value)
        for response in ('forces', 'stresses', 'strains'):
            ops.recorder(
                'Element',
                '-file',
                str(tmp_path / response),
                '-precision',
                16,
                '-time',
                '-ele',
                1,
                response,
            )
        ops.constraints('Penalty', 1e14, 1e14)
        ops.numberer('Plain')
        ops.system('BandGeneral')
        ops.algorithm('Linear')
        ops.integrator('LoadControl', 1.0)
        ops.analysis('Static')
        assert ops.analyze(1) == 0
        ops.remove('recorders')
        resultants = np.loadtxt(tmp_path / 'stresses')[1:]
        deformations = np.loadtxt(tmp_path / 'strains')[1:]
    finally:
        ops.wipe()

    rows = shell_point_responses(resultants, deformations)
    assert [point['point'] for point in rows] == [1, 2, 3, 4]
    expected_deformations = {
        'extension': [0.01, 0, 0, 0, 0, 0, 0, 0],
        'shear': [0, 0, 0.02, 0, 0, 0, 0, 0],
        'bend': [0, 0, 0, -0.01, 0, 0, 0, 0],
        'twist': [0, 0, 0, 0, 0, -0.02, 0, 0],
        'transverse': [0, 0, 0, 0, 0, 0, 0.01, 0.02],
    }
    if case == 'nonuniform':
        expected = [
            [0.01 * (t + 1) / 2, 0, 0.01 * (s + 1), 0, 0, 0, 0, 0]
            for s, t in SHELL_GAUSS_POINTS
        ]
    else:
        expected = list(repeat(expected_deformations[case], 4))
    membrane = e_mod * thickness / (1 - nu**2)
    shear = e_mod * thickness / (2 * (1 + nu))
    bending = e_mod * thickness**3 / (12 * (1 - nu**2))
    for row, deformation in zip(rows, expected, strict=True):
        eps11, eps22, gamma12, k11, k22, twice_k12, gamma13, gamma23 = deformation
        resultant = [
            membrane * (eps11 + nu * eps22),
            membrane * (eps22 + nu * eps11),
            shear * gamma12,
            -bending * (k11 + nu * k22),
            -bending * (k22 + nu * k11),
            -bending * (1 - nu) * twice_k12 / 2,
            (5 / 6) * shear * gamma13,
            (5 / 6) * shear * gamma23,
        ]
        np.testing.assert_allclose(row['deformations'], deformation, atol=1e-10)
        np.testing.assert_allclose(row['resultants'], resultant, atol=1e-8)


@pytest.mark.parametrize(
    'bad', [[0.0] * 31, [0.0] * 33, [0.0] * 31 + [float('nan')]]
)
def test_shell_response_rejects_malformed_records(bad: list[float]) -> None:
    """Reject invalid lengths or nonfinite data before mapping native points."""
    with pytest.raises(ValueError, match='32 finite'):
        shell_point_responses(bad, [0.0] * 32)
    with pytest.raises(ValueError, match='32 finite'):
        shell_point_responses([0.0] * 32, bad)
