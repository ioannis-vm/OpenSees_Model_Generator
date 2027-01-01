"""Analytical native stdBrick stress and strain response checks."""

from __future__ import annotations

import itertools
import math

import pytest

from osmg.app.brick_responses import brick_point_responses

_COORDINATES = [
    (x, y, z)
    for z in (0.0, 3.0)
    for x, y in ((0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (0.0, 2.0))
]
_E = 2000.0
_G = _E / 2.0


@pytest.mark.parametrize('nonuniform', [False, True])
def test_native_brick_aggregate_response(*, nonuniform: bool) -> None:
    ops = pytest.importorskip('openseespy.opensees')
    # Prescribe an exactly representable displacement field. Keep one z
    # DOF free to give a nonempty system; Poisson ratio is zero and
    # its analytical displacement in the nonuniform field is zero.
    ops.wipe()
    try:
        ops.model('basic', '-ndm', 3, '-ndf', 3)
        for tag, point in enumerate(_COORDINATES, 1):
            ops.node(tag, *point)
        ops.nDMaterial('ElasticIsotropic', 1, _E, 0.0)
        ops.element('stdBrick', 1, *range(1, 9), 1)
        ops.timeSeries('Linear', 1)
        ops.pattern('Plain', 1, 1)
        for tag, (x, y, z) in enumerate(_COORDINATES, 1):
            displacements = (
                (0.001 * x * y + 0.002 * x * z, 0.0, 0.0)
                if nonuniform
                else (
                    0.001 * x + 0.004 * y + 0.006 * z,
                    0.002 * y + 0.005 * z,
                    0.003 * z,
                )
            )
            for dof, value in enumerate(displacements, 1):
                if tag == 8 and dof == 3:
                    # Tag 8: x=0, y=2, z=3. The analytical equivalent
                    # force of constant stress is the sum of outward
                    # face tractions times one fourth of each face area.
                    # For the nonuniform field, integrate tau_xz *
                    # dN8/dx = G * 0.002*x * (-y/2*z/3) over the brick.
                    ops.load(
                        tag,
                        0,
                        0,
                        -_G * 0.002 * 6 / 8
                        if nonuniform
                        else (
                            -_G * 0.006 * 2 * 3
                            + _G * 0.005 * 1 * 3
                            + _E * 0.003 * 1 * 2
                        )
                        / 4,
                    )
                else:
                    ops.sp(tag, dof, value)
        ops.constraints('Transformation')
        ops.numberer('RCM')
        ops.system('BandGeneral')
        ops.test('NormDispIncr', 1e-12, 10)
        ops.algorithm('Linear')
        ops.integrator('LoadControl', 1.0)
        ops.analysis('Static')
        assert ops.analyze(1) == 0
        points = brick_point_responses(
            ops.eleResponse(1, 'stresses'), ops.eleResponse(1, 'strains')
        )
        # Brick.cpp enumerates the natural coordinate loops i, j, k,
        # with k changing fastest. The nonuniform field varies in x/y/z,
        # verifying point order rather than just the vector length.
        coordinate = 1 / math.sqrt(3)
        for point, (r, s, t) in zip(
            points,
            itertools.product((-coordinate, coordinate), repeat=3),
            strict=True,
        ):
            expected = (
                [
                    0.001 * (s + 1) + 0.003 * (t + 1),
                    0,
                    0,
                    0.001 * (r + 1) / 2,
                    0,
                    0.002 * (r + 1) / 2,
                ]
                if nonuniform
                else [0.001, 0.002, 0.003, 0.004, 0.005, 0.006]
            )
            assert point['strains'] == pytest.approx(expected, abs=1e-12)
            stress = [
                e * modulus
                for e, modulus in zip(
                    expected, (_E, _E, _E, _G, _G, _G), strict=True
                )
            ]
            assert point['stresses'] == pytest.approx(stress, abs=1e-10)
            assert point['stresses'] == pytest.approx(
                ops.eleResponse(1, 'material', point['point'], 'stress')
            )
            assert point['strains'] == pytest.approx(
                ops.eleResponse(1, 'material', point['point'], 'strain')
            )
    finally:
        ops.wipe()


def test_brick_response_rejects_incomplete_and_nonfinite_vectors() -> None:
    with pytest.raises(ValueError, match='stresses'):
        brick_point_responses([0.0] * 47, [0.0] * 48)
    with pytest.raises(ValueError, match='strains'):
        brick_point_responses([0.0] * 48, [math.nan] * 48)
