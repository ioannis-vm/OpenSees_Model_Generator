"""Decode native OpenSees stdBrick integration-point output without averaging."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence

BRICK_STRESS_COMPONENTS = (
    'sigma_xx',
    'sigma_yy',
    'sigma_zz',
    'tau_xy',
    'tau_yz',
    'tau_xz',
)
BRICK_STRAIN_COMPONENTS = (
    'eps_xx',
    'eps_yy',
    'eps_zz',
    'gamma_xy',
    'gamma_yz',
    'gamma_xz',
)
BRICK_POINT_COUNT = 8
BRICK_COMPONENT_COUNT = 6


class BrickPointResponse(TypedDict):
    """Stress and engineering strain vectors at one native integration point."""

    point: int
    stresses: list[float]
    strains: list[float]


def brick_point_responses(
    stresses: Sequence[float], strains: Sequence[float]
) -> list[BrickPointResponse]:
    """Decode native aggregate responses in one-based Gauss point order.

    Components use global Cartesian axes and engineering shear strains.
    See OpenSees v3.7.1 Brick.cpp, computeBasis, computeB, setResponse,
    and getResponse. No extrapolation or averaging is applied.

    Raises:
        ValueError: If either response has a wrong size or nonfinite values.
    """
    expected = BRICK_POINT_COUNT * BRICK_COMPONENT_COUNT
    for name, values in (('stresses', stresses), ('strains', strains)):
        if len(values) != expected or not all(
            math.isfinite(value) for value in values
        ):
            msg = f'Invalid stdBrick {name}: expected {expected} finite values.'
            raise ValueError(msg)

    return [
        {
            'point': i // BRICK_COMPONENT_COUNT + 1,
            'stresses': list(stresses[i : i + BRICK_COMPONENT_COUNT]),
            'strains': list(strains[i : i + BRICK_COMPONENT_COUNT]),
        }
        for i in range(0, expected, BRICK_COMPONENT_COUNT)
    ]
