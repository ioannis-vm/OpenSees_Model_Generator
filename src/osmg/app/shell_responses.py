"""Native ShellMITC4 section response mapping, without stress extrapolation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from collections.abc import Sequence


SHELL_RESULTANT_COMPONENTS = ('N11', 'N22', 'N12', 'M11', 'M22', 'M12', 'Q1', 'Q2')
SHELL_DEFORMATION_COMPONENTS = (
    'eps11',
    'eps22',
    'gamma12',
    'kappa11',
    'kappa22',
    '2*kappa12',
    'gamma13',
    'gamma23',
)
_A = 1.0 / math.sqrt(3.0)
SHELL_GAUSS_POINTS = ((-_A, -_A), (_A, -_A), (_A, _A), (-_A, _A))
_SHELL_COMPONENT_COUNT = len(SHELL_RESULTANT_COMPONENTS)


class ShellPointResponse(TypedDict):
    """One native section response in one-based integration-point order."""

    point: int
    resultants: list[float]
    deformations: list[float]


def shell_point_responses(
    resultants: Sequence[float], deformations: Sequence[float]
) -> list[ShellPointResponse]:
    """Map aggregate native recorder rows, after omitting any time column.

    OpenSees v3.7.1 ShellMITC4::getResponse returns all eight section
    components at each of four native integration points, in point order.
    Its "stresses" response means section resultants, not material stresses;
    its "strains" response means section deformations, including curvatures.

    See docs/shell-section-responses.md for axes, units and source links.

    Raises:
        ValueError: Either record has wrong size or contains nonfinite data.

    """
    expected = len(SHELL_GAUSS_POINTS) * _SHELL_COMPONENT_COUNT
    for values in (resultants, deformations):
        if len(values) != expected or not all(map(math.isfinite, values)):
            msg = f'ShellMITC4 section response requires {expected} finite values'
            raise ValueError(msg)
    return [
        {
            'point': index + 1,
            'resultants': [
                float(value)
                for value in resultants[
                    index * _SHELL_COMPONENT_COUNT : (index + 1)
                    * _SHELL_COMPONENT_COUNT
                ]
            ],
            'deformations': [
                float(value)
                for value in deformations[
                    index * _SHELL_COMPONENT_COUNT : (index + 1)
                    * _SHELL_COMPONENT_COUNT
                ]
            ],
        }
        for index in range(len(SHELL_GAUSS_POINTS))
    ]
