"""Conservative geometric validation for native shell and brick models."""

import numpy as np


def validate_shell(points: list[list[float]]) -> None:
    """Require a nondegenerate, planar convex quadrilateral in boundary order.

    Raises:
        ValueError: Invalid shell geometry.
    """
    coords = np.asarray(points, dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        local = coords - coords[0]
    scale = np.max(np.abs(local))
    if not np.isfinite(scale) or scale <= 0:
        msg = 'Shell geometry must have a finite positive span.'
        raise ValueError(msg)
    local /= scale
    edges = np.roll(local, -1, axis=0) - local
    crosses = np.cross(edges, np.roll(edges, -1, axis=0))
    normal = crosses[0]
    norm = np.linalg.norm(normal)
    tolerance = 1e-10
    if norm <= tolerance:
        msg = 'Shell must be a nondegenerate convex quadrilateral.'
        raise ValueError(msg)
    normal /= norm
    if np.any(np.abs(local @ normal) > tolerance) or np.any(
        crosses @ normal <= tolerance
    ):
        msg = (
            'Shell nodes must form a planar convex quadrilateral in boundary order.'
        )
        raise ValueError(msg)


def validate_brick(points: list[list[float]]) -> None:
    """Require an axis-aligned rectangular brick with positive right-handed order.

    Raises:
        ValueError: Invalid brick geometry.
    """
    x, y, z = points[0]
    x2, y2, z2 = points[6]
    spans = np.asarray([x2 - x, y2 - y, z2 - z])
    if not np.isfinite(spans).all() or np.any(spans <= 0):
        msg = 'Brick requires positive finite axis-aligned spans.'
        raise ValueError(msg)
    expected = [
        [x, y, z],
        [x2, y, z],
        [x2, y2, z],
        [x, y2, z],
        [x, y, z2],
        [x2, y, z2],
        [x2, y2, z2],
        [x, y2, z2],
    ]
    if points != expected:
        msg = 'Brick nodes must be ordered lower face (+X,+Y,-X), then upper face in the same order.'
        raise ValueError(msg)
