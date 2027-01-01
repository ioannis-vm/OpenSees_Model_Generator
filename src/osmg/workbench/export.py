"""Export a model and recorder results to a standalone offline HTML viewer."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from plotly.offline import get_plotlyjs

from osmg.graphics.scene import extract_scene
from osmg.workbench.template import PAGE

if TYPE_CHECKING:
    from osmg.core.model import Model


def export_workbench(
    model: Model,
    path: str | Path,
    *,
    displacements: pd.DataFrame | None = None,
    length_unit: str = 'model length unit',
    analysis_name: str = 'Nodal displacements',
    deformation_scale: float = 1.0,
    show_deformed: bool = False,
) -> Path:
    """Write a read-only engineering viewer that works without a server.

    Displacements use NodeRecorder's (node UID, one-based DOF) columns.
    Each row is a recorded step; its index is displayed (not assumed to be
    physical time). Missing translations remain missing, not zero. Only
    nodes with complete results can be displaced; incomplete frames are
    available for inspection but their deformation overlay is disabled.
    Length unit labels are caller-supplied; values are not converted.

    Raises:
        ValueError: Invalid result column layout or deformation scale.
    """
    if not math.isfinite(deformation_scale) or deformation_scale < 0:
        msg = 'Deformation scale must be finite and nonnegative.'
        raise ValueError(msg)
    elements = [
        element
        for component in model.components.values()
        for element in component.elements.values()
    ]
    scene = extract_scene(elements, nodes=model.get_all_nodes().values())
    ndm = int(model.dimensionality[0])
    frames = []
    if displacements is not None:
        column_levels = 2
        if displacements.columns.nlevels != column_levels:
            msg = 'Displacements require (node UID, one-based DOF) columns.'
            raise ValueError(msg)
        if not displacements.columns.is_unique:
            msg = 'Duplicate displacement columns.'
            raise ValueError(msg)
        column_map = {column: i for i, column in enumerate(displacements.columns)}
        for label, row in zip(
            displacements.index,
            displacements.itertuples(index=False, name=None),
            strict=True,
        ):
            vectors = []
            for uid in scene.node_ids:
                vector = []
                for dof in range(1, ndm + 1):
                    pos = column_map.get((uid, dof))
                    value = (
                        float(row[pos])
                        if pos is not None and not pd.isna(row[pos])
                        else math.nan
                    )
                    vector.append(value if math.isfinite(value) else None)
                vectors.append(vector)
            frames.append({'label': str(label), 'vectors': vectors})
    payload = {
        'name': model.name,
        'dimensionality': model.dimensionality,
        'ndm': ndm,
        'lengthUnit': length_unit,
        'analysis': analysis_name,
        'initialScale': deformation_scale,
        'initialDeformed': show_deformed,
        'scene': asdict(scene),
        'elements': [
            {
                'id': element.uid,
                'type': getattr(element, 'native_name', type(element).__name__),
                'nodes': [node.uid for node in element.nodes],
            }
            for element in elements
        ],
        'steps': frames,
    }
    # Keep JSON inert inside its script element, even with user-defined names.
    data = json.dumps(payload, allow_nan=False).replace('<', '\\u003c')
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        PAGE.replace('__MODEL_DATA__', data, 1).replace(
            '__PLOTLY_JS__', get_plotlyjs(), 1
        ),
        encoding='utf-8',
    )
    return output
