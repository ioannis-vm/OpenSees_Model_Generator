"""Validate offline-viewer payload, units and geometry against OSMG objects."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from osmg.core.model import Model2D
from osmg.core.osmg_collections import ComponentAssembly
from osmg.model_objects.element import GenericElement
from osmg.model_objects.node import Node
from osmg.workbench import export_workbench


def _fixture() -> tuple[Model2D, list[Node]]:
    model = Model2D('Example </script><script>alert(1)</script>', '2D Frame')
    nodes = [
        Node(model.uid_generator, p)
        for p in ((0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))
    ]
    component = ComponentAssembly(model.uid_generator, {'fixture'})
    for n in nodes:
        model.nodes.add(n)
        component.external_nodes.add(n)
    component.elements.add(
        GenericElement(
            model.uid_generator,
            nodes,
            'quad',
            render_faces=((0, 1, 2, 3),),
        )
    )
    component.elements.add(GenericElement(model.uid_generator, nodes, 'unknown'))
    model.components.add(component)
    return model, nodes


def _payload(path: Path) -> dict[str, object]:
    html = path.read_text(encoding='utf-8')
    match = re.search(
        r'<script type="application/json" id="model-data">(.*?)</script>', html
    )
    assert match
    assert '<script>' not in match.group(1)
    assert '__PLOTLY_JS__' not in html
    return json.loads(match.group(1))


def test_export_topology_and_displacements(tmp_path: Path) -> None:
    model, nodes = _fixture()
    # Known test values, not analysis output. Include a rotational DOF that
    # must not be interpreted as an out-of-plane translation.
    columns = pd.MultiIndex.from_tuples(
        [(n.uid, dof) for n in nodes for dof in (1, 2, 3)],
        names=('node', 'dof'),
    )
    records = pd.DataFrame(
        [[0.1, -0.2, 9.9] * 4, [0.2, pd.NA, 0.0] * 4],
        columns=columns,
        index=[0.5, 1.0],
    )
    path = export_workbench(
        model,
        tmp_path / 'workbench.html',
        displacements=records,
        length_unit='m',
        deformation_scale=10,
    )
    d = _payload(path)
    assert d['name'] == model.name
    assert d['lengthUnit'] == 'm'
    assert d['initialScale'] == 10
    scene = d['scene']
    assert scene['positions'][2] == [4.0, 0.0, 3.0]
    assert len(scene['triangles']) == 2
    assert len(scene['edges']) == 4
    assert len(scene['unsupported_element_ids']) == 1
    assert d['steps'][0]['vectors'][2] == [0.1, -0.2]
    assert d['steps'][0]['label'] == '0.5'
    assert d['steps'][1]['vectors'][2] == [0.2, None]


def test_sparse_results_and_model_only(tmp_path: Path) -> None:
    model, nodes = _fixture()
    columns = pd.MultiIndex.from_tuples([(nodes[0].uid, 1)])
    partial = pd.DataFrame([[0.0]], columns=columns)
    sparse = _payload(
        export_workbench(model, tmp_path / 'sparse.html', displacements=partial)
    )
    assert sparse['steps'][0]['vectors'][0] == [0.0, None]
    assert sparse['steps'][0]['vectors'][1] == [None, None]
    bare = _payload(export_workbench(model, tmp_path / 'bare.html'))
    assert bare['steps'] == []


def test_reject_invalid_input(tmp_path: Path) -> None:
    model, _ = _fixture()
    with pytest.raises(ValueError, match='columns'):
        export_workbench(
            model, tmp_path / 'bad.html', displacements=pd.DataFrame([[0.0]])
        )
    with pytest.raises(ValueError, match='nonnegative'):
        export_workbench(model, tmp_path / 'bad.html', deformation_scale=-1.0)
