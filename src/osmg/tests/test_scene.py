"""Tests for backend-independent scene extraction and Figure3D integration."""

from __future__ import annotations

from itertools import pairwise

import pandas as pd
import plotly.graph_objects as go
import pytest

from osmg.creators.uid import UIDGenerator
from osmg.graphics.plotly import (
    DeformationConfiguration,
    Figure3D,
    Figure3DConfiguration,
)
from osmg.graphics.scene import extract_scene, plotly_traces
from osmg.model_objects.element import Bar, Element
from osmg.model_objects.node import Node
from osmg.model_objects.uniaxial_material import Elastic


class _TestChild(Element):
    """A solver-independent fixture with the same topology protocol."""

    render_edges: tuple[tuple[int, ...], ...] = ()
    render_faces: tuple[tuple[int, ...], ...] = ()


def _brick(uid: UIDGenerator, offset: float = 0.0) -> _TestChild:
    nodes = [
        Node(uid, (x + offset, y, z))
        for x, y, z in (
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        )
    ]
    element = _TestChild(uid, nodes)
    element.render_faces = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    )
    return element


def test_brick_and_batched_lines() -> None:
    uid = UIDGenerator()
    brick = _brick(uid)
    chain = [Node(uid, (float(i), 2.0, 0.0)) for i in range(1001)]
    lines = [_TestChild(uid, [a, b]) for a, b in pairwise(chain)]
    orphan = Node(uid, (0.0, 0.0, 2.0))
    scene = extract_scene([brick, *lines], nodes=[orphan])
    assert len(scene.positions) == 1010
    assert len(scene.edges) == 1012
    assert len(scene.triangles) == 12
    assert scene.node_ids[0] == orphan.uid
    assert scene.triangle_element_ids == (brick.uid,) * 12
    figure = go.Figure(plotly_traces(scene, show_nodes=True))
    assert len(figure.data) == 3
    assert figure.data[0].customdata[0] == brick.uid
    assert set(figure.data[1].customdata) == {brick.uid}
    assert len(figure.data[1].x) == 8
    assert figure.data[2].customdata[0] == orphan.uid


def test_unknown_hidden_and_explicit_topology() -> None:
    uid = UIDGenerator()
    nodes = [Node(uid, (0.0, 1.0)), Node(uid, (1.0, 1.0)), Node(uid, (2.0, 1.0))]
    unknown = _TestChild(uid, nodes)
    hidden = _TestChild(uid, nodes[:2])
    hidden.visibility.hidden_at_line_plots = True
    explicit = _TestChild(uid, nodes)
    explicit.render_edges = ((0, 2),)
    scene = extract_scene([unknown, hidden, explicit])
    assert scene.positions == ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0))
    assert scene.unsupported_element_ids == (unknown.uid,)
    assert scene.edges == ((0, 2),)
    assert scene.edge_element_ids == (explicit.uid,)
    explicit.render_edges = ((0, 3),)
    with pytest.raises(ValueError, match='invalid render topology'):
        extract_scene([explicit])


def test_2d_deformation_and_missing_results() -> None:
    uid = UIDGenerator()
    a = Node(uid, (1.0, 2.0))
    b = Node(uid, (2.0, 2.0))
    line = _TestChild(uid, [a, b])
    disp = {a.uid: (0.5, 1.0, 50.0), b.uid: (-0.5, 2.0, -20.0)}
    scene = extract_scene([line], displacements=disp, scale=2.0)
    assert scene.positions == ((2.0, 0.0, 4.0), (1.0, 0.0, 6.0))
    with pytest.raises(ValueError, match='Results not available'):
        extract_scene([line], displacements={a.uid: (0.0, 0.0)})


def test_legacy_figure_merges_bricks_and_deformation() -> None:
    uid = UIDGenerator()
    brick1, brick2 = _brick(uid), _brick(uid, 2.0)
    figure = Figure3D(Figure3DConfiguration())
    figure.add_elements([brick1])
    figure.add_elements([brick2])
    assert len(figure.data) == 2
    mesh = go.Figure(figure.data).data[1]
    assert max(mesh.i + mesh.j + mesh.k) == 15
    assert set(mesh.customdata) == {brick1.uid, brick2.uid}
    nodes = brick1.nodes + brick2.nodes
    columns = pd.MultiIndex.from_product([[n.uid for n in nodes], range(3)])
    data = pd.DataFrame([[0.0, 0.0, 1.0] * len(nodes)], columns=columns)
    cfg = DeformationConfiguration(10.0, 3, 3, data, 0)
    assert cfg.amplification_factor == pytest.approx(1.0)
    assert DeformationConfiguration(
        10.0, 3, 3, data, -1
    ).amplification_factor == pytest.approx(1.0)
    figure.add_elements([brick1, brick2], cfg)
    deformed = go.Figure(figure.data).data[3]
    assert max(deformed.z) == pytest.approx(2.0)
    with pytest.raises(ValueError, match='requested step'):
        DeformationConfiguration(10.0, 3, 3, data, 1, 1.0)


def test_optimized_bar_geometry() -> None:
    uid = UIDGenerator()
    a, b, c = (Node(uid, (float(i), 2.0)) for i in range(3))
    mat = Elastic(uid, 'steel', 29000.0)
    first = Bar(uid, [a, b], 'Linear', 1.0, mat)
    second = Bar(uid, [b, c], 'Linear', 1.0, mat)
    second.visibility.hidden_at_line_plots = True
    figure = Figure3D(Figure3DConfiguration(ndm=2))
    figure.add_elements([first, second])
    figure.add_elements([first])
    trace = go.Figure(figure.data).data[0]
    assert trace.customdata == (first.uid, first.uid, None) * 2
    assert trace.z == (2.0, 2.0, None) * 2
    assert trace.y == (0.0, 0.0, None) * 2


def test_generic_recorder_dofs_are_labelled() -> None:
    uid = UIDGenerator()
    a, b = (Node(uid, (float(i), 0.0)) for i in range(2))
    element = _TestChild(uid, [a, b])
    columns = pd.MultiIndex.from_product(
        [[a.uid, b.uid], [3, 2, 1]], names=['node', 'dof']
    )
    data = pd.DataFrame([[99.0, 1.0, 2.0] * 2], columns=columns)
    fig = Figure3D(Figure3DConfiguration(ndm=2))
    assert DeformationConfiguration(
        1.0, 2, 3, data, 0
    ).amplification_factor == pytest.approx(0.5 / 99.0)
    cfg = DeformationConfiguration(1.0, 2, 3, data, 0, 1.0)
    fig.add_elements([element], cfg)
    assert fig.data[0]['x'] == [2.0, 3.0, None]
    assert fig.data[0]['z'] == [1.0, 1.0, None]
    missing = data.drop(columns=1, level='dof')
    cfg = DeformationConfiguration(1.0, 2, 3, missing, 0, 1.0)
    with pytest.raises(ValueError, match='missing translational'):
        fig.add_elements([element], cfg)
