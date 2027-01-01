"""Backend-independent nodal geometry for lightweight model visualization.

This is a connectivity view, not a finite-element interpolation engine.
For specialized beam curvature, offsets and force diagrams, use Figure3D.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from osmg.model_objects.element import Element
    from osmg.model_objects.node import Node


_LINE_NODES = 2


@dataclass(frozen=True)
class Scene:
    """Nodal mesh with per-primitive element IDs and stable node IDs.

    Connectivity indexes positions (not node IDs). Positions are in XYZ
    view coordinates, including XZ for two-dimensional models.
    """

    node_ids: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]
    edges: tuple[tuple[int, int], ...]
    edge_element_ids: tuple[int, ...]
    triangles: tuple[tuple[int, int, int], ...]
    triangle_element_ids: tuple[int, ...]
    unsupported_element_ids: tuple[int, ...]


def _position(
    node: Node,
    displacements: Mapping[int, Sequence[float]] | None,
    scale: float,
) -> tuple[float, float, float]:
    coords = tuple(float(x) for x in node.coordinates)
    if len(coords) not in {2, 3}:
        msg = f'Node {node.uid}: expected 2 or 3 coordinates.'
        raise ValueError(msg)
    if displacements is not None:
        if node.uid not in displacements:
            msg = f'Results not available for node: {node.uid}.'
            raise ValueError(msg)
        values = displacements[node.uid]
        if len(values) < len(coords):
            msg = f'Node {node.uid}: missing translational displacement components.'
            raise ValueError(msg)
        coords = tuple(x + scale * float(values[i]) for i, x in enumerate(coords))
    if not all(isfinite(x) for x in coords):
        msg = f'Node {node.uid}: non-finite coordinates.'
        raise ValueError(msg)
    if len(coords) == _LINE_NODES:
        return coords[0], 0.0, coords[1]
    return coords[0], coords[1], coords[2]


def _indices(
    vertices: Iterable[int], count: int, minimum: int, element_id: int
) -> tuple[int, ...]:
    indices = tuple(vertices)
    if (
        len(indices) < minimum
        or len(set(indices)) != len(indices)
        or any(
            not isinstance(index, Integral) or index < 0 or index >= count
            for index in indices
        )
    ):
        msg = f'Element {element_id}: invalid render topology {indices}.'
        raise ValueError(msg)
    return indices


def _element_topology(
    element: Element, local_nodes: tuple[int, ...]
) -> tuple[list[tuple[int, int]], list[tuple[int, int, int]]]:
    faces = getattr(element, 'render_faces', None) or ()
    local_edges = getattr(element, 'render_edges', None) or ()
    if not local_edges and not faces and len(local_nodes) == _LINE_NODES:
        return [(local_nodes[0], local_nodes[1])], []
    triangles: list[tuple[int, int, int]] = []
    edges: list[tuple[int, int]] = []
    perimeter: dict[tuple[int, int], None] = {}
    for face in faces:
        indices = _indices(face, len(local_nodes), 3, element.uid)
        for index, start in enumerate(indices):
            end = indices[(index + 1) % len(indices)]
            perimeter[min(start, end), max(start, end)] = None
        anchor = local_nodes[indices[0]]
        triangles.extend(
            (anchor, local_nodes[indices[i]], local_nodes[indices[i + 1]])
            for i in range(1, len(indices) - 1)
        )
    if not local_edges:
        local_edges = perimeter
    for edge in local_edges:
        indices = _indices(edge, len(local_nodes), 2, element.uid)
        if len(indices) != _LINE_NODES:
            msg = f'Element {element.uid}: an edge requires exactly two nodes.'
            raise ValueError(msg)
        edges.append((local_nodes[indices[0]], local_nodes[indices[1]]))
    return edges, triangles


def extract_scene(
    elements: Iterable[Element],
    *,
    nodes: Iterable[Node] = (),
    displacements: Mapping[int, Sequence[float]] | None = None,
    scale: float = 1.0,
) -> Scene:
    """Extract render geometry from nodes and elements.

    Elements may specify local node-index pairs in `render_edges` and/or
    convex, ordered face polygons in `render_faces`. Concave faces must be
    triangulated by the caller. If edges are omitted, face perimeters are
    derived without triangulation diagonals. Only two-node elements default
    to a line; unknown multi-node topology is reported, never guessed.
    Hidden line-plot elements are omitted. Elements flagged as not defined
    in OpenSees may be intentional model-only construction geometry.
    Displacements are keyed by UID in model coordinates with rotations
    ignored. Missing translations are an error, not assumed zero.

    Raises:
        ValueError: If geometry or displacement data is invalid.
    """
    if not isfinite(scale):
        msg = 'Displacement scale must be finite.'
        raise ValueError(msg)
    node_indices: dict[int, int] = {}
    positions: list[tuple[float, float, float]] = []
    edges: list[tuple[int, int]] = []
    edge_ids: list[int] = []
    triangles: list[tuple[int, int, int]] = []
    triangle_ids: list[int] = []
    unsupported: list[int] = []

    def add_node(node: Node) -> int:
        if node.uid not in node_indices:
            node_indices[node.uid] = len(positions)
            positions.append(_position(node, displacements, scale))
        return node_indices[node.uid]

    for node in nodes:
        add_node(node)
    for element in elements:
        if element.visibility.hidden_at_line_plots:
            continue
        local_nodes = tuple(add_node(node) for node in element.nodes)
        element_edges, element_triangles = _element_topology(element, local_nodes)
        if not element_edges and not element_triangles:
            unsupported.append(element.uid)
        edges.extend(element_edges)
        edge_ids.extend([element.uid] * len(element_edges))
        triangles.extend(element_triangles)
        triangle_ids.extend([element.uid] * len(element_triangles))

    return Scene(
        tuple(node_indices),
        tuple(positions),
        tuple(edges),
        tuple(edge_ids),
        tuple(triangles),
        tuple(triangle_ids),
        tuple(unsupported),
    )


def plotly_traces(
    scene: Scene,
    *,
    name: str = 'Elements',
    opacity: float = 1.0,
    show_nodes: bool = False,
) -> list[dict[str, object]]:
    """Create one trace per primitive type, with IDs for picking.

    Mesh vertices are shared within each element, but not across elements,
    so a single vertex customdata identifies the correct owner for hover.
    """
    traces: list[dict[str, object]] = []
    if scene.edges:
        x: list[float | None] = []
        y: list[float | None] = []
        z: list[float | None] = []
        ids: list[int | None] = []
        for (i, j), uid in zip(scene.edges, scene.edge_element_ids, strict=True):
            pi, pj = scene.positions[i], scene.positions[j]
            x.extend((pi[0], pj[0], None))
            y.extend((pi[1], pj[1], None))
            z.extend((pi[2], pj[2], None))
            ids.extend((uid, uid, None))
        traces.append(
            {
                'name': name,
                'type': 'scatter3d',
                'mode': 'lines',
                'x': x,
                'y': y,
                'z': z,
                'customdata': ids,
                'hovertemplate': 'Element: %{customdata}<extra></extra>',
                'line': {'width': 4, 'color': '#0f24db'},
                'opacity': opacity,
            }
        )
    if scene.triangles:
        vertex_indices: dict[tuple[int, int], int] = {}
        vertices: list[tuple[float, float, float]] = []
        face_ids: list[int] = []
        i_list: list[int] = []
        j_list: list[int] = []
        k_list: list[int] = []
        for triangle, uid in zip(
            scene.triangles, scene.triangle_element_ids, strict=True
        ):
            mapped = []
            for index in triangle:
                key = (uid, index)
                if key not in vertex_indices:
                    vertex_indices[key] = len(vertices)
                    vertices.append(scene.positions[index])
                    face_ids.append(uid)
                mapped.append(vertex_indices[key])
            i_list.append(mapped[0])
            j_list.append(mapped[1])
            k_list.append(mapped[2])
        traces.append(
            {
                'name': name + ' surfaces',
                'type': 'mesh3d',
                'x': [v[0] for v in vertices],
                'y': [v[1] for v in vertices],
                'z': [v[2] for v in vertices],
                'i': i_list,
                'j': j_list,
                'k': k_list,
                'customdata': face_ids,
                'opacity': opacity * 0.55,
                'color': '#6398bb',
                'flatshading': True,
                'hovertemplate': 'Element: %{customdata}<extra></extra>',
                'showlegend': True,
            }
        )
    if show_nodes and scene.positions:
        traces.append(
            {
                'name': 'Nodes',
                'type': 'scatter3d',
                'mode': 'markers',
                'x': [p[0] for p in scene.positions],
                'y': [p[1] for p in scene.positions],
                'z': [p[2] for p in scene.positions],
                'customdata': list(scene.node_ids),
                'opacity': opacity,
                'marker': {'size': 3, 'color': '#7ac4b7'},
                'hovertemplate': 'Node: %{customdata}<extra></extra>',
            }
        )
    return traces
