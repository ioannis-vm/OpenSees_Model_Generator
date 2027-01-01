"""Regression tests for restored integrated beam columns."""

from pathlib import Path

import numpy as np
import pytest

from osmg.analysis.common import PointLoad
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model
from osmg.core.osmg_collections import BeamColumnAssembly, ComponentAssembly
from osmg.creators.component import BeamColumnCreator
from osmg.geometry.mesh import Mesh
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.model_objects.node import Node
from osmg.model_objects.section import ElasticSection, FiberSection


@pytest.mark.parametrize('dimensionality', ['2D Frame', '3D Frame'])
def test_elastic_disp_cantilever(tmp_path: Path, dimensionality: str) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    ndm = int(dimensionality[0])
    ndf = 3 if ndm == 2 else 6
    model = Model('Integrated cantilever', dimensionality)
    nodes = [
        Node(model.uid_generator, (x, *(0.0 for _ in range(ndm - 1))))
        for x in (0.0, 2.0)
    ]
    section = ElasticSection(
        model.uid_generator,
        'elastic',
        1000.0,
        2.0,
        0.25,
        0.5,
        400.0,
        0.1,
        0.0,
    )
    element = BeamColumnCreator(model, 'disp').define_beamcolumn(
        *nodes, np.zeros(ndm), np.zeros(ndm), 'Linear', section
    )
    component = BeamColumnAssembly(model.uid_generator, tags={'beam'})
    component.elements.add(element)
    for node in nodes:
        model.nodes.add(node)
        component.external_nodes.add(node)
    model.components.add(component)
    case = StaticLoadCase(model=model)
    case.fixed_supports[nodes[0].uid] = FixedSupport((True,) * ndf)
    load = np.zeros(ndf)
    load[ndm - 1] = 3.0
    case.load_registry.nodal_loads[nodes[1].uid] = PointLoad(tuple(load))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    analysis.run_static(case)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    react = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    assert np.isclose(disp[nodes[1].uid, ndm], 3.0 * 2.0**3 / (3.0 * 1000.0 * 0.5))
    assert np.isclose(react[nodes[0].uid, ndm], -3.0)
    forces = analysis.recorders['default_basic_force'].get_data()
    assert forces.shape == (1, 2 * ndf)
    assert forces.columns.names == ['element', 'station', 'dof']


def test_generic_nonlinear_aggregated_section(tmp_path: Path) -> None:
    """Native section integration yields the exact bilinear axial response."""
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model('Bilinear native beam', '2D Frame')
    nodes = [Node(model.uid_generator, (x, 0.0)) for x in (0.0, 1.0)]
    element = GenericElement(
        model.uid_generator,
        nodes,
        'dispBeamColumn',
        (1, 1),
        dependencies=(
            NativeDependency('uniaxialMaterial', 'Steel01', 1, (10.0, 1000.0, 0.1)),
            NativeDependency('uniaxialMaterial', 'Elastic', 2, (500.0,)),
            NativeDependency('section', 'Aggregator', 1, (1, 'P', 2, 'Mz')),
            NativeDependency('geomTransf', 'Linear', 1),
            NativeDependency('beamIntegration', 'Lobatto', 1, (1, 3)),
        ),
        required_ndm=2,
        required_ndf=3,
    )
    component = ComponentAssembly(model.uid_generator, tags={'native'})
    component.elements.add(element)
    for node in nodes:
        model.nodes.add(node)
        component.external_nodes.add(node)
    model.components.add(component)
    case = StaticLoadCase(model=model)
    case.fixed_supports[nodes[0].uid] = FixedSupport((True, True, True))
    case.fixed_supports[nodes[1].uid] = FixedSupport((False, True, True))
    case.load_registry.nodal_loads[nodes[1].uid] = PointLoad((15.0, 0.0, 0.0))
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    analysis.run_static(case, num_steps=5)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    react = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    assert np.isclose(disp[nodes[1].uid, 1], 10 / 1000 + 5 / 100)
    assert np.isclose(react[nodes[0].uid, 1], -15.0)


def test_fiber_section_assigns_uid() -> None:
    """Fiber and elastic sections must occupy the same section tag namespace."""
    model = Model('Sections', '3D Frame')
    mesh = Mesh([])
    fiber_section = FiberSection(
        model.uid_generator,
        'fiber',
        mesh,
        {},
        1.0,
        {},
        {},
        2,
        2,
    )
    elastic_section = ElasticSection(
        model.uid_generator,
        'elastic',
        1000.0,
        2.0,
        0.25,
        0.5,
        400.0,
        0.1,
        0.0,
    )
    assert fiber_section.uid != elastic_section.uid
