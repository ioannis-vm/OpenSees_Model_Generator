"""OpenSees native shell validation with a wall membrane patch test."""

from pathlib import Path

import numpy as np
import pytest

from osmg.analysis.common import PointLoad
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.recorders import ElementRecorder
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model
from osmg.core.osmg_collections import ComponentAssembly
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.model_objects.node import Node


def test_native_shell_wall_membrane(tmp_path: Path) -> None:
    """A vertical shell panel has the axial stiffness E*t*width/length."""
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model('Shell wall membrane patch', '3D Frame')
    nodes = [
        Node(model.uid_generator, coordinates)
        for coordinates in (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 2.0),
            (0.0, 0.0, 2.0),
        )
    ]
    shell = GenericElement(
        model.uid_generator,
        nodes,
        'ShellMITC4',
        (1,),
        dependencies=(
            NativeDependency(
                'section',
                'ElasticMembranePlateSection',
                1,
                (2000.0, 0.0, 0.2, 0.0),
            ),
        ),
        required_ndm=3,
        required_ndf=6,
        render_faces=((0, 1, 2, 3),),
    )
    component = ComponentAssembly(model.uid_generator, tags={'wall'})
    component.elements.add(shell)
    for node in nodes:
        model.nodes.add(node)
        component.external_nodes.add(node)
    model.components.add(component)
    case = StaticLoadCase(model=model)
    for node in nodes:
        base = bool(np.isclose(node.coordinates[2], 0.0))
        # Restrain transverse translations and rotations; Poisson ratio zero
        # makes the in-plane extension independent of transverse restraint.
        case.fixed_supports[node.uid] = FixedSupport(
            (True, True, base, True, True, True)
        )
        if not base:
            case.load_registry.nodal_loads[node.uid] = PointLoad(
                (0.0, 0.0, 0.5, 0.0, 0.0, 0.0)
            )
    analysis = Analysis(model, AnalysisSettings(result_directory=str(tmp_path)))
    labels = tuple(
        f'node{position}_{dof}'
        for position in range(1, 5)
        for dof in ('fx', 'fy', 'fz', 'mx', 'my', 'mz')
    )
    recorder = ElementRecorder(
        uid_generator=model.uid_generator,
        file_name='shell_forces',
        recorder_type='Element',
        elements=(shell.uid,),
        element_arguments=('forces',),
        number_of_significant_digits=12,
        output_time=True,
        response_components={shell.uid: labels},
    )
    analysis.recorders['shell_forces'] = recorder
    analysis.run_static(case)
    disp = analysis.recorders['default_node'].get_data().iloc[-1]
    react = analysis.recorders['default_node_reaction'].get_data().iloc[-1]
    expected = 1.0 * 2.0 / (2000.0 * 1.0 * 0.2)
    assert np.allclose([disp[node.uid, 3] for node in nodes[2:]], expected)
    assert np.isclose(sum(react[node.uid, 3] for node in nodes[:2]), -1.0)
    forces = recorder.get_data().iloc[-1]
    assert np.allclose(
        [forces[shell.uid, f'node{i}_fz'] for i in (1, 2, 3, 4)],
        [-0.5, -0.5, 0.5, 0.5],
    )
    assert np.isclose(
        sum(forces[shell.uid, f'node{i}_fz'] for i in (1, 2, 3, 4)), 0.0
    )
