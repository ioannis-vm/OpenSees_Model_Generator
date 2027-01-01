"""Reproducible two-brick cantilever demo with actual OpenSees results.

Run python -m osmg.workbench.demo path/to/brick.html
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from osmg.analysis.common import PointLoad
from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.supports import FixedSupport
from osmg.core.model import Model3D
from osmg.core.osmg_collections import ComponentAssembly
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.model_objects.node import Node
from osmg.workbench import export_workbench


def run_demo(path: Path) -> Path:
    """Solve two stacked elastic bricks, then open their results in the viewer.

    Raises:
        RuntimeError: Recorded results fail the elastic scaling or equilibrium check.
    """
    from osmg.analysis.solver import Analysis, AnalysisSettings  # noqa: PLC0415

    model = Model3D('Elastic solid cantilever · two bricks', '3D Truss')
    nodes = [
        Node(model.uid_generator, (x, y, z))
        for z in (0.0, 1.0, 2.0)
        for x, y in ((0.0, 0.0), (0.7, 0.0), (0.7, 0.7), (0.0, 0.7))
    ]
    for node in nodes:
        model.nodes.add(node)
    component = ComponentAssembly(model.uid_generator, {'solid'})
    for node in nodes:
        component.external_nodes.add(node)
    model.components.add(component)
    faces = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    )
    material = NativeDependency('nDMaterial', 'ElasticIsotropic', 1, (30e9, 0.2))
    for index in (0, 4):
        component.elements.add(
            GenericElement(
                model.uid_generator,
                nodes[index : index + 8],
                'stdBrick',
                (1,),
                dependencies=(material,),
                render_faces=faces,
            )
        )
    load_case = StaticLoadCase(model=model)
    for node in nodes[:4]:
        load_case.fixed_supports[node.uid] = FixedSupport((True, True, True))
    for node in nodes[-4:]:
        load_case.load_registry.nodal_loads[node.uid] = PointLoad((1e5, 0.0, 0.0))

    # The complete workflow uses OSMG's model definition, native dependencies,
    # supports, loads, solver, and default node/reaction recorders.
    num_steps = 4
    with TemporaryDirectory(prefix='osmg-workbench-') as directory:
        analysis = Analysis(model, AnalysisSettings(result_directory=directory))
        analysis.run_static(load_case, num_steps=num_steps)
        displacements = analysis.recorders['default_node'].get_data()
        reactions = analysis.recorders['default_node_reaction'].get_data()

    # Validate the captured results before displaying the demo. The model is
    # linear elastic and the total applied load is 400 kN in X. The support
    # reactions must balance, and displacements must scale with load factor.
    values = displacements.to_numpy()
    if (
        len(values) != num_steps
        or not np.allclose(
            values,
            values[-1] * np.arange(1, num_steps + 1)[:, None] / num_steps,
            rtol=2e-5,
            atol=1e-10,
        )
        or not np.allclose(displacements[[n.uid for n in nodes[:4]]], 0.0)
        or not np.isclose(
            sum(reactions.iloc[-1][n.uid, 1] for n in nodes[:4]), -4e5, rtol=2e-5
        )
    ):
        msg = 'Demo results did not satisfy elastic scaling and support equilibrium.'
        raise RuntimeError(msg)
    return export_workbench(
        model,
        path,
        displacements=displacements,
        length_unit='m',
        analysis_name='Static lateral load · 400 kN at full load',
        deformation_scale=300,
        show_deformed=True,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    args = parser.parse_args()
    print(run_demo(args.path))
