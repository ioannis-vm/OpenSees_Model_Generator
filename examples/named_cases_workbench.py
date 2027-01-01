"""Create, analyze and inspect two named static cases in consistent kN-m units."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from osmg.analysis.solver import AnalysisRegistry
from osmg.analysis.workflow import StaticCaseOptions
from osmg.preprocessing.builder import ModelBuilder
from osmg.workbench import export_workbench


def run_example(output: Path) -> Path:
    """Build a cantilever, verify two load cases and export wind displacements.

    Raises:
        RuntimeError: If the recorded results disagree with the closed-form solution.
    """
    frame = ModelBuilder('Named cantilever', '2D Frame', units='kN, m, s')
    frame.node('Base', 0.0, 0.0)
    tip = frame.node('Tip', 3.0, 0.0)
    frame.elastic_section('Section', e_mod=200e6, area=0.02, inertia=8e-5)
    frame.beam('Beam', 'Base', 'Tip', 'Section')
    frame.fix('Base')
    frame.static_case('DEAD')
    frame.nodal_load('DEAD', 'Tip', 0.0, -10.0, 0.0)
    frame.static_case('WIND')
    frame.nodal_load('WIND', 'Tip', 0.0, 5.0, 0.0)

    registry = AnalysisRegistry(frame.load_cases)
    results = registry.run_static_batch(
        {
            'DEAD': StaticCaseOptions(num_steps=1),
            'WIND': StaticCaseOptions(num_steps=4),
        },
        results_directory=output.parent / 'analyses',
        unit_system=frame.units,
    )
    final = results.final_table()
    expected = np.array([-0.005625, 0.0028125])
    if not np.allclose(final.loc[['DEAD', 'WIND'], (tip.uid, 2)], expected):
        msg = 'Recorded tip displacements do not match cantilever theory.'
        raise RuntimeError(msg)
    print('Final displacements (model units):')
    print(final)
    print('Governing case envelope:')
    print(results.envelope())
    viewer = export_workbench(
        frame.model,
        output,
        displacements=results.analyses['WIND'].recorders['default_node'].get_data(),
        length_unit='m',
        analysis_name='WIND · independent static case',
        deformation_scale=100,
        show_deformed=True,
    )
    print(f'Case manifests stored beneath {results.directory}')
    return viewer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(run_example(parser.parse_args().output))
