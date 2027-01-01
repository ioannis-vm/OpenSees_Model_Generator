"""A two-node cantilever using the named builder (kN, m)."""  # ruff: ignore[implicit-namespace-package]

from tempfile import TemporaryDirectory

from osmg.analysis.solver import Analysis, AnalysisSettings
from osmg.preprocessing.builder import ModelBuilder


def main() -> None:
    """Build, solve, and verify an elastic cantilever."""
    frame = ModelBuilder('Cantilever', '2D Frame', units='kN, m, s')
    frame.node('Base', 0.0, 0.0)
    frame.node('Tip', 3.0, 0.0)
    frame.elastic_section('Section', e_mod=200e6, area=0.02, inertia=8e-5)
    frame.beam('Beam', 'Base', 'Tip', 'Section')
    frame.fix('Base')
    gravity = frame.static_case('Gravity')
    frame.nodal_load('Gravity', 'Tip', 0.0, -10.0, 0.0)

    # The builder exposes the ordinary OSMG model and load case.
    with TemporaryDirectory() as directory:
        analysis = Analysis(
            frame.model, AnalysisSettings(result_directory=directory)
        )
        analysis.run_static(gravity)
        displacement = analysis.recorders['default_node'].get_data()
        tip_y = displacement.iloc[-1][frame.nodes['Tip'].uid, 2]
        print(f'Tip y displacement: {tip_y * 1e3:.3f} mm')
        print('Expected: -5.625 mm')


if __name__ == '__main__':
    main()
