"""Native integration-point recorder schemas for supported continuum elements."""

from __future__ import annotations

from typing import TYPE_CHECKING

from osmg.analysis.recorders import ElementRecorder
from osmg.model_objects.element import GenericElement

if TYPE_CHECKING:
    from osmg.analysis.solver import AnalysisSettings
    from osmg.core.model import Model

# OpenSees 3.7.1 ShellMITC4 returns generalized section response vectors,
# not Cauchy stress. stdBrick returns global 3D material response vectors.
# Within each native response, components are consecutive by one-based
# integration-point index. The formulation-specific conventions and native
# regression patches are documented in docs/native-continuum-demands.md.
POINT_RECORDERS = {
    'shell_resultants': (
        'ShellMITC4',
        'stresses',
        4,
        ('N11', 'N22', 'N12', 'M11', 'M22', 'M12', 'Q13', 'Q23'),
    ),
    'shell_deformations': (
        'ShellMITC4',
        'strains',
        4,
        (
            'epsilon11',
            'epsilon22',
            'gamma12',
            'kappa11',
            'kappa22',
            '2kappa12',
            'gamma13',
            'gamma23',
        ),
    ),
    'brick_stresses': (
        'stdBrick',
        'stresses',
        8,
        ('sigmaXX', 'sigmaYY', 'sigmaZZ', 'tauXY', 'tauYZ', 'tauXZ'),
    ),
    'brick_strains': (
        'stdBrick',
        'strains',
        8,
        ('epsilonXX', 'epsilonYY', 'epsilonZZ', 'gammaXY', 'gammaYZ', 'gammaXZ'),
    ),
}


def native_point_recorders(
    model: Model, settings: AnalysisSettings
) -> dict[str, ElementRecorder]:
    """Define native point recorders for all active supported elements.

    Register only after a native global forces recorder for these elements.
    ShellMITC4 resisting-force evaluation refreshes the section response;
    a response read without it can otherwise report stale section state.

    Raises:
        ValueError: No active supported continuum elements exist.
    """
    active: dict[str, list[int]] = {}
    for component in model.components.values():
        if component.tags & settings.ignore_by_tag:
            continue
        for element in component.elements.values():
            if isinstance(element, GenericElement) and not (
                element.visibility.skip_opensees_definition
            ):
                active.setdefault(element.native_name, []).append(element.uid)
    recorders = {}
    for name, (native_type, response, count, components) in POINT_RECORDERS.items():
        uids = tuple(active.get(native_type, ()))
        if not uids:
            continue
        labels = tuple(
            f'point{point}_{label}'
            for point in range(1, count + 1)
            for label in components
        )
        recorders[name] = ElementRecorder(
            uid_generator=model.uid_generator,
            file_name=name,
            recorder_type='Element',
            elements=uids,
            element_arguments=(response,),
            number_of_significant_digits=12,
            output_time=True,
            response_components=dict.fromkeys(uids, labels),
        )
    if not recorders:
        msg = 'No supported continuum elements for native point responses.'
        raise ValueError(msg)
    return recorders
