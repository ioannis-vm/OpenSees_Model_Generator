"""Defines Analysis objects."""

from __future__ import annotations

import logging
import platform
import socket
import sys
from dataclasses import dataclass, field
from itertools import pairwise, product
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from tqdm import tqdm

from osmg.analysis.load_case import HasLoads, ModalLoadCase, StaticLoadCase
from osmg.analysis.recorders import ElementRecorder, NodeRecorder
from osmg.core.common import (
    NDF,
    NDM,
    SIX_DOF,
    THREE_DIMENSIONAL,
    THREE_DOF,
    TWO_DIMENSIONAL,
)
from osmg.core.model import Model
from osmg.core.osmg_collections import BarAssembly, BeamColumnAssembly
from osmg.model_objects.element import (
    Bar,
    BeamColumnElement,
    DispBeamColumn,
    ElasticBeamColumn,
    GenericElement,
    LeadRubberX,
    NativeDependency,
    TripleFrictionPendulum,
    TwoNodeLink,
    ZeroLength,
)
from osmg.model_objects.section import ElasticSection
from osmg.model_objects.uniaxial_material import Elastic

try:
    import opensees.openseespy as ops
except (ImportError, ModuleNotFoundError):
    import openseespy.opensees as ops

if TYPE_CHECKING:
    from osmg.analysis.common import UDL, PointLoad, PointMass
    from osmg.analysis.load_case import LoadCaseRegistry
    from osmg.analysis.recorders import Recorder
    from osmg.analysis.supports import ElasticSupport, FixedSupport
    from osmg.analysis.workflow import (
        NodeResultRequest,
        StaticAnalysisResults,
        StaticCaseOptions,
    )
    from osmg.core.osmg_collections import ComponentAssembly
    from osmg.model_objects.friction_model import FrictionModel
    from osmg.model_objects.uniaxial_material import UniaxialMaterial


@dataclass()
class AnalysisSettings:
    """Analysis settings object."""

    result_directory: str | None = field(default=None)
    log_file_name: str = field(default='log.txt')
    log_level: int = field(default=logging.DEBUG)
    solver: str = field(default='UmfPack')
    restrict_dof: tuple[bool, ...] | None = field(default=None)
    disable_default_recorders: bool = field(default=False)
    constraints: tuple[str] = ('Transformation',)
    numberer: Literal['RCM'] = 'RCM'
    system: Literal['Umfpack'] = 'Umfpack'
    ignore_by_tag: set[str] = field(default_factory=set)


@dataclass()
class TransientDriftCheckSetup:
    """Transient analysis drift check setup."""

    node_uids: list[int]
    drift_limit: float
    elevation_dof: int = field(default=3)


@dataclass(repr=False)  # noqa: PLR0904
class Analysis:
    """Parent analysis class."""

    model: Model = field(default_factory=Model)
    settings: AnalysisSettings = field(default_factory=AnalysisSettings)
    _logger: logging.Logger = field(init=False)
    recorders: dict[str, Recorder] = field(default_factory=dict)
    _defined_materials: list[int] = field(default_factory=list)
    _defined_friction_models: list[int] = field(default_factory=list)
    _native_uniaxial_tags: set[int] = field(default_factory=set, init=False)
    _basic_force_cache: dict = field(default_factory=dict, init=False)
    _time_series_tags: list = field(default_factory=list)
    _yielded_elements: list = field(default_factory=list)

    def initialize_logger(self) -> None:
        """
        Initialize the logger of the analysis.

        Analysis objects are instantiated with a default configuration
        to make it possible for each load case to initialize a
        corresponding analysis. Their configuration needs to be
        updated before running. Part of that is to set the log file
        path.

        Raises:
          ValueError: If the log file path is still None.
        """
        if (
            self.settings.log_file_name is None
            or self.settings.result_directory is None
        ):
            msg = 'Analysis log file is required.'
            raise ValueError(msg)
        logging.basicConfig(
            filename=(
                Path(self.settings.result_directory) / self.settings.log_file_name
            ),
            filemode='w',
            format='%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%m/%d/%Y %I:%M:%S %p',
            force=True,
        )
        self._logger: logging.Logger = logging.getLogger('OpenSees_Model_Generator')
        self._logger.setLevel(self.settings.log_level)

        # Log system info
        self._logger.info('Analysis initialized.')
        os_system = platform.system()
        self._logger.info(f'Platform: {os_system}.')
        if os_system == 'Linux':
            self._logger.info(f'Hostname: {socket.gethostname()}.')
        self._logger.info(f'Python Version: {sys.version}.')

    def log(
        self,
        msg: str,
        level: Literal['debug', 'info', 'warning', 'error', 'critical'] = 'info',
    ) -> None:
        """
        Add a message to the log file.

        Raises:
          ValueError: If an invalid logging level is specified.
        """
        if level == 'info':
            self._logger.info(msg)
        elif level == 'debug':
            self._logger.debug(msg)
        elif level == 'warning':
            self._logger.warning(msg)
        elif level == 'error':
            self._logger.error(msg)
        elif level == 'critical':
            self._logger.critical(msg)
        else:
            msg = f'Invalid logging level: {level}'
            raise ValueError(msg)

    def opensees_instantiate(self) -> None:
        """Instantiate the model in OpenSees."""
        ops.wipe()
        self._defined_materials.clear()
        self._defined_friction_models.clear()
        self._native_uniaxial_tags.clear()
        self._time_series_tags.clear()
        ops.model(
            'basic',
            '-ndm',
            NDM[self.model.dimensionality],
            '-ndf',
            NDF[self.model.dimensionality],
        )

    def opensees_define_material(self, material: UniaxialMaterial) -> None:
        """Recursively define materials with predecessors."""
        if material.uid not in self._defined_materials:
            while (
                hasattr(material, 'predecessor')
                and material.predecessor.uid not in self._defined_materials
            ):
                self.opensees_define_material(material.predecessor)
            ops.uniaxialMaterial(*material.ops_args())
            self._defined_materials.append(material.uid)

    def opensees_define_friction_model(self, friction_model: FrictionModel) -> None:
        """Define friction models."""
        if friction_model.uid not in self._defined_friction_models:
            ops.frictionModel(*friction_model.ops_args())
            self._defined_friction_models.append(friction_model.uid)

    def opensees_define_nodes(self) -> None:
        """Define the nodes of the model in OpenSees."""
        for uid, node in self.model.get_all_nodes(
            self.settings.ignore_by_tag
        ).items():
            ops.node(uid, *node.coordinates)

    def opensees_define_elements(self) -> None:  # noqa: C901
        """Define elements.

        Raises:
            TypeError: If an unsupported element type is present.
        """
        elastic_beamcolumn_elements: list[ElasticBeamColumn] = []
        disp_beamcolumn_elements: list[DispBeamColumn] = []
        bar_elements: list[Bar] = []
        two_node_link_elements: list[TwoNodeLink] = []
        zerolength_elements: list[ZeroLength] = []
        lead_rubber_x_elements: list[LeadRubberX] = []
        triple_friction_pendulum_elements: list[TripleFrictionPendulum] = []
        generic_elements: list[GenericElement] = []
        unsupported_element_types: list[str] = []

        # Note: Materials are defined on an as-needed basis.  We keep
        # track of defined materials in `self._defined_materials` to
        # avoid trying to define the same material twice. After
        # elements are defined, we clear that list, to start with an
        # empty list in subsequent model definitions.

        components = self.model.components.values()
        for component in components:
            if component.tags & self.settings.ignore_by_tag:
                continue
            elements = component.elements
            for element in elements.values():
                if isinstance(element, ElasticBeamColumn):
                    elastic_beamcolumn_elements.append(element)
                elif isinstance(element, DispBeamColumn):
                    disp_beamcolumn_elements.append(element)
                elif isinstance(element, Bar):
                    bar_elements.append(element)
                elif isinstance(element, TwoNodeLink):
                    two_node_link_elements.append(element)
                elif isinstance(element, ZeroLength):
                    zerolength_elements.append(element)
                elif isinstance(element, LeadRubberX):
                    lead_rubber_x_elements.append(element)
                elif isinstance(element, TripleFrictionPendulum):
                    triple_friction_pendulum_elements.append(element)
                elif isinstance(element, GenericElement):
                    generic_elements.append(element)
                else:
                    unsupported_element_types.append(element.__class__.__name__)

        if unsupported_element_types:
            msg = f'Unsupported element types: {sorted(set(unsupported_element_types))}'
            raise TypeError(msg)

        self.opensees_define_elastic_beamcolumn_elements(elastic_beamcolumn_elements)
        self.opensees_define_disp_beamcolumn_elements(disp_beamcolumn_elements)
        self.opensees_define_bar_elements(bar_elements)
        self.opensees_define_two_node_link_elements(two_node_link_elements)
        self.opensees_define_zerolength_elements(zerolength_elements)
        self.opensees_define_lead_rubber_x_elements(lead_rubber_x_elements)
        self.opensees_define_triple_friction_pendulum_elements(
            triple_friction_pendulum_elements
        )

        self.opensees_define_generic_elements(generic_elements)

        # clear defined materials
        self._defined_materials = []
        self._defined_friction_models = []

    def opensees_define_generic_elements(
        self, elements: list[GenericElement]
    ) -> None:
        """Define native dependencies once, then elements with explicit error context.

        Raises:
            ValueError: If connectivity, definitions or native construction fail.
        """
        nodes = self.model.get_all_nodes(self.settings.ignore_by_tag)
        dependencies: dict[tuple[str, int], NativeDependency] = {}
        active = [e for e in elements if not e.visibility.skip_opensees_definition]
        for element in active:
            element.validate_domain(
                NDM[self.model.dimensionality], NDF[self.model.dimensionality]
            )
            if any(nodes.get(node.uid) is not node for node in element.nodes):
                msg = f'{element.native_name} element {element.uid} has an unregistered node.'
                raise ValueError(msg)
            for dependency in element.dependencies:
                key = (dependency.command, dependency.tag)
                if key in dependencies and dependencies[key] != dependency:
                    msg = f'Conflicting native dependency definitions for {key}.'
                    raise ValueError(msg)
                dependencies[key] = dependency

        # Domain definitions are emitted in declared encounter order. Repeated
        # identical dependencies are intentionally shared by connected elements.
        for dependency in dependencies.values():
            try:
                getattr(ops, dependency.command)(*dependency.ops_args())
                if dependency.command == 'uniaxialMaterial':
                    self._native_uniaxial_tags.add(dependency.tag)
            except Exception as exc:
                msg = (
                    f'Failed defining {dependency.command} '
                    f'{dependency.native_name} tag {dependency.tag}.'
                )
                raise ValueError(msg) from exc
        for element in active:
            try:
                ops.element(*element.ops_args())
            except Exception as exc:
                msg = f'Failed defining {element.native_name} element {element.uid}.'
                raise ValueError(msg) from exc

    def opensees_define_lead_rubber_x_elements(
        self, elements: list[LeadRubberX]
    ) -> None:
        """
        Define LeadRubberX elements.

        Raises:
          ValueError: If the analysis is not 3D.
        """
        if not elements:
            return
        ndm = NDM[self.model.dimensionality]
        ndf = NDF[self.model.dimensionality]
        if not (ndm == THREE_DOF and ndf == SIX_DOF):
            msg = 'LeadRubberX elements only work with ndm=3 and ndf=6.'
            raise ValueError(msg)
        for element in elements:
            ops.element(*element.ops_args())

    def opensees_define_triple_friction_pendulum_elements(
        self, elements: list[TripleFrictionPendulum]
    ) -> None:
        """
        Define TripleFrictionPendulum elements.

        Raises:
          ValueError: If the analysis is not 3D.
        """
        if not elements:
            return
        ndm = NDM[self.model.dimensionality]
        ndf = NDF[self.model.dimensionality]
        if not (ndm == THREE_DOF and ndf == SIX_DOF):
            msg = 'LeadRubberX elements only work with ndm=3 and ndf=6.'
            raise ValueError(msg)
        for element in elements:
            for friction_model in (
                element.friction_model_1,
                element.friction_model_2,
                element.friction_model_3,
            ):
                self.opensees_define_friction_model(friction_model)
            for material in (
                element.vertical_material,
                element.rot_z_material,
                element.rot_x_material,
                element.rot_y_material,
            ):
                self.opensees_define_material(material)
            ops.element(*element.ops_args())

    def opensees_define_elastic_beamcolumn_elements(
        self, elements: list[ElasticBeamColumn]
    ) -> None:
        """
        Define elastic beamcolumn elements.

        Raises:
          TypeError: If the model type is invalid.
        """
        for element in elements:
            if element.visibility.skip_opensees_definition:
                continue
            ops.geomTransf(*element.geomtransf.ops_args())
            if self.model.dimensionality == '2D Frame':
                ops.element(*element.ops_args_2d())
            elif self.model.dimensionality == '3D Frame':
                ops.element(*element.ops_args())
            else:
                msg = f'Invalid model dimensionality: `{self.model.dimensionality}`.'
                raise TypeError(msg)

    def opensees_define_disp_beamcolumn_elements(  # noqa: C901
        self, elements: list[DispBeamColumn]
    ) -> None:
        """Define displacement-based elements with supported elastic sections.

        Raises:
            ValueError: Unsupported domain or conflicting integration/section.
            NotImplementedError: Fiber/nonlinear typed sections are not implemented.
        """
        if not elements:
            return
        if self.model.dimensionality not in {'2D Frame', '3D Frame'}:
            msg = 'DispBeamColumn requires a 2D or 3D frame model.'
            raise ValueError(msg)
        defined_sections: dict[int, ElasticSection] = {}
        defined_integrations: set[int] = set()
        defined_transforms: set[int] = set()
        for element in elements:
            if element.visibility.skip_opensees_definition:
                continue
            section = element.section
            if not isinstance(section, ElasticSection):
                msg = 'DispBeamColumn currently supports ElasticSection only; use GenericElement for native nonlinear sections.'
                raise NotImplementedError(msg)
            if element.integration.parent_section is not section:
                msg = 'Beam integration section must match DispBeamColumn.section.'
                raise ValueError(msg)
            if (
                section.uid in defined_sections
                and defined_sections[section.uid] is not section
            ):
                msg = f'Conflicting frame sections for tag {section.uid}.'
                raise ValueError(msg)
            if section.uid not in defined_sections:
                if self.model.dimensionality == '2D Frame':
                    ops.section(
                        'Elastic',
                        section.uid,
                        section.e_mod,
                        section.area,
                        section.i_x,
                    )
                else:
                    ops.section(
                        'Elastic',
                        section.uid,
                        section.e_mod,
                        section.area,
                        section.i_x,
                        section.i_y,
                        section.g_mod,
                        section.j_mod,
                    )
                defined_sections[section.uid] = section
            if element.geomtransf.uid not in defined_transforms:
                ops.geomTransf(*element.geomtransf.ops_args())
                defined_transforms.add(element.geomtransf.uid)
            if element.integration.uid not in defined_integrations:
                ops.beamIntegration(*element.integration.ops_args())
                defined_integrations.add(element.integration.uid)
            ops.element(*element.ops_args())

    def opensees_define_bar_elements(self, elements: list[Bar]) -> None:
        """Define bar elements."""
        for element in elements:
            self.opensees_define_material(element.material)
            ops.element(*element.ops_args())

    def opensees_define_two_node_link_elements(
        self, elements: list[TwoNodeLink]
    ) -> None:
        """Define TwoNodeLink elements."""
        for element in elements:
            for material in element.materials:
                self.opensees_define_material(material)
            ops.element(*element.ops_args())

    def opensees_define_zerolength_elements(
        self, elements: list[ZeroLength]
    ) -> None:
        """Define Zerolength elements."""
        for element in elements:
            for material in element.materials:
                self.opensees_define_material(material)
            ops.element(*element.ops_args())

    def opensees_define_node_restraints(
        self,
        fixed_supports: dict[int, FixedSupport],
        elastic_supports: dict[int, ElasticSupport],
    ) -> None:
        """Define node restraints."""
        ndf = NDF[self.model.dimensionality]

        for uid, support in fixed_supports.items():
            fix = []
            for i in range(ndf):
                if support[i] is True or (
                    self.settings.restrict_dof
                    and self.settings.restrict_dof[i] is True
                ):
                    fix.append(True)
                else:
                    fix.append(False)
            if True in fix:
                ops.fix(uid, *[int(x) for x in fix])

        nodes = self.model.get_all_nodes()
        elastic_materials = {}
        for uid, support in elastic_supports.items():
            assert len(support) == ndf
            node = nodes[uid]
            # for each direction.
            material_uids_for_this_support = []
            for value in support:
                # define material if needed.
                if value not in elastic_materials:
                    material = Elastic(self.model.uid_generator, 'support', value)
                    while material.uid in self._native_uniaxial_tags:
                        material = Elastic(
                            self.model.uid_generator, 'support', value
                        )
                    material_uid = material.uid
                    elastic_materials[value] = material_uid
                    ops.uniaxialMaterial(*material.ops_args())
                else:
                    material_uid = elastic_materials[value]
                material_uids_for_this_support.append(material_uid)
            # define a node at the same location.
            new_node_uid = next(self.model.uid_generator.NODE)
            ops.node(new_node_uid, *node.coordinates)
            # fix that node.
            ops.fix(new_node_uid, *([1] * ndf))
            # define a zerolength element connecting the two nodes.
            ops.element(
                'zeroLength',
                next(self.model.uid_generator.ELEMENT),
                uid,
                new_node_uid,
                '-mat',
                *material_uids_for_this_support,
                '-dir',
                *range(1, ndf + 1),
            )

    def opensees_define_node_constraints(
        self, rigid_diaphragm: dict[int, tuple[int, ...]]
    ) -> None:
        """
        Define node constraints.

        Raises:
          ValueError: If the model dimensionality is not supported.
        """
        if not rigid_diaphragm:
            return

        for (
            parent_node_uid,
            children_node_uids,
        ) in rigid_diaphragm.items():
            if self.model.dimensionality in {'3D Frame', '3D Truss'}:
                ops.rigidDiaphragm(3, parent_node_uid, *children_node_uids)
            elif self.model.dimensionality in {'2D Frame', '2D Truss'}:
                for child_node_uid in children_node_uids:
                    ops.equalDOF(parent_node_uid, child_node_uid, 1)
            else:
                msg = 'Unsupported model dimensionality: {model.dimensionality}'
                raise ValueError(msg)

    def opensees_define_model(self) -> None:
        """Define the model in OpenSees."""
        self.opensees_instantiate()
        self.opensees_define_nodes()
        self.opensees_define_elements()
        if not self.settings.disable_default_recorders:
            self.define_default_recorders()

    def opensees_define_loads(
        self,
        nodal_loads: dict[int, PointLoad],
        component_udl: dict[int, UDL],
        amplification_factor: float = 1.00,
        time_series_tag: int = 1,
        pattern_tag: int = 1,
    ) -> None:
        """
        Define loads in OpenSees.

        Defines a `Linear` `timeSeries` with a `Plain` `pattern` and
        assigns all loads in the `laodase`.

        Raises:
          TypeError: If the model type is invalid.
          ValueError: If a uniform load is assigned to a nonlinear member.
        """
        if time_series_tag not in self._time_series_tags:
            ops.timeSeries('Linear', time_series_tag)
            self._time_series_tags.append(time_series_tag)

        ops.pattern('Plain', pattern_tag, time_series_tag)

        # Point load on nodes
        for node_uid, point_load in nodal_loads.items():  # type: ignore
            ops.load(node_uid, *(v * amplification_factor for v in point_load))

        # UDL on components
        for component_uid, global_udl in component_udl.items():  # type: ignore
            component = self.model.components[component_uid]
            if component.tags & self.settings.ignore_by_tag:
                continue
            assert isinstance(component, BeamColumnAssembly)
            if any(
                isinstance(element, BeamColumnElement)
                and element.geomtransf.transf_type != 'Linear'
                for element in component.elements.values()
            ):
                msg = 'Uniform member loads require Linear transformation.'
                raise ValueError(msg)
            local_udls = component.calculate_element_udl(global_udl)
            for beamcolumn_element_uid, local_udl in local_udls.items():
                if self.model.dimensionality == '3D Frame':
                    ops.eleLoad(
                        '-ele',
                        beamcolumn_element_uid,
                        '-type',
                        '-beamUniform',
                        local_udl[1] * amplification_factor,
                        local_udl[2] * amplification_factor,
                        local_udl[0] * amplification_factor,
                    )
                elif self.model.dimensionality == '2D Frame':
                    ops.eleLoad(
                        '-ele',
                        beamcolumn_element_uid,
                        '-type',
                        '-beamUniform',
                        local_udl[1] * amplification_factor,
                        local_udl[0] * amplification_factor,
                    )
                else:
                    msg = f'Invalid model dimensionality: `{self.model.dimensionality}`.'
                    raise TypeError(msg)

    @staticmethod
    def opensees_define_mass(
        mass_registry: dict[int, PointMass], amplification_factor: float = 1.00
    ) -> None:
        """Define mass in OpenSees."""
        for node_uid, point_mass in mass_registry.items():  # type: ignore
            amplified_mass = [float(v) * amplification_factor for v in point_mass]
            if any(amplified_mass):  # Skip if all elements are zero
                ops.mass(node_uid, *amplified_mass)

    def define_default_recorders(self) -> None:
        """
        Create a set of default recorders.

        Does not define them in  OpenSees.

        Raises:
          ValueError: If the results directory is unspecified.
        """
        ndf = NDF[self.model.dimensionality]
        store_dir = self.settings.result_directory
        if store_dir is None:
            msg = 'Please specify a result directory in the analysis options.'
            raise ValueError(msg)
        node_recorder = NodeRecorder(
            uid_generator=self.model.uid_generator,
            file_name='node_displacements',
            recorder_type='Node',
            nodes=tuple(self.model.get_all_nodes(self.settings.ignore_by_tag)),
            dofs=tuple(v + 1 for v in range(ndf)),
            response_type='disp',
            number_of_significant_digits=6,
            output_time=True,
        )
        self.recorders['default_node'] = node_recorder
        node_reaction_recorder = NodeRecorder(
            uid_generator=self.model.uid_generator,
            file_name='node_reactions',
            recorder_type='Node',
            nodes=tuple(self.model.get_all_nodes(self.settings.ignore_by_tag)),
            dofs=tuple(v + 1 for v in range(ndf)),
            response_type='reaction',
            number_of_significant_digits=6,
            output_time=True,
        )
        self.recorders['default_node_reaction'] = node_reaction_recorder

        applicable_elements = []
        components = self.model.components.values()
        for component in components:
            if component.tags & self.settings.ignore_by_tag:
                continue
            elements = component.elements
            for element in elements.values():
                if isinstance(element, (ElasticBeamColumn, DispBeamColumn, Bar)):
                    if element.visibility.skip_opensees_definition:
                        continue
                    if (
                        isinstance(element, Bar)
                        and element.transf_type == 'Corotational'
                    ):
                        # Crurently `localForce` is not a valid
                        # recorder argument for corotational truss
                        # elements.
                        continue
                    applicable_elements.append(element.uid)

        if not applicable_elements:
            self.recorders.pop('default_basic_force', None)
            return

        element_force_recorder = ElementRecorder(
            uid_generator=self.model.uid_generator,
            file_name='basic_forces',
            recorder_type='Element',
            elements=tuple(applicable_elements),
            element_arguments=('localForce',),
            number_of_significant_digits=6,
            output_time=True,
        )
        self.recorders['default_basic_force'] = element_force_recorder

    def opensees_define_recorders(self) -> None:
        """Define recorders in OpenSees.

        Raises:
            ValueError: If a native recorder response does not match its schema.
        """
        assert self.settings.result_directory is not None
        for recorder in self.recorders.values():
            # Update file name to include the base directory
            recorder.file_name = str(
                (Path(self.settings.result_directory) / recorder.file_name).resolve()
            )
            if (
                isinstance(recorder, ElementRecorder)
                and recorder.response_components
            ):
                for uid, labels in recorder.response_components.items():
                    native_response = ops.eleResponse(
                        uid, *recorder.element_arguments
                    )
                    if native_response is None or len(native_response) != len(
                        labels
                    ):
                        msg = (
                            f'Element {uid} response {recorder.element_arguments!r} '
                            f'does not match its {len(labels)} schema labels.'
                        )
                        raise ValueError(msg)
            ops.recorder(*recorder.ops_args())

    def opensees_mck(self) -> None:
        """Get the mass, damping, and stiffness matrices."""
        ops.wipeAnalysis()
        ops.system('FullGeneral')
        ops.numberer(self.settings.numberer)
        ops.constraints(*self.settings.constraints)
        ops.analysis('Transient')
        # Mass
        ops.integrator('GimmeMCK', 1.0, 0.0, 0.0)
        ops.analyze(1, 0.0)
        # Number of equations in the model
        num = ops.systemSize()  # Has to be done after analyze
        # Convert to np array and reshape to NxN matrix
        mass_mat = np.array(ops.printA('-ret')).reshape((num, num))
        # Damping
        ops.integrator('GimmeMCK', 0.0, 1.0, 0.0)
        ops.analyze(1, 0.0)
        damping_mat = np.array(ops.printA('-ret')).reshape((num, num))
        # Stiffness
        ops.integrator('GimmeMCK', 0.0, 0.0, 1.0)
        ops.analyze(1, 0.0)
        stiffness_mat = np.array(ops.printA('-ret')).reshape((num, num))
        return {
            'number_of_equations': num,
            'stiffness_matrix': stiffness_mat,
            'damping_matrix': damping_mat,
            'mass_matrix': mass_mat,
        }

    def calculate_basic_forces(  # noqa: C901
        self,
        recorder_name: str,
        components: dict[int, ComponentAssembly],
        *,
        ndm: int,
        num_stations: int = 12,
    ) -> tuple[
        pd.DataFrame,  # Axial forces
        pd.DataFrame,  # Shear forces (Y)
        pd.DataFrame,  # Shear forces (Z)
        pd.DataFrame,  # Torsion
        pd.DataFrame,  # Bending moments (Y)
        pd.DataFrame,  # Bending moments (Z)
    ]:
        """
        Calculate basic forces at intermediate locations.

        This function calculates axial forces, shear forces (in Y and
        Z directions), torsion, and bending moments (in Y and Z
        directions) at multiple stations along each element based on
        the provided recorder data and element lengths.  The results
        are computed for either 2D or 3D elements and returned as a
        tuple of Pandas DataFrames.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
            pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                A tuple containing six DataFrames in the following
                order:
                - Axial forces (`axial_df`)
                - Shear forces in the Y direction (`shear_y_df`)
                - Shear forces in the Z direction (`shear_z_df`) or
                  zeros for 2D
                - Torsion (`torsion_df`) or zeros for 2D
                - Bending moments in the Y direction (`moment_y_df`)
                  or zeros for 2D
                - Bending moments in the Z direction (`moment_z_df`)
                Each DataFrame is multi-indexed by 'element' and
                'station', with forces computed at evenly spaced
                stations along each element.

        Raises:
            ValueError: If the specified recorder is not found.
            TypeError: If the specified recorder is not an Element
              recorder.
            ValueError: If `ndf` (number of degrees of freedom) is not
              2 or 3.
            ValueError: If the recorder data do not have required
              column levels 'dof' or 'station'.
            ValueError: If element length information is missing for
              any element.
        """
        cache_key = (recorder_name, tuple(components.keys()), ndm, num_stations)

        # Check if the result is already cached
        if cache_key in self._basic_force_cache:
            return self._basic_force_cache[cache_key]

        recorder = self.recorders.get(recorder_name)
        if recorder is None:
            msg = f'Specified recorder not available: {recorder_name}.'
            raise ValueError(msg)
        if not isinstance(recorder, ElementRecorder):
            msg = f'The specified recorder (`{recorder_name}`) is not an Element recorder.'
            raise TypeError(msg)

        if isinstance(self, HasLoads):
            udls_global = self.load_registry.component_udl
        else:
            udls_global = {}

        udls_local = {}
        elements = {}
        for component_uid, component in components.items():
            if not isinstance(component, BeamColumnAssembly):
                if isinstance(component, BarAssembly):
                    elements.update(component.elements)
                continue
            for element in component.elements.values():
                if isinstance(element, (BeamColumnElement, Bar)):
                    elements[element.uid] = element
            elements.update(component.elements)
            component_global_udl = udls_global.get(component_uid)
            if component_global_udl:
                component_local_udls = component.calculate_element_udl(
                    component_global_udl
                )
                udls_local.update(component_local_udls)

        data = recorder.get_data()

        required_levels = {'dof', 'station'}
        if not required_levels.issubset(data.columns.names):
            msg = f'Data must have levels: {required_levels}'
            raise ValueError(msg)

        ndf = data.columns.get_level_values('dof').max()
        if ndf not in {3, 6}:
            msg = 'Must be either 2D or 3D Frame.'
            raise ValueError(msg)
        dof_data = {
            dof: data.xs(dof, level='dof', axis=1)
            for dof in data.columns.get_level_values('dof').unique()
        }
        dof_data_i = {
            dof: df.xs(0.0, level='station', axis=1) for dof, df in dof_data.items()
        }

        # dof_data_j = {
        #     dof: df.xs(1.0, level='station', axis=1) for dof, df in dof_data.items()
        # }

        missing_elements = [e for e in recorder.elements if e not in elements]
        if missing_elements:
            msg = f'Missing elements: {missing_elements}'
            raise ValueError(msg)

        element_lengths: dict[int, float] = {
            element.uid: element.clear_length()
            for element in elements.values()
            if isinstance(element, (BeamColumnElement, Bar))
        }

        locations = np.array(
            [
                np.linspace(0.00, element_lengths[element], num=num_stations)
                for element in recorder.elements
            ]
        )
        locations_expanded = locations[np.newaxis, :, :]

        columns = pd.MultiIndex.from_tuples(
            [
                (element, loc)
                for element, loc in product(
                    recorder.elements,
                    [
                        float(f'{v:.2f}')
                        for v in np.linspace(0.00, 1.00, num=num_stations)
                    ],
                )
            ],
            names=['element', 'station'],
        )

        # ~~~ Local X axis axial force ~~~

        data_i_axial = dof_data_i[1].to_numpy()[:, :, np.newaxis]
        # data_j_axial = dof_data_j[1]
        w_data_axial = np.array(
            [
                udls_local[element_uid][0]
                if udls_local.get(element_uid) is not None
                else 0.00
                for element_uid in recorder.elements
            ]
        )[np.newaxis, :, np.newaxis]

        result_axial = -(data_i_axial + w_data_axial * locations_expanded)
        result_axial_flattened = result_axial.reshape(result_axial.shape[0], -1)
        axial_df = pd.DataFrame(
            result_axial_flattened, index=dof_data_i[1].index, columns=columns
        )

        # # check: results at station '1.00' should be equal to `data_j`.
        # pd.testing.assert_frame_equal(
        #     axial_df.xs(1.0, level='station', axis=1),
        #     data_j_axial,
        #     check_exact=False,
        #     atol=1e-6,
        # )

        # ~~~ Local Y axis shear force ~~~

        data_i_shear_y = dof_data_i[2].to_numpy()[:, :, np.newaxis]
        # data_j_shear_y = dof_data_j[2]
        w_data_shear_y = np.array(
            [
                udls_local[element_uid][1]
                if udls_local.get(element_uid) is not None
                else 0.00
                for element_uid in recorder.elements
            ]
        )[np.newaxis, :, np.newaxis]

        result_shear_y = data_i_shear_y + w_data_shear_y * locations_expanded
        result_shear_y_flattened = result_shear_y.reshape(
            result_shear_y.shape[0], -1
        )
        shear_y_df = pd.DataFrame(
            result_shear_y_flattened, index=dof_data_i[1].index, columns=columns
        )

        # # check: results at station '1.00' should be equal to `data_j`.
        # pd.testing.assert_frame_equal(
        #     shear_y_df.xs(1.0, level='station', axis=1),
        #     - data_j_shear_y,
        #     check_exact=False,
        #     atol=1e-6,
        # )

        # ~~~ Local Z axis shear force ~~~

        # In 2D this is zero.
        if ndm == TWO_DIMENSIONAL:
            shear_z_df = pd.DataFrame(
                0.00, index=axial_df.index, columns=shear_y_df.columns
            )
        elif ndm == THREE_DIMENSIONAL:
            data_i_shear_z = dof_data_i[3].to_numpy()[:, :, np.newaxis]
            # data_j_shear_z = dof_data_j[3]
            w_data_shear_z = np.array(
                [
                    udls_local[element_uid][2]
                    if udls_local.get(element_uid) is not None
                    else 0.00
                    for element_uid in recorder.elements
                ]
            )[np.newaxis, :, np.newaxis]

            result_shear_z = data_i_shear_z + w_data_shear_z * locations_expanded
            result_shear_z_flattened = result_shear_z.reshape(
                result_shear_z.shape[0], -1
            )
            shear_z_df = pd.DataFrame(
                result_shear_z_flattened, index=dof_data_i[1].index, columns=columns
            )

            # # check: results at station '1.00' should be equal to `data_j`.
            # pd.testing.assert_frame_equal(
            #     shear_z_df.xs(1.0, level='station', axis=1),
            #     data_j_shear_z,
            #     check_exact=False,
            #     atol=1e-6,
            # )

        # ~~~ Local X axis torsional moment ~~~

        # In 2D this is zero.
        if ndm == TWO_DIMENSIONAL:
            torsion_df = pd.DataFrame(
                0.00, index=axial_df.index, columns=shear_y_df.columns
            )
        elif ndm == THREE_DIMENSIONAL:
            data_i_torsion = dof_data_i[4].to_numpy()[:, :, np.newaxis]
            # data_j_torsion = dof_data_j[4]

            result_torsion = -data_i_torsion * np.ones_like(locations_expanded)
            result_torsion_flattened = result_torsion.reshape(
                result_torsion.shape[0], -1
            )
            torsion_df = pd.DataFrame(
                result_torsion_flattened, index=dof_data_i[1].index, columns=columns
            )

            # # check: results at station '1.00' should be equal to `data_j`.
            # pd.testing.assert_frame_equal(
            #     torsion_df.xs(1.0, level='station', axis=1),
            #     data_j_torsion,
            #     check_exact=False,
            #     atol=1e-6,
            # )

        # ~~~ Local Y axis bending moment (typically the weak axis) ~~~
        if ndm == TWO_DIMENSIONAL:
            moment_y_df = pd.DataFrame(
                0.00, index=axial_df.index, columns=shear_y_df.columns
            )
        elif ndm == THREE_DIMENSIONAL:
            data_i_moment_y = dof_data_i[5].to_numpy()[:, :, np.newaxis]
            # data_j_moment_y = dof_data_j[5]

            # Already obtained: {w_data_shear_z, data_i_shear_z, data_j_shear_z}

            result_moment_y = (
                locations_expanded**2 * 0.50 * w_data_shear_z
                + locations_expanded * data_i_shear_z
                + data_i_moment_y
            )
            result_moment_y_flattened = result_moment_y.reshape(
                result_moment_y.shape[0], -1
            )
            moment_y_df = pd.DataFrame(
                result_moment_y_flattened, index=dof_data_i[1].index, columns=columns
            )

            # # check: results at station '1.00' should be equal to `data_j`.
            # pd.testing.assert_frame_equal(
            #     moment_y_df.xs(1.0, level='station', axis=1),
            #     data_j_moment_y,
            #     check_exact=False,
            #     atol=1e-6,
            # )

        # ~~~ Local Z axis bending moment (typically the strong axis) ~~~
        if ndm == TWO_DIMENSIONAL:
            data_i_moment_z = dof_data_i[3].to_numpy()[:, :, np.newaxis]
            # data_j_moment_z = dof_data_j[3]

        elif ndm == THREE_DIMENSIONAL:
            data_i_moment_z = dof_data_i[6].to_numpy()[:, :, np.newaxis]
            # data_j_moment_z = dof_data_j[6]

        # Already obtained: {w_data_shear_y, data_i_shear_y, data_j_shear_y}

        result_moment_z = (
            locations_expanded**2 * 0.50 * w_data_shear_y
            + locations_expanded * data_i_shear_y
            - data_i_moment_z
        )
        result_moment_z_flattened = result_moment_z.reshape(
            result_moment_z.shape[0], -1
        )
        moment_z_df = pd.DataFrame(
            result_moment_z_flattened, index=dof_data_i[1].index, columns=columns
        )

        # # check: results at station '1.00' should be equal to `data_j`.
        # pd.testing.assert_frame_equal(
        #     moment_z_df.xs(1.0, level='station', axis=1),
        #     data_j_moment_z,
        #     check_exact=False,
        #     atol=1e-6,
        # )

        result = (
            axial_df,
            shear_y_df,
            shear_z_df,
            torsion_df,
            moment_y_df,
            moment_z_df,
        )
        self._basic_force_cache[cache_key] = result

        return result

    def run_static(
        self, load_case: StaticLoadCase, num_steps: int = 1, *, wipe: bool = True
    ) -> None:
        """Run a static analysis and check that all load steps converge.

        A failed analysis always releases the OpenSees domain. On success,
        `wipe=False` preserves the domain for further analysis.

        Raises:
          ValueError: If the number of load steps is not a positive integer.
          RuntimeError: If OpenSees fails to converge.
        """
        if (
            isinstance(num_steps, bool)
            or not isinstance(num_steps, int)
            or num_steps < 1
        ):
            msg = 'The number of static load steps must be a positive integer.'
            raise ValueError(msg)
        self.initialize_logger()
        completed = False
        try:
            self.log('Running a static analysis.')
            self.log('Defining model in OpenSees.')
            # Reset state tied to the previous OpenSees domain.
            self._defined_materials.clear()
            self._defined_friction_models.clear()
            self._time_series_tags.clear()
            self._basic_force_cache.clear()
            for recorder in self.recorders.values():
                recorder.clear_data()
            self.opensees_define_model()
            self.opensees_define_recorders()
            self.opensees_define_node_restraints(
                load_case.fixed_supports, load_case.elastic_supports
            )
            self.opensees_define_node_constraints(load_case.rigid_diaphragm)
            self.log('Defining loads in OpenSees.')
            self.opensees_define_loads(
                load_case.load_registry.nodal_loads,
                load_case.load_registry.component_udl,
            )
            self.log('Setting up analysis.')
            self.log(f'Setting system solver to {self.settings.system}')
            ops.system(self.settings.system)
            self.log(f'Setting numberer to {self.settings.numberer}')
            ops.numberer(self.settings.numberer)
            self.log(f'Setting constraints to {self.settings.constraints}')
            ops.constraints(*self.settings.constraints)
            self.log("Setting test to ('EnergyIncr', 1.0e-8, 20, 3)")
            ops.test('EnergyIncr', 1.0e-8, 20, 3)
            self.log('Setting algorithm to KrylovNewton')
            ops.algorithm('KrylovNewton')
            self.log(f'Setting integrator to LoadControl with {num_steps} steps')
            ops.integrator('LoadControl', 1.00 / num_steps)
            self.log('Setting analysis to Static')
            ops.analysis('Static')
            self.log('Analyzing.')
            out = ops.analyze(num_steps)
            if out != 0:
                msg = f'Static analysis failed (OpenSees return code {out}).'
                self.log(msg, level='error')
                raise RuntimeError(msg)
            self.log('Analysis finished.')
            completed = True
        finally:
            if wipe or not completed:
                ops.wipe()

    def run_pushover(  # noqa: C901
        self,
        target_displacements: list[float | None],
        control_node_uid: int,
        dof: int,
        displ_incr: float,
        *,
        pattern_tag: int,
        max_steps: int = 50,
        norm: float = 1e-8,
    ) -> None:
        """
        Run a pushover analysis.

        Raises:
          ValueError: If it fails to unload.
        """
        curr_displ = ops.nodeDisp(control_node_uid, dof)

        self.log('Starting pushover analysis')
        ops.system(self.settings.system)
        ops.numberer(self.settings.numberer)
        ops.constraints(*self.settings.constraints)

        total_fail = False
        num_subdiv = 0
        num_times = 0
        algorithm_idx = 0

        scale = [1.0, 1.0e-1, 1.0e-2, 1.0e-3]
        algorithms = [('KrylovNewton',), ('KrylovNewton', 'initial')]

        for i_loop, target_displacement in enumerate(target_displacements):  # noqa: PLR1702
            if total_fail:
                break
            if target_displacement is not None:
                # determine push direction
                if curr_displ < target_displacement:
                    displ_incr = abs(displ_incr)
                    sign = +1.00
                else:
                    displ_incr = -abs(displ_incr)
                    sign = -1.00

                while curr_displ * sign < target_displacement * sign:
                    # determine increment
                    if (
                        abs(curr_displ - target_displacement)
                        < abs(displ_incr) * scale[num_subdiv]
                    ):
                        incr = sign * abs(curr_displ - target_displacement)
                    else:
                        incr = displ_incr * scale[num_subdiv]

                    ops.test('NormDispIncr', norm, max_steps, 0)
                    ops.algorithm(*algorithms[algorithm_idx])
                    ops.system(self.settings.solver)
                    ops.integrator(
                        'DisplacementControl', control_node_uid, dof, incr
                    )
                    ops.analysis('Static')
                    flag = ops.analyze(1)
                    if flag != 0:
                        if num_subdiv == len(scale) - 1:
                            # can't refine further
                            print('Analysis failed to converge')
                            self.log(f'Analysis failed at disp {curr_displ:.5f}')
                            total_fail = True
                            break
                        # can still reduce step size
                        if algorithm_idx != len(algorithms) - 1:
                            algorithm_idx += 1
                        else:
                            algorithm_idx = 0
                            num_subdiv += 1
                            # how many times to run with reduced step size
                            num_times = 5
                    else:
                        # analysis was successful
                        if num_times != 0:
                            num_times -= 1

                        curr_displ = ops.nodeDisp(control_node_uid, dof)
                        print(
                            f'Loop ({i_loop + 1}/'
                            f'{len(target_displacements)}) | '
                            'Target displacement: '
                            f'{target_displacement:.2f}'
                            f' | Current: {curr_displ:.4f}',
                            end='\r',
                        )
                        algorithm_idx = 0
                        if num_subdiv != 0:
                            if num_times == 0:
                                num_subdiv -= 1
                                num_times = 5

            else:
                # Need to unload
                ops.test('NormDispIncr', norm[num_subdiv], max_steps, 0)
                ops.algorithm(*algorithms[algorithm_idx])
                current_load = ops.getLoadFactor(pattern_tag)
                load_threshold = 1e-4
                while current_load > load_threshold:
                    increment = -current_load / 10.00
                    ops.integrator('LoadControl', increment)
                    flag = ops.analyze(1)
                    if flag != 0:
                        msg = 'Failed to unload.'
                        raise ValueError(msg)
                    current_load = ops.getLoadFactor(pattern_tag)
                    curr_displ = ops.nodeDisp(control_node_uid, dof)
                    print(
                        f'Loop ({i_loop + 1}/'
                        f'{len(target_displacements)}) | '
                        'Target displacement: '
                        f'(Unloading)'
                        f' | Current: {curr_displ:.4f}',
                        end='\r',
                    )

        print('Analysis finished.')

    @staticmethod
    def opensees_define_transient_time_series_and_pattern(
        direction: int,
        ag_vec: np.ndarray,
        dt: float | None,
        factor: float,
        time_series_tag: int,
        pattern_tag: int,
        *,
        times: np.ndarray | None = None,
    ) -> None:
        """Define a uniform excitation using a piecewise-linear acceleration record.

        Supply either the uniform record spacing dt, or explicit strictly
        increasing times with dt=None. The factor scales acceleration values;
        no implicit unit conversion is performed.

        Raises:
          ValueError: If the time or acceleration record is invalid.
        """
        acceleration = np.asarray(ag_vec, dtype=float)
        if (
            acceleration.ndim != 1
            or acceleration.size == 0
            or not np.isfinite(acceleration).all()
            or not np.isfinite(factor)
        ):
            msg = 'Acceleration record must be a nonempty finite vector with a finite factor.'
            raise ValueError(msg)
        time_args: list[object]
        if times is None:
            if dt is None or not np.isfinite(dt) or dt <= 0.0:
                msg = 'A finite, positive dt is required for a uniformly spaced record.'
                raise ValueError(msg)
            time_args = ['-dt', dt]
        else:
            if dt is not None:
                msg = 'Supply either dt or explicit times, not both.'
                raise ValueError(msg)
            record_times = np.asarray(times, dtype=float)
            min_record_points = 2
            if (
                record_times.shape != acceleration.shape
                or record_times.size < min_record_points
                or not np.isfinite(record_times).all()
                or not (np.diff(record_times) > 0.0).all()
            ):
                msg = 'Record times must match acceleration values and increase strictly.'
                raise ValueError(msg)
            time_args = ['-time', *record_times]

        ops.timeSeries(
            'Path',
            time_series_tag,
            *time_args,
            '-values',
            *acceleration,
            '-factor',
            factor,
        )
        ops.pattern(
            'UniformExcitation', pattern_tag, direction, '-accel', time_series_tag
        )

    @staticmethod
    def opensees_define_viscous_damping_rayleigh(
        period_1: float, period_2: float, ratio: float
    ) -> None:
        """
        Assign Rayleigh damping.

        Assigns Rayleigh damping given two periods and the damping
        ratio.
        """
        w_i = 2 * np.pi / period_1
        w_j = 2 * np.pi / period_2
        zeta_i = ratio
        zeta_j = ratio
        a_mat = np.array([[1 / w_i, w_i], [1 / w_j, w_j]])
        b_vec = np.array([zeta_i, zeta_j])
        x_sol = np.linalg.solve(a_mat, 2 * b_vec)
        ops.rayleigh(x_sol[0], 0.0, 0.0, x_sol[1])
        # https://portwooddigital.com/2020/11/08/rayleigh-damping-coefficients/
        # --thanks, prof. Scott

    @staticmethod
    def opensees_define_viscous_damping_stiffness(
        period: float, ratio: float
    ) -> None:
        """Assign stiffness-proportional damping."""
        ops.rayleigh(0.00, 0.0, 0.0, ratio * period / np.pi)

    @staticmethod
    def opensees_define_viscous_damping_modal(num_modes: int, ratio: float) -> None:
        """Assign modal damping."""
        ops.eigen(num_modes)
        ops.modalDampingQ(ratio)

    @staticmethod
    def opensees_define_viscious_damping_modal_and_stiffness(
        ratio_stiffness: float, period: float, ratio_modal: float, num_modes: int
    ) -> None:
        """
        Assign modal + stiffness-proportional damping.

        Assigns modal combined with stiffness proportional damping.
        """
        alpha_1 = ratio_stiffness * period / np.pi
        ops.rayleigh(
            0.00,
            0.0,
            0.0,
            alpha_1,
        )
        omega_squareds = np.array(ops.eigen(num_modes))
        damping_vals = ratio_modal - alpha_1 * np.sqrt(omega_squareds) / 2.00
        assert np.min(damping_vals) > 0.00
        ops.modalDampingQ(*damping_vals)

    def run_transient(
        self,
        *,
        analysis_time_increment: float,
        finish_time: float,
        print_progress: bool = True,
        time_limit: float | None = None,
        transient_drift_check_setup: TransientDriftCheckSetup | None = None,
    ) -> str:
        """Run transient analysis from the current OpenSees domain time.

        The maximum analysis step is reduced as needed for convergence and
        clipped to the absolute finish_time, including on resumed analyses.
        The domain and any committed records are retained for follow-up analysis.

        Arguments:
          analysis_time_increment: Maximum time increment in seconds.
          finish_time: Absolute target domain time in seconds.
          print_progress: Controls whether the current time is printed out.
          time_limit: Maximum analysis time allowed, in hours.
          transient_drift_check_setup: Drift limit monitor for ordered nodes.

        Returns:
          A termination status: converged_to_last_time_step, no_convergance
          (legacy spelling), drift, time_limit, or interrupted.

        Raises:
          ValueError: If input timing, drift setup, or mass is invalid.
        """
        curr_time, time_tolerance, time_limit_seconds = (
            self._validate_transient_times(
                analysis_time_increment, finish_time, time_limit
            )
        )
        if transient_drift_check_setup is not None:
            self._validate_transient_drift_check(transient_drift_check_setup)

        total_mass = 0.00
        node_tags = ops.getNodeTags()
        ndf = NDF[self.model.dimensionality]
        for node in node_tags:
            total_mass += np.sum([ops.nodeMass(node, i + 1) for i in range(ndf)])
        if not np.isfinite(total_mass) or total_mass <= 0.0:
            msg = 'No positive finite mass assigned.'
            raise ValueError(msg)

        if finish_time - curr_time <= time_tolerance:
            return 'converged_to_last_time_step'

        self.log('Starting transient analysis')

        # Remove only old analysis objects, retaining the committed domain,
        # loading, and recorders when starting or resuming a transient run.
        ops.wipeAnalysis()
        ops.numberer(self.settings.numberer)
        ops.constraints(*self.settings.constraints)
        ops.system(self.settings.solver)
        ops.test('EnergyIncr', 1e-9, 100, 0)
        ops.integrator('Newmark', 0.5, 0.25)
        ops.algorithm('Newton')
        ops.analysis('Transient')

        pbar = self._initialize_progress_bar(
            print_progress=print_progress, finish_time=finish_time - curr_time
        )
        start_time = perf_counter()
        last_log_time = start_time

        self.log('Initiating time traversal')
        self.log(f'Max time step: {analysis_time_increment}')

        try:
            termination_flag = self._perform_analysis_loop(
                curr_time,
                finish_time,
                analysis_time_increment,
                start_time,
                last_log_time,
                pbar,
                time_limit_seconds,
                transient_drift_check_setup,
                time_tolerance,
            )
        except KeyboardInterrupt:
            self._logger.warning('Analysis interrupted')
            termination_flag = 'interrupted'
        finally:
            if pbar is not None:
                pbar.close()

        status = termination_flag or 'converged_to_last_time_step'
        self.log(f'Analysis finished: {status}.')
        return status

    @staticmethod
    def _validate_transient_times(
        analysis_time_increment: float,
        finish_time: float,
        time_limit: float | None,
    ) -> tuple[float, float, float | None]:
        if (
            not np.isfinite(analysis_time_increment)
            or analysis_time_increment <= 0.0
        ):
            msg = 'Analysis time increment must be finite and positive.'
            raise ValueError(msg)
        curr_time = float(ops.getTime())
        if not np.isfinite(finish_time) or not np.isfinite(curr_time):
            msg = 'Current and finish times must be finite.'
            raise ValueError(msg)
        # The tolerance is for floating-point roundoff in time, rather than
        # the model's dimensional geometric tolerance.
        time_tolerance = 16.0 * np.finfo(float).eps * max(1.0, abs(finish_time))
        if finish_time < curr_time - time_tolerance:
            msg = 'Finish time precedes the current OpenSees domain time.'
            raise ValueError(msg)
        if time_limit is not None and (
            not np.isfinite(time_limit) or time_limit <= 0.0
        ):
            msg = 'Time limit must be finite and positive.'
            raise ValueError(msg)
        time_limit_seconds = time_limit * 3600.0 if time_limit is not None else None
        return curr_time, time_tolerance, time_limit_seconds

    def _validate_transient_drift_check(
        self, setup: TransientDriftCheckSetup
    ) -> None:
        node_uids = setup.node_uids
        min_nodes_required = 2
        if len(node_uids) < min_nodes_required or len(set(node_uids)) != len(
            node_uids
        ):
            msg = 'Drift check requires at least two distinct nodes.'
            raise ValueError(msg)
        if not set(node_uids) <= set(ops.getNodeTags()):
            msg = 'Drift check references an unknown node.'
            raise ValueError(msg)
        if not np.isfinite(setup.drift_limit) or setup.drift_limit <= 0.0:
            msg = 'The drift limit must be finite and positive.'
            raise ValueError(msg)
        ndm = NDM[self.model.dimensionality]
        if (
            isinstance(setup.elevation_dof, bool)
            or not isinstance(setup.elevation_dof, (int, np.integer))
            or setup.elevation_dof not in range(1, ndm + 1)
        ):
            msg = f'Drift check elevation DOF must be between 1 and {ndm}.'
            raise ValueError(msg)
        elevations = [
            float(ops.nodeCoord(uid)[setup.elevation_dof - 1]) for uid in node_uids
        ]
        if not np.isfinite(elevations).all() or any(
            abs(top - bottom) <= 0.0 for bottom, top in pairwise(elevations)
        ):
            msg = 'Successive drift-monitor nodes must have different finite elevations.'
            raise ValueError(msg)

    def run_transient_dampen_residual_response(
        self,
        prior_load_patterns: list,
        analysis_time_increment: float,
        *,
        print_norm: bool = True,
        velocity_threshold: float = 1e-2,
        rayleigh_factor: float = 1.00,
        absolute_tolerance: float = 1e-4,
    ) -> None:
        """Dampen out any residual motion."""
        ndf = NDF[self.model.dimensionality]
        for load_pattern in prior_load_patterns:
            ops.remove('loadPattern', load_pattern)

        ops.rayleigh(rayleigh_factor, 0.00, 0.0, 0.00)

        vel_norm = np.inf
        while vel_norm > velocity_threshold:
            check = ops.analyze(1, analysis_time_increment)

            if check != 0:
                self.log('Failed to dampen out residual motion: Analysis fails.')
                break

            vel = np.zeros(ndf)
            node_tags = ops.getNodeTags()
            num_nodes = len(node_tags)
            for ntag in node_tags:
                vel += [x / num_nodes for x in ops.nodeVel(ntag)]
            previous_norm = vel_norm
            vel_norm = np.sqrt(vel @ vel)

            if print_norm:
                print(f'{vel_norm:5.3e} > {velocity_threshold:5.3e}', end='\r')

            if np.abs(vel_norm - previous_norm) < absolute_tolerance:
                self.log(
                    'Failed to dampen out residual motion: '
                    'Velocity norm stopped decreasing.'
                )
                break

        print()

    @staticmethod
    def _initialize_progress_bar(
        *, print_progress: bool, finish_time: float
    ) -> tqdm.std.tqdm | None:
        """Initialize a progress bar if requested."""
        if not print_progress:
            return None

        pbar: tqdm.std.tqdm = tqdm(
            total=finish_time,
            bar_format='{percentage:3.0f}%|{bar:25}| [{elapsed}<{remaining}, {rate_fmt}{postfix}]',
        )
        return pbar

    def _perform_analysis_loop(
        self,
        curr_time: float,
        finish_time: float,
        analysis_time_increment: float,
        start_time: float,
        last_log_time: float,
        pbar: tqdm.std.tqdm | None,
        time_limit_seconds: float | None,
        transient_drift_check_setup: TransientDriftCheckSetup | None,
        time_tolerance: float,
    ) -> str | None:
        """Perform the main loop of a transient analysis."""
        scale = (1.0, 1.0e-1, 1.0e-2, 1.0e-3)
        algorithms = (
            ('KrylovNewton',),
            ('KrylovNewton', '-iterate', 'initial', '-increment', 'initial'),
            ('NewtonLineSearch',),
        )
        num_subdiv = 0
        num_times = 0
        algorithm_idx = 0

        while finish_time - curr_time > time_tolerance:
            if (
                time_limit_seconds is not None
                and perf_counter() - start_time > time_limit_seconds
            ):
                self._logger.warning(
                    f'Analysis time limit reached at {curr_time:.5f} s.'
                )
                return 'time_limit'
            ops.test('EnergyIncr', 1e-9, 100, 0)
            ops.algorithm(*algorithms[algorithm_idx])
            step = min(
                analysis_time_increment * scale[num_subdiv], finish_time - curr_time
            )
            check: int = ops.analyze(1, step)
            if check != 0:
                num_subdiv, num_times, algorithm_idx, should_stop = (
                    self._handle_analysis_failure(
                        curr_time,
                        num_subdiv,
                        algorithm_idx,
                        num_times,
                        scale,
                        algorithms,
                    )
                )
            else:
                algorithm_idx = 0
                curr_time, num_times, num_subdiv, last_log_time, should_stop = (
                    self._handle_successful_analysis(
                        curr_time,
                        finish_time,
                        pbar,
                        start_time,
                        last_log_time,
                        num_subdiv,
                        num_times,
                        time_limit_seconds,
                        transient_drift_check_setup,
                    )
                )
            if should_stop is not None:
                return should_stop

        return None

    def _handle_analysis_failure(
        self,
        curr_time: float,
        num_subdiv: int,
        algorithm_idx: int,
        num_times: int,
        scale: tuple[float, ...],
        algorithms: tuple[tuple[str, ...], ...],
    ) -> tuple[int, int, int, str | None]:
        """Handle an analysis failure by adjusting parameters or logging failure."""
        if num_subdiv == len(scale) - 1 and algorithm_idx == len(algorithms) - 1:
            self.log('Analysis failed to converge.')
            self._logger.warning(
                f'Analysis failed at time {curr_time:.5f} and cannot continue.'
            )
            return (
                num_subdiv,
                num_times,
                algorithm_idx,
                'no_convergance',
            )  # Analysis failed

        if algorithm_idx < len(algorithms) - 1:
            # Try another algorithm.
            algorithm_idx += 1
            print(f'{num_subdiv=}\t{num_times=}\t{algorithm_idx=}')
            return (
                num_subdiv,
                num_times,
                algorithm_idx,
                None,
            )

        # Increase subdivisions if all algorithms have been attempted
        algorithm_idx = 0
        num_subdiv += 1
        num_times = 5  # Reset retries

        return num_subdiv, num_times, algorithm_idx, None

    def _handle_successful_analysis(  # noqa: C901
        self,
        curr_time: float,
        finish_time: float,
        pbar: tqdm.std.tqdm | None,
        start_time: float,
        last_log_time: float,
        num_subdiv: int,
        num_times: int,
        time_limit_seconds: float | None,
        transient_drift_check_setup: TransientDriftCheckSetup | None,
    ) -> tuple[float, int, int, float, str | None]:
        """Handle successful analysis updates."""
        prev_time: float = curr_time
        curr_time = float(ops.getTime())
        if not np.isfinite(curr_time) or curr_time <= prev_time:
            self._logger.warning(
                'OpenSees did not advance the transient analysis time.'
            )
            return prev_time, num_times, num_subdiv, last_log_time, 'no_convergance'
        test_iter: int = ops.testIter()

        # Update progress bar
        if pbar is not None:
            pbar.set_postfix(
                {'time': f'{curr_time:.4f}/{finish_time:.2f} [{test_iter}]'}
            )
            pbar.update(curr_time - prev_time)

        # Periodic logging
        if perf_counter() - last_log_time > 5.00 * 60.00:  # 5 min
            last_log_time = perf_counter()
            running_time: float = last_log_time - start_time
            remaining_time: float = finish_time - curr_time
            average_speed: float = curr_time / running_time
            est_remaining_dur: float = remaining_time / average_speed
            self.log(
                f'Analysis status: {{curr: {curr_time:.2f}, target: {finish_time:.2f}, '
                f'num_subdiv: {num_subdiv}, ~ {est_remaining_dur:.0f} s to finish}}'
            )

        # Time limit check
        if time_limit_seconds and (perf_counter() - start_time) > time_limit_seconds:
            self._logger.warning(
                f'Analysis interrupted at time {curr_time:.5f} because the time limit was reached.'
            )
            return (
                curr_time,
                num_times,
                num_subdiv,
                last_log_time,
                'time_limit',
            )  # Return flag to stop the loop

        # Maximum drift check
        ndm = NDM[self.model.dimensionality]
        if transient_drift_check_setup is not None:
            node_uids = transient_drift_check_setup.node_uids
            drift_limit = transient_drift_check_setup.drift_limit
            elevation_dof = transient_drift_check_setup.elevation_dof
            other_dofs = tuple(
                dof for dof in range(1, ndm + 1) if dof != elevation_dof
            )
            node_pairs = list(pairwise(node_uids))
            for bottom_node, top_node in node_pairs:
                bottom_elev = ops.nodeCoord(bottom_node)[elevation_dof - 1]
                top_elev = ops.nodeCoord(top_node)[elevation_dof - 1]
                for other_dof in other_dofs:
                    top_disp = ops.nodeDisp(top_node, other_dof)
                    bottom_disp = ops.nodeDisp(bottom_node, other_dof)
                    drift = np.abs(
                        (top_disp - bottom_disp) / (top_elev - bottom_elev)
                    )
                    if drift > drift_limit:
                        self.log(
                            f'Drift limit reached: {drift * 100:.2}% at dofs ({top_node}, {bottom_node}). '
                            f'Time: {curr_time:.3f} s.'
                            f'Stopping analysis.'
                        )
                        return (
                            curr_time,
                            num_times,
                            num_subdiv,
                            last_log_time,
                            'drift',
                        )  # Stop

        if num_times != 0:
            num_times -= 1
        elif num_subdiv != 0:
            num_subdiv -= 1
            num_times = 5

        return (
            curr_time,
            num_times,
            num_subdiv,
            last_log_time,
            None,
        )  # Continue analysis


@dataclass()
class ModalAnalysisSettings(AnalysisSettings):
    """Modal analysis settings."""

    num_modes: int = field(default=3)
    retrieve_basic_forces: bool = field(default=True)


@dataclass(repr=False)
class ModalAnalysis(Analysis):
    """Modal analysis."""

    load_case: ModalLoadCase = field(default_factory=ModalLoadCase)
    settings: ModalAnalysisSettings = field(default_factory=ModalAnalysisSettings)
    periods: list[float] = field(default_factory=list)
    _is_executed: bool = field(default=False, init=False)

    def run_modal(self) -> None:  # noqa: C901  # type: ignore
        """
        Run the modal analysis.

        Raises:
          ValueError: If a solver known to not work with `eigen` is
           specified.
        """
        self.initialize_logger()
        self.log('Running a modal analysis.')

        ndf = NDF[self.model.dimensionality]

        if self.settings.disable_default_recorders is True:
            self.settings.disable_default_recorders = False
            msg = (
                'Default recorders are required for '
                'modal analysis and were force-enabled.'
            )
            self.log(msg)
            print(msg)
            # TODO(JVM): turn into a warning.

        self.log('Defining model in OpenSees.')
        self.opensees_define_model()
        self.opensees_define_recorders()
        self.opensees_define_node_restraints(
            self.load_case.fixed_supports, self.load_case.elastic_supports
        )
        self.opensees_define_node_constraints(self.load_case.rigid_diaphragm)
        self.log('Defining mass in OpenSees.')
        self.opensees_define_mass(self.load_case.mass_registry)

        self.log('Setting up analysis.')
        if self.settings.system.lower() in {'sparsesym', 'sparsespd'}:
            msg = (
                f'{self.settings.solver} is unable '
                'to run a modal analysis. Use UmfPack.'
            )
            self.log(msg)
            raise ValueError(msg)

        ops.system(self.settings.system)
        ops.numberer(self.settings.numberer)
        ops.constraints(*self.settings.constraints)

        self.log('Analyzing.')
        lambda_values = np.array(ops.eigen(self.settings.num_modes))

        self.log('Calculating periods.')
        omega_values = np.sqrt(lambda_values)
        periods = 2.0 * np.pi / omega_values
        self.periods = periods
        self.log(f'Periods: {periods}')

        self.log('Retrieving node eigenvectors.')

        node_recorder = self.recorders['default_node']

        assert isinstance(node_recorder, NodeRecorder)
        nodes = node_recorder.nodes
        data = {}
        for mode in range(1, self.settings.num_modes + 1):
            for node in nodes:
                disp = ops.nodeEigenvector(node, mode)
                data[node, mode] = disp
        eigenvectors = pd.DataFrame(
            data.values(),
            index=pd.MultiIndex.from_tuples(data.keys(), names=['node', 'mode']),
            columns=range(1, ndf + 1),
        )
        eigenvectors.columns.name = 'dof'
        eigenvectors = eigenvectors.unstack(level='node')  # noqa: PD010
        eigenvectors.columns = eigenvectors.columns.reorder_levels(['node', 'dof'])
        node_order = eigenvectors.columns.get_level_values('node').unique()
        eigenvectors = eigenvectors.loc[:, node_order]
        self.recorders['default_node'].set_data(eigenvectors.copy())
        self.log('Retrieved node eigenvectors.')

        basic_force_data = {}

        if self.settings.retrieve_basic_forces:
            self.log('Obtaining basic forces for each mode.')
            # Recover basic forces
            self.log('   Wiping OpenSees domain.')
            ops.wipe()
            progress_bar = tqdm(
                range(1, self.settings.num_modes + 1),
                ncols=80,
                desc='Processing modes',
                unit='mode',
                position=0,
                leave=False,
            )
            for mode in range(1, self.settings.num_modes + 1):
                self.log(f'  Working on mode {mode}.')
                self.log('  Defining model in OpenSees.')
                self.opensees_define_model()
                self.opensees_define_recorders()
                self.opensees_define_node_restraints(
                    self.load_case.fixed_supports, self.load_case.elastic_supports
                )
                self.opensees_define_node_constraints(self.load_case.rigid_diaphragm)
                mode_eigenvectors = eigenvectors.loc[mode, :].copy()
                # ignore the node-dof pairs with a fixed constraint.
                to_drop = []
                for uid, support in self.load_case.fixed_supports.items():
                    for i, dof in enumerate(support):
                        if dof:
                            to_drop.append((uid, i + 1))
                mode_eigenvectors = mode_eigenvectors.drop(to_drop)
                if (
                    bool(
                        (
                            mode_eigenvectors.isna() | np.isinf(mode_eigenvectors)
                        ).any()
                    )
                    is True
                ):
                    self.log(
                        f'  NaNs or infs present in displacement data, skipping mode {mode}.'
                    )
                    continue

                self.log('  Setting up Sp constraints.')
                ops.timeSeries('Constant', 1)
                ops.pattern('Plain', 1, 1)

                for key, displacement in mode_eigenvectors.items():
                    node, dof = key
                    ops.sp(node, dof, displacement)

                self.log('  Setting up analysis.')
                ops.integrator('LoadControl', 0.0)
                ops.constraints('Transformation')
                ops.algorithm('Linear')
                ops.numberer(self.settings.numberer)
                ops.system(self.settings.system)
                ops.analysis('Static')

                self.log('  Analyzing.')
                out = ops.analyze(1)
                assert out == 0, 'Analysis failed.'
                # The recorders should have captured the results here.
                self.log('  Retrieving data from recorder output.')
                # TODO(JVM): read basic_force_data from the recorder, add
                # in the dict.

                # Verifying displacements are correct.
                for key, value in mode_eigenvectors.items():
                    node_uid, dof = key
                    assert np.allclose(ops.nodeDisp(node_uid, dof), value)

                self.log('   Wiping OpenSees domain.')
                # Doing this before reading the basic force recorder data
                # ensures the recorder's buffer will have been flushed.
                ops.wipe()

                if 'default_basic_force' in self.recorders:
                    basic_force_data[mode] = self.recorders[
                        'default_basic_force'
                    ].get_data()
                    basic_force_data[mode].index.name = 'mode'
                    basic_force_data[mode].index = [mode]

                progress_bar.update(1)

            progress_bar.close()
            self.log('Obtained basic forces for each mode.')
            if basic_force_data:
                self.recorders['default_basic_force'].set_data(
                    pd.concat(basic_force_data.values(), axis=0)
                )
            self.recorders['default_node'].set_data(eigenvectors)

        self.log('Analysis finished.')
        ops.wipe()
        self._is_executed = True


def _validate_result_axes(data: pd.DataFrame) -> None:
    """
    Reject duplicate labels, which cannot safely identify a response.

    Raises:
        ValueError: If a row or column label is duplicated.
    """
    if not data.index.is_unique or not data.columns.is_unique:
        msg = 'Result row and column labels must be unique.'
        raise ValueError(msg)


def _align_result_axis(reference: pd.Index, other: pd.Index, axis_name: str) -> None:
    """
    Require matching labeled axes without requiring matching order.

    Raises:
        ValueError: If labels or index-level names differ.
    """
    if (
        reference.nlevels != other.nlevels
        or list(reference.names) != list(other.names)
        or len(reference) != len(other)
        or not reference.isin(other).all()
    ):
        msg = f'Cannot align DataFrames with different {axis_name}.'
        raise ValueError(msg)


def _minmax_columns(columns: pd.Index) -> pd.MultiIndex:
    """Build adjacent max/min columns for the actual response labels."""
    prefix = (
        list(columns)
        if isinstance(columns, pd.MultiIndex)
        else [(column,) for column in columns]
    )
    return pd.MultiIndex.from_tuples(
        [(*column, bound) for column in prefix for bound in ('max', 'min')],
        names=[*columns.names, 'min/max'],
    )


def ensure_minmax_level_exists_or_add(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert responses to an envelope with a final 'min/max' level.

    Each response has adjacent max and min columns. An ordinary response
    has identical bounds. Existing envelopes must provide both bounds
    for each response and may have their columns in any order.

    Raises:
        ValueError: If response labels are ambiguous or bounds are invalid.
    """
    _validate_result_axes(data)
    columns = data.columns
    if 'min/max' not in columns.names:
        repeated_data = data.iloc[:, np.repeat(np.arange(len(columns)), 2)].copy()
        repeated_data.columns = _minmax_columns(columns)
        return repeated_data

    if columns.nlevels == 1 or list(columns.names).count('min/max') != 1:
        msg = 'An envelope must have exactly one min/max level and response labels.'
        raise ValueError(msg)
    bounds = columns.get_level_values('min/max')
    if set(bounds) != {'max', 'min'}:
        msg = 'An envelope must contain max and min bounds for every response.'
        raise ValueError(msg)

    maximum = data.xs('max', level='min/max', axis=1)
    minimum = data.xs('min', level='min/max', axis=1)
    _align_result_axis(maximum.columns, minimum.columns, 'columns')
    minimum = minimum.reindex(columns=maximum.columns)
    if minimum.gt(maximum).to_numpy().any():
        msg = 'An envelope contains a minimum greater than its maximum.'
        raise ValueError(msg)
    # Normalize to the canonical inner bound level, retaining the order of
    # the actual responses (not the Cartesian product of index levels).
    desired_columns = _minmax_columns(maximum.columns)
    if columns.names[-1] != 'min/max':
        bound_level = list(columns.names).index('min/max')
        order = [i for i in range(columns.nlevels) if i != bound_level]
        data = data.reorder_levels([*order, bound_level], axis=1)
    return data.reindex(columns=desired_columns)


def combine_single(
    df1: pd.DataFrame, df2: pd.DataFrame, action: Literal['add', 'envelope']
) -> pd.DataFrame:
    """
    Combine matching responses by addition or by their extreme values.

    Rows and columns are aligned by label, preserving the first input's
    order. Missing response or step labels and duplicate labels are errors:
    an absent result must not be interpreted as zero. Existing NaNs
    propagate instead of being replaced by a physical response of zero.

    The envelope action accepts ordinary results, existing envelopes,
    or a mixture of both. Addition requires matching response schemas.

    Raises:
        ValueError: If the action, response labels or bounds are invalid.
    """
    if action not in {'add', 'envelope'}:
        msg = 'Action must be one of `add` or `envelope`.'
        raise ValueError(msg)

    _validate_result_axes(df1)
    _validate_result_axes(df2)
    _align_result_axis(df1.index, df2.index, 'rows')
    if action == 'envelope':
        df1 = ensure_minmax_level_exists_or_add(df1)
        df2 = ensure_minmax_level_exists_or_add(df2)

    _align_result_axis(df1.columns, df2.columns, 'columns')
    df2 = df2.reindex(index=df1.index, columns=df1.columns)
    if action == 'add':
        return df1 + df2

    # Columns now have adjacent max/min pairs. Compare corresponding
    # labeled bounds and reconstruct them in the same interleaved order.
    maximum = np.maximum(df1.iloc[:, 0::2].to_numpy(), df2.iloc[:, 0::2].to_numpy())
    minimum = np.minimum(df1.iloc[:, 1::2].to_numpy(), df2.iloc[:, 1::2].to_numpy())
    values = np.stack((maximum, minimum), axis=-1).reshape(df1.shape)
    return pd.DataFrame(values, index=df1.index, columns=df1.columns)


def combine(
    dfs: list[pd.DataFrame], action: Literal['add', 'envelope']
) -> pd.DataFrame:
    """
    Combine multiple DataFrames sequentially based on the specified action.

    Args:
        dfs: List of DataFrames to combine.
        action: Action to perform:
            - 'add': Element-wise addition of the DataFrames.
            - 'envelope': Take the largest of the maxes and the
              smallest of the mins.

    Returns:
        Combined DataFrame based on the action.

    Raises:
        ValueError: If less than two DataFrames are provided.
    """
    min_df_count = 2
    if len(dfs) < min_df_count:
        msg = 'At least two DataFrames are required to combine.'
        raise ValueError(msg)

    # Combine DataFrames sequentially
    combined_df = dfs[0]
    for df in dfs[1:]:
        combined_df = combine_single(combined_df, df, action)

    return combined_df


@dataclass(repr=False)
class AnalysisRegistry:
    """Analysis registry."""

    load_case_registry: LoadCaseRegistry
    analysis_objects: dict[str, Analysis] = field(default_factory=dict)

    def run_static_batch(
        self,
        cases: dict[str, StaticCaseOptions] | None = None,
        *,
        results_directory: str | Path | None = None,
        node_results: tuple[NodeResultRequest, ...] = (),
        unit_system: str | None = None,
        continue_on_failure: bool = False,
    ) -> StaticAnalysisResults:
        """Run named static load cases and return their result set.

        By default, all registered static cases are selected, not modal or
        seismic cases. Successful analyses are retained in `analysis_objects`.
        Each case uses its own fresh OpenSees domain and results directory.

        Raises:
          StaticBatchError: If a case fails and continue_on_failure is False.
        """
        from osmg.analysis.workflow import (  # noqa: PLC0415
            StaticBatchError,
            run_static_cases,
        )

        try:
            results = run_static_cases(
                self.load_case_registry,
                cases,
                results_directory=results_directory,
                node_results=node_results,
                unit_system=unit_system,
                continue_on_failure=continue_on_failure,
            )
        except StaticBatchError as exc:
            self._store_static_results(exc.results)
            raise
        self._store_static_results(results)
        return results

    def _store_static_results(self, results: StaticAnalysisResults) -> None:
        for name in results.requested_cases:
            self.analysis_objects.pop(name, None)
        self.analysis_objects.update(results.analyses)

    def get_combined_results(
        self, recorder_name: str, combination: dict[str, float]
    ) -> pd.DataFrame:
        """
        Get results for a specific load combination.

        Raises:
          ValueError: If the recorder is not found for some load case.

        Returns:
          The results.
        """
        associated_load_cases = set(combination.keys())
        load_case_objects = {
            load_case: self.load_case_registry.find_load_case_by_name(load_case)
            for load_case in associated_load_cases
        }
        all_data = []
        for load_case_name, scale_factor in combination.items():
            load_case = load_case_objects[load_case_name]
            if recorder_name not in self.analysis_objects[load_case_name].recorders:
                msg = (
                    f'Recorder not found: {recorder_name} for load case {load_case}.'
                )
                raise ValueError(msg)
            data = (
                self.analysis_objects[load_case_name]
                .recorders[recorder_name]
                .get_data()
            )
            if isinstance(data, list):
                scaled_data = []
                for element in data:
                    assert isinstance(element, pd.DataFrame)
                    scaled_data.append(element * scale_factor)
                all_data.append(scaled_data)
                lists = True
            else:
                all_data.append(data * scale_factor)
                lists = False
        if lists:
            return [combine(item, action='add') for item in all_data]
        return combine(all_data, action='add')

    def get_combined_basic_forces(
        self,
        recorder_name: str,
        combination: dict[str, float],
        live_load_reduction_factors: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Get combined basic forces for a specific load combination.

        Raises:
          ValueError: If the recorder is not found for some load case.

        Returns:
          The results.
        """
        associated_load_cases = set(combination.keys())
        load_case_objects = {
            load_case: self.load_case_registry.find_load_case_by_name(load_case)
            for load_case in associated_load_cases
        }
        all_data = []
        for load_case_name, scale_factor in combination.items():
            load_case = load_case_objects[load_case_name]
            if recorder_name not in self.analysis_objects[load_case_name].recorders:
                msg = (
                    f'Recorder not found: {recorder_name} for load case {load_case}.'
                )
                raise ValueError(msg)
            data = self.analysis_objects[load_case_name].calculate_basic_forces(
                recorder_name,
                self.load_case_registry.model.components,
                ndm=NDM[self.load_case_registry.model.dimensionality],
                num_stations=12,
            )
            scaled_data = []
            for element in data:
                assert isinstance(element, pd.DataFrame)
                if (
                    '_live' in load_case_name
                    and live_load_reduction_factors is not None
                ):
                    element_names = element.columns.get_level_values(0)
                    reduction_factors = element_names.map(
                        live_load_reduction_factors.to_dict()
                    ).fillna(1.0)
                    scaled_data.append(element * scale_factor * reduction_factors)
                else:
                    scaled_data.append(element * scale_factor)
            all_data.append(scaled_data)
        return [combine([x[i] for x in all_data], action='add') for i in range(6)]
