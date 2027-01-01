"""Recorder objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from osmg.core.uid_object import UIDObject


@dataclass
class Recorder(UIDObject):
    """Recorder base class."""

    file_name: str
    # TODO(JVM): figure out binary format.

    def __post_init__(self) -> None:
        """Post-initialization."""
        self._data = None

    def ops_args(self) -> list[object]:
        """Obtain the OpenSees arguments."""
        msg = 'Child classes should implement this.'
        raise NotImplementedError(msg)

    def get_data(self) -> pd.DataFrame:
        """Retrieve the data."""
        msg = 'Child classes should implement this.'
        raise NotImplementedError(msg)

    def set_data(self, data: pd.DataFrame) -> None:
        """Overwrite the data."""
        self._data = data

    def clear_data(self) -> None:
        """Clear data."""
        self._data = None


@dataclass
class NodeRecorder(Recorder):
    """
    OpenSees Node recorder.

    The Node recorder type records the response of a number of nodes
    at every converged step.

    Note: I haven't been able to get the `eigen` type working.

    https://opensees.berkeley.edu/wiki/index.php?title=Node_Recorder
    """

    recorder_type: Literal['Node', 'EnvelopeNode']
    nodes: tuple[int, ...]
    dofs: tuple[int, ...]
    response_type: Literal[
        'disp', 'vel', 'accel', 'incrDisp', 'reaction', 'rayleighForces'
    ]
    number_of_significant_digits: int
    output_time: bool | None
    delta_t: float | None = field(default=None)
    time_series_tag: int | None = field(default=None)

    def ops_args(self) -> list[object]:
        """
        Obtain the OpenSees arguments.

        Returns:
          The OpenSees arguments.
        """
        output: list[object] = [
            self.recorder_type,
            '-file',
            self.file_name,
            '-precision',
            self.number_of_significant_digits,
        ]
        if self.time_series_tag:
            output.extend(
                [
                    '-timeSeries',
                    self.time_series_tag,
                ]
            )
        if self.output_time:
            output.extend(['-time'])
        if self.delta_t:
            output.extend(['-dT', self.delta_t])
        output.extend(['-node', *self.nodes])
        output.extend(['-dof', *self.dofs])
        output.append(self.response_type)
        return output

    def get_data(self) -> pd.DataFrame:
        """
        Retrieve the data.

        Returns:
          The data.
        """
        if self.recorder_type == 'EnvelopeNode':
            raise NotImplementedError

        if self._data is None:
            index_col = 0 if self.output_time else None
            data = pd.read_csv(
                self.file_name,
                sep=' ',
                index_col=index_col,
                header=None,
                engine='pyarrow',
            )
            data = data.astype(float)
            header_data = [(node, dof) for node in self.nodes for dof in self.dofs]
            data.columns = pd.MultiIndex.from_tuples(
                header_data, names=('node', 'dof')
            )
            data.index.name = 'time' if self.output_time else None
            self._data = data
        return self._data


@dataclass
class DriftRecorder(Recorder):
    """
    OpenSees Drift recorder.

    The Drift type records the displacement drift between two
    nodes. The drift is taken as the ratio between the prescribed
    relative displacement and the specified distance between the
    nodes.
    https://opensees.berkeley.edu/wiki/index.php?title=Node_Recorder
    """

    nodes_i: tuple[int, ...]
    nodes_j: tuple[int, ...]
    perpendicular_directions: tuple[int, ...]
    dofs: tuple[int, ...]
    file_name: str
    number_of_significant_digits: int
    output_time: bool
    # delta_t: float | None = field(default=None)

    def ops_args(self) -> list[object]:
        """
        Obtain the OpenSees arguments.

        Returns:
          The OpenSees arguments.
        """
        output: list[object] = [
            'Drift',
            '-file',
            self.file_name,
            '-precision',
            self.number_of_significant_digits,
        ]
        if self.output_time:
            output.extend(['-time'])
        # if self.delta_t:
        #     output.extend(['-dT', self.delta_t])
        output.extend(['-iNode', *self.nodes_i])
        output.extend(['-jNode', *self.nodes_j])
        output.extend(['-dof', *self.dofs])
        output.extend(['-perpDirn', *self.perpendicular_directions])
        # TODO(JVM): see if delta_t is supported.
        return output


@dataclass
class ElementRecorder(Recorder):
    """
    OpenSees Element recorder.

    The Element recorder type records the response of a number of
    elements at every converged step. The response recorded is
    element-dependent and also depends on the arguments which are
    passed to the setResponse() element method.
    https://opensees.berkeley.edu/wiki/index.php?title=Node_Recorder
    """

    recorder_type: Literal['Element', 'EnvelopeElement']
    elements: tuple[int, ...]
    element_arguments: tuple[str, ...]
    file_name: str
    number_of_significant_digits: int | None
    output_time: bool
    delta_t: float | None = field(default=None)
    # One ordered set of native response labels per element tag. The
    # widths may differ. If omitted, preserve the legacy beam-end layout.
    response_components: dict[int, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        """Validate any explicit response schema and initialize the cache.

        Raises:
            ValueError: Schema and recorder element IDs or labels are inconsistent.
        """
        super().__post_init__()
        if self.response_components is not None:
            if (
                not self.elements
                or len(set(self.elements)) != len(self.elements)
                or set(self.elements) != set(self.response_components)
            ):
                msg = 'Response schema must describe every recorded element exactly once.'
                raise ValueError(msg)
            for labels in self.response_components.values():
                if (
                    not labels
                    or not all(isinstance(label, str) and label for label in labels)
                    or len(set(labels)) != len(labels)
                ):
                    msg = 'Each element response must have unique, nonempty labels.'
                    raise ValueError(msg)

    def ops_args(self) -> list[object]:
        """
        Obtain the OpenSees arguments.

        Returns:
          The OpenSees arguments.
        """
        output: list[object] = [
            self.recorder_type,
            '-file',
            self.file_name,
        ]
        if self.number_of_significant_digits:
            output.extend(
                [
                    '-precision',
                    self.number_of_significant_digits,
                ]
            )
        if self.output_time:
            output.extend(['-time'])
        if self.delta_t:
            output.extend(['-dT', self.delta_t])
        output.extend(['-ele', *self.elements])
        output.extend([*self.element_arguments])
        return output

    def get_data(self, *, update_index: bool = True) -> pd.DataFrame:
        """Retrieve the raw data, or apply the specified response column schema.

        Raises:
            ValueError: If the response width does not match the requested schema.
        """
        if self.recorder_type == 'EnvelopeElement':
            raise NotImplementedError

        if self._data is None:
            index_col = 0 if self.output_time else None
            data = pd.read_csv(
                self.file_name,
                sep=' ',
                index_col=index_col,
                header=None,
                engine='pyarrow',
            )
            data = data.astype(float)
            data.index.name = 'time' if self.output_time else None
            self._data = data
        # Cache the raw samples; choosing a view must not change later reads.
        data = self._data.copy()
        if not update_index:
            data.columns = pd.RangeIndex(data.shape[1])
            return data
        if isinstance(data.columns, pd.MultiIndex):
            # set_data() is also used to install already-indexed modal results.
            return data
        if self.response_components is not None:
            headers = [
                (element, label)
                for element in self.elements
                for label in self.response_components[element]
            ]
            names = ('element', 'response')
        else:
            # Legacy two-station beam response.
            if not self.elements or data.shape[1] % (2 * len(self.elements)):
                msg = 'Non-beam response requires explicit response_components.'
                raise ValueError(msg)
            num_dof = data.shape[1] // (2 * len(self.elements))
            headers = [
                (element, station, dof)
                for element in self.elements
                for station in (0.00, 1.00)
                for dof in range(1, num_dof + 1)
            ]
            names = ('element', 'station', 'dof')
        if len(headers) != data.shape[1]:
            msg = (
                f'Recorder schema expects {len(headers)} response columns; '
                f'file contains {data.shape[1]}.'
            )
            raise ValueError(msg)
        data.columns = pd.MultiIndex.from_tuples(headers, names=names)
        return data
