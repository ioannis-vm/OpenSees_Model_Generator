"""Unit tests for load case and related functions."""

import numpy as np
import pandas as pd
import pytest

from osmg.analysis.solver import (
    combine,
    combine_single,
    ensure_minmax_level_exists_or_add,
)


class TestAddMinMaxLevel:
    """Tests the `ensure_minmax_level_exists_or_add` function."""

    def test_ensure_minmax_level_exists_or_add_single_level(self) -> None:
        """Test adding 'min/max' level to a single-level MultiIndex DataFrame."""
        test_df = pd.DataFrame(
            [[1, 2], [3, 4]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )
        result = ensure_minmax_level_exists_or_add(test_df)

        expected_columns = pd.MultiIndex.from_tuples(
            [
                ('a', 'x', 'max'),
                ('a', 'x', 'min'),
                ('a', 'y', 'max'),
                ('a', 'y', 'min'),
            ],
            names=['level_1', 'level_2', 'min/max'],
        )
        assert result.columns.equals(expected_columns)
        assert np.allclose(result.iloc[:, 0::2].to_numpy(), test_df.to_numpy())
        assert np.allclose(result.iloc[:, 1::2].to_numpy(), test_df.to_numpy())

    def test_ensure_minmax_level_exists_or_add_existing_level(self) -> None:
        """Does not alter a DataFrame with an existing 'min/max' level."""
        has_minmax = pd.DataFrame(
            [[2, 1, 4, 3], [6, 5, 8, 7]],
            columns=pd.MultiIndex.from_tuples(
                [
                    ('a', 'x', 'max'),
                    ('a', 'x', 'min'),
                    ('a', 'y', 'max'),
                    ('a', 'y', 'min'),
                ],
                names=['level_1', 'level_2', 'min/max'],
            ),
        )
        result = ensure_minmax_level_exists_or_add(has_minmax)
        pd.testing.assert_frame_equal(result, has_minmax)


class TestCombineSingle:
    """Tests the `combine_single` function."""

    def setup_method(self) -> None:
        """Set up common test data."""
        self.df1 = pd.DataFrame(
            [[1, 2], [3, 4]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )
        self.df2 = pd.DataFrame(
            [[5, 6], [7, 8]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )

    def test_combine_add(self) -> None:
        """Test the 'add' action in combine."""
        result = combine_single(self.df1, self.df2, 'add')
        expected = pd.DataFrame(
            [[6, 8], [10, 12]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')],
                names=['level_1', 'level_2'],
            ),
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_combine_envelope(self) -> None:
        """Test the 'envelope' action in combine."""
        result = combine_single(self.df1, self.df2, 'envelope')
        expected = pd.DataFrame(
            [[5, 1, 6, 2], [7, 3, 8, 4]],
            columns=pd.MultiIndex.from_tuples(
                [
                    ('a', 'x', 'max'),
                    ('a', 'x', 'min'),
                    ('a', 'y', 'max'),
                    ('a', 'y', 'min'),
                ],
                names=['level_1', 'level_2', 'min/max'],
            ),
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_combine_invalid_action(self) -> None:
        """An invalid action raises a ValueError."""
        with pytest.raises(
            ValueError, match=r'Action must be one of `add` or `envelope`.'
        ):
            combine_single(self.df1, self.df2, 'invalid')  # type: ignore

    def test_combine_different_columns(self) -> None:
        """Combining DataFrames with different columns raises an error."""
        df3 = pd.DataFrame(
            [[9], [10]],  # Adjust to match the number of columns
            columns=pd.MultiIndex.from_tuples(
                [('b', 'z')], names=['level_1', 'level_2']
            ),
        )
        with pytest.raises(
            ValueError, match='Cannot align DataFrames with different columns'
        ):
            combine_single(self.df1, df3, 'add')


class TestCombine:
    """Tests the `combine` function."""

    def setup_method(self) -> None:
        """Set up common test data."""
        self.df1 = pd.DataFrame(
            [[1, 2], [3, 4]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )
        self.df2 = pd.DataFrame(
            [[5, 6], [7, 8]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )
        self.df3 = pd.DataFrame(
            [[9, 10], [11, 12]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')], names=['level_1', 'level_2']
            ),
        )

    def test_combine_add(self) -> None:
        """Test combining  DataFrames with the 'add' action."""
        result = combine([self.df1, self.df2, self.df3], 'add')
        expected = pd.DataFrame(
            [[15, 18], [21, 24]],
            columns=pd.MultiIndex.from_tuples(
                [('a', 'x'), ('a', 'y')],
                names=['level_1', 'level_2'],
            ),
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_combine_envelope(self) -> None:
        """Test combining  DataFrames with the 'envelope' action."""
        result = combine([self.df1, self.df2, self.df3], 'envelope')
        expected = pd.DataFrame(
            [[9, 1, 10, 2], [11, 3, 12, 4]],
            columns=pd.MultiIndex.from_tuples(
                [
                    ('a', 'x', 'max'),
                    ('a', 'x', 'min'),
                    ('a', 'y', 'max'),
                    ('a', 'y', 'min'),
                ],
                names=['level_1', 'level_2', 'min/max'],
            ),
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_combine_insufficient_dataframes(self) -> None:
        """Test that combining fewer than two DataFrames raises a ValueError."""
        with pytest.raises(
            ValueError, match=r'At least two DataFrames are required to combine.'
        ):
            combine([self.df1], 'add')

    def test_combine_different_columns(self) -> None:
        """Test combining  DataFrames with mismatched columns raises an error."""
        df4 = pd.DataFrame(
            [[1], [2]],
            columns=pd.MultiIndex.from_tuples(
                [('b', 'z')], names=['level_1', 'level_2']
            ),
        )
        with pytest.raises(
            ValueError, match='Cannot align DataFrames with different columns'
        ):
            combine([self.df1, self.df2, df4], 'add')

    def test_combine_invalid_action(self) -> None:
        """Test that an invalid action raises a ValueError."""
        with pytest.raises(
            ValueError, match=r'Action must be one of `add` or `envelope`.'
        ):
            combine([self.df1, self.df2], 'invalid')  # type: ignore


def test_sparse_three_level_envelope_and_alignment() -> None:
    """Real element/station/component labels are not a Cartesian product."""
    columns = pd.MultiIndex.from_tuples(
        [(10, 0.0, 'Fx'), (20, 0.5, 'Mz'), (10, 1.0, 'Fx')],
        names=['element', 'station', 'response'],
    )
    index = pd.Index([0.0, 1.0], name='time')
    first = pd.DataFrame([[-3, 7, 1], [10, -2, 4]], columns=columns, index=index)
    second = pd.DataFrame([[-1, -5, 3], [6, 3, -8]], columns=columns, index=index)
    second = second.iloc[::-1, ::-1]
    combined = combine_single(first, second, 'envelope')
    assert combined.index.equals(index)
    expected = pd.DataFrame(
        [[-1, -3, 7, -5, 3, 1], [10, 6, 3, -2, 4, -8]],
        columns=ensure_minmax_level_exists_or_add(first).columns,
        index=index,
    )
    pd.testing.assert_frame_equal(combined, expected)
    pd.testing.assert_frame_equal(
        combine_single(first, second, 'add'), first + second.reindex_like(first)
    )


def test_existing_envelope_with_different_bound_level_order() -> None:
    """Align existing extrema even when the bounds level is not the last."""
    ordinary = pd.DataFrame(
        [[0.5, -3.0]], columns=pd.Index(['Fx', 'Mz'], name='response')
    )
    bounds = pd.DataFrame(
        [[-2.0, 1.0, -4.0, -1.0]],
        columns=pd.MultiIndex.from_tuples(
            [('min', 'Fx'), ('max', 'Fx'), ('min', 'Mz'), ('max', 'Mz')],
            names=['min/max', 'response'],
        ),
    )
    expected = pd.DataFrame(
        [[1.0, -2.0, -1.0, -4.0]],
        columns=ensure_minmax_level_exists_or_add(ordinary).columns,
    )
    pd.testing.assert_frame_equal(
        combine_single(ordinary, bounds, 'envelope'), expected
    )


@pytest.mark.parametrize('action', ['add', 'envelope'])
def test_missing_step_labels(action: str) -> None:
    """A result at a different step cannot be combined by row position."""
    first = pd.DataFrame([[1], [2]], columns=['Fx'], index=[0, 1])
    second = pd.DataFrame([[3], [4]], columns=['Fx'], index=[0, 2])
    with pytest.raises(ValueError, match='different rows'):
        combine_single(first, second, action)  # type: ignore[arg-type]


@pytest.mark.parametrize('action', ['add', 'envelope'])
def test_duplicate_labels(action: str) -> None:
    """Duplicated identifiers make physical response alignment ambiguous."""
    first = pd.DataFrame([[1, 2]], columns=['Fx', 'Fx'])
    with pytest.raises(ValueError, match='must be unique'):
        combine_single(first, first, action)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ('labels', 'values'),
    [
        ([('Fx', 'max'), ('Mz', 'min')], [[1, 2]]),
        ([('Fx', 'max'), ('Fx', 'min')], [[-1, 2]]),
    ],
)
def test_invalid_envelope(
    labels: list[tuple[str, str]], values: list[list[int]]
) -> None:
    """Reject incomplete and reversed bounds rather than hiding the mistake."""
    invalid = pd.DataFrame(
        values,
        columns=pd.MultiIndex.from_tuples(labels, names=['response', 'min/max']),
    )
    with pytest.raises(ValueError, match=r'different columns|minimum greater'):
        ensure_minmax_level_exists_or_add(invalid)


def test_envelope_nan_and_mixed_numeric_types() -> None:
    """Unknown responses stay unknown and mixed dtypes retain fractions."""
    first = pd.DataFrame([[1, 2]], columns=['Fx', 'Mz'])
    second = pd.DataFrame([[1.25, np.nan]], columns=['Fx', 'Mz'])
    result = combine_single(first, second, 'envelope')
    assert result['Fx', 'max'].iloc[0] == pytest.approx(1.25)
    assert np.isnan(result['Mz', 'max'].iloc[0])
    assert np.isnan(result['Mz', 'min'].iloc[0])
