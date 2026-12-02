import pytest  # noqa: F401
from datar.base import which, which_max, which_min
from .utils import assert_iterable_equal, assert_equal


def test_which():
    assert_iterable_equal(which([True, False, True]), [0, 2])


def test_which_min():
    assert_equal(which_min([1, 2, 3]), 0)


def test_which_max():
    assert_equal(which_max([1, 2, 3]), 2)


def test_which_na_is_not_true():
    """R: which(c(1, NA, 3)) -> 1 3. NA is not TRUE."""
    import pyarrow as pa

    assert_iterable_equal(which(pa.array([1, None, 3])), [0, 2])
    assert_iterable_equal(which(pa.array([True, None, True])), [0, 2])
    assert_iterable_equal(which(pa.array([None, None])), [])


def test_which_min_max_ignore_na():
    """R's which.min()/which.max() skip NAs."""
    import pyarrow as pa

    assert_equal(which_min(pa.array([5, None, 2])), 2)
    assert_equal(which_max(pa.array([5, None, 2])), 0)
    assert_iterable_equal(which_min(pa.array([None, None])), [])
    assert_iterable_equal(which_max(pa.array([None, None])), [])
