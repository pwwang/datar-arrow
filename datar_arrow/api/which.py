import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datar.apis.base import (
    which,
    which_min,
    which_max,
)
from ..utils import make_array


@which.register(object, backend="arrow")
def _which(x):
    # NA is not TRUE in R: which(c(1, NA, 3)) -> 1 3
    x = make_array(x)
    if pa.types.is_boolean(x.type):
        keep = pc.fill_null(x.storage, False)
    else:
        keep = pc.if_else(
            pc.is_valid(x.storage),
            pc.not_equal(x.storage, 0),
            pa.scalar(False),
        )
    return make_array(np.flatnonzero(keep.to_numpy(zero_copy_only=False)))


@which_min.register(object, backend="arrow")
def _which_min(x):
    # R's which.min() ignores NAs
    x = make_array(x)
    smallest = pc.min(x.storage, skip_nulls=True)
    if not smallest.is_valid:
        return make_array(np.array([], dtype=np.int64))
    return make_array(np.array([pc.index(x.storage, smallest).as_py()]))


@which_max.register(object, backend="arrow")
def _which_max(x):
    # R's which.max() ignores NAs
    x = make_array(x)
    largest = pc.max(x.storage, skip_nulls=True)
    if not largest.is_valid:
        return make_array(np.array([], dtype=np.int64))
    return make_array(np.array([pc.index(x.storage, largest).as_py()]))
