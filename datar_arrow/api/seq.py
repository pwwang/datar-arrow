from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datar.core.utils import logger
from datar.apis.base import (
    rep,
    c_,
    length,
    lengths,
    order,
    sort,
    rank,
    rev,
    sample,
    seq,
    seq_along,
    seq_len,
    match,
)
from ..utils import make_array, is_scalar, wrap_arrow_result


@rep.register(object, backend="arrow")
def _rep(
    x,
    times=1,
    length=None,
    each=1,
):
    x = make_array(x)
    xtype = x.type
    times = make_array(times)
    length = make_array(length)
    each = make_array(each)
    if len(times) == 1:
        times = times[0]
    if len(length) >= 1:
        if len(length) > 1:
            logger.warning(
                "[datar_arrow] " "In rep(...): first element used of 'length' argument"
            )
        length = length[0]
    if len(each) == 1:
        each = each[0]

    if not is_scalar(times):
        if len(times) != len(x):
            raise ValueError(
                "Invalid times argument, expect length " f"{len(x)}, got {len(times)}"
            )

        if not isinstance(each, int) or each != 1:
            raise ValueError("Unexpected each argument when times is an iterable.")

    if is_scalar(times) and isinstance(times, int):
        x = make_array(np.tile(np.repeat(x, each), times), dtype=xtype)
    else:
        x = make_array(np.repeat(x, times), dtype=xtype)

    if length is None:
        return x

    repeats = length // len(x) + 1
    x = np.tile(x, repeats)

    return make_array(x[:length], dtype=xtype)


@c_.register(object, backend="arrow")
@wrap_arrow_result
def _c(*args):
    return pa.concat_arrays(
        [
            (
                make_array(xi).storage
                if is_scalar(xi)
                else c_(
                    *xi,
                    __backend="arrow",  # type: ignore
                    __ast_fallback="normal",  # type: ignore
                ).storage
            )
            for xi in args
        ]
    )


@length.register(object, backend="arrow")
def _length(x):
    return len(make_array(x))


@lengths.register(object, backend="arrow")
def _lengths(x) -> pa.IntegerArray:
    return (
        make_array(1) if is_scalar(x) else make_array([len(make_array(xi)) for xi in x])
    )


@order.register(object, backend="arrow")
def _order(x, decreasing: bool = False, na_last: bool = True):
    x = make_array(x)
    nulls = np.asarray(pc.is_null(x.storage), dtype=bool)
    if not nulls.any():
        out = np.asarray(pc.sort_indices(x.storage))
        return make_array(out[::-1] if decreasing else out)

    # Sort the non-null values first and place the nulls at the front or the
    # back. Filling with +/-inf only works for numbers; object arrays (strings
    # with None) need the nulls kept out of the comparison.
    keep = np.flatnonzero(~nulls)
    sub = make_array(x.storage.take(pa.array(keep, type=pa.int64())))
    out = keep[np.asarray(pc.sort_indices(sub.storage))]
    if decreasing:
        out = out[::-1]

    null_idx = np.flatnonzero(nulls)
    if na_last:
        return make_array(np.concatenate([out, null_idx]))
    return make_array(np.concatenate([null_idx, out]))


@sort.register(object, backend="arrow")
def _sort(x, decreasing: bool = False, na_last: bool = True):
    x = make_array(x)
    idx = order(
        x,
        decreasing=decreasing,
        na_last=na_last,
        __ast_fallback="normal",  # type: ignore
        __backend="arrow",  # type: ignore
    )
    return x.take(idx)


@rank.register(object, backend="arrow")
def _rank(x, na_last: bool = True, ties_method: str = "average"):
    if not na_last:
        raise NotImplementedError("na_last=False is not supported yet")

    try:
        from scipy import stats
    except ImportError as imperr:  # pragma: no cover
        raise ImportError(
            "`rank` requires `scipy` package.\n" "Try: pip install -U scipy"
        ) from imperr

    # R's ties methods use different names in scipy
    ties_method = {"first": "ordinal"}.get(ties_method, ties_method)
    return make_array(stats.rankdata(x, method=ties_method))


@rev.register(object, backend="arrow")
def _rev(x):
    return make_array(x)[::-1]


@sample.register(object, backend="arrow")
def _sample(
    x,
    size: int | None = None,
    replace: bool = False,
    prob: float | np.ndarray | None = None,
):
    x = make_array(x)
    size = len(x) if size is None else int(size)

    return make_array(
        np.random.choice(x, size, replace=replace, p=prob),
        dtype=x.type,
    )


@seq.register(object, backend="arrow")
def _seq(
    from_,
    to=None,
    by=None,
    length_out=None,
    along_with=None,
):
    if along_with is not None:
        return seq_along(
            along_with,
            __backend="arrow",  # type: ignore
            __ast_fallback="normal",  # type: ignore
        )

    if not is_scalar(from_):
        return seq_along(
            from_,
            __backend="arrow",  # type: ignore
            __ast_fallback="normal",  # type: ignore
        )

    if length_out is not None and from_ is None and to is None:
        return seq_len(
            length_out,
            __backend="arrow",  # type: ignore
            __ast_fallback="normal",  # type: ignore
        )

    if from_ is None:
        from_ = 1
    elif to is None:
        from_, to = 1, from_

    if to is None:  # pragma: no cover
        to = from_

    if length_out is not None:
        # R: seq(from, to, length.out = n) divides the interval into n - 1
        # steps, so the sequence always reaches `to`.
        #   seq(1, 5, length.out = 3) -> 1 3 5
        length_int = int(length_out)
        if length_int <= 0:
            return make_array([])
        if length_int == 1:
            return make_array([from_])
        by = (float(to) - float(from_)) / float(length_int - 1)
        length_out = length_int
    elif by is None:
        by = 1 if to > from_ else -1
        length_out = to - from_ + 1 if to > from_ else from_ - to + 1
    else:
        length_out = (to - from_ + 1.1 * by) // by

    out = [from_ + n * by for n in range(int(length_out))]
    # R keeps the sequence integral when both ends are integral and the step
    # lands on whole numbers.
    integral_ends = isinstance(from_, int) and isinstance(to, int)
    if integral_ends and all(float(val).is_integer() for val in out):
        out = [int(val) for val in out]
    return make_array(out)


@seq_along.register(object, backend="arrow")
def _seq_along(x):
    return make_array(np.arange(len(make_array(x))) + 1)


@seq_len.register((list, tuple, pa.Array), backend="arrow")
def _seq_len_obj(length_out):
    if len(length_out) > 1:
        logger.warning(
            "[datar_arrow] In seq_len(...): "
            "first element used of 'length_out' argument"
        )

    length_out = length_out[0]
    if isinstance(length_out, pa.Scalar):
        length_out = length_out.as_py()
    return make_array(np.arange(length_out) + 1)


@seq_len.register(
    (
        int,
        np.integer,
        pa.Int8Scalar,
        pa.Int16Scalar,
        pa.Int32Scalar,
        pa.Int64Scalar,
    ),
    backend="arrow",
)
def _seq_len_int(length_out):
    length_out = length_out.as_py() if isinstance(length_out, pa.Scalar) else length_out
    return make_array(np.arange(length_out) + 1)


@match.register(object, backend="arrow")
def _match(x, table, nomatch=-1):
    sorter = np.argsort(table)
    searched = np.searchsorted(table, x, sorter=sorter).ravel()
    out = sorter.take(searched, mode="clip")
    out[~np.isin(x, table)] = nomatch
    return make_array(out)
