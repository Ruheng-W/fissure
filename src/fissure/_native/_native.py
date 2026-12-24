"""Bindings to the compiled kernels. Every array crosses by pointer; none is copied."""

from __future__ import annotations

import ctypes
import functools
import math
import os
from ctypes import POINTER, byref, c_double, c_int, c_int32, c_int64, c_void_p
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ERRORS = {
    1: MemoryError("Not enough memory for a native kernel."),
    3: ArithmeticError("The connected diffusion operator lost positive curvature."),
    4: ArithmeticError("Lost a quadrature interval to roundoff."),
}
OWN = 1 << 31
_DTYPES = {np.dtype(t): i for i, t in enumerate("f4 f8 i1 u1 i2 u2 i4 u4 i8 u8".split())}


def _ext():
    if os.name == "nt":
        return ".dll"
    return ".dylib" if os.uname().sysname == "Darwin" else ".so"


def _load():
    names = ["libfissure"]
    try:
        flags = set()
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
        if {"avx2", "fma", "bmi2"} <= flags:
            names.insert(0, "libfissure_x86-64-v3")
        if {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512cd"} <= flags:
            names.insert(0, "libfissure_x86-64-v4")
    except OSError:
        pass
    wanted = os.environ.get("FISSURE_LIBRARY")
    for path in ([Path(wanted)] if wanted else [_HERE / f"{n}{_ext()}" for n in names]):
        if path.exists():
            return ctypes.CDLL(str(path))
    raise ImportError(f"No compiled fissure kernels next to {_HERE}.")


_lib = _load()


class _Source(ctypes.Structure):
    _fields_ = [
        ("data", c_void_p), ("n", c_int64), ("d", c_int64), ("row_stride", c_int64), ("col_stride", c_int64),
        ("ptr", c_void_p), ("col", c_void_p), ("index", c_void_p), ("table", c_void_p), ("origin", c_void_p), ("mean", c_void_p), ("unit", c_double),
        ("dtype", c_int32), ("device", c_int32), ("columns", c_void_p),
    ]


class Measure(ctypes.Structure):
    """The rows of a source in canonical order, optionally on some axes."""

    _fields_ = [("source", c_void_p), ("order", c_void_p), ("n", c_int64), ("axes", c_void_p), ("rank", c_int64)]

    def __init__(self, source, order=None, axes=None):
        super().__init__(ctypes.addressof(source._c), _at(order), len(source), _at(axes), 0 if axes is None else axes.shape[1])
        self._keep = source, order, axes


class Block(ctypes.Structure):
    """Rows of a measure by position, their mean and, when at hand, their scatter matrix."""

    _fields_ = [("rows", c_void_p), ("count", c_int64), ("mean", c_void_p), ("dense", c_void_p)]


def _quota():
    """Processors a container may use at once, or infinity. Threads beyond it only stall each other."""
    root = Path("/sys/fs/cgroup")
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):
        try:
            quota, period = " ".join((root / f).read_text() for f in files).split()
            if quota.isdigit():
                return max(1, int(quota) // int(period))
        except (OSError, ValueError):
            continue
    return math.inf


@functools.cache
def _processors():
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(count, _quota())


def threads():
    """Threads for the kernels: an explicit request, or every processor at hand."""
    for name in ("FISSURE_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "")
        if value.isdigit() and int(value) > 0:
            return int(value)
    return _processors()


def _at(a):
    """Address of an array. The pointer keeps the array alive, so a temporary may be passed."""
    return None if a is None else a.ctypes.data_as(c_void_p)


def _check(status):
    if status:
        raise _ERRORS.get(status, RuntimeError("A native kernel failed."))


def _convert(args):
    for a in args:
        if a is None or isinstance(a, np.ndarray):
            yield _at(a)
        elif isinstance(a, (int, np.integer)):
            yield c_int64(int(a))
        elif isinstance(a, float):
            yield c_double(a)
        else:
            yield a


class Source:
    """Rows of a matrix with a location and a unit, read where the caller keeps them.

    ``index`` lists the rows; ``None`` takes all of them. Entries from ``OWN``
    on count rows of ``table``, in binary64. With ``device`` large neighbour
    searches among the rows may run on a CUDA device.
    """

    def __init__(self, raw, index=None, origin=None, unit=1.0, mean=None, table=None, device=False):
        self.raw, self.table, (n, self.d) = raw, table, raw.shape
        ptr = col = None
        strides = (0, 0)
        data = raw if isinstance(raw, np.ndarray) else raw.data
        if data.dtype == bool:
            data = data.view(np.uint8)
        if data.dtype not in _DTYPES or not data.dtype.isnative or not data.flags.aligned:
            data = data.astype(np.float32 if self.narrow else np.float64)
        if isinstance(raw, np.ndarray):
            strides = data.strides
        else:
            ptr, col = np.ascontiguousarray(raw.indptr, np.int64), np.ascontiguousarray(raw.indices, np.int32)
        self._keep = data, ptr, col
        self._c = _Source(_at(data), n, self.d, *strides, _at(ptr), _at(col), None, _at(table), None, None, 1.0,
                          _DTYPES[data.dtype], device)
        self._take(index)
        self.relocate(np.zeros(self.d) if origin is None else origin, unit, np.zeros(self.d) if mean is None else mean)

    def _take(self, index):
        self.index = index
        self.n = self._c.n = self.raw.shape[0] if index is None else len(index)
        self._c.index = None if index is None else index.ctypes.data

    @property
    def narrow(self):
        """Whether binary32 holds every value of this type."""
        kind = self.raw.dtype
        return kind.kind in "fiub" and np.can_cast(kind, np.float32)

    def relocate(self, origin, unit, mean):
        self.origin, self.unit, self.mean = origin, unit, mean
        self._c.origin, self._c.unit, self._c.mean = origin.ctypes.data, unit, mean.ctypes.data

    def _view(self):
        # Not copy.copy: that goes through __reduce__, which gathers the rows.
        other = object.__new__(Source)
        other.__dict__.update(self.__dict__)
        other._c = type(self._c).from_buffer_copy(self._c)
        return other

    def select(self, rows):
        """The same matrix, location and unit, for some of the rows."""
        other = self._view()
        other._take(np.ascontiguousarray(rows if self.index is None else self.index[rows], dtype=np.uint32))
        return other

    def restrict(self, columns):
        """The same rows, location and unit, in some of the columns of the matrix."""
        other = self._view()
        other._columns = np.ascontiguousarray(columns, dtype=np.uint32)
        other.d = other._c.d = len(columns)
        other._c.columns = other._columns.ctypes.data
        other.relocate(self.origin[columns], self.unit, self.mean[columns])
        return other

    def __len__(self):
        return self.n

    def __reduce__(self):
        rows = self.raw
        if self.table is not None:
            own = self.index >= OWN
            rows = rows[np.where(own, 0, self.index)].astype(np.float64)
            rows[own] = self.table[self.index[own] - OWN]
        elif self.index is not None:
            rows = rows[self.index]
        return Source, (rows, None, self.origin, self.unit, self.mean)

    def digest(self):
        """A number that changes when any value of the rows does."""
        out = np.empty(1, np.uint64)
        call("fissure_digest", self.ref, out)
        return int(out[0])

    def load(self):
        """All rows, normalized, as a new array."""
        out = np.empty((self.n, self.d))
        call("fissure_load", self.ref, out)
        return out

    @property
    def ref(self):
        return byref(self._c)


def call(name, *args):
    """Run a parallel kernel on arrays (by pointer), integers and floats."""
    _check(getattr(_lib, name)(*_convert(args), c_int(threads())))


def serial(name, *args):
    """Run a kernel that takes no thread count."""
    _check(getattr(_lib, name)(*_convert(args)))


def driver():
    """Whether the machine has a driver for CUDA devices."""
    return bool(_lib.fissure_driver())


def gpu():
    """Whether a CUDA device can be used; opens it."""
    return bool(_lib.fissure_gpu())


def call_int(name):
    """A constant of the kernels."""
    f = getattr(_lib, name)
    f.restype = c_int64
    return f()


def pointers(arrays):
    """Addresses of a list of arrays, null for None."""
    return (c_void_p * len(arrays))(*(None if a is None else a.ctypes.data for a in arrays))


# Matrix algebra runs in the kernels: numpy's own is not safe to call from
# several threads at once and keeps buffers for every processor.
def matmul(a, b):
    """Matrix product; a one-dimensional operand is a row on the left, a column on the right."""
    left = a[None, :] if a.ndim == 1 else a
    right = b[:, None] if b.ndim == 1 else b
    (m, d), p = left.shape, right.shape[1]
    out = np.zeros((m, p))
    if d and out.size:
        call("fissure_product", np.ascontiguousarray(left), m, d, np.ascontiguousarray(right), p, out)
    return out.reshape(a.shape[:-1] + b.shape[1:])


def eigh(a):
    """Ascending eigenvalues of a symmetric matrix and the eigenvectors as columns."""
    values, rows = np.empty(len(a)), np.empty(a.shape)
    call("fissure_eigen", np.ascontiguousarray(a), len(a), values, rows)
    return values, rows.T


def svd(a):
    """Thin singular decomposition u, s, v without the directions that vanish."""
    m, n = a.shape
    room = min(m, n)
    u, s, v = np.empty(m * room), np.empty(room), np.empty(n * room)
    rank = count("fissure_svd", np.ascontiguousarray(a), m, n, u, s, v)
    return u[: m * rank].reshape(m, rank), s[:rank], v[: n * rank].reshape(rank, n)


def count(name, *args):
    """Run a kernel that returns how many results it wrote."""
    f = getattr(_lib, name)
    f.restype = c_int64
    found = f(*_convert(args), c_int(threads()))
    if found < 0:
        raise MemoryError("Not enough memory for a native kernel.")
    return found


class Upright:
    """A right factor packed once for many products."""

    def __init__(self, table):
        make = _lib.fissure_upright
        make.restype = c_void_p
        self.handle = c_void_p(make(_at(np.ascontiguousarray(table)), *map(c_int64, table.shape), c_int(threads())))
        if not self.handle:
            raise MemoryError("Not enough memory for a native kernel.")

    def __del__(self):
        handle, self.handle = getattr(self, "handle", None), None
        if handle:
            _lib.fissure_upright_free(handle)


class Metric:
    """Common metric of blocks: one row's share of their pooled scatter plus that of the centres."""

    def __init__(self, pooled, centres, n):
        make = _lib.fissure_metric
        make.restype = c_void_p
        free = np.empty(1)
        k, d = centres.shape
        handle = make(_at(np.ascontiguousarray(pooled)), c_int64(d), _at(np.ascontiguousarray(centres)), c_int64(k),
                      c_double(n), _at(free), c_int(threads()))
        if not handle:
            raise ArithmeticError("The pooled scatter lost positive definiteness.")
        self.handle, self.dimension = c_void_p(handle), float(free[0])

    def __del__(self):
        handle, self.handle = getattr(self, "handle", None), None
        if handle:
            _lib.fissure_metric_free(handle)


class Contacts:
    """The reversible contact measure, owned by the kernels and viewed as arrays."""

    def __init__(self, sites, spread, count, idx, columns, width, population, inverse, state):
        make = _lib.fissure_contacts
        make.restype = c_void_p
        n = len(sites)
        self._handle = make(sites.ref, _at(spread), _at(count), _at(idx), c_int64(idx.shape[1]), c_int64(columns), _at(width),
                            _at(population), _at(inverse), _at(state), c_int(threads()))
        if not self._handle:
            raise MemoryError("Not enough memory for the contact graph.")
        nnz, clock = c_int64(), c_double()
        ptr, col, w, v = (c_void_p() for _ in range(4))
        _lib.fissure_contacts_view(c_void_p(self._handle), byref(nnz), byref(ptr), byref(col), byref(w), byref(v), byref(clock))
        self.n, self.nnz, self.clock, self.state = n, nnz.value, clock.value, state

        def view(p, kind, size):
            return np.ctypeslib.as_array(ctypes.cast(p, POINTER(kind)), (size,)) if size else np.empty(0, kind)

        self.ptr = view(ptr, c_int64, n + 1)
        self.col = view(col, ctypes.c_uint16, self.nnz)
        self.w = view(w, c_double, self.nnz)
        self.v = view(v, c_double, n)

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self.ptr = self.col = self.w = self.v = None
            _lib.fissure_contacts_free(c_void_p(handle))

    def components(self):
        labels = np.empty(self.n, np.int32)
        f = _lib.fissure_components
        f.restype = c_int64
        return f(c_int64(self.n), _at(self.ptr), _at(self.col), _at(labels), c_int(threads())), labels

    def propose(self):
        labels = np.empty(self.n, np.int32)
        state = self.state
        call("fissure_propose", self.n, self.ptr, self.col, self.w, state, labels)
        return labels

    def quotient(self, labels):
        """Contacts between groups as (ptr, col, weight) rows."""
        k = int(labels.max()) + 1
        f = _lib.fissure_contract
        f.restype = c_int64
        room = min(self.nnz, k * k)
        labels = np.ascontiguousarray(labels, dtype=np.int32)
        ptr, col, w = np.empty(k + 1, np.int64), np.empty(room, np.int32), np.empty(room)
        size = f(c_int64(self.n), _at(self.ptr), _at(self.col), _at(self.w), _at(labels), c_int32(k), c_int64(room),
                 _at(ptr), _at(col), _at(w), c_int(threads()))
        if not 0 <= size <= room:
            raise MemoryError("Not enough memory to contract the contact graph.")
        return ptr, col[:size].copy(), w[:size].copy()

    def arrange(self, labels):
        """Hand the contacts over to a layout with one contiguous range per label."""
        layout = Arrangement(self, np.ascontiguousarray(labels, dtype=np.int32))
        self.__del__()
        return layout


class Arrangement:
    """Contacts of labelled sites, arranged for solving pairs of label sets."""

    def __init__(self, contacts, labels):
        make = _lib.fissure_arrange
        make.restype = c_void_p
        self._handle = make(c_int64(contacts.n), _at(contacts.ptr), _at(contacts.col), _at(contacts.w), _at(contacts.v),
                            _at(labels), c_int64(int(labels.max()) + 1), c_int(threads()))
        if not self._handle:
            raise MemoryError("Not enough memory to arrange the contact graph.")

    def __del__(self):
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            _lib.fissure_arrange_free(c_void_p(handle))

    def pairs(self, pairs):
        """Residual, conductance, perimeter and mass of pairs of label sets."""
        out = np.empty((len(pairs), 4))
        call("fissure_pairs", c_void_p(self._handle), len(pairs), *self._lists([labels for pair in pairs for labels in pair]), out)
        return out

    def mouths(self, sets, conducts):
        """The same of single label sets against all other conducting labels as one conductor without end."""
        out = np.empty((len(sets), 4))
        call("fissure_mouths", c_void_p(self._handle), len(sets), *self._lists(sets), conducts, out)
        return out

    @staticmethod
    def _lists(sets):
        """Starts and members of some label sets, end to end."""
        start = np.zeros(len(sets) + 1, np.int64)
        np.cumsum([len(s) for s in sets], out=start[1:])
        return start, np.array([b for s in sets for b in s], np.int32)


def multilevel(ptr, col, w):
    """Block moves on a small mesh of integer weights, from singletons."""
    n = len(ptr) - 1
    labels = np.empty(n, np.int32)
    call("fissure_multilevel", n, np.ascontiguousarray(ptr, dtype=np.int64), np.ascontiguousarray(col, dtype=np.uint16),
         np.ascontiguousarray(w, dtype=np.float64), labels)
    return labels
