"""CPU-style instructions written as dense tensor operations.

Loads, stores, population count, find-first-set, compress and the like, each
without an indexing instruction. Two rules keep the results exact:

1. A matrix product only ever multiplies 0/1 selectors or integer pieces below
   256, so nothing is lost when a backend narrows FP32 matmul inputs to BF16,
   which TPUs do by default. Products run with autocast disabled.
2. Real values (logits, probabilities) move through where + sum, never through
   a product: 0 * inf is NaN.

The one-hot forms do K x N work where an index does K, so they pay off only
where indexing itself is slow. On the one TPU measured (see bench/results)
that was a narrow row being written or read by index; on a 150k-wide row the
order was reversed. For reading a row of a small constant table the two tied at
batch 1 and 1024, and indexing was about twice as fast at batch 64. The defaults
below follow those results: load_int always indexes, the others use the one-hot
form on a TPU when the row is at most DENSE_MAX_WIDTH wide. Pass dense=True or
dense=False to choose yourself.
"""
import torch

# 'xla' also names XLA's CPU and GPU backends, where one-hot is the slow choice.
DENSE_DEVICE_TYPES = {'xla', 'tpu'}
# Measured at 1,025 (one-hot wins) and 151,936 (indexing wins). Nothing in
# between was measured; the boundary is a guess, move it if you have numbers.
DENSE_MAX_WIDTH = 4096


def prefers_dense(tensor, width, dense=None):
    """Should this row width use the one-hot form on this tensor's device?"""
    if dense is not None:
        return bool(dense)
    return tensor.device.type in DENSE_DEVICE_TYPES and width <= DENSE_MAX_WIDTH


def matmul(a, b):
    """FP32 product that ignores autocast."""
    with torch.autocast(device_type=a.device.type, enabled=False):
        return a.to(torch.float32) @ b.to(torch.float32)


# --- selectors -------------------------------------------------------------

def one_hot(indices, size):
    """Address decode. int64 (...) -> bool (..., size); out-of-range rows are all False."""
    if indices.dtype != torch.int64 or type(size) is not int or size < 1:
        raise ValueError('int64 indices and a positive static size required')
    return indices.unsqueeze(-1) == torch.arange(size, device=indices.device)


def outer(a, b):
    """Joint one-hot of two one-hot codes: index = a_index * len(b) + b_index."""
    return matmul(a.unsqueeze(-1), b.unsqueeze(-2)).flatten(-2)


# --- tests and counts ------------------------------------------------------

def count(flags):
    """POPCNT over the last axis: flags @ ones."""
    ones = torch.ones(flags.shape[-1], 1, dtype=torch.float32, device=flags.device)
    return matmul(flags, ones).squeeze(-1).round().to(torch.int64)


def any_(flags):
    """Wide OR."""
    return count(flags) > 0


def all_(flags):
    """Wide AND, as NOT(OR(NOT x)), so it never compares against a large count."""
    return ~any_(~flags)


def isin(values, constants):
    """Compare against a small set of constants."""
    if constants.ndim != 1:
        raise ValueError('one-dimensional constants required')
    return any_(values.unsqueeze(-1) == constants)


# --- loads -----------------------------------------------------------------

_SIGN_CLEAR = torch.iinfo(torch.int64).max


def int_limbs(values, limbs=8):
    """int64 (...) -> FP32 (..., limbs): base-256 digits, least significant first.

    The sign bit is cleared before shifting and added back to the top digit,
    because torch_xla 2.9 turns >> on a negative int64 into a truncating
    division (-1 >> 8 gives 0 there).
    """
    if values.dtype != torch.int64 or not 1 <= limbs <= 8:
        raise ValueError('int64 values and 1..8 limbs required')
    shifts = torch.arange(limbs, device=values.device, dtype=torch.int64) * 8
    digits = ((values & _SIGN_CLEAR).unsqueeze(-1) >> shifts) & 255
    if limbs == 8:
        top = torch.arange(8, device=values.device) == 7
        digits = digits + (values < 0).unsqueeze(-1) * top * 128
    return digits.to(torch.float32)


def join_limbs(limbs):
    """Inverse of int_limbs. Eight limbs reproduce any int64 exactly."""
    weights = torch.tensor([1 << (8 * i) for i in range(limbs.shape[-1])],
                           dtype=torch.int64, device=limbs.device)
    return (limbs.round().to(torch.int64) * weights).sum(-1)


def lookup_int(selectors, table, limbs=8):
    """LOAD as a product. One-hot rows (..., N) x int64 table (N, *payload).

    Fewer than eight limbs is valid only for values in [0, 256**limbs). An
    all-False selector row returns zero.
    """
    if table.shape[0] != selectors.shape[-1]:
        raise ValueError('selector width differs from table rows')
    planes = int_limbs(table.reshape(table.shape[0], -1), limbs)
    loaded = matmul(selectors, planes.reshape(table.shape[0], -1))
    return join_limbs(loaded.reshape(selectors.shape[:-1] + table.shape[1:] + (limbs,)))


def lookup_real(selectors, payload):
    """LOAD of real values. bool rows (..., K, N), payload (..., N) -> (..., K).

    One selected value plus zeros, so NaN and inf survive. The sign of zero does not.
    """
    if selectors.dtype != torch.bool:
        raise ValueError('bool selector rows required')
    zero = torch.zeros((), dtype=payload.dtype, device=payload.device)
    return torch.where(selectors, payload.unsqueeze(-2), zero).sum(-1)


def load_int(indices, table, *, dense=False):
    """table[indices], for int64 indices and an int64 table.

    Indices must be in range. Outside it the product form gives zero, while
    plain indexing raises on CPU, wraps for negative values and clamps on XLA.
    """
    if dense:
        return lookup_int(one_hot(indices, table.shape[0]), table)
    return table[indices]


def load_real(indices, payload, *, dense=None):
    """payload.gather(-1, indices): indices (..., K) in range, payload (..., N)."""
    if prefers_dense(indices, payload.shape[-1], dense):
        return lookup_real(one_hot(indices, payload.shape[-1]), payload)
    return payload.gather(-1, indices)


# --- stores ----------------------------------------------------------------

def scatter_mask(selectors, keep=None):
    """STORE of flags. bool rows (..., K, N) [and keep (..., K)] -> bool (..., N).

    zeros(N).scatter(-1, indices, keep) as one (1, K) @ (K, N) product.
    """
    if selectors.dtype != torch.bool:
        raise ValueError('bool selector rows required')
    if keep is None:
        keep = torch.ones(selectors.shape[:-1], dtype=torch.bool, device=selectors.device)
    return matmul(keep.unsqueeze(-2), selectors).squeeze(-2) > 0.5


def store_mask(indices, size, keep=None, *, dense=None):
    """bool (..., size), True at indices[..., k] where keep[..., k].

    Indices must be in range; duplicates OR together.
    """
    if prefers_dense(indices, size, dense):
        return scatter_mask(one_hot(indices, size), keep)
    if keep is None:
        keep = torch.ones_like(indices, dtype=torch.bool)
    hits = torch.zeros(indices.shape[:-1] + (size,), dtype=torch.int64, device=indices.device)
    return hits.scatter_add(-1, indices, keep.to(torch.int64)) > 0


# --- order and packing -----------------------------------------------------

def rank_desc(values):
    """Stable descending rank from pairwise compares.

    Memory grows with the square of the last axis: a few hundred entries at
    most. NaN has no rank.
    """
    size = values.shape[-1]
    earlier = torch.ones(size, size, dtype=torch.bool, device=values.device).tril(-1)
    left, right = values.unsqueeze(-1), values.unsqueeze(-2)
    return count((right > left) | ((right == left) & earlier))


def prefix_count(flags):
    """Running count of set flags (inclusive): flags @ upper-triangular ones.

    Memory grows with the square of the last axis, here and in first_true and
    compress_int, which are built on it.
    """
    size = flags.shape[-1]
    upper = torch.ones(size, size, dtype=torch.float32, device=flags.device).triu()
    return matmul(flags, upper).round().to(torch.int64)


def first_true(flags):
    """BSF (find first set) as a one-hot bool row; all False when nothing is set."""
    return flags & (prefix_count(flags) == 1)


def compress_int(values, keep, limbs=8):
    """VPCOMPRESS. Move kept int64 entries to the front, in order, zeros after.

    Returns (packed, kept_count).
    """
    if values.shape != keep.shape or keep.dtype != torch.bool:
        raise ValueError('matching int64 values and bool keep flags required')
    if not values.shape[-1]:
        return values, count(keep)
    routes = one_hot(prefix_count(keep) - 1, values.shape[-1]) & keep.unsqueeze(-1)
    packed = matmul(routes.transpose(-1, -2), int_limbs(values, limbs))
    return join_limbs(packed), count(keep)


def pack_int(values, keep, *, dense=None):
    """Move kept int64 entries to the front: (packed, kept_count)."""
    if prefers_dense(values, values.shape[-1], dense):
        return compress_int(values, keep)
    position = (keep.to(torch.int64).cumsum(-1) - 1).clamp(min=0)
    return torch.zeros_like(values).scatter_add(-1, position, values * keep), keep.sum(-1)
