"""Control logic that stays on the accelerator: tables, matrix products, no host round trips."""
from .ops import (all_, any_, compress_int, count, first_true, isin, load_int, load_real,
                  lookup_int, lookup_real, one_hot, outer, pack_int, prefix_count, rank_desc,
                  scatter_mask, store_mask)

__all__ = ['all_', 'any_', 'compress_int', 'count', 'first_true', 'isin', 'load_int', 'load_real',
           'lookup_int', 'lookup_real', 'one_hot', 'outer', 'pack_int', 'prefix_count', 'rank_desc',
           'scatter_mask', 'store_mask']
