"""Each dense operation against the ordinary torch operation it stands in for."""
import pytest
import torch

from tpu_matrix_logic import ops

INDEXING = ('scatter', 'gather', 'sort', 'index', 'topk', 'isin', 'nonzero', '_local_scalar')


def traced(function, *arguments):
    from torch.fx.experimental.proxy_tensor import make_fx
    graph = make_fx(function)(*arguments)
    return [str(node.target) for node in graph.graph.nodes if node.op == 'call_function']


def test_count_any_all_isin():
    torch.manual_seed(1)
    flags = torch.rand(5, 7, 300) > .5
    flags[0, 0], flags[0, 1] = False, True
    assert torch.equal(ops.count(flags), flags.sum(-1))
    assert torch.equal(ops.any_(flags), flags.any(-1))
    assert torch.equal(ops.all_(flags), flags.all(-1))
    values, constants = torch.randint(0, 40, (6, 9)), torch.tensor([3, 17, 39, 151662])
    assert torch.equal(ops.isin(values, constants), torch.isin(values, constants))


def test_limbs_round_trip_int64_extremes():
    values = torch.tensor([-2**63, -2**62, -257, -256, -1, 0, 1, 255, 256, 151662, 2**62, 2**63 - 1])
    assert torch.equal(ops.join_limbs(ops.int_limbs(values)), values)
    small = torch.tensor([0, 255, 256, 65535, 151662])
    assert torch.equal(ops.join_limbs(ops.int_limbs(small, 3)), small)


def test_lookup_int_matches_indexing():
    torch.manual_seed(2)
    table = torch.randint(-2**63, 2**63 - 1, (37, 3, 2))
    table[0, 0, 0], table[1, 0, 0] = -2**63, 2**63 - 1
    indices = torch.randint(0, 37, (4, 11))
    assert torch.equal(ops.lookup_int(ops.one_hot(indices, 37), table), table[indices])
    outside = ops.lookup_int(ops.one_hot(torch.tensor([-1, 37, 5]), 37), table[:, 0, 0])
    assert torch.equal(outside, torch.tensor([0, 0, table[5, 0, 0].item()]))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float64])
def test_lookup_real_keeps_nan_and_inf(dtype):
    torch.manual_seed(3)
    payload = torch.randn(4, 50).to(dtype)
    payload[0, 3], payload[1, 4], payload[2, 5] = float('nan'), float('inf'), -float('inf')
    indices = torch.randint(0, 50, (4, 9))
    indices[0, 0], indices[1, 0], indices[2, 0] = 3, 4, 5
    actual, expected = ops.lookup_real(ops.one_hot(indices, 50), payload), payload.gather(-1, indices)
    assert actual.dtype == dtype
    assert torch.equal(actual.isnan(), expected.isnan())
    assert torch.equal(actual.nan_to_num(nan=7.), expected.nan_to_num(nan=7.))


def test_scatter_mask_with_duplicate_indices():
    torch.manual_seed(4)
    indices, keep = torch.randint(0, 60, (3, 5, 25)), torch.rand(3, 5, 25) > .4
    rows = ops.one_hot(indices, 60)
    everything = torch.zeros(3, 5, 60, dtype=torch.bool).scatter(-1, indices, torch.ones_like(keep))
    assert torch.equal(ops.scatter_mask(rows), everything)
    kept = torch.zeros(3, 5, 60, dtype=torch.int64).scatter_add(-1, indices, keep.long()) > 0
    assert torch.equal(ops.scatter_mask(rows, keep), kept)


def test_rank_is_the_stable_descending_sort_position():
    torch.manual_seed(5)
    values = torch.randint(0, 6, (8, 25)).float()
    order = torch.sort(values, dim=-1, descending=True, stable=True).indices
    expected = torch.empty_like(order).scatter(-1, order, torch.arange(25).expand(8, 25))
    assert torch.equal(ops.rank_desc(values), expected)


def test_prefix_count_first_true_compress():
    torch.manual_seed(6)
    flags = torch.rand(6, 400) > .7
    flags[0] = False
    assert torch.equal(ops.prefix_count(flags), flags.long().cumsum(-1))
    first = ops.first_true(flags)
    assert torch.equal(first.sum(-1), flags.any(-1).long())
    assert torch.equal(first[1:].float().argmax(-1), flags[1:].float().argmax(-1))
    values = torch.randint(-2**63, 2**63 - 1, (6, 400))
    packed, kept = ops.compress_int(values, flags)
    for row in range(6):
        wanted = values[row][flags[row]]
        assert kept[row].item() == len(wanted)
        assert torch.equal(packed[row, :len(wanted)], wanted)
        assert not packed[row, len(wanted):].any()


def test_dense_forms_contain_no_indexing_or_host_reads():
    indices, table = torch.randint(0, 30, (2, 5)), torch.randint(0, 1000, (30,))
    flags, values, payload = torch.rand(2, 30) > .5, torch.randint(0, 99, (2, 30)), torch.randn(2, 30)

    def everything(indices, table, flags, values, payload):
        rows = ops.one_hot(indices, 30)
        return (ops.lookup_int(rows, table), ops.lookup_real(rows, payload), ops.scatter_mask(rows),
                ops.rank_desc(payload), ops.first_true(flags), ops.compress_int(values, flags),
                ops.isin(values, table[:4]), ops.all_(flags))
    targets = traced(everything, indices, table, flags, values, payload)
    assert not [t for t in targets if any(word in t for word in INDEXING)]
    assert any('mm' in t or 'matmul' in t for t in targets)


def test_products_stay_exact_under_bf16_autocast():
    indices, table = torch.tensor([0, 2, 1]), torch.tensor([151662, 2**40 + 123, -9])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loaded = ops.lookup_int(ops.one_hot(indices, 3), table)
        counted = ops.count(torch.ones(4, 301, dtype=torch.bool))      # BF16 has no 301
    assert torch.equal(loaded, table[indices])
    assert torch.equal(counted, torch.full((4,), 301))


def test_both_forms_agree_and_default_to_indexing_off_tpu():
    torch.manual_seed(7)
    table, indices = torch.randint(-2**63, 2**63 - 1, (40, 3)), torch.randint(0, 40, (5, 12))
    payload, keep = torch.randn(5, 40), torch.rand(5, 12) > .5
    values = torch.randint(-2**63, 2**63 - 1, (5, 12))
    assert not ops.prefers_dense(indices, 40) and ops.prefers_dense(indices, 10**6, True)
    for dense in (False, True):
        assert torch.equal(ops.load_int(indices, table, dense=dense), table[indices])
    for dense in (None, False, True):
        assert torch.equal(ops.load_real(indices, payload, dense=dense), payload.gather(-1, indices))
    for arguments in ((indices, 40), (indices, 40, keep)):
        assert torch.equal(ops.store_mask(*arguments, dense=False), ops.store_mask(*arguments, dense=True))
    for a, b in zip(ops.pack_int(values, keep, dense=False), ops.pack_int(values, keep, dense=True)):
        assert torch.equal(a, b)


def test_empty_rows():
    for shape in ((0,), (3, 0)):
        values, keep = torch.zeros(shape, dtype=torch.int64), torch.zeros(shape, dtype=torch.bool)
        for a, b in zip(ops.pack_int(values, keep, dense=False), ops.pack_int(values, keep, dense=True)):
            assert torch.equal(a, b)


def test_default_on_a_tpu_depends_on_row_width():
    class OnTpu:
        device = torch.device('xla')
    assert ops.prefers_dense(OnTpu, 1025) and not ops.prefers_dense(OnTpu, 151936)
