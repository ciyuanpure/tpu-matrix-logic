"""Gates, compare and add built from matrix products, against integer arithmetic."""
import itertools

import pytest
import torch

from tpu_matrix_logic.gates import Gates, decode_bool, decode_int, encode_bool, encode_int


def test_truth_tables():
    g = Gates()
    for a, b, c in itertools.product((False, True), repeat=3):
        x, y, z = (encode_bool(torch.tensor(v)) for v in (a, b, c))
        for gate, expected in ((g.and_, a and b), (g.or_, a or b), (g.xor, a != b)):
            assert decode_bool(gate(x, y)).item() == expected
        assert decode_bool(g.not_(x)).item() == (not a)
        assert decode_bool(g.mux(x, y, z)).item() == (b if a else c)


@pytest.mark.parametrize('width', [1, 2, 3, 4, 5, 8])
def test_every_pair_of_small_integers(width):
    g = Gates()
    low, high = -(1 << (width - 1)), 1 << (width - 1)
    pairs = list(itertools.product(range(low, high), repeat=2))
    a, b = (torch.tensor([p[i] for p in pairs]) for i in (0, 1))
    x, y = encode_int(a, width), encode_int(b, width)
    assert torch.equal(decode_int(g.add(x, y)), (a + b - low) % (1 << width) + low)
    assert torch.equal(decode_bool(g.lt(x, y)), a < b)
    assert torch.equal(decode_bool(g.eq(x, y)), a == b)


def test_int64_extremes_random_words_and_broadcast():
    torch.manual_seed(99)
    g = Gates()
    edge = torch.tensor([-2**63, -2**62, -1, 0, 1, 2**62, 2**63 - 1])
    a = torch.cat((edge, torch.randint(-2**63, 2**63 - 1, (9,))))[:, None]
    b = torch.cat((edge, torch.randint(-2**63, 2**63 - 1, (12,))))[None, :]
    x, y = encode_int(a), encode_int(b)
    assert torch.equal(decode_int(x), a)
    assert torch.equal(decode_int(g.add(x, y)), a + b)
    assert torch.equal(decode_bool(g.lt(x, y)), a < b)
    assert torch.equal(decode_bool(g.eq(x, y)), a == b)


def test_add_and_compare_use_only_products_and_wiring():
    from torch.fx.experimental.proxy_tensor import make_fx
    g = Gates()
    x, y = encode_int(torch.tensor([1, -1])), encode_int(torch.tensor([0, 1]))
    graph = make_fx(lambda a, b: (g.add(a, b), g.lt(a, b), g.eq(a, b)))(x, y)
    targets = {str(node.target) for node in graph.graph.nodes if node.op == 'call_function'}
    logic = ('where', 'bitwise', 'logical', 'gather', 'scatter', '_local_scalar',
             'aten.eq.', 'aten.lt.', 'aten.gt.', 'aten.ge.', 'aten.le.')
    assert not {t for t in targets if any(word in t for word in logic)}
    assert any('mm' in t for t in targets)
