"""The same comparisons compiled by XLA, on its CPU backend. This does not use a TPU.

    PJRT_DEVICE=CPU python -m pytest tests/test_xla.py
"""
import os

import pytest

if os.environ.get('PJRT_DEVICE') != 'CPU':
    pytest.skip('needs torch_xla and PJRT_DEVICE=CPU', allow_module_level=True)
torch_xla = pytest.importorskip('torch_xla')
import torch
import torch_xla.debug.metrics as metrics

from tpu_matrix_logic import delay, gates, ops
from tpu_matrix_logic.delay import IDLE, DelayState, Tokens
from tpu_matrix_logic.sampling import reference_probs, top_k_top_p_probs, top_p_ties

DEVICE = torch_xla.device()


def to_xla(value):
    return type(value)(*(x.to(DEVICE) for x in value)) if isinstance(value, tuple) else value.to(DEVICE)


def to_cpu(value):
    return type(value)(*(x.cpu() for x in value)) if isinstance(value, tuple) else value.cpu()


def hlo(value):
    return torch_xla._XLAC._get_xla_tensors_hlo([value])


def fell_back_to_cpu():
    return [name for name in metrics.counter_names() if name.startswith('aten::')]


@pytest.mark.parametrize('autocast', [False, True])
def test_both_table_forms_follow_the_rules(autocast):
    torch.manual_seed(31)
    tokens = Tokens()
    matrix, indexed = delay.MatrixDelay().to(DEVICE), delay.IndexedDelay(151700).to(DEVICE)
    state = DelayState(torch.tensor([True, False, True]), torch.zeros(3, dtype=torch.bool),
                       torch.tensor([1, 0, 40]), torch.full((3,), IDLE))
    held, plain = to_xla(delay.encode_state(state)), to_xla(state)
    scores = torch.randn(3, 151700)
    mask, scores_there = delay.MatrixTextMask(151700).to(DEVICE), scores.to(DEVICE)
    ids = torch.tensor([tokens.audio_start, tokens.audio_gen, tokens.audio_delay, tokens.im_end, 42])
    metrics.clear_all()
    for step in range(40):
        now = torch.tensor(step, device=DEVICE)
        legal = delay.legal_text(scores, state, torch.tensor(step))
        assert torch.equal(indexed.legal_text(scores_there, plain, now).cpu(), legal)
        assert torch.equal(mask(scores_there, held, now).cpu(), legal)
        for a, b in zip(indexed.masks(plain), delay.delay_masks(state)[2:]):
            assert torch.equal(a.cpu(), b)
        text = ids[torch.randint(0, 3 if step < 37 else 5, (3,))]
        audio = torch.randint(0, 1025, (3, 32))
        expected = delay.advance(state, text, audio)
        with torch.autocast('xla', dtype=torch.bfloat16, enabled=autocast):
            held, *from_matrix = matrix(held, text.to(DEVICE), audio.to(DEVICE))
            plain, *from_index = indexed(plain, text.to(DEVICE), audio.to(DEVICE))
        for after, emitted in ((delay.decode_state(to_cpu(held)), from_matrix), (to_cpu(plain), from_index)):
            assert all(torch.equal(a, b) for a, b in zip(after, expected[0]))
            assert torch.equal(emitted[0].cpu(), expected[1]) and torch.equal(emitted[1].cpu(), expected[2])
        state = expected[0]
    assert not fell_back_to_cpu()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_narrow_sampling_has_no_scatter_and_one_sort(dtype):
    torch.manual_seed(33)
    logits = (torch.randn(32, 1025) * 3).to(dtype).to(DEVICE)
    clean = ~top_p_ties(logits, 25, .8).cpu()
    assert clean.sum() >= 16
    metrics.clear_all()
    narrow, reference = top_k_top_p_probs(logits, 25, .8), reference_probs(logits, 25, .8)
    # torch_xla 2.9 hands torch.topk to XLA as one full sort plus a slice. This counts
    # the program before XLA's own optimizations.
    assert hlo(narrow).count(' scatter(') == 0 and hlo(narrow).count(' sort(') == 1
    assert hlo(reference).count(' scatter(') == 2 and hlo(reference).count(' sort(') == 2
    assert torch.equal(narrow.cpu()[clean], reference.cpu()[clean])
    assert not fell_back_to_cpu()


def test_integer_operations_including_negative_values():
    torch.manual_seed(34)
    table = torch.tensor([151662, -2**63, 2**63 - 1, -1, 2**40 + 7, -257])
    pick = torch.tensor([4, 0, 2, 1, 3, 9, 5])
    loaded = ops.lookup_int(ops.one_hot(pick.to(DEVICE), 6), table.to(DEVICE)).cpu()
    assert torch.equal(loaded, torch.tensor([2**40 + 7, 151662, 2**63 - 1, -2**63, -1, 0, -257]))
    flags, numbers = torch.rand(3, 300) > .6, torch.randint(-2**63, 2**63 - 1, (3, 300))
    packed, kept = ops.compress_int(numbers.to(DEVICE), flags.to(DEVICE))
    for row in range(3):
        wanted = numbers[row][flags[row]]
        assert kept[row].item() == len(wanted) and torch.equal(packed[row, :len(wanted)].cpu(), wanted)
    assert torch.equal(ops.prefix_count(flags.to(DEVICE)).cpu(), flags.long().cumsum(-1))


def test_gates_on_negative_words():
    g = gates.Gates().to(DEVICE)
    a = torch.tensor([-2**63, -257, -1, 0, 1, 2**63 - 1])
    b = a.flip(0)
    x, y = gates.encode_int(a.to(DEVICE)), gates.encode_int(b.to(DEVICE))
    assert torch.equal(gates.decode_int(x).cpu(), a)
    assert torch.equal(gates.decode_int(g.add(x, y)).cpu(), a + b)
    assert torch.equal(gates.decode_bool(g.lt(x, y)).cpu(), a < b)


def test_default_form_on_an_xla_device():
    row = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    assert ops.prefers_dense(row, 1025) and not ops.prefers_dense(row, 151936)
