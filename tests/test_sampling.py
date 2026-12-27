"""Top-k / top-p without a second sort, against the sort-and-scatter version."""
import pytest
import torch

from tpu_matrix_logic.sampling import reference_probs, top_k_top_p_probs, top_p_ties


DEVICES = ['cpu'] + ['cuda'] * torch.cuda.is_available()


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.isnan(), b.isnan())
    assert torch.equal(a.nan_to_num(nan=3.), b.nan_to_num(nan=3.))


@pytest.mark.parametrize('shape,top_k,top_p', [
    ((3, 151700), 50, 1.), ((3, 151700), 50, .9), ((2, 1025), 25, .8), ((62, 1025), 25, .8),
    ((4, 1025), 25, None), ((4, 9), 25, .8), ((4, 1025), 1, .8), ((4, 1025), 25, 0.), ((5, 1025), 25, .3)])
@pytest.mark.parametrize('device,dtype', [('cpu', torch.bfloat16)] + [(d, torch.float32) for d in DEVICES])
def test_probabilities_are_identical(shape, top_k, top_p, device, dtype):
    torch.manual_seed(11)
    logits = (torch.randn(shape) * 3).to(device, dtype)
    # Only a cut between two equal probabilities may differ; FP32 has none here.
    clean = ~top_p_ties(logits, top_k, top_p)
    assert clean.all() if dtype == torch.float32 else clean.any()
    expected = reference_probs(logits, top_k, top_p)[clean]
    for dense in (None, False, True):
        same(top_k_top_p_probs(logits, top_k, top_p, dense=dense)[clean], expected)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_ties_at_the_top_k_boundary_pick_the_same_ids(dtype):
    torch.manual_seed(15)
    logits = (torch.randn(3, 1025) * 3).to(dtype)
    logits[0, :60] = 9.
    for dense in (False, True):
        same(top_k_top_p_probs(logits, 25, None, dense=dense), reference_probs(logits, 25, None))


def test_rows_with_inf_nan_and_a_single_candidate():
    logits = torch.randn(4, 1025)
    logits[1] = torch.where(torch.arange(1025) == 0, 0., -float('inf'))
    logits[2, 7], logits[3, 9] = float('nan'), float('inf')
    for dense in (False, True):
        same(top_k_top_p_probs(logits, 25, .8, dense=dense), reference_probs(logits, 25, .8))


def test_the_entry_that_reaches_top_p_exactly_does_not_cut_the_next_one():
    # Worked by hand: probabilities .5 .5 0, and the running sum has to exceed .5.
    logits, expected = torch.tensor([[0., 0., -float('inf')]]), torch.tensor([[.5, .5, 0.]])
    same(reference_probs(logits, 2, .5), expected)
    for dense in (False, True):
        same(top_k_top_p_probs(logits, 2, .5, dense=dense), expected)


def test_without_top_k_nothing_changes():
    torch.manual_seed(12)
    logits = torch.randn(3, 200)
    for top_k in (None, 0):
        same(top_k_top_p_probs(logits, top_k, .8), reference_probs(logits, top_k, .8))


def test_a_tie_across_the_cut_is_reported():
    logits = torch.full((1, 40), -20.)
    logits[0, :4] = torch.tensor([2., 1., 1., 0.])
    probabilities = torch.softmax(logits, -1)[0]
    between = (probabilities[0] + probabilities[1] * .5).item()
    assert top_p_ties(logits, 25, between).item()
    assert not top_p_ties(logits, 25, .999999).item()


def test_neither_form_sorts_the_vocabulary():
    from torch.fx.experimental.proxy_tensor import make_fx
    logits = torch.randn(2, 64)

    def names(function):
        return {str(n.target) for n in make_fx(function)(logits).graph.nodes if n.op == 'call_function'}
    dense = names(lambda x: top_k_top_p_probs(x, 25, .8, dense=True))
    assert not [t for t in dense if any(word in t for word in ('scatter', 'sort', 'gather', 'index'))]
    assert not [t for t in names(lambda x: top_k_top_p_probs(x, 25, .8, dense=False)) if 'sort' in t]
    assert [t for t in names(lambda x: reference_probs(x, 25, .8)) if 'sort' in t]
