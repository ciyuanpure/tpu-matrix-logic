"""Rules against the upstream statements, then every table form against the rules."""
import itertools

import pytest
import torch

from tpu_matrix_logic import delay, gates
from tpu_matrix_logic.delay import IDLE, DelayState, Tokens

SMALL = Tokens(0, 1, 2, 3, 4, 5)
SETTINGS = [(32, Tokens(), 1024, 151700), (2, SMALL, 8, 8), (7, Tokens(10, 11, 12, 13, 14, 15), 99, 40)]
DEVICES = ['cpu'] + ['cuda'] * torch.cuda.is_available()


def every_state(n_vq, lengths):
    delayed = list(range(n_vq + 1)) + [IDLE]
    rows = list(itertools.product((False, True), (False, True), lengths, delayed))
    return DelayState(*(torch.tensor([row[i] for row in rows]) for i in range(4)))


def token_kinds(tokens, vocab):
    return list(tokens) + [6 if 6 not in tokens else 7, vocab - 1]


def to(device, value):
    return DelayState(*(x.to(device) for x in value)) if isinstance(value, DelayState) else value.to(device)


def same(actual, expected):
    for a, b in zip((*actual[0], *actual[1:]), (*expected[0], *expected[1:])):
        assert a.dtype == b.dtype and torch.equal(a.cpu(), b)


def upstream_step(state, sampled_text, sampled_audio, n_vq, tokens, audio_pad):
    """The state updates of MossTTSDelayModel.generate, statement by statement.

    From moss_tts_delay/modeling_moss_tts.py at 6d24d68 (Apache-2.0, Copyright
    2026 OpenMOSS and the HuggingFace Inc. team), with the sampled ids passed in.
    """
    is_audio, is_stopping, audio_lengths, delayed_lengths = (x.clone() for x in state)
    batch_size = len(is_audio)
    next_text = torch.full((batch_size,), tokens.pad)
    next_text[~is_stopping & (delayed_lengths < n_vq)] = tokens.audio_delay
    is_audio_eos = ~is_stopping & (delayed_lengths == n_vq)
    next_text[is_audio_eos] = tokens.audio_end
    is_audio[is_audio_eos] = False
    sampling_text = ~is_stopping & (delayed_lengths > n_vq)
    next_text[sampling_text] = sampled_text[sampling_text]
    is_audio[next_text == tokens.audio_start] = True
    is_stopping[next_text == tokens.im_end] = True
    channels = torch.arange(n_vq).expand(batch_size, n_vq)
    pre_audio = audio_lengths.unsqueeze(1) > channels
    post_audio = channels > delayed_lengths.unsqueeze(1) - 1
    post_audio[delayed_lengths == IDLE] = True
    next_audio = torch.where(pre_audio & post_audio, sampled_audio, audio_pad)
    audio_lengths[(next_text == tokens.audio_start) | (next_text == tokens.audio_gen)
                  | (next_text == tokens.audio_delay)] += 1
    audio_lengths[next_text == tokens.audio_end] = 0
    delayed_lengths[(delayed_lengths == IDLE) & (next_text == tokens.audio_delay)] = 0
    delayed_lengths[delayed_lengths != IDLE] += 1
    delayed_lengths[delayed_lengths > n_vq] = IDLE
    return DelayState(is_audio, is_stopping, audio_lengths, delayed_lengths), next_text, next_audio


def upstream_text_mask(logits, state, time_step, n_vq, tokens):
    """The masking statements of the same generate(), just before text is sampled."""
    is_audio, is_stopping, _, delayed_lengths = (x.clone() for x in state)
    logits = logits.clone()
    is_audio[~is_stopping & (delayed_lengths == n_vq)] = False
    pre_exclude_mask0 = torch.tensor([tokens.pad, tokens.audio_gen, tokens.audio_delay, tokens.audio_end])
    pre_exclude_mask1 = torch.ones(logits.shape[-1]).bool()
    pre_exclude_mask1[[tokens.audio_gen, tokens.audio_delay]] = False
    logits[~is_audio] = logits[~is_audio].index_fill(-1, pre_exclude_mask0, float('-inf'))
    logits[is_audio] = logits[is_audio].masked_fill(pre_exclude_mask1, float('-inf'))
    if time_step == 0:
        logits[..., tokens.audio_delay] = float('-inf')
    if time_step <= n_vq:
        logits[..., tokens.im_end] = float('-inf')
    return logits


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('n_vq,tokens,audio_pad,vocab', SETTINGS)
def test_every_form_matches_upstream_on_every_state(n_vq, tokens, audio_pad, vocab, device):
    torch.manual_seed(21)
    matrix = delay.MatrixDelay(n_vq, tokens, audio_pad).to(device)
    indexed = delay.IndexedDelay(vocab, n_vq, tokens, audio_pad).to(device)
    # Nothing looks past min(audio_lengths, n_vq), so these lengths are all of them.
    state = every_state(n_vq, [*range(n_vq + 2), 5000])
    rows, here = len(state.is_audio), to(device, state)
    for token in token_kinds(tokens, vocab):
        text, audio = torch.full((rows,), token), torch.randint(0, audio_pad + 1, (rows, n_vq))
        expected = upstream_step(state, text, audio, n_vq, tokens, audio_pad)
        sampled = to(device, text), to(device, audio)
        same(delay.advance(here, *sampled, n_vq, tokens, audio_pad), expected)
        same(indexed(here, *sampled), expected)
        after, *emitted = matrix(delay.encode_state(here, n_vq), *sampled)
        same((delay.decode_state(after, n_vq), *emitted), expected)
        assert torch.equal(after.length.argmax(-1).cpu(), expected[0].audio_lengths.clamp(max=n_vq))


def test_gate_level_version_matches_the_rules():
    torch.manual_seed(42)
    # Any int64 is a legal input here, so cross the signs and the overflow points too.
    lengths = [-2**63, -1, 0, 1, 31, 32, 33, 2**63 - 1]
    kinds = token_kinds(Tokens(), 151700)
    rows = list(itertools.product((False, True), (False, True), lengths, lengths, kinds))
    state = DelayState(*(torch.tensor([row[i] for row in rows]) for i in range(4)))
    text = torch.tensor([row[4] for row in rows])
    audio = torch.randint(0, 1025, (len(rows), 32))
    after, *emitted = gates.GateDelay()(gates.encode_state(state), gates.encode_int(text), gates.encode_int(audio))
    same((gates.decode_state(after), *(gates.decode_int(x) for x in emitted)), delay.advance(state, text, audio))


def test_long_trajectories_stay_identical():
    torch.manual_seed(22)
    tokens, matrix, indexed = Tokens(), delay.MatrixDelay(), delay.IndexedDelay(151700)
    state = DelayState(torch.rand(64) > .5, torch.zeros(64, dtype=torch.bool),
                       torch.randint(0, 3, (64,)), torch.full((64,), IDLE))
    held, plain = delay.encode_state(state), state
    ids = torch.tensor(list(tokens) + [42])
    weights = torch.tensor([.05, .1, .02, .5, .1, .01, .22])
    for _ in range(400):
        text = ids[torch.multinomial(weights, 64, replacement=True)]
        audio = torch.randint(0, 1025, (64, 32))
        expected = delay.advance(state, text, audio)
        plain, *emitted = indexed(plain, text, audio)
        same((plain, *emitted), expected)
        held, *emitted = matrix(held, text, audio)
        same((delay.decode_state(held), *emitted), expected)
        assert torch.equal(held.core.sum(-1), torch.ones(64)) and torch.equal(held.length.sum(-1), torch.ones(64))
        state = expected[0]


@pytest.mark.parametrize('n_vq,tokens,audio_pad,vocab', SETTINGS)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_text_mask_and_live_heads(n_vq, tokens, audio_pad, vocab, dtype):
    torch.manual_seed(23)
    matrix = delay.MatrixTextMask(vocab, n_vq, tokens)
    indexed = delay.IndexedDelay(vocab, n_vq, tokens, audio_pad)
    state = every_state(n_vq, [0, 1, n_vq, 5000])
    masks = indexed.masks(state)
    assert all(torch.equal(a, b) for a, b in zip(masks, delay.delay_masks(state, n_vq)[2:]))
    state = every_state(n_vq, [1])      # the text mask does not depend on audio_lengths
    text_sampled = delay.delay_masks(state, n_vq)[2]
    logits = torch.randn(len(state.is_audio), vocab).to(dtype)
    logits[0, 6], logits[1, 6], logits[2, 7] = float('nan'), -0., float('inf')
    bits = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[dtype]
    for time_step in (0, 1, n_vq, n_vq + 1, 900):
        expected = delay.legal_text(logits, state, torch.tensor(time_step), n_vq, tokens).view(bits)
        upstream = upstream_text_mask(logits, state, time_step, n_vq, tokens).view(bits)
        assert torch.equal(expected[text_sampled], upstream[text_sampled])
        assert torch.equal(matrix(logits, delay.encode_state(state, n_vq), time_step).view(bits), expected)
        assert torch.equal(indexed.legal_text(logits, state, time_step).view(bits), expected)


def test_states_outside_the_table_are_rejected():
    good = DelayState(torch.tensor([True]), torch.tensor([False]), torch.tensor([1]), torch.tensor([IDLE]))
    delay.encode_state(good)
    for field, value in (('delayed_lengths', 33), ('delayed_lengths', -1), ('audio_lengths', -1)):
        with pytest.raises(ValueError):
            delay.encode_state(good._replace(**{field: torch.tensor([value])}))
    with pytest.raises(ValueError):
        delay.IndexedDelay(8, 2, SMALL._replace(pad=-1), 8)


def test_reading_by_row_number_never_asks_the_host():
    from torch.fx.experimental.proxy_tensor import make_fx
    indexed = delay.IndexedDelay(8, 2, SMALL, 8)

    def step(is_audio, is_stopping, lengths, delayed, logits, time_step, text, audio):
        state = DelayState(is_audio, is_stopping, lengths, delayed)
        return indexed.masks(state), indexed.legal_text(logits, state, time_step), indexed(state, text, audio)
    state = every_state(2, [0, 1, 2])
    rows = len(state.is_audio)
    graph = make_fx(step)(*state, torch.randn(rows, 8), torch.tensor(1), torch.zeros(rows, dtype=torch.int64),
                          torch.zeros(rows, 2, dtype=torch.int64))
    targets = [str(node.target) for node in graph.graph.nodes if node.op == 'call_function']
    assert targets and not [t for t in targets if 'nonzero' in t or '_local_scalar' in t]


@pytest.mark.parametrize('autocast', [False, True])
def test_matrix_step_is_a_few_products_without_indexing(autocast):
    from torch.fx.experimental.proxy_tensor import make_fx
    kernel = delay.MatrixDelay()
    state = DelayState(torch.tensor([True, False]), torch.tensor([False, True]),
                       torch.tensor([1, 32]), torch.tensor([IDLE, 32]))
    text, audio = torch.tensor([151656, 151645]), torch.zeros(2, 32, dtype=torch.int64)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
        graph = make_fx(kernel)(delay.encode_state(state), text, audio)
        after, *emitted = kernel(delay.encode_state(state), text, audio)
    targets = [str(node.target) for node in graph.graph.nodes if node.op == 'call_function']
    assert not [t for t in targets if any(word in t for word in
                                          ('scatter', 'gather', 'sort', 'index', 'nonzero', '_local_scalar'))]
    assert len([t for t in targets if 'mm' in t or 'matmul' in t]) <= 8
    assert after.core.dtype == after.length.dtype == torch.float32
    same((delay.decode_state(after), *emitted), delay.advance(state, text, audio))
