"""The literal version: every AND, OR, compare and add as its own matrix product.

A bit is a pair (is 0, is 1). A two-input gate joins two pairs into a one-hot
of length 4 and multiplies it with a 4 x 2 truth table; words are 64 such bits
and addition is a prefix adder built from gates. It is exact, and far too slow
to use: a 4 x 2 product leaves a matrix unit almost empty, and one step of the
MOSS-TTS state machine takes thousands of operations. It is kept as the
baseline that shows why whole blocks of logic are tabulated instead.

GateDelay restates the MOSS-TTS rules of delay.py (Apache-2.0), see NOTICE.
"""
import itertools
from typing import NamedTuple

import torch

from .delay import DelayState, Tokens
from .ops import matmul, outer

_SIGN_CLEAR = torch.iinfo(torch.int64).max


def encode_bool(value):
    bits = value.to(torch.float32)
    return torch.stack((1 - bits, bits), -1)


def decode_bool(value):
    return value[..., 1].to(torch.bool)


def encode_int(value, width=64):
    """int64 -> two's-complement bit pairs, least significant first."""
    if not 1 <= width <= 64 or value.dtype != torch.int64:
        raise ValueError('int64 input and a bit width in [1, 64] required')
    shifts = torch.arange(width, device=value.device, dtype=torch.int64)
    # The sign bit is read from the comparison: see ops.int_limbs for why
    # negative values are never shifted.
    bits = ((value & _SIGN_CLEAR).unsqueeze(-1) >> shifts) & 1
    if width == 64:
        bits = torch.where(shifts == 63, (value < 0).unsqueeze(-1).to(torch.int64), bits)
    return encode_bool(bits)


def decode_int(value):
    width = value.shape[-2]
    weights = [1 << i for i in range(width - 1)] + [-(1 << (width - 1))]
    weights = torch.tensor(weights, device=value.device, dtype=torch.int64)
    return (value[..., 1].to(torch.int64) * weights).sum(-1)


class Gates(torch.nn.Module):
    """Boolean gates, 64-bit compare and add on encoded bits."""

    def __init__(self):
        super().__init__()
        table = lambda rows: torch.tensor(rows, dtype=torch.float32)
        self.register_buffer('zero', table([1, 0]))
        self.register_buffer('not_table', table([[0, 1], [1, 0]]))
        for name, gate in (('and_table', lambda a, b: a & b), ('or_table', lambda a, b: a | b),
                           ('xor_table', lambda a, b: a ^ b)):
            self.register_buffer(name, table(
                [[1 - gate(a, b), gate(a, b)] for a, b in itertools.product((0, 1), repeat=2)]))

    def not_(self, a):
        return matmul(a, self.not_table)

    def and_(self, a, b):
        return matmul(outer(a, b), self.and_table)

    def or_(self, a, b):
        return matmul(outer(a, b), self.or_table)

    def xor(self, a, b):
        return matmul(outer(a, b), self.xor_table)

    def mux(self, control, yes, no):
        """yes if control else no, bit by bit."""
        return self.or_(self.and_(control, yes), self.and_(self.not_(control), no))

    def word_mux(self, control, yes, no):
        return self.mux(control.unsqueeze(-2), yes, no)

    def all_(self, bits):
        while bits.shape[-2] > 1:
            even = bits.shape[-2] // 2 * 2
            bits = torch.cat((self.and_(bits[..., :even:2, :], bits[..., 1:even:2, :]),
                              bits[..., even:, :]), -2)
        return bits[..., 0, :]

    def add(self, a, b):
        """Two's-complement sum with a parallel-prefix carry chain."""
        self._check(a, b)
        half_sum = self.xor(a, b)
        propagate, generate = half_sum, self.and_(a, b)
        stride = 1
        while stride < a.shape[-2]:
            carried = self.or_(generate[..., stride:, :],
                               self.and_(propagate[..., stride:, :], generate[..., :-stride, :]))
            passed = self.and_(propagate[..., stride:, :], propagate[..., :-stride, :])
            generate = torch.cat((generate[..., :stride, :], carried), -2)
            propagate = torch.cat((propagate[..., :stride, :], passed), -2)
            stride *= 2
        no_carry = self.zero.expand(generate.shape[:-2] + (1, 2))
        return self.xor(half_sum, torch.cat((no_carry, generate[..., :-1, :]), -2))

    def eq(self, a, b):
        self._check(a, b)
        return self.all_(self.not_(self.xor(a, b)))

    def lt(self, a, b):
        """Signed a < b."""
        self._check(a, b)
        equal, less = self.not_(self.xor(a, b)), self.and_(self.not_(a), b)
        while less.shape[-2] > 1:
            even = less.shape[-2] // 2 * 2
            high = slice(1, even, 2)
            low = slice(0, even, 2)
            less = torch.cat((self.or_(less[..., high, :], self.and_(equal[..., high, :], less[..., low, :])),
                              less[..., even:, :]), -2)
            equal = torch.cat((self.and_(equal[..., low, :], equal[..., high, :]), equal[..., even:, :]), -2)
        sign_a, sign_b = a[..., -1, :], b[..., -1, :]
        return self.mux(self.xor(sign_a, sign_b), sign_a, less[..., 0, :])

    @staticmethod
    def _check(a, b):
        if a.shape[-2:] != b.shape[-2:] or a.shape[-1] != 2:
            raise ValueError('encoded words of the same bit width required')


class GateState(NamedTuple):
    is_audio: torch.Tensor
    is_stopping: torch.Tensor
    audio_lengths: torch.Tensor
    delayed_lengths: torch.Tensor


def encode_state(state):
    return GateState(encode_bool(state.is_audio), encode_bool(state.is_stopping),
                     encode_int(state.audio_lengths), encode_int(state.delayed_lengths))


def decode_state(state):
    return DelayState(decode_bool(state.is_audio), decode_bool(state.is_stopping),
                      decode_int(state.audio_lengths), decode_int(state.delayed_lengths))


class GateDelay(Gates):
    """delay.advance() out of gates only. Inputs and outputs are encoded."""

    def __init__(self, n_vq=32, tokens=Tokens(), audio_pad=1024):
        super().__init__()
        words = dict(pad=tokens.pad, start=tokens.audio_start, end=tokens.audio_end,
                     gen=tokens.audio_gen, delay=tokens.audio_delay, im_end=tokens.im_end,
                     audio_pad=audio_pad, n_vq=n_vq, idle=2**63 - 1, plus_one=1, minus_one=-1, nil=0)
        for name, value in words.items():
            self.register_buffer(name, encode_int(torch.tensor(value, dtype=torch.int64)))
        self.register_buffer('channels', encode_int(torch.arange(n_vq)))

    def forward(self, state, sampled_text, sampled_audio):
        delayed = state.delayed_lengths
        running = self.not_(state.is_stopping)
        forced_delay = self.and_(running, self.lt(delayed, self.n_vq))
        forced_end = self.and_(running, self.eq(delayed, self.n_vq))
        sample_text = self.and_(running, self.lt(self.n_vq, delayed))
        started = self.lt(self.channels, state.audio_lengths.unsqueeze(-3))
        previous = self.add(delayed, self.minus_one)
        not_done = self.or_(self.lt(previous.unsqueeze(-3), self.channels),
                            self.eq(delayed, self.idle).unsqueeze(-2))
        live = self.and_(started, not_done)
        text = self.word_mux(forced_delay, self.delay, self.pad)
        text = self.word_mux(forced_end, self.end, text)
        text = self.word_mux(sample_text, sampled_text, text)
        audio = self.word_mux(live, sampled_audio, self.audio_pad)
        is_audio = self.or_(self.and_(state.is_audio, self.not_(forced_end)), self.eq(text, self.start))
        stopping = self.or_(state.is_stopping, self.eq(text, self.im_end))
        grows = self.or_(self.or_(self.eq(text, self.start), self.eq(text, self.gen)),
                         self.eq(text, self.delay))
        lengths = self.add(state.audio_lengths, self.word_mux(grows, self.plus_one, self.nil))
        lengths = self.word_mux(self.eq(text, self.end), self.nil, lengths)
        restart = self.and_(self.eq(delayed, self.idle), self.eq(text, self.delay))
        delayed = self.word_mux(restart, self.nil, delayed)
        delayed = self.word_mux(self.not_(self.eq(delayed, self.idle)),
                                self.add(delayed, self.plus_one), delayed)
        delayed = self.word_mux(self.lt(self.n_vq, delayed), self.idle, delayed)
        return GateState(is_audio, stopping, lengths, delayed), text, audio
