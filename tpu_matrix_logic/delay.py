"""A real example: the per-step control logic of MOSS-TTS, as rules and as a table.

MOSS-TTS produces one text token and 32 audio codes per step, each audio head
running one step behind the one before it (its "delay pattern"). After every
step something has to decide whether we are in text or speech, which heads are
live, whether a delay or end token is forced, and whether the tail is flushed.

    advance, delay_masks, legal_text   the rules, written with compare and where
    MatrixDelay, MatrixTextMask        the answers as a table, read as one-hot @ table
    IndexedDelay                       the same table, read by row number

The state is small: 2 (speech or not) x 2 (stopping or not) x 34 (delay
counter 0..32 or idle) = 136 states, times 7 kinds of text token = 952 cases.
Those rows say which state comes next and which text token goes out. Which
heads are live also depends on how long the speech has run, so that is a second
table of 33 x 34 rows; which text tokens are legal is a third.

The tables are filled by running the rules. That is enough as long as the rules
look at audio_lengths only through min(audio_lengths, n_vq) and at time_step
only as "first", "<= n_vq" or "later". Change that and the probes in the
constructors have to change too; the tests compare every case again.

The rules are adapted from moss_tts_delay/modeling_moss_tts.py in MOSS-TTS at
6d24d68 (Apache-2.0, Copyright 2026 OpenMOSS and the HuggingFace Inc. team. All
rights reserved.). Changed: no in-place or boolean-mask updates, so every shape
is fixed. See NOTICE.
"""
from typing import NamedTuple

import torch

from .ops import matmul, outer

IDLE = torch.iinfo(torch.int64).max     # delayed_lengths when no tail is being flushed


class DelayState(NamedTuple):
    is_audio: torch.Tensor          # (B,) bool
    is_stopping: torch.Tensor       # (B,) bool
    audio_lengths: torch.Tensor     # (B,) int64, frames since speech started
    delayed_lengths: torch.Tensor   # (B,) int64, 0..n_vq while flushing, else IDLE


class Tokens(NamedTuple):
    pad: int = 151643
    audio_start: int = 151652
    audio_end: int = 151653
    audio_gen: int = 151656
    audio_delay: int = 151662
    im_end: int = 151645


# --- the rules -------------------------------------------------------------

def delay_masks(state, n_vq=32):
    """(force a delay token, force the end token, text is sampled, live audio heads)."""
    channels = torch.arange(n_vq, device=state.audio_lengths.device)
    forced_delay = ~state.is_stopping & (state.delayed_lengths < n_vq)
    forced_end = ~state.is_stopping & (state.delayed_lengths == n_vq)
    sample_text = ~state.is_stopping & (state.delayed_lengths > n_vq)
    started = state.audio_lengths[:, None] > channels[None, :]
    not_done = ((channels[None, :] > state.delayed_lengths[:, None] - 1)
                | (state.delayed_lengths[:, None] == IDLE))
    return forced_delay, forced_end, sample_text, started & not_done


def advance(state, sampled_text, sampled_audio, n_vq=32, tokens=Tokens(), audio_pad=1024):
    """One step: (next state, text token to emit, audio codes to emit)."""
    forced_delay, forced_end, sample_text, live = delay_masks(state, n_vq)
    text = torch.full_like(sampled_text, tokens.pad)
    text = torch.where(forced_delay, tokens.audio_delay, text)
    text = torch.where(forced_end, tokens.audio_end, text)
    text = torch.where(sample_text, sampled_text, text)
    audio = torch.where(live, sampled_audio, audio_pad)
    is_audio = (state.is_audio & ~forced_end) | (text == tokens.audio_start)
    stopping = state.is_stopping | (text == tokens.im_end)
    grows = (text == tokens.audio_start) | (text == tokens.audio_gen) | (text == tokens.audio_delay)
    lengths = torch.where(text == tokens.audio_end, 0, state.audio_lengths + grows.to(torch.int64))
    delayed = torch.where((state.delayed_lengths == IDLE) & (text == tokens.audio_delay),
                          0, state.delayed_lengths)
    delayed = torch.where(delayed != IDLE, delayed + 1, delayed)
    delayed = torch.where(delayed > n_vq, IDLE, delayed)
    return DelayState(is_audio, stopping, lengths, delayed), text, audio


def legal_text(logits, state, time_step, n_vq=32, tokens=Tokens()):
    """Set the logits of text tokens that are not allowed right now to -inf."""
    ids = torch.arange(logits.shape[-1], device=logits.device)
    audio_only = ((ids == tokens.pad) | (ids == tokens.audio_gen)
                  | (ids == tokens.audio_delay) | (ids == tokens.audio_end))
    in_speech = (ids == tokens.audio_gen) | (ids == tokens.audio_delay)
    audio_state = state.is_audio & ~(state.delayed_lengths == n_vq)
    allowed = torch.where(audio_state[:, None], in_speech[None, :], ~audio_only[None, :])
    allowed = allowed & ~((time_step == 0) & (ids[None, :] == tokens.audio_delay))
    allowed = allowed & ~((time_step <= n_vq) & (ids[None, :] == tokens.im_end))
    return torch.where(allowed, logits, -float('inf'))


# --- the table, read as one-hot @ table ------------------------------------

class MatrixState(NamedTuple):
    core: torch.Tensor            # (B, 4 * (n_vq + 2)) FP32 one-hot of (is_audio, is_stopping, delayed)
    length: torch.Tensor          # (B, n_vq + 1) FP32 one-hot of min(audio_lengths, n_vq)
    audio_lengths: torch.Tensor   # (B,) int64, exact


def _core_states(n_vq):
    """Every (is_audio, is_stopping, delayed_lengths) in table order."""
    width = n_vq + 2
    index = torch.arange(4 * width)
    delayed = index % width
    return (index // (2 * width) == 1, (index // width) % 2 == 1,
            torch.where(delayed == n_vq + 1, IDLE, delayed))


def encode_state(state, n_vq=32):
    """DelayState -> MatrixState. Checks the range on the host; call it once, before the loop."""
    if (state.audio_lengths < 0).any():
        raise ValueError('audio_lengths must be non-negative')
    delayed = state.delayed_lengths
    if not ((delayed == IDLE) | ((delayed >= 0) & (delayed <= n_vq))).all():
        raise ValueError('delayed_lengths must be 0..n_vq or IDLE')
    width = n_vq + 2
    index = ((state.is_audio.to(torch.int64) * 2 + state.is_stopping.to(torch.int64)) * width
             + torch.where(delayed == IDLE, n_vq + 1, delayed))
    one_hot = torch.nn.functional.one_hot
    return MatrixState(one_hot(index, 4 * width).to(torch.float32),
                       one_hot(state.audio_lengths.clamp(max=n_vq), n_vq + 1).to(torch.float32),
                       state.audio_lengths)


def decode_state(state, n_vq=32):
    width = n_vq + 2
    index = state.core.argmax(-1)
    delayed = index % width
    return DelayState(index // (2 * width) == 1, (index // width) % 2 == 1, state.audio_lengths,
                      torch.where(delayed == n_vq + 1, IDLE, delayed))


class MatrixDelay(torch.nn.Module):
    """advance() as a handful of table products; the state stays one-hot between steps."""

    def __init__(self, n_vq=32, tokens=Tokens(), audio_pad=1024):
        super().__init__()
        specials = list(tokens)
        if len(set(specials)) != len(specials):
            raise ValueError('special text tokens must be distinct')
        other = next(i for i in range(len(specials) + 1) if i not in specials)
        classes = specials + [other]
        self.n_vq, self.states, self.classes = n_vq, 4 * (n_vq + 2), len(classes)

        # Run the rules once for every (state, token kind). audio_lengths is
        # unbounded, so probe it with 5 and record what happened to it:
        # kept (5), incremented (6) or reset (0).
        is_audio, stopping, delayed = (x.repeat_interleave(len(classes)) for x in _core_states(n_vq))
        sampled = torch.tensor(classes).repeat(self.states)
        probe = DelayState(is_audio, stopping, torch.full_like(delayed, 5), delayed)
        after, text, _ = advance(probe, sampled, torch.zeros(len(sampled), n_vq, dtype=torch.int64),
                                 n_vq, tokens, audio_pad)
        forced_delay, forced_end, sample_text, _ = delay_masks(probe, n_vq)
        fixed = torch.tensor([tokens.pad, tokens.audio_delay, tokens.audio_end])
        source = torch.where(sample_text, 3, torch.where(forced_end, 2, torch.where(forced_delay, 1, 0)))
        rebuilt = torch.where(source == 3, sampled, fixed[source.clamp(max=2)])
        change = torch.where(after.audio_lengths == 5, 0, torch.where(after.audio_lengths == 6, 1, 2))
        if not torch.equal(rebuilt, text) or not ((after.audio_lengths == 0) | (change < 2)).all():
            raise RuntimeError('the rules no longer fit this table layout')
        target = encode_state(DelayState(after.is_audio, after.is_stopping, torch.zeros_like(delayed),
                                         after.delayed_lengths), n_vq).core
        one_hot = torch.nn.functional.one_hot
        self.register_buffer('table', torch.cat(
            (target, one_hot(source, 4).float(), one_hot(change, 3).float()), -1))

        # Which heads are live depends on min(audio_lengths, n_vq) and the delay counter.
        lengths = torch.arange(n_vq + 1).repeat_interleave(n_vq + 2)
        delays = torch.arange(n_vq + 2).repeat(n_vq + 1)
        delays = torch.where(delays == n_vq + 1, IDLE, delays)
        idle = torch.zeros_like(lengths, dtype=torch.bool)
        self.register_buffer('live_table', delay_masks(DelayState(idle, idle, lengths, delays), n_vq)[3].float())
        self.register_buffer('delay_of_core', torch.eye(n_vq + 2).repeat(4, 1))
        steps = torch.arange(n_vq + 1)
        moved = torch.stack((steps, (steps + 1).clamp(max=n_vq), torch.zeros_like(steps)), -1)
        self.register_buffer('length_table', one_hot(moved.reshape(-1), n_vq + 1).float())
        self.register_buffer('specials', torch.tensor(specials))
        self.register_buffer('fixed_text', fixed)
        self.register_buffer('audio_pad', torch.tensor(audio_pad))

    def forward(self, state, sampled_text, sampled_audio):
        matched = (sampled_text.unsqueeze(-1) == self.specials).to(torch.float32)
        token_class = torch.cat((matched, 1 - matched.sum(-1, keepdim=True)), -1)
        row = matmul(outer(state.core, token_class), self.table)
        core = row[..., :self.states]
        source = row[..., self.states:self.states + 4].round().to(torch.int64)
        change = row[..., self.states + 4:]
        text = (source[..., :3] * self.fixed_text).sum(-1) + source[..., 3] * sampled_text
        live = matmul(outer(state.length, matmul(state.core, self.delay_of_core)), self.live_table)
        audio = torch.where(live > .5, sampled_audio, self.audio_pad)
        length = matmul(outer(state.length, change), self.length_table)
        step = change.round().to(torch.int64)
        audio_lengths = state.audio_lengths * (step[..., 0] + step[..., 1]) + step[..., 1]
        return MatrixState(core, length, audio_lengths), text, audio


class MatrixTextMask(torch.nn.Module):
    """legal_text() as one (speech or not x phase) @ (6, vocab) product.

    The final select stays a where: logits may hold NaN or inf.
    """

    def __init__(self, vocab, n_vq=32, tokens=Tokens()):
        super().__init__()
        if type(vocab) is not int or vocab < 1:
            raise ValueError('positive static vocabulary size required')
        self.n_vq = n_vq
        rows = []
        for is_audio in (False, True):
            for time_step in (0, 1, n_vq + 1):      # first step, may not stop yet, may stop
                state = DelayState(torch.tensor([is_audio]), torch.tensor([False]),
                                   torch.tensor([1]), torch.tensor([0]))
                rows.append(legal_text(torch.zeros(1, vocab), state, torch.tensor(time_step),
                                       n_vq, tokens)[0] == 0)
        self.register_buffer('allowed', torch.stack(rows).float())
        is_audio, _, delayed = _core_states(n_vq)
        audio_state = is_audio & (delayed != n_vq)
        self.register_buffer('gate', torch.stack((~audio_state, audio_state), -1).float())

    def forward(self, logits, state, time_step):
        time_step = torch.as_tensor(time_step, device=logits.device)
        phase = torch.stack((time_step == 0, (time_step != 0) & (time_step <= self.n_vq),
                             time_step > self.n_vq)).to(torch.float32)
        audio_state = matmul(state.core, self.gate)
        allowed = matmul(outer(audio_state, phase.expand(audio_state.shape[0], 3)), self.allowed)
        return torch.where(allowed > .5, logits, -float('inf'))


# --- the same table, read by row number ------------------------------------

class IndexedDelay(torch.nn.Module):
    """The tables above addressed by an integer; the state stays a plain DelayState.

    Same domain as MatrixDelay (delayed_lengths 0..n_vq or IDLE, audio_lengths
    >= 0), assumed here rather than checked on the device.
    """

    def __init__(self, vocab, n_vq=32, tokens=Tokens(), audio_pad=1024):
        super().__init__()
        if min(tokens) < 0:
            raise ValueError('special text tokens must be non-negative')
        machine, mask = MatrixDelay(n_vq, tokens, audio_pad), MatrixTextMask(vocab, n_vq, tokens)
        self.n_vq, self.width, self.classes = n_vq, n_vq + 2, machine.classes
        states, table = machine.states, machine.table
        target = table[:, :states].argmax(-1)
        source = table[:, states:states + 4].argmax(-1)
        change = table[:, states + 4:].argmax(-1)
        is_audio, stopping, delayed = _core_states(n_vq)
        fixed = torch.cat((machine.fixed_text, torch.tensor([-1])))[source]     # -1: emit the sampled id
        self.register_buffer('rows', torch.stack((
            is_audio[target].long(), stopping[target].long(), delayed[target], fixed,
            (change != 2).long(), (change == 1).long()), -1))
        token_class = torch.full((vocab,), machine.classes - 1, dtype=torch.int64)
        for index, token in enumerate(machine.specials.tolist()):
            if token < vocab:
                token_class[token] = index
        self.register_buffer('token_class', token_class)
        self.register_buffer('live', machine.live_table > .5)
        probe = DelayState(is_audio, stopping, torch.ones_like(delayed), delayed)
        self.register_buffer('text_sampled', delay_masks(probe, n_vq)[2])
        self.register_buffer('allowed', mask.allowed > .5)
        self.register_buffer('audio_state', mask.gate.argmax(-1))
        self.register_buffer('audio_pad', torch.tensor(audio_pad))

    def index(self, state):
        """Row of a state; IDLE lands on the last delay slot."""
        return ((state.is_audio.long() * 2 + state.is_stopping.long()) * self.width
                + state.delayed_lengths.clamp(max=self.n_vq + 1))

    def _live(self, state, core):
        return self.live[state.audio_lengths.clamp(max=self.n_vq) * self.width + core % self.width]

    def masks(self, state):
        """(text is sampled, live audio heads): what the sampler needs before drawing."""
        core = self.index(state)
        return self.text_sampled[core], self._live(state, core)

    def legal_text(self, logits, state, time_step):
        time_step = torch.as_tensor(time_step, device=logits.device)
        phase = (time_step != 0).long() + (time_step > self.n_vq).long()
        allowed = self.allowed[self.audio_state[self.index(state)] * 3 + phase]
        return torch.where(allowed, logits, -float('inf'))

    def forward(self, state, sampled_text, sampled_audio):
        core = self.index(state)
        row = self.rows[core * self.classes + self.token_class[sampled_text]]
        text = torch.where(row[..., 3] < 0, sampled_text, row[..., 3])
        audio = torch.where(self._live(state, core), sampled_audio, self.audio_pad)
        lengths = state.audio_lengths * row[..., 4] + row[..., 5]
        return DelayState(row[..., 0] == 1, row[..., 1] == 1, lengths, row[..., 2]), text, audio
