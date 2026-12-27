"""One control step written four ways, timed on this machine's CPU and GPU.

    python bench/local.py OUT.json

Eager PyTorch, batch 1, one CPU thread, inputs of the real MOSS-TTS sizes.
Counts are the torch operations one step issues.
"""
import json
import statistics
import sys
import time

import torch

from tpu_matrix_logic import delay, gates
from tpu_matrix_logic.delay import IDLE, DelayState
from tpu_matrix_logic.sampling import reference_probs, top_k_top_p_probs

VOCAB = 155648


def cases(device):
    torch.manual_seed(7)
    state = DelayState(*(torch.tensor([x], device=device) for x in (True, False, 3, IDLE)))
    text = torch.tensor([151656], device=device)
    audio = torch.randint(0, 1025, (1, 32), device=device)
    text_scores = torch.randn(1, VOCAB, device=device) * 3
    audio_scores = torch.randn(32, 1025, device=device) * 3
    gate, matrix = gates.GateDelay().to(device), delay.MatrixDelay().to(device)
    mask, indexed = delay.MatrixTextMask(VOCAB).to(device), delay.IndexedDelay(VOCAB).to(device)
    one_hot = delay.encode_state(state)
    return {
        'state step': {
            'rules (compare + where)': (delay.advance, state, text, audio),
            'one product per gate': (gate, gates.encode_state(state), gates.encode_int(text), gates.encode_int(audio)),
            'table, one-hot @ table': (matrix, one_hot, text, audio),
            'table, by row number': (indexed, state, text, audio)},
        'text mask': {
            'rules (compare + where)': (delay.legal_text, text_scores, state, 5),
            'table, one-hot @ table': (mask, text_scores, one_hot, 5),
            'table, by row number': (indexed.legal_text, text_scores, state, 5)},
        'audio top-k/top-p (32 x 1025)': {
            'sort + scatter': (reference_probs, audio_scores, 25, .8),
            'one-hot': (lambda *a: top_k_top_p_probs(*a, dense=True), audio_scores, 25, .8),
            'by index': (lambda *a: top_k_top_p_probs(*a, dense=False), audio_scores, 25, .8)},
        'text top-k/top-p (1 x 155648)': {
            'sort + scatter': (reference_probs, text_scores, 50, .9),
            'one-hot': (lambda *a: top_k_top_p_probs(*a, dense=True), text_scores, 50, .9),
            'by index': (lambda *a: top_k_top_p_probs(*a, dense=False), text_scores, 50, .9)},
    }


class Count(torch.utils._python_dispatch.TorchDispatchMode):
    def __enter__(self):
        self.total = self.products = 0
        return super().__enter__()

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        self.total += 1
        self.products += function.__name__.split('.')[0] in ('mm', 'bmm')
        return function(*args, **(kwargs or {}))


def median_ms(forms, wait, seconds=5):
    """Take turns, so that whatever else the machine is doing hits every form alike."""
    samples, stop = {name: [] for name in forms}, time.perf_counter() + seconds
    while time.perf_counter() < stop or len(samples[name]) < 12:
        for name, (function, *arguments) in forms.items():
            tick = time.perf_counter()
            function(*arguments)
            wait()
            samples[name].append((time.perf_counter() - tick) * 1e3)
    return {name: round(statistics.median(times[2:]), 3) for name, times in samples.items()}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    torch.set_num_threads(1)
    out = {'torch': torch.__version__, 'gpu': None, 'cases': {}}
    devices = {'cpu': lambda: None}
    if torch.cuda.is_available():
        devices['cuda'], out['gpu'] = torch.cuda.synchronize, torch.cuda.get_device_name(0)
    for device, wait in devices.items():
        for group, forms in cases(device).items():
            times = median_ms(forms, wait)
            for name, (function, *arguments) in forms.items():
                with Count() as counted:
                    function(*arguments)
                row = out['cases'].setdefault(group, {}).setdefault(name, {})
                row.update({'operations': counted.total, 'products': counted.products, f'{device}_ms': times[name]})
    for group, forms in out['cases'].items():
        print(f"\n{group}\n{'':28s}{'ops':>6s}{'products':>10s}" + ''.join(f'{d + " ms":>10s}' for d in devices))
        for name, row in forms.items():
            print(f"{name:28s}{row['operations']:6d}{row['products']:10d}"
                  + ''.join(f"{row[f'{d}_ms']:10.3f}" for d in devices))
    with open(sys.argv[1], 'w') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
