"""What does it cost on a TPU to decide something, and what does it cost to ask the host?

    python bench/tpu.py OUT.json [--quick] [--baked]

Needs only JAX, so it runs as is on a Colab TPU runtime. Without a TPU it runs
on whatever JAX finds, which is good for checking the script and nothing else;
use --quick there (JAX 0.11.2 on Windows overflows its stack on the full loops).
OUT.json is rewritten after every case, so an interrupted run keeps its results.

Each case repeats one operation K times inside a single compiled function and
reports (median run - median empty run) / K, with the fastest and slowest run
next to it. "empty_launch_ms" is the empty run: start a compiled program that
adds 1 to a number and wait for it. It is measured again at the end; if the two
differ much, distrust the smallest numbers. Compilation is in first_ms. Each
repeat feeds the next, except in read/*, where the K reads are independent and
summed.

The loop/* cases compare whole generation loops, launches and waits included:
everything in one program, one launch per step without waiting, one launch per
step plus reading one value back, and fetching all scores to decide on the host.

--baked closes over the index arrays, so they are compile-time constants, as in
the run stored in results/. The default passes them in as arguments, which is
what a real sampling step looks like.
"""
import json
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

PATHS = [a for a in sys.argv[1:] if not a.startswith('--')]
if len(PATHS) != 1:
    sys.exit(__doc__)
QUICK, BAKED = '--quick' in sys.argv, '--baked' in sys.argv
RUNS, K = (5, 8) if QUICK else (25, 32)
OUT = {'jax': jax.__version__, 'device': str(jax.devices()[0]),
       'device_kind': jax.devices()[0].device_kind, 'baked_indices': BAKED, 'cases': {}}
rng = np.random.default_rng(3)


def clock(f, *args):
    times = []
    for _ in range(RUNS + 2):
        tick = time.perf_counter()
        value = jax.block_until_ready(f(*args))
        times.append((time.perf_counter() - tick) * 1e3)
    return times[0], sorted(times[2:]), value


def save():
    with open(PATHS[0], 'w') as f:
        json.dump(OUT, f, indent=1)


def empty_run():
    return clock(jax.jit(lambda x: x + 1), jnp.ones(()))[1]


runs = empty_run()
EMPTY = OUT['empty_launch_ms'] = statistics.median(runs)
OUT['empty_range_ms'] = [runs[0], runs[-1]]
save()
print(OUT, flush=True)


def case(name, f, *args, repeats=K, same=None, whole=False):
    """f(x, *extra): x is always an argument, extra is baked in with --baked.

    whole=True times f as it is: not compiled here, and no empty run subtracted.
    """
    x, extra = args[0], args[1:]
    if whole:
        first, times, value = clock(f, *args)
    else:
        first, times, value = clock(jax.jit(lambda x: f(x, *extra)), x) if BAKED else clock(jax.jit(f), *args)
    per_op = lambda ms: round((ms - (0 if whole else EMPTY)) / repeats * 1e3, 3)
    row = {'per_op_us': per_op(statistics.median(times)), 'range_us': [per_op(times[0]), per_op(times[-1])],
           'first_ms': round(first, 1)}
    if same is not None:
        row['same_as_native'] = bool(np.array_equal(value, same))
    OUT['cases'][name] = row
    print(f'{name:42s} {row}', flush=True)
    save()
    return value


def chain(step, x, n=K):
    for i in range(n):
        x = step(x, i)
    return x


# Reading and writing k entries of a row by index, against comparing every
# position. The shapes are the audio heads of MOSS-TTS and a row about as wide as
# its text head, which has 155,648 entries.
for rows, width, k in ((32, 1025, 25), (1, 151936, 50)):
    x = jnp.asarray(rng.standard_normal((rows, width)), jnp.float32)
    at = jnp.asarray(np.stack([rng.permutation(width)[:k] for _ in range(rows)]))
    v = jnp.broadcast_to(jnp.arange(k, dtype=jnp.float32), (rows, k))
    r, grid, tag = jnp.arange(rows)[:, None], jnp.arange(width), f'{rows}x{width}k{k}'
    move = lambda at, i: (at + i) % width

    a = case(f'read/{tag}/gather', lambda x, at: chain(
        lambda t, i: t + jnp.take_along_axis(x, move(at, i), -1), jnp.zeros((rows, k))), x, at)
    case(f'read/{tag}/onehot_where', lambda x, at: chain(
        lambda t, i: t + jnp.where(move(at, i)[..., None] == grid, x[:, None], 0.).sum(-1), jnp.zeros((rows, k))),
        x, at, same=a)

    a = case(f'write/{tag}/scatter', lambda x, at, v: chain(
        lambda y, i: y.at[r, move(at, i)].set(v), x), x, at, v)
    case(f'write/{tag}/scatter_unique', lambda x, at, v: chain(
        lambda y, i: y.at[r, move(at, i)].set(v, unique_indices=True), x), x, at, v, same=a)

    def onehot(y, i, at, v):
        hot = move(at, i)[..., None] == grid
        return jnp.where(hot.any(1), jnp.where(hot, v[..., None], 0.).sum(1), y)
    case(f'write/{tag}/onehot_where', lambda x, at, v: chain(lambda y, i: onehot(y, i, at, v), x), x, at, v, same=a)

    case(f'topk/{tag}/exact', lambda x: chain(
        lambda y, i: y + jax.lax.top_k(y, k)[0].sum(-1, keepdims=True) * 1e-6, x), x)
    case(f'topk/{tag}/approx_max_k', lambda x: chain(
        lambda y, i: y + jax.lax.approx_max_k(y, k)[0].sum(-1, keepdims=True) * 1e-6, x), x)
    case(f'sort/{tag}', lambda x: chain(lambda y, i: y + jnp.sort(y, -1)[:, :1] * 1e-6, x), x)

# One step of a 136-state, 7-class transition table: integer lookup against one-hot @ table.
# f32, bf16 and int8 name the stored type. A TPU multiplies FP32 inputs as BF16 unless
# told otherwise, which is harmless here: every entry is 0 or 1. The bf16 and int8
# forms cast their result back on every step; f32 does not have to.
STATES, CLASSES, STEPS = 136, 7, K * 4
target = rng.integers(0, STATES, STATES * CLASSES)
index, table = jnp.asarray(target), jnp.asarray(np.eye(STATES, dtype=np.float32)[target])
for batch in (1, 64, 1024):
    s0, c = jnp.asarray(rng.integers(0, STATES, batch)), jnp.asarray(rng.integers(0, CLASSES, (STEPS, batch)))

    def lookup(s, c):
        return chain(lambda s, i: index[s * CLASSES + c[i]], s, STEPS)

    def matrix(s, c, dtype, kind):
        hot = jax.nn.one_hot(s, STATES, dtype=dtype)
        t = table.astype(dtype)

        def step(h, i):
            pair = (h[:, :, None] * jax.nn.one_hot(c[i], CLASSES, dtype=dtype)[:, None]).reshape(batch, -1)
            return jnp.matmul(pair, t, preferred_element_type=kind).astype(dtype)
        return jnp.argmax(chain(step, hot, STEPS), -1)
    a = case(f'state/lookup/b{batch}', lookup, s0, c, repeats=STEPS)
    for name, dtype, kind in (('f32', jnp.float32, jnp.float32), ('bf16', jnp.bfloat16, jnp.float32),
                              ('int8', jnp.int8, jnp.int32)):
        case(f'state/matrix_{name}/b{batch}', lambda s, c: matrix(s, c, dtype, kind), s0, c, repeats=STEPS, same=a)

# A whole decision per step: score every head, pick one, look up the next state.
# The stand-in for the model returns as many scores as MOSS-TTS does (155,648
# text + 32 x 1,025 audio). Not part of the stored run.
if not BAKED:
    scores = jnp.asarray(rng.standard_normal(155648 + 32 * 1025), jnp.bfloat16)
    model = lambda s: jnp.roll(scores, s)
    step = lambda s: index[s * CLASSES + jnp.argmax(model(s)) % CLASSES]
    predict, one_step, all_steps = jax.jit(model), jax.jit(step), jax.jit(lambda s: chain(lambda s, i: step(s), s))

    def launch_each(s, read_back):
        for _ in range(K):
            s = one_step(s)
            if read_back and int(s) < 0:        # like `if stopped.all(): break`
                break
        return s

    def decide_on_host(s):
        s = int(s)
        for _ in range(K):
            token = np.asarray(predict(s)).astype(np.float32).argmax() % CLASSES
            s = int(target[s * CLASSES + token])
        return jnp.asarray(s)
    start = jnp.asarray(5)
    a = case('loop/one_program', all_steps, start, whole=True)
    case('loop/launch_each_step', lambda s: launch_each(s, False), start, whole=True, same=a)
    case('loop/read_one_value_each_step', lambda s: launch_each(s, True), start, whole=True, same=a)
    case('loop/decide_on_host', decide_on_host, start, whole=True, same=a)

OUT['empty_launch_end_ms'] = statistics.median(empty_run())
save()
