"""把一段 if/else 变成表，在设备上读。

    python example.py          # 有显卡用显卡，没有就用 CPU
"""
import torch

from tpu_matrix_logic import load_int

PAUSED, PLAYING, DONE = range(3)
STAY, TOGGLE, STOP = range(3)


def rule(state, token):
    """原来在 CPU 上做的判断。"""
    if state == DONE or token == STOP:
        return DONE
    if token == TOGGLE:
        return PLAYING if state == PAUSED else PAUSED
    return state


# 3 种状态 × 3 种输入，一共 9 种情况，答案提前全算好。
table = torch.tensor([rule(s, t) for s in range(3) for t in range(3)])

device = 'cuda' if torch.cuda.is_available() else 'cpu'
table = table.to(device)
tokens = torch.randint(0, 3, (1000, 8), device=device)   # 8 条序列，各 1000 步
tokens = torch.where(torch.rand(1000, 8, device=device) < .99, tokens % 2, tokens)

for dense in (False, True):         # 按行号读；一行独热乘整张表
    state = torch.zeros(8, dtype=torch.int64, device=device)
    history = []
    for token in tokens:            # 循环里没有一步要把值读回 CPU
        state = load_int(state * 3 + token, table, dense=dense)
        history.append(state)
    history = torch.stack(history).tolist()

    expected = [PAUSED] * 8
    for step, row in enumerate(tokens.tolist()):
        expected = [rule(s, t) for s, t in zip(expected, row)]
        assert history[step] == expected
    print('矩阵乘读表' if dense else '按行号读表', f'8 × 1000 步，跟原来的 if/else 逐步一致（{device}）')
