# tpu-matrix-logic

把逻辑判断换成矩阵运算和查表，留在 TPU（谷歌的 AI 芯片）上做，不必每一步都回 CPU 问一次。

*Replace host-side if/else with tables and matrix products that stay on the TPU. Library code and comments are in English.*

生成模型每走一步，后面都跟着一串判断：该不该停，哪些输出有效，下一步进入什么状态。如果判断写在 CPU 上，又要等结果才能走下一步，TPU 每一步都得停下来。只要情况数得完，就可以把每种情况的答案提前算好，存成表放在 TPU 上直接读，结果跟原来的规则逐项相同。

| TPU v5e，单芯片 | 耗时 |
|---|---:|
| 回一次 CPU：CPU 让 TPU 跑一个空程序，等它返回 | 147 微秒 |
| 留在 TPU 上：读一次表，跳到下一个状态 | 0.8 微秒 |

147 微秒只是一个来回的等待，搬数据和 CPU 做判断的时间没算进去。0.8 微秒是批量为 1、把 128 步编进一个程序、扣掉启动时间后的平均。整个模型不会因此快一百多倍，能快多少要看这段等待在一步里占多大比例。

两个数都是用 JAX 在 Colab 上量的，仓库里的 PyTorch 代码还没有在 TPU 上跑过。[测法和原始数据](bench/results/README.md)

## 一个真实的例子

语音模型 [MOSS-TTS](https://github.com/OpenMOSS/MOSS-TTS) 每一步生成 1 个文字 token 和 32 路音频码，后一路比前一路晚一步。每走一步都要判断：现在是文字还是语音，32 路里哪几路有效，要不要开始收尾。[上游代码](https://github.com/OpenMOSS/MOSS-TTS/blob/6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0/moss_tts_delay/modeling_moss_tts.py#L484-L516)里有 `if sampling_audio_mask.sum() > 0` 和 `if is_stopping.sum() == batch_size` 这样的语句，得先把 TPU 或显卡上的值读回 CPU，才知道往哪边走。

这些情况数得完。状态有 136 种（是否在生成语音 2 种 × 是否已停止 2 种 × 收尾进度 34 种），文字 token 分 7 类，一共 952 种。先把规则在每种情况上跑一遍，答案存成 952 行的表，每行写着下一个状态，以及文字 token 是照用模型抽到的，还是换成指定的那个。32 路里哪几路有效，还要看这段语音已经走了几步，另存一张 1122 行的表（步数 33 种 × 收尾进度 34 种，满 32 步以后就不再变）。以后每一步各取对应的一行。

填表用的规则照上游改写过。上游用布尔掩码挑出要采样的行，行数随状态变，XLA（TPU 用的编译器）遇到新形状就要重新编译。这里形状固定，每行每路都采样，用不上的再遮掉。测试把每种状态配上每类 token 都跑了一遍，结果跟上游更新状态的那几句代码逐项相同。

读表有两种办法，结果相同：

- **矩阵乘**　一个只有第 n 位是 1 的向量乘整张表，得到第 n 行。
- **按行号**　直接取第 n 行。

在 TPU 上量过一次，批量 1 和 1024 时两种差不多，批量 64 时按行号约快一倍。在 CPU 和显卡上也是按行号快，所以默认按行号读。查表是很成熟的做法，省时间靠的是不回 CPU。

矩阵写法用得上的地方是窄行的读写。给 1025 宽的音频打分做筛选时，把每一格都比一遍，在 TPU 上比用 gather、scatter 按下标读写快，所以 `sampling.py` 在 TPU 上默认这样做。TPU 默认按 BF16（一种精度较低的 16 位小数）做乘法，大整数会丢位，`ops.py` 用矩阵乘读整数时先拆成小于 256 的几段，乘完再拼回来。

接进生成循环时，可以把许多步编进一个程序，JAX 里用 `lax.scan` 或 `lax.while_loop`，上面的 0.8 微秒就是编在一起量的。也可以由 CPU 一步步往下派，只要不等上一步的结果。是否已停止也记在状态里，CPU 隔几十步读一次就够，停止后多生成的那些步丢掉。

## 用在自己的代码上

```python
import torch
from tpu_matrix_logic import load_int

def rule(state, token):                 # 原来在 CPU 上做的判断
    if state == DONE or token == STOP:
        return DONE
    if token == TOGGLE:
        return PLAYING if state == PAUSED else PAUSED
    return state

# 3 种状态 × 3 种输入，9 种情况的答案提前算好
table = torch.tensor([rule(s, t) for s in range(3) for t in range(3)]).to(device)

# 行号 = 状态 × 输入的种数 + 输入
# 默认就是 table[行号]，加上 dense=True 改用矩阵乘读，结果相同
state = load_int(state * 3 + token, table)
```

能直接跑的版本在 [example.py](example.py)。JAX 里同样写 `table[行号]`。

| 文件 | 内容 |
|---|---|
| [ops.py](tpu_matrix_logic/ops.py) | 读表、写掩码、计数、成员判断、压缩这些操作的矩阵写法 |
| [delay.py](tpu_matrix_logic/delay.py) | 上面的 MOSS-TTS 例子：规则、矩阵乘读表、按行号读表 |
| [sampling.py](tpu_matrix_logic/sampling.py) | top-k / top-p 过滤。top-p 只在取出的前 k 个里做，少给整张词表排一次序。15 万宽的一行，在 TPU v5e 上排一次要 1.5 毫秒 |
| [gates.py](tpu_matrix_logic/gates.py) | 把每个与、或、比较、加法都单独写成矩阵乘，用作对照 |

## 什么时候用

- 判断夹在设备计算中间，情况又数得完，适合写成表。
- 循环本来就不回 CPU，就没有等待可省。
- 把规则改写成一串 `where`，也能留在设备上。小规则不用改写，照常用 if/else 写，跑一遍就成表，见 `example.py`。MOSS-TTS 的例子是先改写成 `where`，再用它填表，规则改了要重跑测试，看表的分法还够不够。
- 拿 MOSS-TTS 的状态走一步来比，PyTorch 在 RTX 3050 上逐个算子执行，`where` 写法要 0.87 毫秒，按行号读表 0.51 毫秒，矩阵乘读表 0.95 毫秒。XLA 会把一串 `where` 合并起来算，在 TPU 上差多少没有量过。
- 把整段判断写成一张表，别把里面的与、或、比较逐个换成矩阵乘。`gates.py` 就是逐个换的，结果也对，但走一步要近五千个算子，在 CPU 和 RTX 3050 上都比整段写成表慢 40 倍以上。

## 运行

```bash
git clone https://github.com/ciyuanpure/tpu-matrix-logic
cd tpu-matrix-logic
pip install -e ".[test]"
python example.py
python -m pytest
```

没有 TPU 也能跑，测试核对的是结果对不对。XLA 那组默认跳过，在 Linux 上装好 torch_xla 2.9 后，用 `PJRT_DEVICE=CPU python -m pytest tests/test_xla.py` 跑。

要量 TPU 上的耗时，在 Colab 里选 TPU 运行时，执行 `python bench/tpu.py out.json`，只需要 JAX。想按上面那次的设置重测，加 `--baked`。

## 验证范围

- TPU 的耗时来自 2026 年 12 月 25 日在 Colab 上的一次运行，每项跑 25 遍取中位数。量的是用 JAX 写的单个操作，状态机用同样大小的随机表，只量读表，不含掩码和采样。
- PyTorch 代码在 CPU、RTX 3050（FP32）和 XLA 的 CPU 后端上核对过结果，没有接进完整模型。
- 一步步往下派、每步读回一个数、把模型输出搬回 CPU 再决定，这几种接法各要多久还没有量，测它们的代码在 `bench/tpu.py` 里。

## 参考

- 状态规则和采样规则来自 MOSS-TTS（Apache-2.0），详见 [NOTICE](NOTICE)。
- [STATIC](https://arxiv.org/abs/2602.22647) 把约束解码的规则存成表，留在 TPU v6e 上查。2000 万条约束时，每步多花 0.033 毫秒；放在 CPU 上查，连传输带查找多花 31.3 毫秒。
- [Outlines](https://arxiv.org/abs/2307.09702) 提前算好每个状态允许哪些 token。
- [vLLM #15736](https://github.com/vllm-project/vllm/pull/15736) 为 TPU 去掉了 top-p 里的 scatter。

许可证：[Apache-2.0](LICENSE)
