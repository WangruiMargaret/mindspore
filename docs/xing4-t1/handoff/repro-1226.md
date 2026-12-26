# Xing4 T1 遗留问题复现与验收｜2026-12-26

[返回分工表](remaining-1226.md) · [转测版本与环境](README.md)

下文根据转测包两轮核查记录整理，保留触发输入与关键输出，删去个人路径、进程和内部日志。代码片段用于隔离复现，不是新一轮实跑结果。HP 指 HyperParallel；路线 1 是 HP + PyTorch/TorchNPU，路线 2 是 HP + 内嵌 MSAdapter + MindSpore。两者使用同一份现场 HP。

## 复现前

- 使用已授权的 Linux 转测包副本，按转测指南设好 CANN、插件、库路径和对应路线的解释器。先执行 `bash scripts/t1.sh check`。该命令验证包与历史参考，**不执行下列用例**。
- 每个小例在独立进程、空白可写临时目录运行。按 [t1.sh](t1.sh) 的两条路径设置导入环境；核对 `torch.__file__`、`hyper_parallel.__file__`。路线 1 不引入 Adapter，路线 2 必须先导入 Adapter 再导入 torch。跨路线示例仅交换本次生成的数据。
- 下列片段默认已执行对应的公共导入。单卡仅在取得共享锁、确认设备空闲且只暴露获准卡后使用逻辑卡 0；未分配设备则不执行。禁止把 D05、E03 原地更新切到 CPU。报错看首个异常，不能只看进程退出码。

路线 1：

```python
import torch
```

路线 2（无卡用例）：

```python
import mindspore as ms
ms.set_device("CPU")
import mindspore.msadapter
import torch
```

路线 2（Ascend 单卡用例，替换无卡导入）：

```python
import mindspore as ms
ms.set_device("Ascend", 0)
import mindspore.msadapter
import torch
import torch_npu
```

## A13

**HP 分片 TopK｜路线 2，无卡。** 先对照 [#1773](https://github.com/mindspore-ai/hyper-parallel/pull/1773)，旧策略将 `sorted` 命名成了 `sorted_output`。这是策略参数绑定测试，不代表普通 Tensor 的 MoE 一定触发。

```python
from hyper_parallel.core.shard.ops.parallel_topk import _normalize_topk_args
print(_normalize_topk_args(None, 2, sorted=False))
```

- 观察：`TypeError: _normalize_topk_args() got an unexpected keyword argument 'sorted'`。
- 验收：归一化结果保留 False；补测 `input=`、位置参数、函数与方法两种入口。用真实 DTensor 分别验证两种排序选项；无序模式不要求输出一定乱序。

## B03

**共享参数｜双路线分别运行，meta 张量，无通信。** 转测包使用 `hyper_parallel/core/dtensor/dtensor.py` 中的 `distribute_module` 自动复制路径。对照 [#1874](https://github.com/mindspore-ai/hyper-parallel/pull/1874)。

```python
import hyper_parallel as hp
mesh = hp.init_device_mesh("npu", (2,), mesh_dim_names=("dp",),
                           rank_list=(0, 1), init_backend=False)
for case in ("same", "siblings", "distinct"):
    m = torch.nn.Module()
    m.left, m.right = torch.nn.Module(), torch.nn.Module()
    left, right = (m, m) if case == "same" else (m.left, m.right)
    left.x = torch.nn.Parameter(torch.empty(2, device="meta"))
    right.y = torch.nn.Parameter(torch.empty(2, device="meta")) if case == "distinct" else left.x
    print(case, "before", left.x is right.y, len(list(m.parameters())))
    hp.distribute_module(m, mesh)
    print(case, "after", left.x is right.y, len(list(m.parameters())))
```

- 观察：两种共享场景均由 `True, 1` 变为 `False, 2`，独立参数仍是 `False, 2`。另有路线 2 双卡两个 rank 的身份断言失败。不能仅凭对象不同推定存储已分离。
- 验收：共享场景保持 `True, 1`，独立对照保持 `False, 2`。再做双卡两处使用、梯度相加、优化器只更新一次的验证。T1 配置 `tie_word_embeddings=false`，不能用整网标量替代此项。

## N76

**训练中途补存后漏步｜HP Trainer。** 对照 [#2047](https://github.com/mindspore-ai/hyper-parallel/pull/2047)。排查 `trainer/text_trainer.py` 的轮次推进与 `trainer/callbacks/checkpoint_callback.py` 的保存时机。普通加载器每轮 43 步，另以每轮 5 步复核。

1. 固定初始化与数据，连续跑 4 步，记录消费索引 `[0,1,2,3]`。
2. 独立重启，限制为 3 步，启用实际保存，保存间隔设为 500，使用结束回调补存。重载该档后将总步数改为 4。
3. 用另一目录将保存间隔改为 3，重复步骤 2，作为按步保存对照。不要复用上次输出目录。

| 原始回调逻辑的模拟记录 | 保存值 [epoch, global_step, force_sync] | 恢复后消费 | 与连续训练一致 |
|---|---|---|---|
| 结束补存 | [1, 3, True] | [] | 否 |
| 按步保存 | [0, 3, False] | [3] | 是 |

两种轮长均如此。上述证据来自真实训练循环和回调方法，替换了数据、更新与写盘，**不是完整模型存档成功的证明**。验收时两种间隔都要执行第 4 步且不重读数据，对齐模型权重、优化器状态、调度器、RNG、loss 和 grad_norm。先以小模型验证，再核对容量、预留空间后做真实八卡存档。不能通过把间隔固定为 3 关闭问题。

## EXT-01

**无通信组存档｜双路线各用独立进程，无卡。** 不调用 `init_process_group`。关联 F07，不重复计入历史 11 项。

```python
from tempfile import TemporaryDirectory
from hyper_parallel.core.distributed_checkpoint import save, load

with TemporaryDirectory() as folder:
    save({"step": 3}, checkpoint_id=folder, no_dist=True)
    restored = {"step": -1}
    load(restored, checkpoint_id=folder, no_dist=True)
    assert restored == {"step": 3}, restored
```

- 观察：两路线保存时均报 `ValueError: Default process group has not been initialized`。路线 2 的原始小例使用嵌套字典。双卡已初始化组的小型 DCP 读写对照正常。
- 处理：检查 `hyper_parallel/core/distributed_checkpoint/api.py` 内保存路径的 rank、world_size 和末尾 barrier。参考加载路径，在明确 no_dist 且无组时使用 0/1，避免依赖未初始化的组。已初始化时不能一律改为 rank 0。
- 验收：简单与嵌套对象均能独立往返，已有组的各 rank 元数据正确；补查异步分支，不用创建假通信组绕过。

## N78

**CPU 随机状态｜路线 1 写，路线 2 读，无卡。** 两个进程使用同一个新建的临时目录。

路线 1：

```python
state = torch.Generator(device="cpu").manual_seed(42).get_state()
print(state.numel())
state.numpy().tofile("state.bin")
```

路线 2：

```python
import numpy as np
print(torch.get_rng_state().numel())
torch.set_rng_state(ms.Tensor(np.fromfile("state.bin", np.uint8), device="CPU"))
```

观察：5056 字节对 16 字节，报 `Legacy Generator state must be a 16-byte uint8 vector`。先确认是否要求互读及随机序列一致。若要求，定义算法、种子及进度转换并核对后续序列；不能直接截取 16 字节。若不要求，记录范围决定，各路线仍需验证自身恢复。

## N79

**Size 序列化｜路线 2 写，路线 1 读，无卡。** 只读本次自己生成的可信文件，两个进程共享空白临时目录；路线 1 不安装或引入 Adapter。

路线 2：

```python
import pickle
with open("size.pkl", "wb") as f:
    pickle.dump({"size": torch.Size([2, 3])}, f)
```

路线 1：

```python
import pickle
with open("size.pkl", "rb") as f:
    print(pickle.load(f))
```

观察：类型来自 `msadapter._C.size`，读取报 `ModuleNotFoundError: No module named 'msadapter'`。仅证明该元数据跨框架反序列化失败。若要求互读，优先设计中立形状表示或明确的读取映射，验证值、维度语义、旧档以及真实模型加载；否则分别验同路线恢复。

## D05

**Tensor 原地操作｜路线 2，Ascend 单卡。**

```python
a = torch.tensor([1., 2.], device="npu")
b = a.view(-1)
print(a.add_(1) is a, b.mul_(2) is b, a.tolist())
torch.npu.synchronize()
```

观察：`False False [4.0, 6.0]`。区分 Adapter 包装、原生返回对象与视图写回。预期 `True True [4.0, 6.0]`，且母张量和视图继续共享存储；补查版本计数、反向约束及非法原地操作，不应仅改断言或无条件返回 self。

## E03

**SGD 启动失败｜路线 2，Ascend 单卡。**

```python
a = torch.nn.Parameter(torch.tensor([1., 2.], device="npu"))
a.grad = torch.tensor([1., 2.], device="npu")
with torch.no_grad():
    torch.optim.SGD([a], lr=0.1).step()
torch.npu.synchronize()
print(a.tolist())
```

观察：三参数场景报 `EZ3003: No supported Ops kernel and engine are found for [SGD3]`，单参数有梯度时也报 `Launch kernel failed`。记录芯片、CANN、OPP、dtype、算子选择及原生最小调用。预期单参数约为 `[0.9, 1.8]`，随后分别回归多参数全有梯度和部分无梯度。不能直接归因于 D06。

## stream-02

[准备环境并同时复现 02、03](kda-02-03.md) · [流句柄方案](kda-02-03-design.md#stream)

**待审02 · KDA 流句柄｜路线 2，Ascend 单卡。**

```python
print(torch.npu.current_stream().npu_stream)
```

观察：`Stream` 缺 `npu_stream`，影响 `fla_npu/ops/ascendc/_runtime.py:188` 的直接取值。核对底层句柄类型、当前设备和生命周期，验证默认流、切换流、退出恢复及真实 ctypes 调用；不能用 Python 对象地址代替流句柄。

## format-03

[准备环境并同时复现 02、03](kda-02-03.md) · [存储格式方案](kda-02-03-design.md#format)

**待审03 · KDA 存储格式｜路线 2，Ascend 单卡。**

```python
x = torch.tensor([1., 2.], device="npu")
print(torch_npu.get_npu_format(x))
```

观察：`torch_npu` 缺 `get_npu_format`。调用点在 `fla_npu/ops/ascendc/_runtime.py:91`，有回退时未必阻塞训练。区分接口导出与底层格式查询，验证普通和设备支持的特殊格式及实际分支选择，不能固定返回 ND。

## dsa-07

[准备环境并同时复现 07、08](dsa-07-08.md) · [稀疏注意力适配建议](dsa-07-08-design.md#attention)

**待审07 · DSA 稀疏注意力｜路线 2，无卡查入口。**

```python
import torch_npu
print(torch_npu.npu_sparse_flash_attention)
```

观察：`AttributeError`。复核 HP `dsa_sparse_attention.py:229` 是否命中旧调用，另查增强路径。确定目标芯片与 OPP 版本后验证真实输入、输出形状、dtype、前向数值和训练所需反向；仅补同名符号不算通过。

## dsa-08

[准备环境并同时复现 07、08](dsa-07-08.md) · [融合 KL 适配建议](dsa-07-08-design.md#kl)

**待审08 · DSA 融合 KL 梯度｜路线 2，无卡查入口。**

```python
import torch_npu
print(torch_npu.npu_sparse_lightning_indexer_grad_kl_loss)
```

观察：上述属性访问报 `AttributeError`，现场 HP `dsa_kl_loss.py:45` 的具名导入报 `ImportError`。用同一输入与路线 1 或可信参考对照 KL 损失和各路梯度，登记误差与阈值；该入口缺失不代表所有 KL 路径失败。
