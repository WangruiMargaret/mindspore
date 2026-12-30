# CFG-A03 · AdamW 关闭路由偏置的联合并行续训

**12 月 30 日夜间复核**　首轮穿刺完成。组合修复下从 BASE01 第 5 步恢复，第 6～30 步 200 对卡步全部一致。新增 [#1115](https://github.com/mindspore-ai/mindspore/pull/1115)、[#1133](https://github.com/mindspore-ai/mindspore/pull/1133)、[#1140](https://github.com/mindspore-ai/mindspore/pull/1140)、[#1146](https://github.com/mindspore-ai/mindspore/pull/1146) 均已合入，复用的 [#1099](https://github.com/mindspore-ai/mindspore/pull/1099) 尚未合入。纯主线和独立性能尚未验证。下方门禁信息保留各轮当时状态。

**目标**　对照 PTA 和 MSAdapter 各自的 BASE01，从第 5 步恢复到第 6 步。首步检查通过后，再分别从原存档恢复至第 30 步。B01、B02 尚待单项验证，本轮是提前诊断。

|项目|条件|
|---|---|
|启动来源|129/adamw-bias-off/joint，six-layer/adamw-bias-off/joint/config.yaml|
|硬件与通信|Ascend 950DT 单机八卡，CANN 9.2.1，确定性训练，AllGather 与 ReduceScatter 统一使用 Mesh|
|训练版本|MS 9ddab0ae2b60，PTA 2.7.1，归档 HP ff1a4ab0，Python 3.11。主线查询和归档实验分开记录|
|变量|TP2、CP2、EP2、序列并行、损失并行。dp_shard_size 与 edp_shard_size 从 8 变为 4。另启用六层选择性重计算|
|输入|种子 1234，GBS 8，微批 1，序列长度 4096。YAML 摘要 774f8a108edbad2723ff894c90fd249be14adab55774e71fcc20ff657a6c84a3|
|存档|129/adamw-bias-off/fsdp8。PTA、MS 各有八个非空 safetensors 分片、八份额外状态及元数据，每条路线检查了 4,062 个连续数据区间。此项仅检查结构|

## A03-01 · TP 汇总注意力头时找不到集合通信接口

**复现**　PTA 八个 rank 均在恢复后第 6 步的首次前向失败。稀疏注意力的辅助损失需要跨 TP 组收集教师注意力头，调用 `_gather_tp` 时找不到 `all_gather_single`。纯 FSDP8 的 TP 为 1，直接返回，不触发该路径。启动器退出码 1。尚无这一步的有效精度数据。

**最小接口检查**　在本次 PyTorch 2.7.1 环境运行。第一条检查输出 False、True，下一行复现 AttributeError。此例检查接口存在性，通信结果需用多进程验证。

```python
import torch.distributed._functional_collectives as fc

print(hasattr(fc, "all_gather_single"), hasattr(fc, "all_gather_tensor"))
getattr(fc, "all_gather_single")
```

**处理**　[HyperParallel 主线对应实现](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/modules/attention/deepseek_sparse_attention/deepseek_sparse_attention.py#L395) 已使用 `all_gather_tensor`。保留原张量连续化、维度、TP 进程组和 `wait_tensor`，仅在隔离副本中替换调用名。归档版本与当前运行环境的兼容问题单列，暂不重复提交主线 Issue 或 PR。

**小例实测**　用两个 CPU 进程和 Gloo，构造非连续输入，连续化后按维度 0、1、2 收集，与按 rank 顺序拼接的结果逐元素比较，均一致。第一次自动加载 NPU 后端时，断言完成但退出超时。关闭 CPU 小例的后端自动加载后复测，两个进程通过，退出码 0。此测试不代替八卡整网。

## A03-02 · MS 在恢复联合分片时报告设备不匹配

**复现**　同一份 A03 配方，MS 从本路线 FSDP8 第 5 步存档恢复，八个 rank 均在加载阶段报 `[Dispatch]The tensor device address type is 1. Need to call Tensor.to first`，未进入第 6 步前向。

**当前证据**　调用路径为 DCP 加载、文件读取、目标张量切片、读取 size 和 shape，最终到 CheckAutoH2D。异步执行时，报错位置可能晚于首个失败操作。先在隔离副本中逐条记录参数名、分片范围、源和目标的设备、类型、形状、步幅，并在复制后同步。

**缩小范围**　提取首个异常切片，用合成张量分别对照连续目标、非连续目标和显式同设备复制。比较原版与最新主线，确定属于框架还是调用方后再提单。不能直接将所有存档转到 NPU，也不能把该错误归因于通信超时。

## 验收与证据

1. 分别核对双路线加载后参数和优化器键、形状、类型及摘要。跨并行布局不直接比较同一 rank 的分片。
2. 每步 8 个逻辑样本，预期 32 条物理微批记录。按槽位拼接 CP 切片并核对 TP 副本，比较相同配置两路线首次可见层输出、5 项训练指标、梯度和更新权重。
3. 第 6～30 步共 25 步，每路线 200 个卡步。诊断采集不计性能，不将短跑计为整网通过。

## 运行记录

|日期|版本|结果|
|---|---|---|
|12-29|归档 PTA|已完成加载，进入首次前向，8/8 触发 A03-01。未完成第 6 步|
|12-29|归档 MS|8/8 在加载时出现 A03-02，尚未完成首次前向|
|12-29|隔离诊断|准备同一处 DSA 接口替换，MS 侧另加分片复制诊断。等待两侧结果|

## A03-02 的单卡复现和修复进展

[MindSpore Issue #1114](https://github.com/mindspore-ai/mindspore/issues/1114) · [正式 PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115) · [修复提交 2e55a9029e5](https://github.com/mindspore-ai/mindspore/commit/2e55a9029e597dc435209853507e85be51d0ecac)

**缩小范围**　检查点加载时，目标可能只覆盖参数的部分列。目标列之间按行存放，相邻两行之间有空隙。下面单卡小例在原有制品上复现了相同的设备错误，无需真实存档。同步是为了让错误在这次复制后暴露。

```python
import mindspore as ms

ms.set_device("Ascend", 0)
import mindspore.msadapter
import torch

src = torch.tensor([[1., 2.], [3., 4.]], device="cpu")
dst = torch.zeros((2, 4), device="npu")
view = dst[:, 1:3]
assert not view.is_contiguous()
view.copy_(src)
ms.runtime.synchronize()
assert dst.tolist() == [[0., 1., 2., 0.], [0., 3., 4., 0.]]
```

|单卡对照|结论|
|---|---|
|CPU → NPU 整张量或连续行切片|通过|
|CPU → NPU 非连续列切片|原逻辑 4/4 报错，覆盖列偏移 0 和 1，non_blocking 为 False 和 True|
|先把源放到同一张 NPU 再复制|通过|
|在 MSAdapter 中将 CPU 源移到非连续目标所在的 NPU，再调用原生复制|新增 4 项和原有 2 项均通过，检查源张量及目标相邻列|

**范围**　基于 next_gen 8303f6f6708 提交，在已部署制品的独立副本替换 Python 文件验证。原文件与该基线内容相同。此路径会增加一份源张量大小的临时设备内存。尚未合入，不能据此判定 A03 已恢复或精度通过。

**接续顺序**　先验证 A03-01 的同名接口替换，再在 MS 恢复过程中定位最先失败的复制请求。若 PTA 通过且修复前的 MS 仍失败，再用包含 #1115 改动的隔离版本重跑两条路线。每一轮先比较第 6 步，匹配后再从各自原存档跑至第 30 步。

## 隔离复验 · 源切片和目标切片要分别检查

- A03-01 在归档 HP 副本中仅替换 DSA 汇总接口，PTA 八个 rank 均完成第 6 步，退出码 0。未获得 MS 第 6 步结果，不能计为双路线通过。
- A03-02 在 MS 逐条同步复制后，八个 rank 均停在第 0 层注意力 o_proj.weight 恢复。目标形状为 448 × 2048，步幅为 [2048, 1]，目标连续。
- 只读重放原始存档中 448 × 4096 的张量，取左右各一半列。CPU 源步幅均为 [4096, 1]，偏移分别为 0 和 2048，源不连续。该条件与 #1115 首版覆盖的“非连续目标”不同，需补独立对照。暂沿用 A03-02 跟踪，未新增缺陷计数。
- 新人若遇到相同报错，务必在执行 copy_ 前记录源、目标各自的设备、形状、步幅、存储偏移和是否连续。先对照仅将源连续化，再对照切换目标布局。不要根据报错文本直接合并。

## 首版修复的整网复验 · 2026-12-29 19:40

首版单卡 6 项通过。隔离复验中 PTA 8/8 完成第 6 步，MS 8/8 仍在加载时失败，未作精度比较。两条路线分别使用自己的 BASE01 第 5 步存档。MS 仍在分布式加载阶段抛出 CheckAutoH2D 错误，异步栈中获取目标尺寸的位置不能单独证明出错的复制请求。

下一步只改变 CPU 源切片的连续性，分别验证列偏移 0 和 2。先在连续目标上比较直接复制与将源连续化后复制，再组合非连续目标及非阻塞模式。只有对照能复现且候选修复通过单卡测试，才进入下一轮八卡恢复。保持 A03-02 一个编号，不重复计数。

## 非连续源切片复现和补充修复 · 2026-12-29 19:57

首版在单卡上用 2 × 4 的 CPU 张量复现。只取前两列，步幅为 [4, 1]，目标是连续的 2 × 2 NPU 张量。直接复制在同步时报 CheckAutoH2D。先调用 shard.contiguous() 后复制，左右半列（偏移 0 和 2）均正确。直接复制在偏移 0 处中止，不能据此计为两次失败。

|验证项|结果|
|---|---|
|原有分片打包和解包|2/2|
|CPU 源连续，NPU 目标为列切片|4/4|
|非连续 CPU 源，NPU 目标连续或为列切片|8/8，覆盖两种偏移和同步、非阻塞两种模式|

[PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115) 已更新为单提交 87374bb0029，先在 CPU 端整理非连续源，目标不连续时再将源移到 NPU。沿用 [Issue #1114](https://github.com/mindspore-ai/mindspore/issues/1114)，不重复计数。测试使用隔离制品替换 Python 文件。下一步在空闲八卡上从各自第 5 步存档恢复，先比第 6 步，匹配后再验至第 30 步。

## A03-03 · 恢复通过后，首次 KDA 状态交换前缺少三个接口

恢复已对齐，权重 1,408/1,408、优化器状态 2,816/2,816 一致。第 6 步 MS 前向 8/8 缺 KDA 上下文并行接口，见 [A03-03 及 Issue #1124](https://github.com/mindspore-ai/mindspore/issues/1124)。

- 恢复核查。src02 使用 #1115 的 87374bb0029。输入清单相同。每卡 176 份权重、352 项优化器状态逐项核对键、形状、类型和内容摘要。未再出现 CheckAutoH2D。PTA 八卡完成第 6 步，MS 未完成第 6 步，尚无该步梯度、更新权重或第 30 步对齐结论。
- 触发条件。AscendC KDA 的状态并行度大于 1。state CP 的 _load_state_ops 在首次通信前要求额外的三个接口。原生 PTA 三个均可调用，MSAdapter 三个均缺失。两端普通 chunk_kda_fwd_prepare 均存在。
- 版本。已核对 next_gen 8303f6f67083 的导出列表，A5 26.10.0 的算子库已有三个对应 ACLNN 入口。与普通反向重算 #1108 不同。B01/B02 只按是否触发 state CP 判断潜在影响，尚未实跑。
- 方案。在 MSAdapter 现有第三方扩展中接通前反向状态摘要与原地合并，分别校验偏移、形状、方向和写回，再从原存档复验。不要关闭 CP 来计为通过。

两个独立进程分别运行，原生 PTA 进程省略第一行。

```python
import mindspore.msadapter
from fla_npu.ops import ascendc
for name in ("chunk_kda_fwd_prepare", "pre_process_fwd_kernel_merged",
             "pre_process_bwd_kernel_merged", "merge_fwd_bwd_kernel"):
    print(name, callable(getattr(ascendc, name, None)))
```

### KDA 修复与环境检查

[PR #1133](https://github.com/mindspore-ai/mindspore/pull/1133) 基于 next_gen 8303f6f67083，提交 9016f029c58b，接入前向摘要、反向摘要和双向状态合并。A5 26.10.0 环境需同时保留 FLA 和 mHC 算子包。

|现象|核查与处理|
|---|---|
|导入后没有三个接口|核对 MSAdapter 导出及编译后的扩展是否一同更新。仅更新 Python 文件不够。|
|接口存在，报 aclnnPreProcessFwdKernelMergedGetWorkspaceSize is not available|本轮只配置了 mHC 算子包，导致 6 个计算用例失败，参数校验通过。将 fla_npu_transformer 目录加入 ASCEND_CUSTOM_OPP_PATH，op_api/lib 加入 LD_LIBRARY_PATH，保留其他包，重启进程后复测。该环境问题不另算产品缺陷。|
|单卡结果与整网边界|固定输入比对前向、反向和两个方向的合并，4 组最大绝对误差均为 0。独立运行非零偏移、合并方向、布局、写回与异常参数等 7 个用例全部通过。八卡已越过原接口检查，尚无整网反向和 30 步精度结论。|

## A03-04 · EP 不均匀分发缺少列表式 all_to_all 实现

- 配置为 129/adamw-bias-off/joint，TP2、CP2、EP2、FSDP4，启用序列并行与损失并行。从各自 BASE01 第 5 步存档恢复，沿用 Mesh 和前述三项处理。
- PTA 8/8 完成第 6 步。MS 8/8 在 _EPAllToAllUneven.forward 调用分片列表交换时报错，提示 ProcessGroup 没有 alltoall。alltoall_base 存在不能证明列表接口可用。
- 归属为 MSAdapter c10d。[Issue #1064](https://github.com/mindspore-ai/mindspore/issues/1064) 和 [PR #1099](https://github.com/mindspore-ai/mindspore/pull/1099) 已覆盖，#1058、#1070 已关闭。复用 #1099 的 69e6dd502899 三个实现文件的差异，未重复提单，也未计入本次新增 PR。
- 最小检查在两个独立 MS 进程中分别对修复前后环境执行以下代码。前者输出 True、False、None，后者为 True、True、True。此检查仅验证 API 可用性，仍需真实多卡通信核验。

```python
import mindspore.msadapter
from torch.distributed.distributed_c10d import AllToAllOptions, ProcessGroup, all_to_all
print(callable(all_to_all), callable(getattr(ProcessGroup, "alltoall", None)),
      getattr(AllToAllOptions(), "asyncOp", None))
```

- B01 先验证 TP，B02 先检查 KDA 的状态并行开关和 FLA 包。只有进入列表式 EP 分发才关联 A03-04，不能直接判定其他配置失败。

### A03-04 复验

复用 #1099 的三个实现文件改动后，PTA 8/8 完成第 6 步，MS 8/8 未再报 alltoall 缺失，后续在 DSA 教师张量汇总处退出。仅确认此次 EP 前向分发通过。

## A03-05 · 函数式集合通信返回结果时缺少张量包装能力

复用 #1099 后，MS 8/8 越过 EP 列表分发，在 DSA 的 all_gather_tensor 返回前缺少 _get_dispatch_mode。已提 [Issue #1139](https://github.com/mindspore-ai/mindspore/issues/1139) 和 [PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140)，CPU 33/33 通过。八卡复验进入反向，发现 CPU 与 Ascend 混用报错，首个算子待定位。

- 同一配置，TP2 按第 1 维汇总，使用归档 HP 的 DSA 汇总接口替换，叠加 #1115、#1133、#1099。报错位于 MSAdapter 的 _maybe_wrap_tensor。底层已发出通信，当前适配层没有延迟等待所需的张量包装子类能力。
- 处理方法为缺少包装能力时先 wait_tensor 再返回，避免通信未结束就读取数据。可能影响通信与计算重叠，性能未测。基于 next_gen 8303f6f67083，提交 7f5d18c2891b。
- 以下 CPU 小例修改前报错，修改后输出 PASS 1。3 项新增测试修复前均失败，修复后整个文件 33 项均通过。

```python
import mindspore as ms
ms.set_device("CPU")
from mindspore import msadapter as torch
from msadapter.distributed import _functional_collectives as fc
from msadapter.distributed.c10d.process_group import register_work


class Work:
    def __init__(self):
        self.count = 0

    def wait(self):
        self.count += 1


x = torch.empty((2, 3), device="cpu")
work = Work()
register_work(x, work)
y = fc._maybe_wrap_tensor(x)
assert y is x and work.count == 1
assert fc.wait_tensor(y) is y and work.count == 1
print("PASS", work.count)
```

### 反向待定位

PTA 8/8 完成第 6 步。MS 运行到 loss.backward()，至少 6 个进程报告 CheckDeviceCount，尚未判定根因或是否与其他配置重复。保留为待查现象，不单独计入新增缺陷或精度失败。

## A03-06 · 词表并行交叉熵反向布尔掩码赋值

反向已定位到交叉熵忽略标签时的布尔掩码标量赋值。[Issue #1144](https://github.com/mindspore-ai/mindspore/issues/1144) 单卡 3 种掩码均复现。修复后 6 组梯度小例与 CPU 一致，八卡复验中。

- 保持设备检查开启。rank 0 的 1,380 个反向节点中，DistributedCrossEntropyFunction 收到 NPU 梯度后没有完成。单卡缩小到 grad_input[ignore_indices_expanded] = 0.0。未带忽略标签时通过，加入 -100 后失败。
- 目标和索引均在 NPU。扩展掩码、连续掩码、行掩码分别在独立进程触发 CPU 与 Ascend 混用。改用同设备同类型的零维张量或 masked_fill_ 均通过。与 #1115 的跨设备分片复制分开记录。
- 验证方案仅在 MSAdapter 的 NPU 布尔掩码赋值路径将 Python 标量按目标类型和设备构造。两个词表起点各覆盖无忽略、部分忽略、全部忽略。6 组单卡输出与 CPU 对照一致，不能据此判定整网精度通过。

```python
import mindspore as ms
ms.set_device("Ascend", 0)
import mindspore.msadapter
import torch

x = torch.ones((4, 4), dtype=torch.float32, device="npu")
mask = torch.tensor([False, False, False, True], dtype=torch.bool, device="npu")
mask = mask.unsqueeze(-1).expand_as(x)
ms.runtime.synchronize()
x[mask] = 0.0
ms.runtime.synchronize()
print(x.asnumpy())
```

### 同轮门禁复核

#1133 更新至 7920de65e17，重编后单卡 7/7 通过。#1140 更新至 666fe279de5，异常传播测试改用公开汇总接口，修复前 3 项均失败，修复后全文件 33/33 通过。

## A03 联合修复验收（2026-12-29 23:36）

#1144 单卡 6 组梯度小例通过，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 单卡 10/10 通过，等待门禁。组合修复后，八卡从第 5 步恢复，第 6～30 步共 25 步，200 组卡步记录一致。未验证纯主线和性能。

- 分别加载 PTA、MS 的 BASE01 第 5 步存档。单独验证第 6 步时，两条路线各 8/8 完成，8 个逻辑样本、32 条物理输入、56 份层输出及更新结果一致。再从相同存档独立续训至第 30 步，首步不重复计入。
- 共 200 个逻辑样本，两条路线各 800 条物理输入均按 256 token 分块核对通过。损失分量、梯度范数、学习率各 200 组一致，初始权重 1,408 份、恢复优化器状态 2,816 份、梯度与更新后权重各 35,200 份、采集的优化器状态 5,632 份均一致。
- 本次使用 MS 9ddab0ae2b60、HP ff1a4ab0、Mesh，适配汇总接口，叠加 #1115 (87374bb0029)、#1133 (7920de65e17)、#1099 (69e6dd50)、#1140 (7f5d18c) 和 #1144 的掩码修复。#1140 后续有更新。单卡 10 项测试（027a9a96d46）使用 next_gen 8303f6f67083 上单独修改的 _tensor.py，关闭自动 H2D。整网结果仅代表本次组合。
- 新人 A 的 B01 和 B02 都要独立使用 BASE02 的 mHC 存档。B01 先查 TP2 切分、SP 顺序和分片损失。B02 先查 CP2 掩码、位置编码、KDA 状态并行及 FLA 算子包。两项未实跑，不能从 A03 推定通过。

### A03-02 门禁结果

[PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115) 的提交 87374bb0029 于 12 月 29 日 23:43 通过 [Jenkins #895](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/895)，尚未合入。

### A03-05 门禁复核

[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 的 5f0e7aeb12b 在 [门禁 #921](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/921) 的 CPU 冒烟测试失败。多线程反向用例 test_no_autodiff_engine_leak 的子进程收到 SIGSEGV。该用例直接使用 PyNative，未直接调用本次修改的 MSAdapter 集合通信接口。关联性待复核，暂不新增 A03 问题。

### A03-03 门禁复核

KDA 上下文并行 [PR #1133](https://github.com/mindspore-ai/mindspore/pull/1133) 的提交 7920de65e17 于 12 月 30 日 01:13 通过 [门禁 #916](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/916)，尚未合入。

### 12 月 30 日 02:40 门禁跟踪

[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 已重新触发 [#933](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/933)，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 的 [#932](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/932) 同在运行。

### 2026-12-30 06:32 门禁复核

[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 同一提交 5f0e7aeb12b 的 [#933](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/933) 重跑失败。#921 的 CPU 崩溃未再次报告。本次是 Ascend 910B 单卡 test_func_profiler_mstx_dot_with_schedule_001 超时（1460.509 秒），最后可见 FrameworkParser 仍在第 1/3 阶段。用例未直接调用 MSAdapter 集合通信接口，关联性未证实，不计新增整网问题。

### 12 月 30 日 07:30 门禁跟踪

[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 的提交 027a9a96d46 于 12 月 30 日 07:16 通过 [门禁 #932](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/932)。A03 新增 4 个 PR 中 3 个已通过门禁，#1140 仍待复核，4 个均未合入。
