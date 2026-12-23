# 12 月 23 日 T1 验证｜按首错推进

**目前不是八卡验收结果。** A 原样在训练器导入失败；A 诊断进程和 B 原样能解析 24 层配置并进入空权重上下文，尚未建立完整模型或运行训练。先跑 A，B 只提前做不依赖八卡的独立对照。

## 可复核的版本

- [锁定清单](t1.lock) 和 [65 项候选的取舍、合入顺序与冲突](pr-scope.md)：A 为固定 next_gen 快照，B 仅增加 16 个已提 GitHub PR；含 7 处 PR 级冲突处理，不带本地诊断。两套包分目录编译、校验并安装。上游 PR 未改写。
- A：`50f8bb6b218b4af490063d0af5089b82c74f0d50`；wheel SHA256 `a7cefecfce775828b2be1d6935c6fd8d8354b411cc1b4f711199ecd18b8b1023`。
- B：合成 tree `5366480e83b23204ecc371bde4e6973108d010ef`；wheel SHA256 `b1bcdbea0956d8e9d6f1cd729753aff8919b2c4b0c729f74233b824cb20eef8f`。
- 共用 HP 快照标识 `2859effd62cf84a8d1ed519a4463db5b2702dc03`（部署目录不是 Git 工作树）；CANN 9.2.0，Python 3.11，Ascend 950DT。训练配方为 T1、24 层、4096、GBS 16、3 步；Wiki 替代数据和实验初始化，不代表客户数据或原始权重。
- YAML SHA256 `3e3709b31c25fcb899b4f55e643077c7095f00a388e4b36b3c5cdbf9a8af2b22`，JSON `35182561660bf46cde8f456e3d94a4e51fc1f70fedd78ce50878f0b1127ca224`。

## 按实际到达顺序看 A

1. 原包的 HP、Xing4 模型模块可导入；训练器经 `trainer/base.py:51 → compile/compiler.py:41`，找不到 `msadapter._prims_common`。同一缺口还直接影响 `fully_shard/hsdp_param.py:26`，只延迟编译器导入不能解决参数分片。
2. 独立进程只载入 B 的步长模块，下一行 `compiler.py:42` 仍缺 `_register_process_group`。
3. 另起 A 进程，仅把 GraphCompiler 的导入放到启用分支（本配方不选它），训练器和配置通过；直接检查多卡构造所用的 `_model_init_context(True)`，在 `core/dtensor/init_weights.py:55` 读取确定性开关报错。再仅引入 #832 的 Python 模块后能进入上下文；不能证明底层填充策略等效。
4. B 无上述诊断改动，`plain` 输出 `steps 3 global batch 16 / MODEL Xing4_0Config 24 / INIT OK`。不代表已完成模型构造。

## 同脚本接口对照

| 检查（计数单位是检查点，不是缺陷） | R1 | A | B |
| --- | --- | --- | --- |
| 步长 (2,3) 与进程组注册符号 | (3,1) / 有 | 均缺 | (3,1) / 有 |
| 确定性属性、HP 空权重上下文 | 可读、可进入 | 同根因失败两次 | 可读、可进入 |
| float32 与 bfloat16 类型提升 | float32 | 缺 | float32 |
| BF16 开关读取 | None | True | True |
| new_empty 拆参 / 元组（meta） | 均通过 | 拆参失败 | 均通过 |
| foreach 的 mul_、norm、add、add_ | 均可见 | 均缺 | 均可见 |
| foreach 的 copy_ | 可见 | 缺 | 缺 |
| 未抛异常 | 13/13 | 2/13 | 12/13 |

R1 为 torch 2.7.1+cpu 搭配 torch_npu；此处没有 CPU 实体原地计算。BF16 返回值并不一致，未据此判定策略或精度一致；注册函数未发起通信。B 比 A 多过 10 个检查点，不代表 10 个独立问题或 10 个已合入修复。

## 独立进程复现

按 [交接说明](README.md) 准备目录。以下在 Linux 执行，`T1_SIDE` 指向本次 A 或 B 的独立目录，`B_SRC` 指向按 lock 生成的 B 源码，`T1_ASSETS` 指向授权资产根目录。先运行 probe.sh，记录首行打印的工作目录为 WORK；A 首错会返回非零。不要从源码包路径启动。

```bash
tools="$(pwd)/docs/xing4-t1"
bash "$tools/probe.sh"
# 将上一步输出的目录赋给 WORK，另开隔离 shell，复用 probe.sh 中的 CANN、离线和插件环境
cd "$WORK"
py="$T1_SIDE/runtime/bin/python"
"$py" -Bu "$tools/frontend.py" plain
"$py" -Bu "$tools/contracts.py"
"$T1_ASSETS/envs/r1/bin/python" -Bu "$tools/contracts.py" --r1
# 只在 A 诊断时逐条运行，每条都是新进程；前两条预期仍报错
"$py" -Bu "$tools/frontend.py" stride --candidate "$B_SRC"
"$py" -Bu "$tools/frontend.py" defer
"$py" -Bu "$tools/frontend.py" defer-fill --candidate "$B_SRC"
```

[前端诊断](frontend.py) 与 [接口用例](contracts.py) 不改安装目录；检查有失败返回非零。每轮保存日志和退出码，切换环境后重新执行 probe.sh；原始日志按 [执行记录](runs.csv) 在受限空间查找。

## N56 单卡核实

实调 HP `core/fully_shard/param_group.py:393 all_gather_copy_in` 和 `core/distributed_checkpoint/broadcast.py:54 copy_each`。前者只在 6 元素原缓冲区上选择第二个 3 元素切片，后者写入两个目标。不是 HCCL collective，也不写档。

- A 仅补步长模块：两处均因 Adapter 缺少 `_foreach_copy_` 失败。只给 torch 代理赋值没有生效。改为进程内给 Adapter 绑定逐对 copy_ 后，原缓冲区为 [0,0,0,1,2,3]，独立目标为 [[1,2],[3]]。仅对同设备、同长度列表诊断，不是完整接口补丁，不能据此测性能。
- B 原样在两个函数中仍报同一错误。#965 已带入 `ms.mint._foreach_copy_`；仅在新进程绑定到 Adapter 后两组输出均正确。建议补齐 Adapter 的入口和参数契约，验证视图、异步、类型转换及梯度；不能把 #965 当成 N56 闭环。该绑定不进入 B。

在 [单卡复现脚本](copy_check.py) 中，plain 使用当前前端，pairs/mint 仅为对照。每条命令前必须确认单张授权卡健康空闲，设置 ASCEND_RT_VISIBLE_DEVICES 为该物理卡号、DEVICE_ID 和 ASCEND_DEVICE_ID 为 0。

```bash
# A
stride="$B_SRC/mindspore/python/mindspore/msadapter/_prims_common.py"
"$py" -Bu "$tools/copy_check.py" plain --stride "$stride"
"$py" -Bu "$tools/copy_check.py" pairs --stride "$stride"
# B（切换工作目录、安装包与插件后）
"$py" -Bu "$tools/copy_check.py" plain
"$py" -Bu "$tools/copy_check.py" mint
```

## N56 修复后复验（独立于锁定 B）

[Issue #1004](https://github.com/mindspore-ai/mindspore/issues/1004) / [正式 PR #1005](https://github.com/mindspore-ai/mindspore/pull/1005) 关联原 [#763](https://github.com/mindspore-ai/mindspore/issues/763)。该 PR 从 A 带入 #965，再直接导出原生算子；没有带入 B 的其他 15 个 PR。B 已含 #965，故验证副本只替换提交 `385483d243d4` 中的 `mindspore/python/mindspore/msadapter/ops/tensor.py`，不重复叠加整个 PR。

在这个副本上，`contracts.py` 为 13/13；单卡 `copy_check.py plain` 不注入函数即得到上述两组正确输出；导出、类型注册和两种 non_blocking 的分片视图测试联合运行 4 passed。未单独重编 #1005 的完整包。A/B 原始结果及锁文件不变，等合入后在 A2 复核并补八卡通信与真实存取续训。

## 续跑顺序

本轮未获得连续八卡窗口。先保留 A 原版首错，再用单独的 A 诊断进程逐项绕过，先核对完整分片构造，再按首次失败的 rank、阶段、栈和最小复现查重。B 训练随后先跑不带规避的原包，再验证诊断改动；不可把二者混报。未验收项还包括同权重同输入、30 步精度、存取续训和性能。表中 T1 编号仅为本轮跟踪键，不新增历史缺陷编号。
