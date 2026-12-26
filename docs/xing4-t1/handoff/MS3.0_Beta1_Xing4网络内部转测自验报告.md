# MS3.0 Beta1｜Xing4 12.6B 网络内部转测自验报告

**建议限定范围转测。** 本次可交由测试团队独立复验的范围为 T1 配置、单机八卡、24 层、从头训练 3 步。两条路线均完成 3 次参数更新，8 张卡每一步的损失值和梯度范数均逐比特一致。路线 2 的实测吞吐量为路线 1 的 **94.06%**。

| 项目 | 本轮结果 | 转测建议 |
|---|---|---|
| 环境与训练功能 | 两条路线均正常退出，8 个训练进程各完成 6 个微批次、3 个训练步 | 开发自验通过，测试侧独立复跑 |
| 确定性精度 | `loss` 和 `grad_norm` 各 24/24 一致，48 组标量比对均无差异 | 开发自验通过，限本次采集范围 |
| 训练性能 | 路线 1 为 7,628.04 ms/步，路线 2 为 8,109.76 ms/步 | 已测量，记录中未给出达标门槛 |
| 断点续训、跨框架互载、长稳 | 本次整网关闭保存，另有专项用例暴露风险 | 不纳入本次通过范围 |

**验证日期**　2026 年 12 月 25–26 日（北京时间）

**内部制品**　`Xing4-T1-1225-v1.tar`，MindSpore 集成提交 [`ae5fd115ac2`](https://github.com/WangruiMargaret/mindspore/commit/ae5fd115ac2c9c63e1b8a87a2d6c68b87c711020)

## 1. 验证目标与范围

在相同 HyperParallel（HP）代码、网络配置和输入下，以 PyTorch + TorchNPU 为对照，验证 MSAdapter + MindSpore 3.0 能否完成 Xing4 的训练更新，并逐卡核对两条路线的计算结果。使用固定 Wiki 索引样本和实验权重，两条路线分别初始化。客户私有数据、原始权重、其他网络配方和无额外补丁的 `next_gen` 均需另行验证。

精度与性能分别运行。**精度实验比较 3 步，性能实验预热 10 步、计时 30 步。** 此前诊断版本的 30 步精度结果和断点恢复结果不计入本包。

## 2. 交付版本与环境

| 组件 | 本次使用的版本或配置 |
|---|---|
| 硬件与系统 | 单机 Ascend 950DT × 8，openEuler 24.03 LTS-SP3，aarch64，驱动 25.1.rc3.2 |
| CANN 与自定义算子 | CANN 9.2.0，cMHC-920-a4ce4650，使用配套自定义 OPP。路线 1 从系统 CANN 加载 `cann_ops_transformer` |
| 共用 HP | [Zhiwei-Yan/hyper-parallel-personal @ 2859effd62cf](https://gitcode.com/Zhiwei-Yan/hyper-parallel-personal/commit/2859effd62cf84a8d1ed519a4463db5b2702dc03) 加现场适配，以包内 `hyper_parallel` 和 `manifests/kit.sha256` 为准 |
| 路线 1 · 对照 | Python 3.11.16，PyTorch 2.7.1，torch_npu 2.7.1.post10，torchdata 0.11.0 |
| 路线 2 · 待测 | CPython 3.11，MindSpore 3.0.0b0，内嵌 MSAdapter，启用 `libms_op_plugin.so` |
| 依赖 | Transformers 5.21.0，NumPy 1.26.4。具体环境清单见包内 `manifests/*.versions` |

本包在 [MindSpore next_gen @ 2b4d58be463b](https://github.com/mindspore-ai/mindspore/commit/2b4d58be463b048c88adf52517b95e43960a3280) 上集成下列 9 个 PR 的相关改动，并处理了代码冲突。另补齐 Ascend Dropout 反向设备参数，清理 `randperm` 对已删除辅助函数的引用。源提交与集成节点见[补丁清单](patches.lock)。

| 涉及模块 | 关联 PR |
|---|---|
| 随机数、第三方接口与 mHC Post 反向 | [#954](https://github.com/mindspore-ai/mindspore/pull/954)、[#934](https://github.com/mindspore-ai/mindspore/pull/934)、[#993](https://github.com/mindspore-ai/mindspore/pull/993) |
| Meta 张量创建、视图分片及 Tensor.data | [#839](https://github.com/mindspore-ai/mindspore/pull/839)、[#1017](https://github.com/mindspore-ai/mindspore/pull/1017) |
| 梯度与主机侧处理、分布式接口、DTensor、TopK | [#987](https://github.com/mindspore-ai/mindspore/pull/987)、[#998](https://github.com/mindspore-ai/mindspore/pull/998)、[#1018](https://github.com/mindspore-ai/mindspore/pull/1018)、[#1019](https://github.com/mindspore-ai/mindspore/pull/1019) |

同名 wheel 有修订版本，复验前请核对以下 SHA-256。校验值不同的制品应单独记录结果。

| 文件 | SHA-256 |
|---|---|
| `mindspore-3.0.0b0-cp311-cp311-linux_aarch64.whl` | `8453fbf3fb193531cbefd9db6fd1d751c59f23cc2ab82cf7aff439819950f5e6` |
| `libms_op_plugin.so` | `a645454ae6469f529a67ef29ff1ab1ef0d2dbcf0b1c0e65940d81d63a7e7b512` |

## 3. 网络配置与功能自验

| 项目 | 设置 |
|---|---|
| 网络与并行 | Xing4 12.6B，T1，24 层，`dp_shard_size=8`，`edp_shard_size=2` |
| 训练参数 | 序列长度 4,096，全局批量 16，微批量 1，每步 65,536 tokens |
| 训练策略 | Muon，全重计算，随机种子 42，开启确定性计算，`HCCL_DETERMINISTIC=true` |
| 输入控制 | 核对 `model.json`、`t1-full-wiki-3steps.yaml`、`zh.bin`、`zh.idx` 的文件摘要，再比较实际取批记录 |

开发侧在独立目录加载候选包，确认 MindSpore、内嵌 MSAdapter、HP 及插件的实际加载路径，成功导入 HP TextTrainer。插件注册 368 个算子，该数量仅表示注册成功，未逐个验证全部算子。

两路线先后完成初始化、取批、前向计算、损失计算、反向传播、梯度裁剪和优化器更新，退出码均为 0。本次路线 1 完成后自动流程退出，开发侧复查八卡空闲后单独启动路线 2，并比对两份结果。测试侧仍需验证完整的一键执行流程。

## 4. 双路线精度结果

按相同步号、相同训练进程编号（rank）配对。对 `loss` 和 `grad_norm` 检查数据类型、字节序、有限性和原始字节。任一项缺失、非有限或出现 1 比特差异即判该项失败。各检查点的证据粒度如下。

| 检查点 | 比对方法 | 一致数 / 比对数 |
|---|---|---:|
| 初始权重 | 每个 rank 独立初始化后的参数摘要 | 8/8 |
| 实际输入 | 每个 rank 的 6 份微批次记录 | 48/48 |
| 首步前向 | 24 层各一份非空输出文件，逐文件校验 SHA-256 | 24/24 |
| 反向梯度 | 每步、每个 rank 的梯度摘要 | 24/24 |
| 更新后权重 | 每步、每个 rank 的权重摘要 | 24/24 |
| 损失值 `loss` | 采集值为 float64，按大端原始字节比较 | **24/24** |
| 梯度范数 `grad_norm` | 采集值为 float32，按小端原始字节比较 | **24/24** |

**rank 0 逐步结果**　表中列出两路线相同的读数，便于人工核对。判定以全部 8 个 rank 的原始字节为准。

| 训练步 | 两路线 loss | 两路线 grad_norm | 本步 8 卡不一致数 |
|---:|---:|---:|---:|
| 1 | 13.577385902404785 | 9.188796997070312 | 0/16 |
| 2 | 13.603686809539795 | 9.198243141174316 | 0/16 |
| 3 | 13.602683067321777 | 9.400459289550781 | 0/16 |

首步逐层检查只覆盖第 1 步。梯度和权重核对的是采集摘要，本次未逐元素核验全部中间张量或优化器状态。

## 5. 八卡性能实测

12 月 26 日使用同一台机器，先运行路线 1，再运行路线 2。两组输入摘要一致、退出码均为 0，设备采样期间未发现其他进程。剔除前 10 步预热后，第 11～40 步各取 8 个 rank 中的最大耗时，再计算均值、中位数和 P95。

| 指标 | 路线 1 · PTA | 路线 2 · MS3.0 |
|---|---:|---:|
| 平均步时（ms） | 7,628.04 | 8,109.76 |
| 中位步时 P50（ms） | 7,613.89 | 7,957.47 |
| P95 步时（ms） | 7,723.69 | 8,611.43 |
| 整机吞吐量（tokens/s，按均值折算） | 8,591.46 | 8,081.13 |
| 相对吞吐量 | 100.00% | **94.06%** |

路线 2 平均每步多用 **481.72 ms**。每步处理的 token 数相同，相对吞吐量按 `7,628.04 ÷ 8,109.76` 计算。路线 2 约每 4 步出现一次较慢的迭代，建议结合各卡的垃圾回收和通信等待时间继续定位。

本轮采用一组独占环境下的对照结果。旧参考包的 93.47%、有并发干扰的 94.40% 和实验性优化结果均未计入。测试侧应约定性能门槛及重复次数，交换执行顺序复测后再评定。

## 6. 遗留风险与转测条件

12 月 26 日对 182 条历史记录逐项核查，确认本包仍可复现 **11 项**，另有 **1 项独立观察 EXT-01**。其中多项只在续训或其他配置下触发。详见[遗留问题分工表](remaining-1226.md)和[逐项复现与验收](repro-1226.md)。

| 风险 | 本次影响及下一步 |
|---|---|
| **P0 · [N76](repro-1226.md#n76) 续训漏步** | 训练循环与回调专项复现显示，第 3 步结束补存后恢复可能跳过第 4 步。正式续训验收前，分别验证按步保存和结束补存。新进程须实际消费第 4 步数据，并与连续训练核对模型、优化器、调度器、随机状态和训练指标。仅退出成功不能判通过。 |
| [B03](repro-1226.md#b03)、[A13](repro-1226.md#a13) | 两路线共用的 HP 在共享参数场景均可能丢失共享关系。当前未绑定词嵌入。同步 HP 修复后分别复验共享参数和分片 TopK。 |
| [N78](repro-1226.md#n78)、[N79](repro-1226.md#n79)、[EXT-01](repro-1226.md#ext-01) | 跨框架随机状态和 Size 元数据互读存在兼容问题。无进程组保存失败另行跟进。若要求双向互载，需分别验证两个方向的保存、加载和继续更新。 |
| D05、E03、待审02/03、待审07/08 | 分别核对原地操作返回对象、SGD、KDA 流与格式接口、DSA 及融合 KL 梯度。当前 Muon 配置通过不能代替这些专项验证。 |

**建议签收顺序**　先在独立环境复验本包的八卡 3 步训练及精度，再按约定复测性能。若要求续训，须补齐真实写盘、重启和第 4 步对照。正式 `next_gen` 交付前应固定新版本及依赖，撤除临时适配后重新回归。

## 7. 证据与测试复核

| 证据 | 定位方式 |
|---|---|
| 候选包精度 | 包内 `evidence/r1-acc.E5FxhhIa`、`evidence/A-acc.L2LmuzXk`、`evidence/verify.7w9VfgtQ/precision.log` |
| 性能实测 | 12 月 26 日内网实验批次 `runs/perf26.7z2wQh6h`，对应 `runs/r1-perf.qh6c5Hfn`、`runs/A-perf.A4IsgXfO`。核对批次的 `status.log`、设备占用记录及两路线各 8 份 `rank*-perf.json`，按第 5 节方法复算 |
| 执行与判定 | [转测指南](README.md) · [启动脚本](t1.sh) · [候选包复验脚本](verify_candidate.sh) · [结果比对脚本](compare.py) |

从内部授权渠道领取制品和校验文件，按转测指南解压至独立可写目录。以下命令在**解包根目录**执行。`check` 校验环境、制品和历史记录，`compare.py` 复核包内精度证据。`verify_candidate.sh` 需要独占八卡并重新训练。

```bash
set -e
bash scripts/t1.sh check
python3 -B scripts/compare.py acc evidence/r1-acc.E5FxhhIa evidence/A-acc.L2LmuzXk
bash scripts/verify_candidate.sh
```

复验后保留制品哈希、环境清单、两条路线的 `RESULT` 目录、`inputs.sha`、`run.exit`、训练日志和 `precision.log`。单独计时时按转测指南运行性能入口，保存各 rank 的计时文件和设备占用记录。开发自验和测试独立复验分别归档。
