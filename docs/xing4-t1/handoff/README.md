# Xing4 12.6B｜T1 双路线转测指南（2026-12-25）

**先复核参考数据，再验新包。** GitHub 只提供源码、清单和工具；模型、输入、环境、worker 和原始证据从内部授权渠道领取。不要将内部包上传到公开仓。

会议材料：[T 配置转测沟通话术](Xing4_T配置转测沟通话术.md)。

### 交付状态（2026-12-25 18:32 CST）

- 参考包：独立解包及历史数据比对通过，结果见第 3 节。这是复核已有记录，不是重新训练。
- 候选版本 `ae5fd115ac2`：已补齐 Ascend dropout 反向的设备参数，并清除 randperm 对已删除 meta 辅助函数的引用。原生构建成功后仅重新打包 Python 修复，包内 CRC 差异为 random_func.py 和 RECORD。请勿使用修复前的 wheel。
- 已在独立目录从新包启动，确认 MindSpore、内嵌 Adapter 和 HP 来源，插件启用标志、实际映射路径及 368 个算子注册通过，HP TextTrainer 可导入。插件按相同编译参数和依赖复用缓存，重编 less_ext.cc 和 reg.cc；导出 LessScalar。启用插件时 CPU 非原地比较 [1,2,3] < 2 结果正确，不代表 NPU 整网通过。
- 本轮未获得八张同时空闲的卡，未启动训练。请使用下列 SHA256 对应的 CPython 3.11 Linux aarch64 制品，勿根据包内通用标签跨平台安装。

|文件|SHA256|
|---|---|
|mindspore-3.0.0b0-cp311-cp311-linux_aarch64.whl|8453fbf3fb193531cbefd9db6fd1d751c59f23cc2ab82cf7aff439819950f5e6|
|libms_op_plugin.so|a645454ae6469f529a67ef29ff1ab1ef0d2dbcf0b1c0e65940d81d63a7e7b512|

- 签收前需记录新包与插件 SHA256、双路线 RESULT 路径及比对输出。当前新版本的 loss、grad_norm 均为**待测**，不沿用参考包结果。

## 1. 测什么

单机 Ascend 950DT ×8，T1 24 层，序列 4096，global batch 16、micro batch 1，dp_shard_size=8、edp_shard_size=2，Muon、全重计算、seed 42、确定性开启。两条路线使用同一份 HP、模型配置和已切分输入，独立初始化。先验证 3 步训练；性能另跑，不用耗时判精度。

|对象|版本和用途|
|---|---|
|路线 1|HP + Python 3.11.16、PyTorch 2.7.1、torch_npu 2.7.1.post10、torchdata 0.11.0，作为对照|
|路线 2 参考包|HP + 内嵌 MSAdapter + MS 3.0.0b0，Python 3.11.6，基线 87e52e7d25a 加当次适配与插件；不能仅安装旧 wheel 复现|
|路线 2 新候选|[个人仓固定提交](https://github.com/WangruiMargaret/mindspore/commit/ae5fd115ac2c9c63e1b8a87a2d6c68b87c711020)，next_gen 2b4d58be463b + #954、#934、#993、#839、#987、#998、#1017、#1018、#1019；**待八卡复验**|
|HP|GitCode Zhiwei-Yan/hyper-parallel-personal 2859effd62cf + 现场适配；以内部包 hyper_parallel 实际文件和 manifests/kit.sha256 为准，不替换为 master|
|系统|openEuler 24.03 LTS-SP3 aarch64，驱动 25.1.rc3.2，CANN 9.2.0，cMHC-920-a4ce4650，Transformers 5.21.0，NumPy 1.26.4|

[补丁清单](patches.lock) 记录源 SHA 和集成后节点。#832、#1000 已在基线，不重复打入。冲突处合并了随机数生成器、设备选择、meta 和 DTensor 逻辑，未照搬任何单一分支。HP 现场改动涉及 distributed、random、chunked_cross_entropy、hsdp_param、muon、runtime_input；HP PR 状态不是现场源码的精确替代。

## 2. 在同规格环境复核

使用独立可写目录、干净 shell。需要 Linux bash、flock、Python 3.11、npu-smi、系统 CANN、原 Python 基座 /usr/bin/python3.11 与 /opt/miniconda3/envs/lsx，以及该环境 torch/lib。其他机器先核对 pyvenv.cfg、动态库和驱动；仅覆盖 T1_CANN、T1_TORCH_LIB 不能替代基座。环境详情见 manifests/*.versions。不要改共享环境。

~~~bash
set -e
sha256sum -c Xing4-T1-reference-1225.tar.sha256
mkdir t1-ref
tar -xf Xing4-T1-reference-1225.tar -C t1-ref
cd t1-ref
bash scripts/t1.sh check
~~~

check 只验文件、依赖元数据和历史结果，不启动训练。新候选请从交付人领取与上述 SHA 对应的 wheel 和匹配的 libms_op_plugin.so；在参考目录执行以下命令，**不要把参考包的 Adapter 覆盖到新包**：

~~~bash
cp /absolute/handoff/{stage.sh,verify_candidate.sh} scripts/
bash scripts/stage.sh /absolute/candidate.whl /absolute/libms_op_plugin.so ../t1-new
cd ../t1-new
~~~

将 /absolute/handoff 替换为本指南所在目录。首版参考归档中的 stage.sh 不支持新包自带的 msadapter，必须同步以上两份脚本。候选目录可直接运行 `bash scripts/verify_candidate.sh`，依次验证导入、启动双路线并比对；退出码 75 表示资源检查未通过，不能视为精度通过。查看 EVIDENCE 目录下的 import.log 和 precision.log。若已执行此流程，无须重复以下手动训练。

若构建物或包布局检查未通过，停止并反馈。只复跑历史版本时跳过此段，留在 t1-ref。确认独占八卡后顺序执行，每次记录终端 RESULT= 的绝对路径。多份副本共机时设 T1_LOCK 为同一可写锁文件。默认超时 900 秒，可用 T1_TIMEOUT 调整。

~~~bash
bash scripts/t1.sh r1-acc
bash scripts/t1.sh A-acc
python3 -B scripts/compare.py acc <路线1精度目录> <路线2精度目录>
~~~

将尖括号整段替换为对应 RESULT 路径。先检查启动退出码、8 rank、步数、输入及初始化，再检查 loss 与 grad_norm 原始位逐步逐 rank 相同；不以打印小数或 allclose 替代。缺文件、非有限值或任一不一致均不能签收。用首步层输出、梯度和更新后权重定位首次分歧。

## 3. 参考结果（仅历史包）

8/8 初始化、48/48 输入一致；首步层输出、梯度及更新后权重摘要各 24/24 一致。3 步 × 8 rank，loss 和 grad_norm 各 24/24 比特一致。rank 0 便于人工核对：

|step|loss|grad_norm|
|---:|---:|---:|
|1|13.577385902404785|9.188796997070312|
|2|13.603686809539795|9.198243141174316|
|3|13.602683067321777|9.400459289550781|

可选性能复测：独占机器、无并发编译，确认插件实际加载，预热 10 步后取 30 步，每步取最慢 rank 再求均值。

~~~bash
bash scripts/t1.sh r1-perf
bash scripts/t1.sh A-perf
python3 -B scripts/compare.py perf <路线1性能目录> <路线2性能目录>
~~~

参考值 7623.47 / 8155.76 ms，路线 2 吞吐为路线 1 的 93.47%，非验收阈值。未覆盖其他配置、长稳、断点续训或无补丁 next_gen。

## 4. 测试回传

提交版本 SHA、wheel 和插件校验值、环境差异、两条命令与 RESULT 目录、run.exit、launcher.log、inputs.sha、比对输出。异常时附首次差异的 rank/step/字段和原始位；先排查输入、实际加载路径、插件和确定性，再关联已有问题或新建记录。任何临时绕过都需单列，不计作原版通过。
