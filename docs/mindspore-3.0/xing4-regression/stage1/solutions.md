# Xing4 专项一 · 20 条问题的解决方案与复验清单

2026-12-28 ｜ [原报告](README.md) · [逐条数据](history.json) · [专项二整网记录](../stage2/README.md)

**20 条中，A10、N77 在原问题范围通过，N76、B03、A14 部分通过，其余 15 条按 3 条候选、9 条受限对照、3 条尚无有效方案分组。按完整验收口径保留 18 条跟踪项。** [查看复验矩阵及新机证据](retest.md)。覆盖 15 条历史记录和 5 条新增观察，未计入互载限制和专项二新增异常。

MS 基线 df4f403d180e，运行制品 9ddab0ae2b60，两者差异仅测试。专项二归档 HP ff1a4ab0 为 11 月 24 日源码，早于下表 4 个 HP PR 的合入。专项一使用 T1 环境内 HP，未凭日期推断其补丁覆盖情况。PR 状态按本次查询记录。

## 一、原始问题复核通过

|编号|处理与证据|关闭范围|
|---|---|---|
|A10|[MS !93513](https://gitcode.com/mindspore/mindspore/pull/93513) 在 [distributed/nn](https://github.com/mindspore-ai/mindspore/blob/df4f403d180e917ce0d26dc16b8e0f80f08cc2a6/mindspore/python/mindspore/msadapter/distributed/nn/__init__.py#L3-L9) 先导入同级 rpc。新机独立进程加载 mindspore.msadapter 后，torch.distributed.nn 和 msadapter.distributed.nn 均导入成功。|原问题可关闭。原探针 导入了不存在的子模块 torch.distributed.nn.rpc，仍报错。应改测原始导入顺序。torch.distributed.rpc.is_available() 返回 False，不能据此宣称支持 RPC 通信。|

## 二、HP 已合入的 4 条复验

以下结果按隔离副本或合入版函数验证，未替换原归档。

|编号|方案与 PR|复验结果和边界|
|---|---|---|
|N76|[HP #2047](https://github.com/mindspore-ai/hyper-parallel/pull/2047) 仅在完整跑完一轮后推进 epoch。|循环抽取对照 已见候选从 0/3 到 0/4。新进程循环测试通过，真实 B5 游标及优化器仍待验证。|
|N77|[HP #2069](https://github.com/mindspore-ai/hyper-parallel/pull/2069) 守护可选 CUDA 和 cuDNN 能力查询。|保护分支已通过。5 个来源均成功开启确定性并跑完 3 步，原阻塞消失。|
|B03|[HP #1874](https://github.com/mindspore-ai/hyper-parallel/pull/1874) 在模块复制时按源参数身份复用转换结果。|双卡原例 复测同层与跨模块共享通过，梯度和更新联测被 C01 阻塞。|
|A14|[HP #1840](https://github.com/mindspore-ai/hyper-parallel/pull/1840) 将 MoE 辅助损失调用改为 new_zeros((2,3)) 形式。|元组小例可用。普通张量前反向通过，双卡形状和前向通过，DTensor 梯度为空，保留跟踪。该改动不新增 DTensor 多位置参数支持。|

## 三、已有候选，按修复范围验证

|编号|方案与状态|复验条件|
|---|---|---|
|E04|本地 C++ 补丁 让 grad_scales 跟随 probs 的类型，无 probs 时沿用 token 类型。历史设备回归 有限定通过证据。|新机仍报 EZ0021。在当前构建复测 BF16 token＋FP32 概率、同型、空概率和 padding，比较前反向。|
|D05|[MS #835](https://github.com/mindspore-ai/mindspore/pull/835) 开放中，写回后返回原 self 或 out 对象。|原例 与 out 对照 候选 Python 层 两项 out= 通过，原地身份仍失败，待完整编译验证。对象差异本身不能证明更新错误。|
|待审02|[MS #1035](https://github.com/mindspore-ai/mindspore/pull/1035) 开放中，给 Ascend Stream 提供原生句柄。|原检查 候选流切换与异常恢复通过，仍待合入及 KDA 六阶段。旧流桥只验证 13 个输入准备。|

## 四、有限规避或诊断对照

历史方案见分类处理汇总和KDA 对照。单卡全复制实验不能当成八卡分片修复。C01 应先于 C02、C03、C05、C07 排查，先确认进入 HP 分发，再查策略。双卡布局输出中这四项均丢失布局。

|编号|已有对照或可用条件|仍需处理|
|---|---|---|
|C01|[MS #829](https://github.com/mindspore-ai/mindspore/pull/829) 已合入子类分发基础。历史桥只覆盖少量算子。|双卡 add 三位置参数仍失败。记录实际调用参数，验证 alpha 关键字转发及自然调用、显式调用和反向。|
|C02|单卡全复制、非空偶数末维二等分时，用 split 对照 chunk。|覆盖非整除、跨分片轴、多输出布局和梯度。|
|C03|历史以 activation_dtype=float32 非融合路径配合分发桥继续。|会改变计算和性能。需为融合 npu_swiglu 验证分片推导及梯度。|
|C05|单卡全复制且偶数末维时，将 unflatten(-1,(-1,2)) 等价改写为 reshape。|检查全局形状和本地分片，不能直接外推到分片维。|
|C07|历史固定形状、单卡复制、末维保维归约，用 custom_shard 声明复制并执行原 amax。|需验证跨卡归约和并列最大值反向，不能随意改为 max。|
|待审03|KDA 格式回退曾推进至反向收尾，依赖流桥。|需实现真实 get_npu_format 并覆盖不同物理格式。禁止以常量作为正式结果。|
|NEW-03|不传 fused 的普通 AdamW 可运行；显式 fused=True 构造失败。|需要融合能力时仍阻塞。应补参数及对应执行路径。[MS #1027](https://github.com/mindspore-ai/mindspore/pull/1027) 处理内部函数求导，未解决这里的构造参数。|
|NEW-04|显式 rsqrt 分解 在小例中反向一致，融合 RMSNorm 有 4/6 元素位差。|逐项比较归约精度、舍入、权重乘法顺序和性能。不能据此归因专项二 AttnRes 梯度差异。|
|NEW-05|显式 NPU 输入 的浮点、整数 clamp_min 可用，默认路径 创建内核失败。|仅当本就要求 NPU 时可用。记录默认设备、实际输入和内核选择，隔离 CPU、NPU 与设备切换。|

## 五、尚无覆盖原语义的有效方案

|编号|当前证据|建议实验，均待验证|
|---|---|---|
|E03|单参数 SGD 已报设备地址类型错误。无动量手工更新只能对照算式。|逐个检查参数、梯度、状态和标量设备，先通单参数，再测动量、多步及部分空梯度。|
|NEW-01|源参与求导时 new_full 为非叶子，结果 grad 为空。[MS #973](https://github.com/mindspore-ai/mindspore/pull/973) 仅优化设备查询。|候选为显式独立创建同 dtype、device 的叶子。核对标量与矩阵、结果梯度及源无额外梯度，单独检查 DTensor 布局。|
|NEW-02|CPU sparse Embedding 经 NPU 反传后变稠密，SparseAdam 拒绝。[MS #987](https://github.com/mindspore-ai/mindspore/pull/987) 已支持相关稀疏更新，未消除此小例。|分别检查纯 CPU、跨设备复制、反向和累积时首次稠密化位置。核对重复索引合并、未命中行及矩状态不变。专项二 Host 的 swap_tensors 发生在初始化，更早阻塞，分开登记。|
