# 专项一 PR 复验与遗留分类

2026-12-28 · Ascend 950DT · CANN 9.2.1

[20 条原始问题与解决方案](solutions.md) ｜ [首次回归](README.md) ｜ [专项二八卡记录](../stage2/README.md)

## 判定范围

历史复现 15 条和新增观察 5 条按编号各计一次，保留首次结果。只有原触发条件及其预期行为已复核，才把该范围记为通过。开放 PR 在候选代码上的结果单列。专项二的 AttnRes 梯度差异、Host 初始化失败和 HCCL 问题不混入这 20 条。

**20 条中，A10、N77 在原问题范围通过，N76、B03、A14 部分通过，其余 15 条按 3 条候选、9 条受限对照、3 条尚无有效方案分组。按完整验收口径保留 18 条跟踪项。** N77 的结论适用于移植保护逻辑的隔离副本，原包未替换。

|处置|编号|数量|
|---|---|---:|
|原问题范围通过|A10、N77|2|
|修复点通过，集成仍需验证|N76、B03、A14|3|
|候选通过或待完整构建|待审02、D05、E04|3|
|仅有限规避或对照|C01、C02、C03、C05、C07、待审03、NEW-03、NEW-04、NEW-05|9|
|无覆盖原语义的有效方案|E03、NEW-01、NEW-02|3|

建议先处理 C01 对 B03 的阻塞、A14 双卡输入梯度为空和 N76 的真实断点恢复。专项二优先另查 AttnRes。

## PR 验证矩阵

|编号|修复和实测范围|本轮结果与剩余边界|
|---|---|---|
|A10|[MS !93513](https://gitcode.com/mindspore/mindspore/pull/93513) 已合入。按原顺序初始化 Adapter、导入 torch.distributed.nn 并检查同级 rpc。|原包复核通过。纠正原错误探针 torch.distributed.nn.rpc。RPC 通信能力仍返回 False。|
|N77|[HP #2069](https://github.com/mindspore-ai/hyper-parallel/pull/2069) 已合入。归档 HP 只引入 random.py 的 cuDNN 条件保护，保留原始配置、Mesh 和输入。|修复前 5 个来源、40 个 rank 均报缺少 cudnn，修复后全部开启确定性，均正常完成 3 步。AdamW、两份 mHC、Engram-Small 的主损失与梯度范数全部一致。AttnRes 仍有差异，见[专项二](../stage2/README.md)。未测试 CUDA 分支。|
|N76|[HP #2047](https://github.com/mindspore-ai/hyper-parallel/pull/2047) 已合入。提取合入提交的原生迭代器、train、_train_epoch 方法，去除恢复装饰器，模拟模型更新和数据游标，两个独立进程经 JSON 交接 epoch 和 step。|循环回归通过。3/43 中断保持 epoch=0，新进程执行第 4 步。整轮、第二轮截断、提前耗尽、平衡加载及未知长度对照通过。尚未覆盖真实 B5 数据游标、优化器或 TP 同步。|
|B03|[HP #1874](https://github.com/mindspore-ai/hyper-parallel/pull/1874) 已合入。自动复制补丁零模糊匹配应用到归档 HP 的 dtensor.py。|两卡的同模块双别名及兄弟模块测试均保持同一个 Parameter，唯一参数数为 1，真实 NPU 参数身份也通过。扩展更新例在两个分支求和时命中 C01，未完成梯度累积与单次更新验证，保留为联测项。|
|A14|[HP #1840](https://github.com/mindspore-ai/hyper-parallel/pull/1840) 已合入。旧 HP 模块目录不同，取合入版 sequence_load_balancing_loss 在 NPU 测真实函数，同时用双卡 DTensor 验证工厂签名。|单卡普通张量 loss=1.8 且梯度符合解析值，两卡元组形状和 Replicate 布局通过。两卡复制 DTensor 前向均为 1.8，反向后源叶子及 DTensor 的 grad 均为 None。仅原尺寸传参问题通过，需单独定位梯度链。rank 0 / rank 1|
|待审02|[MS #1035](https://github.com/mindspore-ai/mindspore/pull/1035) 尚未合入。应用候选 Python 改动，执行 PR 的流句柄测试函数。|原包缺少属性，候选通过指针一致性、只读、切流、正常及异常退出恢复。仅候选接口通过，仍待合入及 KDA 联测。|
|D05|[MS #835](https://github.com/mindspore-ai/mindspore/pull/835) 尚未合入。仅应用 _inner.py 的 out 改动。|原包 add(out=) 和 matmul(out=) 返回身份均错误，Python 候选两项均通过。add_ 和 mul_ 数值正确但返回身份仍失败。未编译该 PR 的 C++ 及生成器变更，不能据此评价完整 PR。|

## 遗留问题及分工

以下按工作归口列出 15 条，另有上表 3 条集成待验。双卡专项结果见 rank 0 / rank 1。其中 A14.full 仅断言前向数值，梯度结论以 leaf20.sh 为准。复验时首次启动因工作目录遮蔽导入被断言拦截，改用 Python -P 并核对实际路径后复跑，初次失败未计入缺陷。

|归口|编号|现象和下一步|
|---|---|---|
|框架分发与 HP 策略|C01、C02、C03、C05、C07|两卡仍报 add(Tensor, Tensor, int)，另四项返回普通 Tensor。先修 add 参数转发并验证自然分发，再验 chunk、融合 SwiGLU、unflatten、amax 的多卡布局及梯度。[MS #829](https://github.com/mindspore-ai/mindspore/pull/829) 只提供部分协议基础。|
|KDA 与 Ascend|待审02、待审03|流句柄和真实物理格式查询分别验收。流接口通过后也要保留 get_npu_format 阻塞，继续跑六阶段。|
|原地写回与设备|D05、NEW-05|用 #835 完整编译产物复验原地身份和别名。ClampMin 显式 NPU 成功，默认路径仍需核对设备和内核。|
|优化器与稀疏梯度|E03、NEW-02、NEW-03|先处理 SGD 单参数设备错误。CPU Embedding 跨设备梯度与 SparseAdam 需检查首次稠密化位置。AdamW 默认构造可用，fused=True 仍不兼容。[MS #987](https://github.com/mindspore-ai/mindspore/pull/987) 和 [MS #1027](https://github.com/mindspore-ai/mindspore/pull/1027) 各自范围不能覆盖这两条。|
|张量与自动求导|NEW-01|源参与求导时 new_full 仍需验证叶子及结果梯度。[MS #973](https://github.com/mindspore-ai/mindspore/pull/973) 优化设备查询。|
|算子类型与精度|E04、NEW-04|E04 有本地 C++ 候选，需在同一制品验证 BF16 token＋FP32 概率反向。融合 RMSNorm 用显式 rsqrt 链对照，未证明与 AttnRes 同根因。|
