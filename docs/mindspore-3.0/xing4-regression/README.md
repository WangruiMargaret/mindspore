# Xing4 双框架回归总台账

更新于 2026-12-30 21:17（北京时间） · [筛选看板](dashboard.html) · [三人方案](plan.md) · [33 份分工表](assignments.csv)

[专项一复验](stage1/README.md) · [专项二整网](stage2/README.md) · [默认 HCCL](stage2/hccl/README.md) · [Host EP1](stage2/host/README.md) · [AttnRes 续训](stage2/attnres/README.md)

> 本分支保留汇总、逐项结果与对比数据。离线查看交互看板时，请下载本目录并用浏览器打开 dashboard.html。原始训练日志、样本与机器配置单独保存。

[查重索引](known.csv) · [受影响配置与复验](coverage.csv)。先按阶段和关键接口查重，同一根因只由一人定位。其他人保留本配置复验记录。索引含历史观察，不能将行数当作新增缺陷数。

## 一、本轮汇报

**既有 5/38 份配置、6/39 个启动来源通过连续训练。新增 CFG-A03 已在组合修复下通过，单独统计。** 在各自修复制品、确定性和 Mesh 条件下，6 组均跑通双路线八卡 30 步连续训练。统一合入版本、默认通信和严格续训分开验收。现场 12.6B T1 作为独立参照，不计入 38 份。

|维度|已完成的工作|仍需跟踪|
|---|---|---|
|专项一 · 历史核查|172 条建档，含 155 条功能等记录、17 条性能记录|15 条复现及 5 条新增观察中，2 条原范围通过，18 条跟踪|
|专项二 · 整网|6 组 × 2 路线 × 30 步，合计 360 个训练步，1,440 对卡步记录|6 组计时已复测，吞吐为 PTA 的 78.22%～93.36%。33 份中 A03 组合验证已通过，A01 通过，A02 正在复验|
|断点续训|5 组做过恢复对照，4 组第 6 步通过，AttnRes 数值对齐至第 30 步|AttnRes 严格状态键待新存档复验，Host EP1 待测|
|专项二 · 提交|原 5 份配置 5 组，A03 另增 4 组，A02 另增 1 组|合计 10 个 Issue、10 个正式 PR。A03 详见独立记录|
|交接与分工|专项一两位新人各 6 项。33 份配置建议由负责人、新人 A、新人 B 分别主责 10、12、11 份|A03 由负责人先行诊断，已完成两位新人首批 5 份预检|

1,440 对按 6 组 × 8 卡 × 30 步计算，同卡同步的 PTA 与 MS3.0 计为一对。360 步只统计已通过的连续训练，不包含预热、计时、续训、失败重跑或微用例。问题数、工作项、卡步和 PR 各自统计。

**当前排查**　[CFG-A02 排查记录](stage2/a02/README.md)。A01 双路线 30 步通过，A02 第 6 步对照通过，MS 四次在第 20 步阻塞，空输入矩阵乘法缺少权重梯度，rank 3 少两次 ReduceScatter，之前 112 对卡步一致。PR [#1229](https://github.com/mindspore-ai/mindspore/pull/1229) 单卡通过，待八卡复验。负责人主查，新人 A 互审。A02 与 A03 的联合并行配置相同，除存档路径外，训练配置只改变专家路由偏置开关。A03 已在组合修复下通过，优先用它作对照。

**A03 组合验证**　[CFG-A03 排查记录](stage2/a03/README.md)。已记录 6 个阻塞点。#1144 单卡 6 组梯度小例通过，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 单卡 10/10 通过。[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 重跑失败 [#933](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/933)，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 的 [#932](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/932) 已通过。组合修复后，八卡从第 5 步恢复，第 6～30 步共 25 步，200 组卡步记录一致。未验证纯主线和性能。A03-01 使用 HP 主线已有的汇总接口。A03-02 [PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115) 门禁 #895 已通过，单卡 14/14，通过八卡恢复检查，权重 1,408/1,408、优化器状态 2,816/2,816 一致。KDA 三接口已提交 [PR #1133](https://github.com/mindspore-ai/mindspore/pull/1133)，单卡 4 组与 PTA 逐元素一致，独立测试 7/7。八卡 MS 前向已进入 EP，8/8 缺少 ProcessGroup.alltoall。复用 #1099 后，MS 8/8 越过 EP 列表分发，在 DSA 的 all_gather_tensor 返回前缺少 _get_dispatch_mode。已提 [Issue #1139](https://github.com/mindspore-ai/mindspore/issues/1139) 和 [PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140)，CPU 33/33 通过。反向已定位到交叉熵忽略标签时的布尔掩码标量赋值。[Issue #1144](https://github.com/mindspore-ai/mindspore/issues/1144) 单卡 3 种掩码均复现。修复后 6 组梯度小例与 CPU 一致。

## 二、当前优先级

|顺序|任务|本次进展|验收条件|
|---|---|---|---|
|P0|默认 HCCL|有效作业表下，八卡双路线 30 步对照已通过|有效作业拓扑、不设 HCCL_ALGO，八卡先 3 步再 30 步。新系统拓扑无表四卡、八卡通信小例通过|
|P1|Host EP1|整网续训与计时完成|继续处理 CPU 小张量精度|
|P1|AttnRes 续训|新存档续训已通过|主线合入后统一复验|
|P1|性能与统一版本|优先 mHC-201、Engram-small|固定卡组与输入，复测慢步和告警收益，最后按统一版本复验 6 组|

## 三、专项二 · 六类问题进度

按通信、自动求导、断点续训、Host EP1、设备分发、整网性能归类。Host EP1 拆成 3 个跟踪项，前两项共用一个 PR。首轮 NET-01 的首步零值和 NET-02 的标签不一致在 Mesh 下未再阻塞，随 S2-01 回查，尚未证明同根因。

|编号|类别|进展|范围|问题|证据与处理|下一步|资料|
|---|---|---|---|---|---|---|---|
|S2-01|通信|指定作业表通过|BASE01、T1|默认 HCCL 大消息超时|原生 AllGather、ReduceScatter 均复现。旧拓扑声明未连通的 CLOS 平面，框架又丢弃作业拓扑表。#1106 拆分版仅保留作业表，原调度器下八卡 30 步通过|八卡默认算法 30 步双路线 240/240 微批及五项指标已对齐。系统拓扑更新后无表四卡及八卡通信小例通过。T1 另验|[定位记录](stage2/hccl/README.md)|
|S2-02|自动求导|已合入|BASE04|AttnRes 融合反向缺失|#1048 补一阶反向，梯度、更新权重摘要各 38,400/38,400 一致|在统一版本复验，续训另记 S2-03|[曲线](stage2/AttnRes.html)|
|S2-03|断点续训|新存档复验通过|BASE04|第 5 步存档恢复后每卡多 4 个全零矩|首层两参数未参与计算，恢复预建了状态。HP #2201 给新存档增加标记。146 项测试通过，48 份历史快照离线核对|移植 #2201 后第 6～30 步 200/200 对卡步一致，恢复时 29,376 项优化器记录对齐|[复验](stage2/attnres/README.md)|
|S2-04a|Host EP1|P1 · 已提 PR|BASE06|CPU normal_ 生成器初始化失败|#1102 修正 CPU 随机状态传递，4096 × 256 分块 12/12 一致|默认和显式生成器双路线各 18/18 一致。小形状边界见 S2-04c|[报告](stage2/host/README.md)|
|S2-04b|Host EP1|P1 · 已提 PR|BASE06|CPU 表跨设备拷贝反向异常|#1102 修复梯度回传，去掉临时规避后 CPU 行梯度 480/480 一致|第 5 步恢复后 200/200 对卡步一致。性能见 S2-06，专项一 NEW-02 独立验收|[数据](stage2/host/result87.json)|
|S2-04c|Host EP1|P2 · 已定位舍入差异|CPU 小张量|normal_ 采样末位差异|84 组中 67 组一致。小形状、标准差 0.02 时最大绝对差约 3.73×10⁻⁹|补测 9,216 个值，319 个不一致。仅 PTA 侧预先舍入标准差后差异清零，原输入待修复|[采样](stage2/host/native-checks.json)|
|S2-05|设备分发|已合入|BASE01～05、T1|默认设备重复告警 NET-03|#1092 双线程对照告警 400 → 2，设备选择前后均 600/600 正确|只关闭重复告警，提速收益转 S2-06|[对照](stage2/README.md)|
|S2-06|整网性能|复测完成，待优化|BASE01～06|吞吐比 78.22%～93.36%|Host EP1 最低。mHC 和 Engram 第 34、36 步仍偏慢，PTA 第 39 步异常未复现|分离通信、设备分发与计算耗时|[明细](stage2/README.md)|

## 四、专项二 · 八卡实验矩阵

Wiki 样本，序列 4096、全局批量 8，Ascend 950DT、CANN 9.2.1。耗时单位为 ms，按每步八卡最大值统计，预热 10 步、正式 30 步。相对吞吐引用当轮实测，尚未统一复测优化后版本。

|配置编号|启动 case|30 步精度|第 5 步恢复|PTA|MS3.0|相对吞吐|重点|
|---|---|---|---|---|---|---|---|
|CFG-BASE01|129/adamw-bias-off/fsdp8|通过|第 6 步通过|651.26|758.63|85.85%|默认通信复验|
|CFG-BASE02|129/mhc/fsdp8|通过|第 6 步通过|732.42|853.74|85.79%|第 34、36 步|
|CFG-BASE03|201/mhc/fsdp8|通过|第 6 步通过|725.80|871.53|83.28%|优先抓取慢步|
|CFG-BASE04|129/attnres/fsdp8|通过|6～30 步数值一致，键待验|682.82|782.45|87.27%|新存档复验|
|CFG-BASE05|129/engram-small/fsdp8|通过|第 6 步通过|876.96|974.92|89.95%|复测 PTA 基线|
|CFG-BASE06|59/host4/ep1|通过|待测|—|—|—|恢复与计时|

BASE02 与 BASE03 共用 six-layer/mhc/fsdp8，独立生成检查点。BASE01、04、05 分别为六层 AdamW bias-off、AttnRes、Engram-small，BASE06 为四层 Host EP1。参见[基线与计时](stage2/report.html)、[AttnRes 数据](stage2/attn34.csv)、[Host 实测](stage2/host/README.md)、[统一条件及分阶段记录](stage2/README.md)。

## 五、专项二 · Issue 和正式 PR

|仓库与目标分支|关联项|改动|Issue|PR|状态|门禁或下一步|
|---|---|---|---|---|---|---|
|MS · next_gen|A02-01|空矩阵梯度|[#1228](https://github.com/mindspore-ai/mindspore/issues/1228)|[#1229](https://github.com/mindspore-ai/mindspore/pull/1229)|已提交|单卡通过，待八卡复验|
|MS · next_gen|S2-02|融合反向|[#1046](https://github.com/mindspore-ai/mindspore/issues/1046)|[#1048](https://github.com/mindspore-ai/mindspore/pull/1048)|已合入|[816 通过](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/816)|
|MS · next_gen|S2-05|重复告警|[#1091](https://github.com/mindspore-ai/mindspore/issues/1091)|[#1092](https://github.com/mindspore-ai/mindspore/pull/1092)|已合入|核实整网收益|
|MS · next_gen|S2-04a/b|CPU 初始化、梯度回传|[#1101](https://github.com/mindspore-ai/mindspore/issues/1101)|[#1102](https://github.com/mindspore-ai/mindspore/pull/1102)|待合入|[862 通过](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/862)|
|MS · next_gen|S2-01|MSAdapter 保留作业表|[#1105](https://github.com/mindspore-ai/mindspore/issues/1105)|[#1106](https://github.com/mindspore-ai/mindspore/pull/1106)|待合入|[旧版 861 通过](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/861)|
|HP · master|S2-03|续训按需建状态|[#2200](https://github.com/mindspore-ai/hyper-parallel/issues/2200)|[#2201](https://github.com/mindspore-ai/hyper-parallel/pull/2201)|待合入|[3859 通过](https://log-build.mindspore.cn/job/Hyper-parallel_Github_Gate/3859)|

## 六、专项一 · 20 条重点记录

历史复现 15 条，补充观察 5 条。按原范围通过 2 条、部分通过 3 条、候选待验 3 条、对照或规避 9 条、待定位 3 条。A、B 对应[新人交接任务](stage1/handoff.md)，其余条目待指定责任人。历史编号与 CFG 配置编号独立。

|编号|类别|进展|分工或场景|复现现象|实测或方案|下一步|关联证据|
|---|---|---|---|---|---|---|---|
|A10|模块导入|通过|公共接口|distributed.nn 缺少 rpc 绑定|按原导入顺序验证通过，纠正旧探针|RPC 通信能力另行验收|[MS !93513](https://gitcode.com/mindspore/mindspore/pull/93513)|
|N77|确定性|通过|现场 T1、六层|开启确定性访问缺失的 cuDNN|归档副本加保护后，5 个启动来源共 40 个进程通过 3 步|原触发点通过，保留版本说明|[HP #2069](https://github.com/mindspore-ai/hyper-parallel/pull/2069)|
|N76|断点续训|部分通过|现场 T1|中断时提前推进 epoch|两个进程模拟续训，3/43 中断可从第 4 步恢复|实测数据游标、优化器及 TP 同步|[HP #2047](https://github.com/mindspore-ai/hyper-parallel/pull/2047)|
|B03|参数共享|部分通过|双卡|共享参数被重复转换|同模块及兄弟模块别名保持，后续命中 C01|C01 解除后验证梯度累加和单次更新|[HP #1874](https://github.com/mindspore-ai/hyper-parallel/pull/1874)|
|A14|辅助损失|部分通过|单卡、双卡|new_zeros 形状传参错误|单卡梯度正确，双卡前向 1.8，叶子梯度仍为空|沿双卡 DTensor 反向链排查|[HP #1840](https://github.com/mindspore-ai/hyper-parallel/pull/1840)|
|待审02|KDA|候选待验|Ascend|流句柄缺少 npu_stream|候选通过切流、只读及异常恢复，关联 PR 已合入|用合入制品联测 KDA 六阶段|[MS #1035](https://github.com/mindspore-ai/mindspore/pull/1035)|
|D05|原地算子|候选待验|Ascend|原地及 out 返回对象身份不一致|候选 Python 路径修复两个 out 用例，原地身份仍失败|完整编译后验证 add_、mul_ 和别名|[MS #835](https://github.com/mindspore-ai/mindspore/pull/835)|
|E04|算子精度|候选待验|B · 单卡 MoE|反排列概率梯度类型错误|新机 EZ0021，已有历史 C++ 候选|复验 BF16 token、FP32 概率及空概率|[明细](stage1/history.json)|
|C01|DTensor|对照或规避|A · 双卡|自然调用未进入 HP 分发|add 的第 3 个参数类型报错，阻塞 B03|核对参数转发、自然分发和梯度|[明细](stage1/history.json)|
|C02|DTensor|对照或规避|A · 双卡|chunk 多输出丢失布局|输出变为普通 Tensor|逐输出核对布局与反向|[明细](stage1/history.json)|
|C03|DTensor|对照或规避|A · 双卡|融合 SwiGLU 丢失布局|融合路径缺少有效布局传播|核对切分轴、融合与非融合梯度|[明细](stage1/history.json)|
|C05|DTensor|对照或规避|A · 双卡 MLA|交错 RoPE 的 unflatten 丢布局|拆维后为普通 Tensor|验证拆维后分片轴和梯度|[明细](stage1/history.json)|
|C07|DTensor|对照或规避|A · 双卡 mHC|amax 归约丢失布局|结果为普通 Tensor|核对归约维度、通信和布局|[明细](stage1/history.json)|
|待审03|KDA|对照或规避|Ascend|缺 get_npu_format|流句柄修复后仍缺真实物理格式查询|核对多种存储格式与真实接口|[明细](stage1/history.json)|
|NEW-03|优化器|对照或规避|B · 单卡|AdamW 不支持 fused=True|默认构造成功，显式融合参数失败|核对参数兼容及权重更新|[明细](stage1/history.json)|
|NEW-04|算子精度|对照或规避|B · 单卡|融合 RMSNorm 反向位差|6 个元素中 4 个不同，显式 rsqrt 链一致|定位融合路径舍入顺序|[明细](stage1/history.json)|
|NEW-05|设备分发|对照或规避|A · 单卡|ClampMin 默认设备路径失败|显式 NPU 可用，默认路径创建内核失败|检查默认设备与内核选择|[明细](stage1/history.json)|
|E03|优化器|待定位|B · 单卡|SGD 单参数更新失败|设备地址类型错误，手工公式仅供对照|跟踪执行引擎及设备地址|[明细](stage1/history.json)|
|NEW-01|自动求导|待定位|B · 单卡|new_full 结果非叶子|源参与求导时结果 grad 为空|核对叶子语义、梯度和源依赖|[明细](stage1/history.json)|
|NEW-02|稀疏梯度|待定位|B · CPU 与 NPU|Embedding 反传变稠密|SparseAdam 拒绝输入|定位首次稠密化，独立复验该小例|[明细](stage1/history.json)|

[172 条历史记录及证据](stage1/README.md) · [逐条数据](stage1/history.json) · [最小用例与处理方案](stage1/solutions.md) · [PR 复验边界](stage1/retest.md)

## 七、追加记录

|日期|关联项|本次动作与结果|证据|
|---|---|---|---|
|12-28|专项一|完成历史建档、20 条复核与 12 项新人任务拆分|[复验矩阵](stage1/retest.md)|
|12-28～29|BASE01～05|累计 5 组连续训练、计时及恢复对照，AttnRes 单独修复反向|[跟踪记录](stage2/README.md)|
|12-29|S2-04a/b|去除临时规避，Host EP1 八卡 30 步完成，5 份 YAML 全部有连续精度结果|[验收报告](stage2/host/README.md)|
|12-29|S2-01|四卡使用有效拓扑表，双路线 3 步、24 个微批一致，5 项指标差为零|[对照数据](stage2/hccl/verified.json)|
|12-29|S2-02、05|MS #1048、#1092 均已合入，分别跟踪反向和告警|见提交表|
|12-29|S2-03|HP 主线复现并提单，48 份摘要中 88,128 个公共项一致，另有 192 次重复观测的全零项|[逐卡回放](stage2/attnres/replay135.json)|
|12-29|S2-01|MS #1106 门禁总体通过。Release_FTP 子阶段失败，发布物可用性另查，八卡验证不据此判通过|[门禁 861](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/861)|
|12-29|S2-03|HP #2201 提交身份关联修正，代码不变。CLA、PR 规范检查通过，已启动 Jenkins|[门禁 3859](https://log-build.mindspore.cn/job/Hyper-parallel_Github_Gate/3859)|
|12-29|S2-01、S2-04|已启用空闲检查。HCCL 两轮通过后才开展 Host EP1 第 5 步存档、恢复和性能测试。未运行的实验不计入完成量|[执行顺序](stage2/hccl/README.md)|
|12-29|S2-01|八卡 MS 默认算法完成 3 步，与历史 PTA Mesh 对照 24 个微批一致，5 项指标各 24/24 对相同。本轮 PTA 补跑排队|[对比数据](stage2/hccl/historical-8x3.json)|
|12-29 16:47|S2-01、03、04|新机最近一次检查有 7 卡空闲，等待 PTA 补跑，Host 队列仍在。MS #1102 尚在 Ascend 冒烟测试，HP #2201 在上传测试用例。共 5 个 PR，已合入 2 个|[执行记录](stage2/hccl/README.md)|
|12-29|S2-01|有效拓扑下，默认算法八卡 3 步双路线 24/24 个微批一致，5 项指标最大绝对差为 0。MS 30 步 8 卡均完成，本轮 PTA 未取得八卡窗口，队列已退出|[3 步数据](stage2/hccl/default-8x3.json)|
|12-29|S2-01、03|HP #2200 和 #2201 的标题与正文均已改为英文。MS #1106 重写说明，补充卡号映射示例及八卡短程结果|见提交表|
|12-29|剩余 33 份|按三人投入重排 5 个批次，已核对 YAML、上游及分工。尚未启动新批次|[三人方案](plan.md)|
|12-29|S2-01|BASE01 八卡 MS 默认算法与历史 PTA Mesh 对照 30 步。240/240 个微批一致，5 项指标各 240/240 一致，最大绝对差为 0。未采集梯度与更新权重分片，仍需本轮默认算法 PTA 对照|[历史基线对比](stage2/hccl/historical-8x30.json)|
|12-29|CFG-A03|首轮八卡两路线均未完成第 6 步。A03-01 已有主线实现，A03-02 待缩小复现。六份配置的预检不计入整网通过|[CFG-A03 排查记录](stage2/a03/README.md)|
|12-29|A03-02|CPU 向非连续 NPU 列切片复制，单卡 4 项均复现，改后 6 项通过。仅记录小例结论，未计整网通过|[PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115)|
|12-29|CFG-A03|替换 DSA 调用后 PTA 8/8 完成第 6 步。MS 恢复仍失败，复核发现 CPU 源切片不连续，目标连续。#1115 首版只覆盖另一种布局|[复验记录](stage2/a03/README.md)|
|12-29|CFG-A03|补充处理非连续 CPU 源后，单卡 14/14 通过。已更新原 PR，等待八卡复验。|[补充复验](stage2/a03/README.md)|
|12-29|A03-02/03|恢复已对齐，权重 1,408/1,408、优化器状态 2,816/2,816 一致。第 6 步 MS 前向 8/8 缺 KDA 上下文并行接口，见 [A03-03 及 Issue #1124](https://github.com/mindspore-ai/mindspore/issues/1124)。|[复验记录](stage2/a03/README.md)|
|12-29|A03-03/04|KDA 三接口已提交 [PR #1133](https://github.com/mindspore-ai/mindspore/pull/1133)，单卡 4 组与 PTA 逐元素一致，独立测试 7/7。八卡 MS 前向已进入 EP，8/8 缺少 ProcessGroup.alltoall。复用已有 [Issue #1064](https://github.com/mindspore-ai/mindspore/issues/1064) 和 [PR #1099](https://github.com/mindspore-ai/mindspore/pull/1099) 复验，尚未完成双路线第 6 步。|[复验记录](stage2/a03/README.md)|
|12-29|A03-04/05|复用 #1099 后，MS 8/8 越过 EP 列表分发，在 DSA 的 all_gather_tensor 返回前缺少 _get_dispatch_mode。已提 [Issue #1139](https://github.com/mindspore-ai/mindspore/issues/1139) 和 [PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140)，CPU 33/33 通过。八卡复验进入反向，发现 CPU 与 Ascend 混用报错，首个算子待定位。|[复验记录](stage2/a03/README.md)|
|12-29|A03-06|反向已定位到交叉熵忽略标签时的布尔掩码标量赋值。[Issue #1144](https://github.com/mindspore-ai/mindspore/issues/1144) 单卡 3 种掩码均复现。修复后 6 组梯度小例与 CPU 一致，八卡复验中。|[复验记录](stage2/a03/README.md)|
|12-29|A03 联合复验|#1144 单卡 6 组梯度小例通过，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 单卡 10/10 通过，等待门禁。组合修复后，八卡从第 5 步恢复，第 6～30 步共 25 步，200 组卡步记录一致。未验证纯主线和性能。|[复验记录](stage2/a03/README.md)|
|12-29|A03-02 门禁|[PR #1115](https://github.com/mindspore-ai/mindspore/pull/1115) 的提交 87374bb0029 于 12 月 29 日 23:43 通过 [Jenkins #895](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/895)，尚未合入。|[复验记录](stage2/a03/README.md)|
|12-30|A03-05 门禁|[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 的 5f0e7aeb12b 在 [门禁 #921](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/921) 的 CPU 冒烟测试失败。多线程反向用例 test_no_autodiff_engine_leak 的子进程收到 SIGSEGV。该用例直接使用 PyNative，未直接调用本次修改的 MSAdapter 集合通信接口。关联性待复核，暂不新增 A03 问题。|[复验记录](stage2/a03/README.md)|
|12-30|A03-03 门禁|KDA 上下文并行 [PR #1133](https://github.com/mindspore-ai/mindspore/pull/1133) 的提交 7920de65e17 于 12 月 30 日 01:13 通过 [门禁 #916](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/916)，尚未合入。|[复验记录](stage2/a03/README.md)|
|12-30|A03 门禁|[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 已重新触发 [#933](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/933)，[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 的 [#932](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/932) 同在运行。|[记录](stage2/a03/README.md)|
|12-30|CFG-A02|A01 预检通过，等待空闲八卡生成成对存档。未计入通过数。|[记录](stage2/a02/README.md)|
|12-30|A03-05|[PR #1140](https://github.com/mindspore-ai/mindspore/pull/1140) 同一提交 5f0e7aeb12b 的 [#933](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/933) 重跑失败。#921 的 CPU 崩溃未再次报告。本次是 Ascend 910B 单卡 test_func_profiler_mstx_dot_with_schedule_001 超时（1460.509 秒），最后可见 FrameworkParser 仍在第 1/3 阶段。用例未直接调用 MSAdapter 集合通信接口，关联性未证实，不计新增整网问题。|[记录](stage2/a03/README.md)|
|12-30|CFG-A02|八卡持续被占用，前两次等待退出码为 75，未启动训练，也没有生成存档。在独立目录继续等卡，A01 首条路线最晚于服务器时间 07:00 启动。|[记录](stage2/a02/README.md)|
|12-30|CFG-A02|八卡持续占用，三轮排队均以 75 退出，最后一轮于服务器时间 07:00 结束。A01 未启动训练，未生成第 5 步存档。A02 仅完成配置对照和脚本准备，尚无精度结论。未发现可归因于产品的新问题。|[记录](stage2/a02/README.md)|
|12-30|A03-06 门禁|[PR #1146](https://github.com/mindspore-ai/mindspore/pull/1146) 的提交 027a9a96d46 于 12 月 30 日 07:16 通过 [门禁 #932](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/932)。A03 新增 4 个 PR 中 3 个已通过门禁，#1140 仍待复核，4 个均未合入。|[复验记录](stage2/a03/README.md)|
|12-30|S2-01|BASE01 使用有效作业拓扑表，未设置 HCCL_ALGO。PTA 和 MS 各 8 卡完成 30 步，输入清单相同，240/240 个微批匹配，基础损失、MTP 损失、路由辅助损失、梯度范数和学习率各 240/240 一致，最大绝对差均为 0。未采集梯度和权重分片。|[实测数据](stage2/hccl/default30.json)|
|12-30|S2-04c|CPU 标准差精度四组对照完成，原输入差异保留。|[采样复验](stage2/host/README.md)|
|12-30|S2-04a、S2-01|CPU 默认与显式采样共 36 块一致。八卡本机链路正常，CLOS 仍未连通。|[采样](stage2/host/README.md) · [通信](stage2/hccl/README.md)|
|12-30|S2-04b|Host EP1 双路线恢复到第 30 步通过，逐路线对照连续训练 400/400 卡步一致。|[续训](stage2/host/README.md)|
|12-30|S2-03|新存档恢复未再出现每卡 4 个额外零状态。PTA 单独补跑验证恢复快照。|[续训](stage2/attnres/README.md)|
|12-30|S2-06|Host EP1 首次独立计时，MS 吞吐为 PTA 的 78.22%。|[计时](stage2/host/README.md)|
|12-30|S2-01、S2-06|拆分版 #1106 通过八卡 30 步。六组性能计时完成。|[通信](stage2/hccl/README.md) · [计时](stage2/README.md)|
|12-30|S2-01、A01|msrun 反序表独立复现。A01 双路线 30 步通过，A02 首步已启动。|[映射](stage2/hccl/README.md) · [A02](stage2/a02/README.md)|
|12-30|A02-01|第 6 步双路线通过，长跑第 20 步阻塞，待核对复现性。|[记录](stage2/a02/README.md)|
|12-30|A02-01|三次阻塞于第 20 步，第三轮捕获 rank 3 少两次 ReduceScatter。|[证据](stage2/a02/README.md)|
|12-30|CFG-A01|组合修复下精度通过，三类告警待核对，其中 4,270 条读回告警与空分片采集次数相符。未新增缺陷。|[逐卡核对](stage2/a02/README.md)|
|12-30|A02-01|第四轮定位到空输入矩阵乘法缺少权重梯度。单卡可复现，待整网对照。|[复现与证据](stage2/a02/README.md)|
|12-30|A02-01|提交 [#1229](https://github.com/mindspore-ai/mindspore/pull/1229)，新增用例 9/9，完整反向测试文件 49/49。|[验证](stage2/a02/README.md)|

## 八、维护规则

- 每次新增、复现、定位、提单、门禁变化、合入或复验，同步修改问题行、关联 PR 和汇报数字，并在追加记录写明日期、配置、版本、实测、结论与证据。旧结果保留。
- 同一问题跨配置复现，扩展范围。独立根因新编子项。跨仓按仓库和编号去重。合入、单测、整网验收分别填写。
- 下一批沿用原 CFG 编号，优先参考[三人推进方案](plan.md)和[逐项分工表](assignments.csv)。首批 C01、A01、B03、B01、B02，实测后再计入实验矩阵。
- 此 Markdown 为主记录。编辑后运行同目录的 [refresh.ps1](refresh.ps1)，生成可离线筛选的 HTML。汇总与明细不符时先核对证据。
