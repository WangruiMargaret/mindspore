# Xing4 双框架专项二回归

## 12 月 30 日 · 六组复测完成

八卡 Mesh，确定性开启。每条路线单独运行 40 步，每步取八卡最大耗时，前 10 步预热，后 30 步计时。相对吞吐取 PTA 平均耗时除以 MS 平均耗时。[逐步计时](perf-1230.json)

|启动配置|PTA 均值 ms|MS 均值 ms|相对吞吐|MS 最慢步|MS 全程设备选择告警|
|---|---:|---:|---:|---:|---:|
|59/host4/ep1|643.63|822.88|78.22%|11|63080|
|129/adamw-bias-off/fsdp8|654.88|800.36|81.82%|18|786|
|129/attnres/fsdp8|724.74|776.31|93.36%|19|814|
|129/engram-small/fsdp8|798.94|939.22|85.06%|33|826|
|129/mhc/fsdp8|723.16|861.71|83.92%|34|794|
|201/mhc/fsdp8|732.00|874.87|83.67%|36|794|

Host 使用 #1102 构建，其他五组使用拆分前 #1106 运行时及移植 #2201 的联调包，AttnRes 还加载 #1048 反向候选。各轮独立启动，未做同一版本开关告警的消融对照。mHC 两个来源及 Engram 的 MS 第 34、36 步仍偏慢。Engram 的 PTA 第 39 步为 796.6 ms，上轮约 3.18 秒的异常未复现。性能复测完成，差距仍需定位。

## 12 月 30 日 · 续训和计时

两项续训均通过，逐项核对第 5 步存档和第 6～30 步。Host EP1 首次计时达到 PTA 的 78.22%。指定作业表时，默认 HCCL 算法双路线 30 步已对齐。自动拓扑和 CPU 小张量仍有差异。详见 [Host EP1](host/README.md) 和 [AttnRes](attnres/README.md)。下方按日期保留历史状态。

2026-12-28（北京时间） · 5 个配置、6 个启动来源。mHC 的两次运行使用同一份配方，各自独立生成存档。现场 24 层 T1 不在本表内。

## 12 月 29 日下午更新

[总台账](../README.md) · [默认 HCCL](hccl/README.md) · [Host EP1](host/README.md) · [AttnRes 续训](attnres/README.md)

在各自修复制品和 Mesh 下，5 份配置、6 组实验均通过八卡 30 步连续训练。Host EP1 的续训和计时待补。AttnRes 反向和设备重复告警修复已合入。默认通信、自动拓扑、严格续训各自验收。下文保留各阶段观察，历史图表仅覆盖当时已完成的实验。

## 12 月 29 日晨间汇总

- 5 份配置中 4 份已完成八卡 30 步精度及计时，包含 mHC 的两个来源。重新按配置、卡号、步号配对曲线文件，共 1,200 对。主损失、梯度范数、学习率、MTP 损失和路由辅助损失各 1,200/1,200 一致。AttnRes 使用修复候选，恢复后数值一致，优化器仍有额外零值键。
- Host EP1 在本轮等待期间未获得八张空闲设备，排队进程已结束，未启动额外整网训练。使用外部采样替代后，CPU 分块初始化对照通过，原生生成器问题仍未解决。后续优先在空闲八卡上验证表初始化和前三步，再决定是否开展完整精度与性能测试。
- 性能需优先复测 Engram-small 的 PTA 基线，并检查 mHC 和 Engram-small 的第 34、36 步。默认 HCCL 算法和设备告警优化后的整网收益仍待验证。
- [AttnRes #1048](https://github.com/mindspore-ai/mindspore/pull/1048) 已通过 [#816](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/816)，等待审阅。
- [设备告警 #1092](https://github.com/mindspore-ai/mindspore/pull/1092) 的测试隔离修正已在 #825 通过 UT_CPP。截至北京时间 07:42，[#826](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/826) 的 Python 第 9 组已通过，Ascend 910B 冒烟测试仍在运行。此前 Python 进程退出异常的根因尚未确认。

## 八卡结果

|配置|30 步精度|第 5 步存档恢复到第 6 步|PTA / MS 平均耗时（ms）|MS 相对吞吐|
|---|---|---|---:|---:|
|AdamW bias-off|通过|通过|651.26 / 758.63|85.85%|
|mHC 129|通过|通过|732.42 / 853.74|85.79%|
|mHC 201|通过|通过|725.80 / 871.53|83.28%|
|Engram-small|通过|通过|876.96 / 974.92|89.95%|
|AttnRes 修复候选|通过|数值通过，状态键集合有差异|682.82 / 782.45|87.27%|
|四层 Host EP1|[通过（#1102）](host/README.md)|待测|—|—|

[汇总与计数](metrics.json) · [四组逐步数据](curves.csv) · [AttnRes 逐步数据](attn34.csv) · [四组曲线](report.html) · [AttnRes 曲线](AttnRes.html)。HTML 下载后可离线打开。

## 复测条件

- Ascend 950DT × 8，CANN 9.2.1，PyTorch 2.7.1，MindSpore 运行包 9ddab0ae2b60，对照 next_gen df4f403d180e，两者差异仅测试。HP ff1a4ab0dcd9 加运行环境兼容修改。使用 Wiki 样本，确定性训练，HCCL AllGather 和 ReduceScatter 指定 Mesh。
- 六层 FSDP8，序列长度 4096，微批量 1，全局批量 8。先比较 30 步输入、损失、梯度范数、梯度和更新后权重，再分别从各自第 5 步存档启动新进程，对照连续训练第 6 步。性能独立预热 10 步，正式计时 30 步，每步取八卡最大值，按 32768 tokens/步计算。单次实测不用于归因。
- AttnRes 对应 129/attnres/fsdp8，抽取第 0、1、2、3、4、11 层。AscendC，块大小 8，Muon，QK Clip 阈值 100。使用 #1048 初版独立编译的绑定。首步每卡原先缺少 138 项参数梯度，修复后与参照一致。30 步梯度、更新后权重各 38,400 项一致。
- AttnRes 两路线恢复时各增加 32 项零值状态，属于第 0 层残差投影和归一化参数的一、二阶矩。公共状态全部一致。第 6 步各自 1,280 项梯度、1,280 项权重与连续训练一致。已延长对照至第 30 步，结果见下方夜间复验。

## 缺陷跟踪

- [#1046](https://github.com/mindspore-ai/mindspore/issues/1046) / [#1048](https://github.com/mindspore-ai/mindspore/pull/1048) 训练路径接入原生反向。505b075 将圈复杂度从 20 降至 14，单卡梯度对照通过。[构建 #813](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/813) 代码检查通过，UT_CPP 发生段错误，尚未确认关联性。
- [#1091](https://github.com/mindspore-ai/mindspore/issues/1091) / [#1092](https://github.com/mindspore-ai/mindspore/pull/1092) 默认设备告警。两线程各 100 轮，两个回退调用加一个显式设备调用。独立编译前后设备选择均为 600/600，告警由 400 条降至 2 条，整网吞吐影响尚未测量。
- Host EP1 在 CPU 插件启用时，显式 Generator 的 normal_ 和 randn 首次读回报 object:generator。模拟插件按五参数检查，实际插件仍按 seed 与 offset 两项读取。需要验证连续采样、状态重放和重新设种。
- 默认通信算法与 Mesh 仍需单变量复验。上述结果不代表默认算法已修复。

## 12 月 28 日夜间复验

从各自第 5 步存档重启，逐步对照同一条路线的原始连续训练。MS 重启进程加载 #1048 的 505b075 绑定，原始连续训练使用 ff87d82。输入、损失、梯度范数每路线各 200/200 一致，梯度和更新权重摘要每路线各 32,000/32,000 一致。[恢复对照统计](restart.json)中，计数为匹配数和总数。每路线 8 卡的 3 次状态抽查（加载时、第 6 和第 30 步）均仅多出上述全零项，公共项全部一致。数值验证通过，状态键集合严格比较仍未通过。

- [#816](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/816) 同提交复测已通过 UT_CPP，#813 段错误未在本轮复现。
- [#814](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/814) 代码检查通过。UT_Python_Group6 的 test_switch_layer_env_eliminate 已显示 1 passed，随后进程报告 terminate called without an active exception。已发起同提交复测，尚不能归因于告警修改。

## Host CPU 生成器对照与门禁复核

在同一个 PyTorch CPU 环境中，使用 FP32 正态分布（标准差 0.02），对 8×4、4096×64、4096×128、4096×256 四种诊断形状各测试四个种子。每次连续采样两次，保存首次采样后的生成器状态。种子为 1729、1730、2147483651 和 1099511629397。

- 直接重新设种后第一批以及恢复状态后第二批均为 16/16 逐值一致。
- 单独编译 bb8d6b63c17a 的 CPU 插件 SplitMix64，分别按偏移 0 和 10 派生种子再创建生成器。第一批、第二批与参照均为 0/16 一致。见[对照计数](ab38.json)。
- 此实验只隔离种子转换逻辑。不能仅将 Generator 拆回 seed 与 offset 后复用旧转换。后续需要保留生成器完整采样状态，并在实际插件端验证。

[#1092 复测 #818](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/818) 已通过上轮失败的 Group6，Group8 的 test_celllist_with_inconsistent_params 显示 1 passed 后进程异常终止。退出栈涉及 FuncGraphManager 清理、NameSpace 析构和 GIL 获取，尚未证明与设备告警修改有关。

## 12 月 29 日 CPU 状态传递验证

使用独立 ATen CPU 小例测试完整生成器状态传递，未改动已安装框架或 CPU 插件。采用上轮四个种子，增加 1、15、17 个元素的短输入，涵盖奇数长度和连续采样。

- [对照计数](controls39.json)中，7 种形状各使用 4 个种子，每种组合连续采样 3 次。输出值和采样后状态分别为 84/84 一致。保存第一次采样后的状态再重放、重新设种均为 28/28 一致。当前 ATen 计算出的状态长度为 5056 字节，传入旧式 16 字节缓冲区在小例中被拒绝。状态长度依赖后端及版本，不应硬编码为通用协议。
- 另用 4096 行、64/128/256 列，2 个种子各采样 2 次。MSAdapter 在 CPU 接收外部生成的 FP32 数据，补 4 行零值并完成参数换入，12/12 个表摘要与 PyTorch 参照一致。
- 以上仅说明完整状态可重放且接收、换参路径在小例中成立。尚未解决真实 CPU 插件的 Generator 传参和状态生命周期。后续四层 EP1 仅以独立进程替换初始化作故障隔离，不计作原生路径验收。

## 12 月 29 日设备告警 PR 的退出异常复核

[构建 #814](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/814) 的 test_switch_layer_env_eliminate 和 [构建 #818](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/818) 的 test_celllist_with_inconsistent_params 都在 pytest 显示通过后出现异常退出。复测时切换了失败组。

- 使用未包含 #1092 修改的 9ddab0ae2b60 运行包，选用 CPU、Python 3.11，在 20 个独立进程中交替运行上述两项公开用例，每个用例 10 次。20/20 用例通过，20/20 进程正常退出。该实验未复现 Jenkins 的退出异常，不能单凭此结果排除 PR 影响。
- #818 栈中出现 AnalysisEngine 和 FuncGraphManager 析构、NameSpace 释放及 GIL 获取。ExecEvaluator 在函数体内递减线程计数，函数参数可能稍后才释放。需继续核实退出时序，现有证据不足以直接修改公共析构逻辑。

## 12 月 29 日 AttnRes 门禁通过

[PR #1048](https://github.com/mindspore-ai/mindspore/pull/1048) 的提交 505b075 已通过 [Jenkins #816](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/816)。[上次构建 #813](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/813) 的 UT_CPP 异常在同一提交复测时未复现。GitHub 的 CLA、标签检查均已通过，仍待审阅。该结果仅适用于 AttnRes 梯度修复。设备告警 [PR #1092](https://github.com/mindspore-ai/mindspore/pull/1092) 仍需排查退出异常。

## 12 月 29 日 AttnRes 首层状态差异定位

六层 AttnRes、FSDP8、块大小 8。首层进入注意力分支时历史块为空，直接使用当前输入，因此该分支的 projection 和 norm_weight 不参与本次计算。该行为与修复前的大范围梯度缺失分开记录。

- 按路线、卡、步、参数对照梯度及初始权重摘要。PTA 与 MS3.0 各自连续训练 1–30 步的 480/480 项、恢复后 6–30 步的 400/400 项均为梯度不存在且权重保持初值。
- 检查两路线第 5 步检查点的元数据。首层两个参数均无一、二阶矩键，对照组第 1 层有完整的 4 个键。恢复后首层每卡多出 4 个全零矩，差异出现在恢复阶段。
- 结论为本配置两路线共有的优化器状态键差异，未观察到训练数值影响。严格键集合对齐仍未通过。后续如调整恢复逻辑，应区分未参与计算的参数和实际丢失的状态，保留对有效参数的完整性检查。

## 12 月 29 日设备告警 PR 的测试隔离修正

[构建 #824](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/824) 中 Python 第 6、8 组通过。UT_CPP 的新增设备分发用例首次读到 GPU，随后 TensorTest 的 ShapeOperations、ChunkOperation 在 CPU 场景请求了 GPU 上下文，创建失败。线程局部运行状态在首次读取时初始化，可能使同一测试线程后续用例沿用旧目标。

[PR #1092](https://github.com/mindspore-ai/mindspore/pull/1092) 已更新至 4c82fa4729e。此次仅调整单测，在独立线程验证两次 CPU 回退、显式 GPU 和切换默认目标后的 GPU 回退。独立编译验证四次选择均符合预期，父线程目标未变，CPU 和 GPU 各告警一次。完整门禁待验证，此调整不涉及之前的 Python 进程退出异常。

## 12 月 29 日 Host 初始化分块边界对照

CPU 隔离实验直接调用 Host 行初始化入口。PTA 使用原生实现，MS3.0 仅在测试进程内替换为外部 ATen 采样实现。以 4096 行为一块，逻辑行数 8195，物理行数 8201，测试宽度 64、128、256 和两个不同的表名。每组覆盖首块、跨块、完整第二块、末尾混合填充和全填充 5 种窗口。

两路线各自 30/30 个局部窗口与整表切片逐字节一致，跨路线 30/30 个窗口摘要一致，尾部填充保持为零。该结果验证隔离实现的行映射，原生 Generator 兼容及八卡训练仍待验证。

设备分发测试隔离修改已进入 [构建 #825](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/825)。

## 12 月 29 日设备告警门禁复验与线程退出对照

[构建 #825](https://log-build.mindspore.cn/job/MindSpore_Github_Gate/825) 的代码检查、编译和 UT_CPP 通过。首个失败分支是 UT_Python_Group9，test_celllist_with_inconsistent_params 显示 1 passed 后进程异常退出。与 #818 一样，栈中可见分析线程释放 AnalysisEngine、NameSpace 后尝试获取 GIL，进入线程退出流程。其余阶段随后中断，暂未确认独立故障。

在 CPU 上用 C++17 与 Python 3.11 构造最小线程时序对照。让主线程短暂持有 GIL，工作线程按值持有最后一个共享引用，析构需获取 GIL。若在工作函数内报告完成，100 次均可观察到完成信号早于析构完成。将引用移入内层函数，等其返回后再报告完成，100 次中为 0 次。两组最终均释放 GIL 并回收工作线程。

此实验只证明该时序可能发生，未在同版 Jenkins 环境复现进程崩溃。建议针对静态分析线程单独验证生命周期修正，并覆盖异常退出与并行分支调度，暂不将调度器修改合入设备告警 PR。

## 12 月 29 日 Host CPU Generator 影响范围补测

已在 CPU、FP32、8×4、显式指定 CPU Generator 的条件下，确认另外 4 个公开接口与 Host 的 normal_、randn 存在相同的参数转换失败。每个接口均在独立进程中运行，未使用临时采样替代实现。

|接口|PTA 连续采样及重设种子|MS3.0 首次采样|
|---|---|---|
|uniform_(-1, 1)|通过|不支持 object:generator，索引 3|
|exponential_(1)|通过|同上，索引 2|
|bernoulli_(0.4)|通过|同上，索引 2|
|rand((8, 4))|通过|同上，索引 3|

复现时将生成器种子设为 1729，连续采样两次，重新设置同一种子后再采样一次。PTA 四项均满足前两次不同、第三次与首次相同。MS3.0 均在首次采样失败，无法进入状态推进验证。

建议按一个公共参数转换问题跟踪上述 6 个入口，优先验证 Host 使用的 normal_，随后在相同制品上验证其余接口的连续采样、状态恢复与重设种子。不外推到未显式传入生成器或 NPU 路径。

另在 Python 3.10.12、MindSpore 2.12.0 CPU 上独立运行 #825 的 vmap 用例 12 次，均通过且进程正常退出。该环境与 Jenkins 制品有差异，仍未确认退出异常根因。

## 12 月 29 日 Host CPU 随机接口默认生成器对照

保持 CPU、FP32、8×4 和六个接口不变，去掉 generator 参数。每项在独立进程中运行。PTA 的 normal_、randn、uniform_、exponential_、bernoulli_ 和 rand 均能连续采样两次且结果不同。MS3.0 六项都无法读出结果。异步模式仅报 Unknown Error，normal_ 的异常在读取结果时出现。

开启 mindspore.runtime.launch_blocking() 后，六项均报无法将零元素张量转为标量，normal_ 栈中可见 InplaceNormal。显式生成器路径则在对象类型转换时失败。删除 generator 参数无法绕过 Host 初始化问题，修复验收需同时覆盖显式与默认生成器，分别检查重复设种和跨调用状态推进。

## 12 月 29 日相关随机算子 PR 覆盖范围

[问题 #1089](https://github.com/mindspore-ai/mindspore/issues/1089) 已记录 CPU Tensor.normal_ 和 uniform_ 的缺口。[PR #1080](https://github.com/mindspore-ai/mindspore/pull/1080) 的 8c5b796e 主要处理随机工厂函数设备路由和 randint 重载，未修改 Host 实际调用的原地 normal_。

按该候选的显式 CPU 分支单独对照 rand 与 randn，未替换运行包或整体验证 PR。两条分支均可返回 FP32 的 8×4 结果，连续调用两次输出不同。但这两条调用未传递显式生成器，生成器状态不变，重设同一种子后均未重现首次输出。PTA 对照的两项均推进状态并成功重现。

因此 Host 仍需独立验收原地写入及生成器状态。仅验证工厂函数可以返回 CPU 张量，不能证明分块初始化与 PTA 对齐。

## 12 月 29 日整网性能波动复核

复用 5 组双路线既有计时数据，逐步核对每个计时点均取 8 卡最大耗时。保留预热后全部 30 步的原始吞吐口径，不剔除慢步。以下以各自路线单步中位数的 1.15 倍标注慢步，仅供定位。步号包含预热的 10 步。

|配置|PTA 中位数 ms|MS 中位数 ms|MS P95 ms|PTA 慢步|MS 慢步|MS 默认设备告警数（整次运行）|
|---|---:|---:|---:|---|---|---:|
|AdamW bias-off|650.79|763.40|774.00|无|无|40,428|
|mHC 129|729.08|843.77|1041.00|无|34、36|76,668|
|mHC 201|724.77|859.10|1088.64|无|34、36|76,668|
|Engram-small|797.44|956.71|1186.40|39|33、34、36|83,708|
|AttnRes 修复候选|681.13|768.05|832.42|无|无|74,774|

Engram-small 的 PTA 第 39 步八卡耗时均在 3182.86–3183.12 ms，明显高于其中位数。全程吞吐比为 89.95%，按两路线中位数耗时比计算为 83.35%。本次排名受单步波动影响，建议复测后再做配置间性能排序。

两个 mHC 来源和 Engram-small 的 MS 第 34、36 步均为八卡同时超过阈值。建议按第 33–36 步对齐分析运行时和通信事件。慢步涉及所有卡，仍不能据此区分同步等待、通信或主机侧开销。告警计数来自优化前运行，不能由计数推算 #1092 的吞吐收益。
