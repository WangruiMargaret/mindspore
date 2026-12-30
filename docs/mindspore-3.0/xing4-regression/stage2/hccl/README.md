# 专项二 · 默认 HCCL 大消息超时与 Rank Table 回归

## 12 月 30 日 · #1106 拆分后复验

[当前提交 c60d42d6a40](https://github.com/mindspore-ai/mindspore/commit/c60d42d6a400f2ec565d8f84c0d62c7d32beec18) 仅保留 MSAdapter 环境变量和导入测试，27 项通过。调度器动态库与基线字节一致。未设置 HCCL_ALGO，指定有效作业表复跑 BASE01，八卡 30 步退出码 0。RANK、RANK_ID、get_rank() 和训练 rank 逐卡一致。与相同输入清单、相同表的 PTA 记录相比，240 个微批及五项指标全部一致。[逐步结果](adapter-only-30.json)

### 八卡补充对照

当前系统文件只声明机内层。使用拆分版和默认算法，不传作业表时，四卡、八卡分别完成 8/8、16/16 项全局组及子组大消息对照。该无表结果是通信小例。八卡 30 步训练仍使用显式作业表。

八卡正序表下原版 msrun 的两组通信 16/16 通过。反序表下，8/8 个进程初始化失败。把同一份反序表交给显式绑定设备的 torchrun 脚本后 16/16 通过。四卡结论与此一致。两种顺序下 msrun 都提示未找到 HOST_IP，跳过重排。#1106 不修改 msrun，映射兼容性留在 #1105 问题二。

### 启动器对照与环境变化

上午 10:41 复查时系统拓扑仍声明 CLOS。随后系统拓扑文件发生变化，服务器文件修改时间为 11:20。复查时 8 张卡均只声明机内层，其内容与原作业表的机内层一致。验证过程未修改系统配置。拆分版的成功不能单独用来量化环境变量修复的贡献。

每卡 33,554,432 个 BF16 元素，默认算法，验证全局组和子组 AllGather、ReduceScatter。

|启动方式|条件|结果|
|---|---|---|
|torchrun + MSAdapter|八卡，正序表|16/16 组逐元素检查通过|
|torchrun + MSAdapter|物理 4～7，反序表，脚本把 rank 0～3 分别绑定至逻辑卡 3～0|8/8 通过，各进程 RANK、RANK_ID、get_rank() 一致|
|msrun 原调度器|物理 4～7，正序表|8/8 通过|
|msrun 原调度器|同一批卡，使用前述反序表|4/4 worker 通信初始化失败|
|torchrun + MSAdapter|物理 4～7，不提供作业表|当前系统拓扑下 8/8 通过|

msrun 的两次调度器日志均提示 HOST_IP 查找失败并跳过重排。正序默认分配恰好吻合，反序时不吻合。现场 torchrun 只需保留路径。若需支持反序 msrun，应单独明确启动器的设备绑定契约，验证容器内外编号及全局 rank 一致性。不能据此推断必须由 Scheduler 解析 HCCL 版本。

原现场 torchrun 路线无需调度器自动重排。下文 9f397fe 的映射实现、测试及门禁仅代表历史组合版本。

2026-12-29 · [Issue #1105](https://github.com/mindspore-ai/mindspore/issues/1105) · [PR #1106](https://github.com/mindspore-ai/mindspore/pull/1106) · [修复提交 9f397fe61f1](https://github.com/mindspore-ai/mindspore/commit/9f397fe61f162909c72f27923681140b04d3cfb1)

[总台账](../../README.md) · [整网矩阵](../README.md)

## 历史组合版 · 八卡 FSDP8 复验

**默认算法八卡双路线 3 步通过，30 步待本轮 PTA 对照。** BASE01 使用 six-layer/adamw-bias-off/fsdp8，两侧提供有效的单机作业拓扑表，未强制指定 Mesh。历史对照沿用此前 PTA Mesh 数据。

|步数|MS 算法|PTA 算法|输入和训练指标|
|---|---|---|---|
|3|默认|默认|[24/24 个微批一致，5 项指标各 24/24 一致](default-8x3.json)|
|30|默认|默认|MS 八个 rank 完成，退出码 0。PTA 等待八卡空闲|
|3|默认|历史 Mesh|[24 个微批与各项指标一致](historical-8x3.json)|
|30|默认|历史 Mesh|[240/240 个微批一致，5 项指标各 240/240 一致](historical-8x30.json)|

按卡号和步号比较主损失、MTP 损失、路由辅助损失、梯度范数和学习率。已对比项最大绝对差均为 0。历史对照 JSON 中每对数值依次给出一致项数和最大绝对差。未采集逐层输出、梯度分片及更新权重分片。历史对照不能替代同一轮默认算法验收。通过后再安排 Host EP1 续训与性能。

## 结论

单机运行时，系统默认拓扑声明了未连通的 CLOS 平面。HCCL 为大消息选择 SoleMeshConcur 后，新增通道无法建链。把作业级拓扑限定在实际可用的机内链路，原生 HCCL、PTA、MindSpore 和 MSAdapter 均能使用默认算法完成四卡通信。所有“默认”测试都未设置 `HCCL_ALGO`。

要让现场训练用到这份有效拓扑，MindSpore 还需要两处修复。

1. MSAdapter 导入时删除了启动器传入的 `RANK_TABLE_FILE`。删除这一副作用后，日志从 `InitByRootInfoConfig` 切换到 `InitByRankTable`。
2. msrun 调度器只认识旧格式的 `server_list`，无法按单机 2.0 的 `rank_list` 匹配设备与 rank。调度器现在先检查数量、单机范围与映射唯一性，再按可见设备和显式 rank 分配。旧格式保持原流程。

**边界**　PR 解决了用户传入的拓扑被丢弃和单机设备映射错误。当前机器仍需提供与实际链路一致的作业表，或由环境维护方修正系统拓扑、恢复 CLOS 连通性。未提供作业表时，不能宣称自动拓扑超时已经消失。未修改系统文件、端口状态、驱动或 TLS 配置。

## 复现与排除过程

环境为单机 Ascend 950DT、CANN 9.2.1、Linux aarch64、Python 3.11。框架基线为 [next_gen 35a518f371d2](https://github.com/mindspore-ai/mindspore/commit/35a518f371d2e5ea66f97f775119dedb1a295d91)。四卡物理编号 0–3。大消息 BF16，AllGather 每卡输入 33,554,432 个元素，ReduceScatter 每卡输出相同数量的元素，SUM 归约。原生测试为每个算子独立创建通信域。

| 层级 | 控制变量 | 实测 |
| --- | --- | --- |
| 原生 ACL/HCCL | 默认拓扑，小消息 ReduceScatter | 4/4 通过 |
| 原生 ACL/HCCL | 默认拓扑，大消息 AllGather 和 ReduceScatter | 各 4/4 返回 9，EI0006，约 120 秒 |
| 同一批大消息 | 指定 Mesh | 两个算子均通过，作为对照 |
| 同一批大消息 | 等分 AllGatherV / ReduceScatterV | 两个原生 V 接口均通过，仅用于评估 [#1087](https://github.com/mindspore-ai/mindspore/pull/1087) 的技术路径 |
| 同一 ClusterInfo 入口 | 保留 CLOS 的完整表 | ReduceScatter 4/4 返回 9 |
| 同一 ClusterInfo 入口 | 只保留实际可用的机内平面 | 两个算子均通过 |
| 原版 msrun | 2.0 反序表 | 4 个 worker 初始化失败，出现 HOST_IP 查找失败和 RanktableCheck 地址错误 |
| 修复后 msrun | 正序及反序表 | 设备 0–3 分别映射至 0–3 或 3–0，全局组和子组均通过 |
| torchrun + MSAdapter | 只改调度器，保留原导入逻辑 | 作业表失效，4 卡 AllGather 均报 ret:9 |
| torchrun + MSAdapter、PTA | 两边使用同一份四卡机内表 | 两条路线均正常退出。每条路线 4 个 rank × 2 个通信组完成异步 AllGather、ReduceScatter 后逐元素验证 |

**物理证据**　只读查询 `hccn_tool -g -dev_info -i <device>`，按本机 `/etc/hccl_rootinfo.json` 逐卡对应地址与端口。8 张卡各有 7 个拓扑声明的机内端口 UP、8 个 CLOS 端口 DOWN。四卡原生 ReduceScatter 失败时每个 rank 都有 3 条新增通道处于 INIT，失败端点与 CLOS 层对应。八卡历史故障同样涉及第 7–13 号通道。光口为何关闭尚需站点确认。

**回归**　独立编译并执行 `SingleHostRankTable.*`，3/3 通过。运行 `tests/msadapter/ut/test_import_frontend.py`，27/27 通过。首次隔离环境通过 lib64 符号链接导入时有 8 个路径断言失败，在真实目录加载相同源码后全部通过。

## Xing4 整网短测

[逐步实测结果](./verified.json)。配置源为 `six-layer/adamw-bias-off/fsdp8`。因其他作业占用部分设备，在独立目录把 `dp_shard_size`、`edp_shard_size` 从 8 改为 4，采集脚本按 4 卡检查并行规模。保持六层、全局批量 8、微批量 1、序列长度 4096、TP/CP/EP 均为 1、确定性训练和原学习率计划。只跑前 3 步，不保存 checkpoint，未复验断点续训或性能。

| 检查 | 结果 |
| --- | --- |
| 训练退出 | 两条路线各 4 个 rank 到达第 3 步，两个启动器均返回 0 |
| 微批输入 | 去除 dtype 名称中的框架前缀后，24/24 的样本位置、形状、类型和内容摘要一致 |
| foundation_loss、MTP loss、router_aux_loss | 各 12/12 相等，最大绝对差为 0 |
| grad_norm、学习率 | 各 12/12 相等，最大绝对差为 0 |

本轮未比对逐层输出和梯度、权重分片摘要。该结果仅代表四卡短测，不能代替原始 FSDP8 三十步精度验收。

## 八卡默认通信算法复验（12 月 30 日）

BASE01 使用有效作业拓扑表，未设置 HCCL_ALGO。PTA 和 MS 各 8 卡完成 30 步，输入清单相同，240/240 个微批匹配，基础损失、MTP 损失、路由辅助损失、梯度范数和学习率各 240/240 一致，最大绝对差均为 0。两轮启动器均正常退出。该结论仅针对六层 AdamW bias-off 的有效作业表场景，不覆盖机器自动拓扑、T1、梯度及更新权重分片。

[逐项对照数据](default30.json)

## 12 月 30 日 · 链路复查

逐卡只读查询，8 张卡各有 7 条本机链路 UP、8 条 CLOS 链路 DOWN。按当前链路重新生成的单机作业表，与通过 30 步验证时的表逐字节一致。自动拓扑仍包含未连通的平面，未修改系统配置。
