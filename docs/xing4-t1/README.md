# Xing4 12.6B · T1 双路线验证交接

**12 月 26 日问题分派**：[转测遗留问题分工表](handoff/remaining-1226.md) · [最小复现、证据与验收条件](handoff/repro-1226.md) · [转测指南](handoff/README.md)。

**12 月 25 日交付入口**：[A 组功能、精度、性能、PR 清单与复算方法](A组夜间验证交付_20261225.md) · [逐轮证据](night-20261223.md) · [12 月 24 日历史 PR 快照](A组问题与PR合入状态_20261224.md)。本轮使用冻结 A 加候选补丁，非下方历史 B 集成版。追加性能优化组合单独统计。

## 历史 A/B 准备与前端验证

先看 [本轮实测与复现步骤](results.md)、[问题跟踪](issues.csv) 和 [执行记录](runs.csv)。前端验证与八卡训练分开登记。

**当前使用 [t1.lock](t1.lock) 的 16 项集成版**，见 [A/B 差异与全部开放 PR 筛选](pr-scope.md)。candidate.lock 是首批七项历史预检。安装后在隔离环境中设置 T1_ASSETS、T1_SIDE 和 CANN_HOME，运行 `bash docs/xing4-t1/probe.sh`。只做前端检查，api 输出为可见性清单，退出码不能代替功能判定。

2026-12-23｜交接对象：构建、执行、问题跟进同事。**本分支可重建两套源码，不是通过验收的安装包。**
先确认版本，再看执行记录；没有结果时不要填“通过”。以下路径均相对于本目录，命令从 MindSpore 仓根目录运行。

## 一、今天接班先做什么

1. 负责人指定一名构建人、一名 8 卡执行人、一名问题登记人及各模块接口人。同步当班时间、授权范围和日志存放点。
2. 构建人先交付 A，再交付 B；执行人同时准备路线 1（R1）。B 出现冲突不得耽误 A。三套环境不共享安装目录和编译缓存。
3. 接手人独立重建一次代码，核对 tree；再独立跑一次三步对照并回传命令、包哈希、各 rank 证据。未完成这两件事，不算交接完成。

| 标识 | 版本 | 回答的问题 |
| --- | --- | --- |
| R1 | HP + PyTorch / torch_npu | 相同输入应该得到什么结果？ |
| A | HP + GitHub MindSpore next_gen 原版（内嵌 MSAdapter） | 今天用户拿到主线能跑到哪？ |
| B | 同一个 A + 经核对的未合入补丁 | 哪些阻塞能解除，继续跑还会遇到什么？ |
| A2 | 周六合入后重新拉取并构建的无补丁主线 | 哪些可以正式关闭？不能沿用 B 的结果。 |

## 二、复建源码，不改当前 checkout

Linux Bash 4+、Git 2.38+（本次本地预检 2.55）、完整历史，能从 GitHub 读取锁定提交。需要独立空间。仅在受信任环境构建已审阅的代码。
交接分支的 HEAD 含工具，**不能当 A**。下列命令读取 [t1.lock](t1.lock) 中的 SHA，缺对象时从官方仓按 SHA 获取，不跟随 PR 漂移，不创建远端分支。

```bash
bash docs/xing4-t1/prepare.sh check t1.lock
# 以下在个人工作目录有足够空间时运行，两个目标目录必须不存在
job=$(mktemp -d "/data/$(id -un)/t1.XXXXXXXX")
bash docs/xing4-t1/prepare.sh A t1.lock "$job/A"
bash docs/xing4-t1/prepare.sh B t1.lock "$job/B"
git -C "$job/A" rev-parse HEAD
git -C "$job/B" rev-parse 'HEAD^{tree}'
```

- A：[50f8bb6b218b4af490063d0af5089b82c74f0d50](https://github.com/mindspore-ai/mindspore/commit/50f8bb6b218b4af490063d0af5089b82c74f0d50)，不是浮动的分支名。
- B：源码树 `5366480e83b23204ecc371bde4e6973108d010ef`，仅用于联调。脚本生成本地临时合并提交，以 tree 比对内容，不提交到主线。
- 首批仅覆盖下表。全组补报格式：问题 ID、仓库、PR、完整 SHA、依赖、目标配置是否命中、责任人、最小复现。另存为新 lock（传绝对路径），复核基线后再更新。PR 改写导致旧 SHA 不可取时找构建人索取已归档源码或包，不静默换版。
- A2：重新获取 `git ls-remote https://github.com/mindspore-ai/mindspore.git refs/heads/next_gen` 的结果，另建只含 `base 完整SHA next_gen -` 的文件，用 A 模式准备。保存历史 lock，不在旧 B 上改。

| 顺序 | 候选 PR | 核验重点 |
| --- | --- | --- |
| 1 | [#841](https://github.com/mindspore-ai/mindspore/pull/841) | N12：视图共享存储，更新后能读到新值 |
| 2–3 | [#934](https://github.com/mindspore-ai/mindspore/pull/934) → [#993](https://github.com/mindspore-ai/mindspore/pull/993) | E01/N73：验证 mHC Post 一阶反向；N50 的 9.2.0 支持另测，不能推定 |
| 4 | [#987](https://github.com/mindspore-ai/mindspore/pull/987) | N15/N74：grad、两个优化器状态保留分片，DCP 保存完整 |
| 5–7 | [#965](https://github.com/mindspore-ai/mindspore/pull/965) → [#840](https://github.com/mindspore-ai/mindspore/pull/840)、[#842](https://github.com/mindspore-ai/mindspore/pull/842) | CMP-007/008：裁剪与批量加法；N56 的 Adapter 导出和复制另验 |

基线已有 #923、#945、#944 对应能力（`e28dbffa286`、`7ce2f2b6c5c`、`545fec0c643`），不重复合并，尤其 clamp_min 反向实现有差别仍须测。#994 普通 mHC Pre 未选；本轮 B 已含 #991，性能归因时需独立消融。七项以外的九项和全部冲突见 [本轮清单](pr-scope.md)。

两个特定冲突：#934 与 #993 的 mhc_post.py 采用 #993 的带反向版本；#841 与 #987 的 creation.py 保留 #987 的 sparse_coo_tensor、zeros_like 和导出，仅换入 #841 的视图实现。脚本对固定版本做校验，其他冲突停下复核。合成源码存在上游空白字符告警，非门禁通过结论。

## 三、需要通过内部渠道交给执行人的材料

| 必需项 | 内容 |
| --- | --- |
| 权限与机器 | 本人账号、VPN、授权只读资产目录、个人可写目录及配额、连续 8 卡窗口、故障联系人。不要转交密码、令牌或借用账号。 |
| 构建与安装 | 分别提供 A/B 的构建命令、完整构建日志、wheel 及 SHA256、匹配的 ms_op_plugin、Xing-ops 和 CANN 初始化方法。使用独立虚拟环境，不在共享环境安装。 |
| 网络与数据 | 共用 HP 提交、模型 JSON、3 步及 30 步 YAML、输入 bin/idx、初始权重或初始化脚本、采样起点和哈希。明确是公开替代样本还是客户原始资产。 |
| 运行入口 | 提供经验证的 R1、A、B 各自启动命令、设备映射、工作目录、端口、环境变量白名单、比对脚本、DCP 续跑命令、独立计时命令及成功日志样例。缺失项由当班负责人补齐后再验。 |
| 历史问题 | 共享最新人工检视表、问题跟进清单、历史复现目录和全组未合入 PR 清单。不要把个人分配清单当成全量。 |

历史对照：HP `2859effd62cf84a8d1ed519a4463db5b2702dc03`，Ascend 950DT、CANN 9.2.0，R1 PyTorch 2.7.1 + torch_npu 2.7.1.post10，Xing-ops `a4ce4650`。版本变动后先核兼容，不直接沿用旧 wheel。
授权同事可从旧共享目录执行 `bash t1.sh check` 了解历史环境；旧 `pair` 加载 quick_next 和 overlay，只供复现历史，不能代替 A/B。共享路径、私有模型及数据另行受控分发。

**启动前**：核对每个 worker 实际加载的 HP、torch、mindspore、msadapter 与插件的文件路径、版本和哈希。排查 PYTHONPATH、sitecustomize、train_probe、动态库路径、运行时替换及旧缓存。仅采集日志的代码也要记录。任何为继续运行而替换实现的结果另标 D，不得回填 A/B。输入、初始权重、拓扑或确定性开关不同，停止精度对比。

## 四、验证顺序及通过依据

T1-fsdp8-baseline：24 层、8 卡，dp_shard/edp_shard=8/2，序列 4096，全局批量 16，微批量 1，seed 42，确定性、cMHC、MTP、完整重计算、Muon + AdamW。历史使用 Wiki 与实验初始化，无客户权重时报告必须注明。

1. **接口**：无规避导入、数据加载、模型构造、分布式初始化。分别验证视图、分片、反向、foreach 等，不因整网首错而停掉独立测试。B 的相关入口示例（使用 B 安装环境，从 B 源码根执行）：
   ```bash
   python -m pytest -q tests/msadapter/ut/test_as_strided_view.py tests/msadapter/ut/test_mhc_post_autograd.py tests/msadapter/ut/test_foreach_clip_norm.py tests/msadapter/ut/test_foreach_add.py
   ```
   A 缺用例时用同一份外部复现脚本分别调用 A/B 的安装包，确认没有把 B 的实现带入 A。mock 通过不等于真机通过。
2. **功能**：先跑 3 步，确认每个 rank 完成前向、反向、裁剪与更新；逐参数看非空梯度、布局和预期更新，不能只看 loss。缩层只用于定位。
3. **精度**：R1 对 A、R1 对 B 分别比较同输入同权重 30 步的 loss、grad_norm、梯度、权重、主权重和优化器状态，记录首个不同的 rank、step、参数名及误差。历史确定性目标为逐位一致，差异需解释。
4. **恢复**：第 3 步保存，新进程恢复第 4、5 步，与本路线连续运行对比。核对模型和优化器分片覆盖、步数、RNG；历史 8788 个逻辑分片仅供相同布局参考。跨框架互载另列。
5. **性能**：独立进程关闭采集、存档和 profiler；同组卡交替顺序跑三轮，各预热 10 步再测 30 步，每步同步取最慢 rank。每卡 tokens/s = 65536 ÷ 平均秒/步 ÷ 8。报告各轮、波动、峰值显存、R2/R1 吞吐比。历史 95.76% 不是本轮实测或验收线，门槛提前约定。

## 五、如何判定和统计遗留

每次执行复制 [runs.csv](runs.csv)，一行一个实验；问题按根因填 [issues.csv](issues.csv)，新问题按 [repro.md](repro.md) 建最小用例。模板空白不代表零问题。

| A | B | 判定与动作 |
| --- | --- | --- |
| 失败 | 通过 | 候选修复有效，关联旧 ID、PR 和验证证据，等 A2 |
| 失败 | 失败 | 比对首错是否同根因；同因沿用 ID，不同因分开记 |
| 通过 | 失败 | 疑似回归；同配置重复、按依赖撤掉补丁组定位 |
| 未到达 | 失败 | 新暴露，不能直接归因为补丁；抽出最小用例在 A/B 分别复测 |
| 通过 | 通过 | 仅本场景通过。检查是否实际命中目标路径，不能据此关闭其他配置 |

故障先保留各 rank 的首个异常及上下文，区分后续通信超时。对照历史调用栈、触发条件和根因；同因复用 ID，不同因再申请新号。日报分列：主线确认未解决的唯一根因数、其中 B 已通过数、B 新暴露及疑似回归、未覆盖场景、责任人和预计合入时间。**B 已通过是主线未闭环的子集，不重复相加。** 周五冻结候选清单，周六 A2 重跑原失败用例及整网关键路径，保留版本与证据后关单。
