# T1 双路线 · A/B 版本差异（2026-12-23）

A = GitHub next_gen `50f8bb6b218b4af490063d0af5089b82c74f0d50`。B = 同一 A + [t1.lock](t1.lock) 的 **16 个 PR**；合成树 `5366480e83b23204ecc371bde4e6973108d010ef`。本地及验证机树相同，差异 488 文件。HP、样本和配置不随 PR 切换。该锁只跟踪已提 PR；不把整合包的单项重复计数。

执行 `bash docs/xing4-t1/prepare.sh check t1.lock`；准备源码见 [README](README.md)，将 candidate.lock 换为 t1.lock。旧 candidate.lock 仅是七项预检，不是本轮 B。

## 依赖及冲突

- 先用 A 原生视图，追加 #841；#934 提供公共绑定，#993 与它重复新增 mhc_post.py，保留带自动求导的实现。#987 与 #841 在 creation.py 相邻改动，保留分片分发、稀疏构造及存储视图。
- #965 为 #840、#842 提供原生 foreach。N56 是否有 Adapter 导出单独验证。#862、#998、#1000 补启动及分布式依赖，#1000 的 stride 辅助函数取扩展实现，promote_types 保留校验并使用主线公共类型提升。
- #980 保留原旋转算子说明，#958 保留可变维度和梯度签名。#815 保留函数及方法的 clone 子类分发，说明重叠取基线；#970 在普通 Tensor 回退中先判断插件。#832 负责确定性填充。#991 与 #970 引入性能变量，因此 B/A 不代表某一个 PR 的净收益。
- 仅解决验证组合冲突，未改写任何作者的 PR。候选是否有效仍需验收，不能由 Git 合并成功推断。

## 开放 PR 筛选快照

查询 `repo:mindspore-ai/mindspore is:open base:next_gen`，返回 65 项；按 T1 相关性筛选，未选项不是已闭环的同义词。后续首错如命中其他候选，另存 B2 清单与结果。

| PR | 快照 SHA | 范围 | 主题 |
| --- | --- | --- | --- |
| [#1003](https://github.com/mindspore-ai/mindspore/pull/1003) | `c7b39edabb4d` | 测试标签或用例，不改变本轮运行时 | test(msadapter): restore eight-device level0 gates for five network tests |
| [#1000](https://github.com/mindspore-ai/mindspore/pull/1000) | `f598abbaa812` | B · 10 | [MSAdapter] Combine FX, operator and tensor compatibility fixes |
| [#998](https://github.com/mindspore-ai/mindspore/pull/998) | `0c9863bdb3b1` | B · 9 | [MSAdapter] Combine distributed and pipeline compatibility fixes |
| [#994](https://github.com/mindspore-ai/mindspore/pull/994) | `5453ef88f73e` | 普通 Sinkhorn Pre；T1 开启 cMHC，若实测命中再追加 | [MSAdapter] Enable first-order autograd for mhc_pre_sinkhorn on Ascend |
| [#993](https://github.com/mindspore-ai/mindspore/pull/993) | `136097e04b9e` | B · 3 | [MSAdapter] Enable first-order autograd for mhc_post on Ascend |
| [#991](https://github.com/mindspore-ai/mindspore/pull/991) | `55dff7b7b711` | B · 16 | perf: write Ascend BF16 matmul results directly into MSAdapter out buffers |
| [#987](https://github.com/mindspore-ai/mindspore/pull/987) | `1d1be1d7064a` | B · 4 | [MSAdapter] 修复 Xing4 Host Engram 稀疏更新与优化器检查点分片丢失 |
| [#985](https://github.com/mindspore-ai/mindspore/pull/985) | `a4c9c1814e67` | A 已有对应主能力，非逐行等价声明 | [Core] Avoid retaining nested function graphs through use-def links |
| [#983](https://github.com/mindspore-ai/mindspore/pull/983) | `0aa2762389e8` | KL Loss 原生扩展，待确认 T1 实际调用及 Adapter 接入 | feat(mint): add mint.npu.npu_sparse_lightning_indexer_grad_kl_loss |
| [#980](https://github.com/mindspore-ai/mindspore/pull/980) | `561736433a99` | B · 11 | feat(msa): forward torch_npu custom ops to mint.npu |
| [#970](https://github.com/mindspore-ai/mindspore/pull/970) | `6b0ce1a9177f` | B · 14 | [MSAdapter] Skip redundant device queries in Tensor.clone with the operator plugin |
| [#965](https://github.com/mindspore-ai/mindspore/pull/965) | `e61e20d871e7` | B · 5 | [Feature] 为 Ascend PyNative 新增 mint._foreach_norm、_foreach_add、_foreach_add_、_foreach_mul_ 和 _foreach_copy_ |
| [#958](https://github.com/mindspore-ai/mindspore/pull/958) | `91f241df3dfe` | B · 12 | [MSAdapter] Accept positional dimensions in Tensor.new_empty |
| [#954](https://github.com/mindspore-ai/mindspore/pull/954) | `f62374ad7c7b` | 整套 RNG 语义变更，独立于本轮确定性验证，需单独对照 | [RNG] 后端 Generator 状态统一与 Ascend/A5 随机数算子对齐 |
| [#949](https://github.com/mindspore-ai/mindspore/pull/949) | `4c3153c7224c` | A 已有对应主能力，非逐行等价声明 | 新增Ascend PyNative mint.rsub标量与Tensor原生接口及梯度 |
| [#948](https://github.com/mindspore-ai/mindspore/pull/948) | `dcd1ee93de41` | A 已有对应主能力，非逐行等价声明 | 修复原生 LayerNorm 可选仿射参数并补齐 mint.layer_norm |
| [#947](https://github.com/mindspore-ai/mindspore/pull/947) | `23609625f12d` | A 已有对应主能力，非逐行等价声明 | 基于统一稀疏 Tensor 重写 mint.optim.SparseAdam（CPU PyNative） |
| [#946](https://github.com/mindspore-ai/mindspore/pull/946) | `542f91aff828` | A 已有对应主能力，非逐行等价声明 | 新增 mint.empty_permuted，支持真实物理布局与步长分配 |
| [#945](https://github.com/mindspore-ai/mindspore/pull/945) | `5c26e90bf623` | A 已有对应主能力，非逐行等价声明 | 新增 mint.as_strided 原生视图与存储边界校验 |
| [#944](https://github.com/mindspore-ai/mindspore/pull/944) | `3cbf418c78df` | A 已有对应主能力，非逐行等价声明 | 补齐 Tensor.clamp_min 标量和张量下界入口及梯度 |
| [#943](https://github.com/mindspore-ai/mindspore/pull/943) | `481acc55dc7a` | A 已有对应主能力，非逐行等价声明 | 为 mint 接入完整列表原地融合 AdamW 更新 |
| [#942](https://github.com/mindspore-ai/mindspore/pull/942) | `f6c828e76a04` | A 已有对应主能力，非逐行等价声明 | 新增 Ascend PyNative Tensor.sqrt_ 原地平方根及反向支持 |
| [#941](https://github.com/mindspore-ai/mindspore/pull/941) | `9cf79a2a8baa` | A 已有对应主能力，非逐行等价声明 | 支持 Ascend PyNative Tensor.square_ 原地平方及梯度 |
| [#940](https://github.com/mindspore-ai/mindspore/pull/940) | `240cb6e04fe2` | A 已有对应主能力，非逐行等价声明 | [Feature] 补齐 Tensor.unflatten 原生视图入口及自动微分 |
| [#939](https://github.com/mindspore-ai/mindspore/pull/939) | `9c95bc8c36fb` | 使用整合 #965，不重复叠加 | 为 Ascend PyNative 新增 mint._foreach_copy_ |
| [#938](https://github.com/mindspore-ai/mindspore/pull/938) | `5121f314f5ae` | 使用整合 #965，不重复叠加 | 为 Ascend PyNative 新增 mint._foreach_mul_ |
| [#937](https://github.com/mindspore-ai/mindspore/pull/937) | `25806493a9b8` | 使用整合 #965，不重复叠加 | 为 Ascend PyNative 新增 mint._foreach_add_ |
| [#936](https://github.com/mindspore-ai/mindspore/pull/936) | `99314bc8d9a6` | 使用整合 #965，不重复叠加 | 为 Ascend PyNative 新增 mint._foreach_add |
| [#935](https://github.com/mindspore-ai/mindspore/pull/935) | `84b9bdc9b6ad` | 使用整合 #965，不重复叠加 | 为 Ascend PyNative 新增 mint._foreach_norm |
| [#934](https://github.com/mindspore-ai/mindspore/pull/934) | `acef44369a02` | B · 2 | MSAdapter 新增三方公共桥接、18 个自定义算子及 A2/A5 适配 |
| [#933](https://github.com/mindspore-ai/mindspore/pull/933) | `82cebc02bf8b` | A 已有对应主能力，非逐行等价声明 | 新增 Ascend PyNative mint.empty_strided 步长存储分配接口 |
| [#931](https://github.com/mindspore-ai/mindspore/pull/931) | `85ffe9865bc3` | A 已有对应主能力，非逐行等价声明 | 修复 Ascend embedding 参数与稠密二阶梯度，明确拒绝 sparse=True |
| [#928](https://github.com/mindspore-ai/mindspore/pull/928) | `f48525fce5f4` | 稀疏存储、构建变体，A 已有统一稀疏实现，本轮未选独立变体 | 支持统一稀疏 Tensor 的 COO/CSR 布局分发与一阶自动微分 |
| [#927](https://github.com/mindspore-ai/mindspore/pull/927) | `b88ffdae92c7` | A 已有对应主能力，非逐行等价声明 | 修复 PyNative 复数 Number 解析、标量类型提升与加减乘反向 |
| [#926](https://github.com/mindspore-ai/mindspore/pull/926) | `29a1d766423c` | 稀疏存储、构建变体，A 已有统一稀疏实现，本轮未选独立变体 | 完善真实 COO 梯度的任意秩元数据校验 |
| [#925](https://github.com/mindspore-ai/mindspore/pull/925) | `1cfe4cfae3da` | 稀疏存储、构建变体，A 已有统一稀疏实现，本轮未选独立变体 | 修复未启用内部库时 HCCL 内部源码排除路径 |
| [#924](https://github.com/mindspore-ai/mindspore/pull/924) | `5f6d16fe8f58` | 测试标签或用例，不改变本轮运行时 | 修正 LayerNorm dispatch 测试回调对保存统计量的假设 |
| [#923](https://github.com/mindspore-ai/mindspore/pull/923) | `33581469c4f5` | A 已有对应主能力，非逐行等价声明 | 补齐 PyNative view dispatch 可空整数转换 |
| [#922](https://github.com/mindspore-ai/mindspore/pull/922) | `b9269006745c` | A 已有对应主能力，非逐行等价声明 | 修复CPU视图隐式迁移到Ascend的H2D与原地对象更新 |
| [#921](https://github.com/mindspore-ai/mindspore/pull/921) | `4cb207804a97` | A 已有对应主能力，非逐行等价声明 | 修复 PyNative 图记录中 Float64 常量 ID 的非法下转 |
| [#920](https://github.com/mindspore-ai/mindspore/pull/920) | `52266f9f7930` | A 已有对应主能力，非逐行等价声明 | 修复 Ascend950 静态双输入浮点 AddN 元组展开后的降级顺序 |
| [#919](https://github.com/mindspore-ai/mindspore/pull/919) | `5b2bb664fa97` | A 已有对应主能力，非逐行等价声明 | 修复浮点标量double恢复及幂运算Float64指数高阶反向 |
| [#918](https://github.com/mindspore-ai/mindspore/pull/918) | `4d9e9c2899f8` | A 已有对应主能力，非逐行等价声明 | 修复复数 Mul/Div 的反向 sensitivity 与单侧梯度 |
| [#917](https://github.com/mindspore-ai/mindspore/pull/917) | `fed54d9c4b00` | 使用整合 #965，不重复叠加 | 补齐 PyBoost ScalarList 与 TensorList 原地调用支持 |
| [#862](https://github.com/mindspore-ai/mindspore/pull/862) | `f39ab6cff083` | B · 8 | [MSAdapter] Consolidate optional graph-tracing import boundaries |
| [#844](https://github.com/mindspore-ai/mindspore/pull/844) | `d550b38c51d8` | 构造/设备/原地更新范围较大，待具体失败对照后单独引入 | [next_gen] 修复 Tensor 子类梯度初始化，统一 MSAdapter 的 Tensor 构造与复制 |
| [#842](https://github.com/mindspore-ai/mindspore/pull/842) | `a03845fb275b` | B · 7 | [MSAdapter] Expose native foreach additions with alpha (CMP-008) |
| [#841](https://github.com/mindspore-ai/mindspore/pull/841) | `5c899c3e297b` | B · 1 | [MSAdapter] Restore storage sharing for as_strided (N12) |
| [#840](https://github.com/mindspore-ai/mindspore/pull/840) | `17b0e4138821` | B · 6 | [MSAdapter] Use native foreach operations for gradient clipping (CMP-007) |
| [#839](https://github.com/mindspore-ai/mindspore/pull/839) | `3619a3f631a6` | 大范围 meta 改造与 #958 重叠，优先选择 new_empty 专项 | [Feature] Support meta device in creation operators and positional dimensions in Tensor.new_empty |
| [#836](https://github.com/mindspore-ai/mindspore/pull/836) | `a60c106657fd` | 构造/设备/原地更新范围较大，待具体失败对照后单独引入 | fix(msadapter): enable input device dispatch and honor explicit transfers |
| [#835](https://github.com/mindspore-ai/mindspore/pull/835) | `c84437f57173` | 构造/设备/原地更新范围较大，待具体失败对照后单独引入 | [Bug] Fix in-place Tensor write-back and returned identity |
| [#832](https://github.com/mindspore-ai/mindspore/pull/832) | `2654a5750997` | B · 15 | [MSAdapter] Add deterministic memory fill support |
| [#815](https://github.com/mindspore-ai/mindspore/pull/815) | `8d308bf4ef73` | B · 13 | fix(msadapter): preserve distributed tensor layouts across both clone APIs |
| [#794](https://github.com/mindspore-ai/mindspore/pull/794) | `0373d33b8d21` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [WIP]feat:Use lowercase Python strings for MindSpore numeric dtypes |
| [#791](https://github.com/mindspore-ai/mindspore/pull/791) | `2b7ea0145d87` | 使用 #840 和 #842，避免重复叠加 | 为 MSAdapter 接入原生批量范数及梯度缩放（CMP-007）依赖#93496和#93501 |
| [#789](https://github.com/mindspore-ai/mindspore/pull/789) | `92e1a097c8c8` | 使用 #840 和 #842，避免重复叠加 | 为 MSAdapter 接入保留 alpha 的批量加法和原地加法（CMP-008）依赖#93499和#93500 |
| [#786](https://github.com/mindspore-ai/mindspore/pull/786) | `f8835526170e` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | feat : [MSAdapter] 支持 safetensors 的 CPU 私有文件映射与字节视图（F07-3） |
| [#781](https://github.com/mindspore-ai/mindspore/pull/781) | `c53bfde050ef` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [MSAdapter] Dispatch optimizer step hooks in MSAdapter |
| [#779](https://github.com/mindspore-ai/mindspore/pull/779) | `d7ad8c475b05` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [MSAdapter] Support Module state dict export hooks in MSAdapter |
| [#776](https://github.com/mindspore-ai/mindspore/pull/776) | `00c37c29b34e` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [MSAdapter] Expose Module load state dict pre-hooks in MSAdapter |
| [#773](https://github.com/mindspore-ai/mindspore/pull/773) | `6c05b3f5acc2` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [MSAdapter] Honor wrapper FQN modifiers in MSAdapter checkpoints |
| [#765](https://github.com/mindspore-ai/mindspore/pull/765) | `18d097f48c5e` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | feat:Use lowercase Python strings for MindSpore numeric dtypes |
| [#759](https://github.com/mindspore-ai/mindspore/pull/759) | `a652df7de4f2` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [MSAdapter] 修复默认进程组销毁后 is_initialized() 仍返回 True 的问题 |
| [#754](https://github.com/mindspore-ai/mindspore/pull/754) | `8f9c8c354bc5` | A 已有对应改动或替代实现，保留 GitHub 已合入版本 | [mirror] mindspore-ai/mindspore#526: [Feature] Add mindspore.mint._foreach_lerp / _foreach_lerp_ (foreach lerp, A2... |
