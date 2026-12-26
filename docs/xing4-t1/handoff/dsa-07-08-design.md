# 待审07、待审08｜DSA 接口适配方案与验收

[复现说明与实测结果](dsa-07-08.md) · [无卡脚本](dsa_repro.sh)

## 建议改哪里

**先改 GitHub `mindspore-ai/mindspore` 仓的 `next_gen` 分支，在内嵌 `msa_thirdparty/torch_npu` 模块补两个公开入口，委托 `mindspore.mint.npu`。** 不先改 HP，不去独立 MSAdapter 仓重写算子，也不直接修改转测包。两项可共用一份 Issue 和一个 PR，测试与验收分别记录。

截至本次 [next_gen 核查快照](https://github.com/mindspore-ai/mindspore/tree/f24cb4e677577509de9394d5244c5044c60da383)，原生实现与适配层的关系如下：

- [torch_npu 兼容模块](https://github.com/mindspore-ai/mindspore/blob/f24cb4e677577509de9394d5244c5044c60da383/mindspore/python/mindspore/msa_thirdparty/torch_npu/__init__.py#L158)：已有 `npu_fusion_attention` 等转发示例，未查到这两个同名入口。优先修改此文件。
- [07 原生函数](https://github.com/mindspore-ai/mindspore/blob/f24cb4e677577509de9394d5244c5044c60da383/mindspore/python/mindspore/mint/npu/__init__.py#L743)：[原生提交 3a9307ec995](https://github.com/mindspore-ai/mindspore/commit/3a9307ec9956c4c0fc54f5f63cf029b53006a51e) 已有前向及自动求导实现。
- [08 原生函数](https://github.com/mindspore-ai/mindspore/blob/f24cb4e677577509de9394d5244c5044c60da383/mindspore/python/mindspore/mint/npu/__init__.py#L797)：[PR #983](https://github.com/mindspore-ai/mindspore/pull/983) 已合入，已有融合 KL 及梯度实现。**原生合入不等于 Adapter 已导出。**

先对最新主线运行包重复核对，避免重复提 PR。以路线 1 配套 `torch_npu` 的实际签名为准，核对默认值、仅限关键字参数、可选输入、返回顺序和异常；若 Python 签名不可检查，查看对应算子 schema 和真实调用。若完全一致，可考虑直接导出；若需做参数映射，参考同文件转发方式写显式签名的薄封装，保持 Tensor 身份及梯度链，不要静默丢弃参数。

## attention

### 待审07：稀疏注意力前向与统计量

现场 HP：`hyper_parallel/components/functional/dsa_sparse_attention.py`。第 216–230 行 CANN 分支把 `torch_npu.npu_sparse_flash_attention` 传给 `_cann_sparse_attention`；第 35–61 行的调用等价于：

```python
out, maximum, total = torch_npu.npu_sparse_flash_attention(
    q, kv, kv, indices, scale,
    query_rope=qr, key_rope=kr, sparse_block_size=1,
    layout_query="TND", layout_kv="TND", sparse_mode=3, attention_mode=2,
    return_softmax_lse=True, actual_seq_lengths_query=q_lens, actual_seq_lengths_kv=kv_lens,
)
```

示意中的输入是经现场 HP 整理后的张量，不是可直接执行的数据。TND 表示把多个样本的有效 token 合并到首维，另外两维为头数和每头维度。这里 K 和 V 共用同一个对象，序列长度按 HP 传入张量；不能丢掉后两个统计量，它们还供 08 使用。

**容易遗漏**：HP 的 `_SparseAttention.backward` 另行加载 `cann_ops_transformer.ops.sparse_flash_attention_grad`，并合并共享 K/V 的梯度。原生自动求导通过不等于 HP 的反向也能跑。若前向成功但反向失败，单独定位该梯度入口、依赖版本和输入，不要在前向包装里重复累加。先测现场不带 sinks 的调用，其他分支按原生支持边界验证。

## kl

### 待审08：融合 KL 损失与索引器梯度

现场 HP：`hyper_parallel/components/functional/dsa_kl_loss.py`。第 88 行 CANN 分支进入 `_sparse_indexer_kl_loss_grad`，第 44–58 行在函数内部导入并调用。仅测试 HP 模块可导入会漏报。

```python
from torch_npu import npu_sparse_lightning_indexer_grad_kl_loss

dqi, dki, dw, inner_loss = npu_sparse_lightning_indexer_grad_kl_loss(
    q, k, qi, ki, weights, indices, maximum, total, scale,
    query_rope=qr, key_rope=kr, actual_seq_qlen=q_lens.tolist(),
    actual_seq_klen=kv_lens.tolist(), layout="TND", sparse_mode=3,
)
```

- 此处是非空长度输入的示意。HP 把长度转为列表；空值保留 None。08 使用 `actual_seq_qlen`、`actual_seq_klen`，与 07 的参数名和类型不同。
- 结果依次为索引 query、索引 key、合并权重的梯度及损失。第 128–143 行 HP 已按有效 query 数量归一化并乘 `loss_coeff`，反向再乘上游梯度。Adapter 不应重复缩放、调换输出、对结果再做一次自动求导。
- 注意核对 `softmax_max` 的 dtype、旋转位置编码输入、芯片和 OPP。原生实现中部分限制注明了特定 CANN 版本，不能直接当作本机 9.2.0 的验证结论。

## 验收和排障

| 层次 | 07 | 08 |
| --- | --- | --- |
| 导出与转发 UT | 属性访问；mock 原生入口检查 K/V 共享、TND、长度、RoPE、LSE 开关，原样返回三项 | 具名导入；检查九个位置参数、两份长度列表及 None、四项顺序和身份，验证异常原样传递 |
| 单卡原生对照 | 先参考[原生前反向和 TND 测试](https://github.com/mindspore-ai/mindspore/blob/f24cb4e677577509de9394d5244c5044c60da383/tests/st/ops/test_ops_npu_sparse_flash_attention.py)，再替换成 HP 的共享 K/V 和实际长度输入 | 参考[原生 KL 数值及边界测试](https://github.com/mindspore-ai/mindspore/blob/f24cb4e677577509de9394d5244c5044c60da383/tests/st/ops/test_ops_npu_sparse_lightning_indexer_grad_kl_loss.py)，用固定参考统计量独立检查三路梯度和 loss |
| HP 实际 CANN 分支 | 对照注意力输出、两份统计量、共享 KV 和 query 梯度，记录真实反向入口 | 使用 07 的统计量串联，比较归一化损失及三路最终梯度；用非单位上游梯度与损失系数识别重复缩放 |

两路线分进程，固定相同输入、TopK 索引、长度、布局、dtype 和缩放值。参照对应原生 ST 与项目验收要求预先登记阈值，逐项报告 shape、dtype、非有限值和最大绝对/相对误差。原生 ST 通过不能代替 Adapter 或真实 HP 的验证。不得用切换到 omni 或提供空函数作为通过依据。

**失败按层定位**：原生成功而 Adapter 失败，回到 MindSpore 兼容入口；原生也失败，先排查版本、输入约束、PyBoost 和 CANN/OPP，再决定是否需要底层算子同事配合；只有 HP 侧异常时再查调用分支、布局与梯度处理。若两路实际都未命中，登记为接口覆盖缺口，不宣称整网被阻塞。
