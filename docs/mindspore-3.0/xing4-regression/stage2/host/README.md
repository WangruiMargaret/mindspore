# BASE06 · 四层 Host EP1 八卡复验

[总台账](../../README.md) · [Issue #1101](https://github.com/mindspore-ai/mindspore/issues/1101) · [PR #1102](https://github.com/mindspore-ai/mindspore/pull/1102)

使用 8ab5a7c 构建的 MindSpore 和 CPU 插件，撤除临时规避。four-layer-host/ep1 在确定性、Mesh 条件下完成 PTA 和 MS 各 30 步。以下结果覆盖连续训练，待补第 5 步存档恢复和独立计时。

|检查项|对比结果|
|---|---|
|输入、拓扑、优化器位级记录|各 240/240 一致|
|主损失、MTP 损失、路由辅助损失、梯度范数和学习率|各 240/240 一致，最大绝对差为 0|
|梯度分片|31,440 对一致，另有 480 对双方均无梯度|
|更新后权重分片|31,920 对一致|
|CPU 表行梯度与更新权重|各 480 对一致|

[逐项计数](result87.json) · [PTA 逐卡数据](pt-steps.csv) · [MS 逐卡数据](ms-steps.csv)

[原生采样对照](native-checks.json) 中，实际使用的 4096 × 256 分块 12/12 一致。全部 84 组有 67 组一致，小形状标准差 0.02 时出现约 3.73 × 10⁻⁹ 的最大绝对差。该差异单列 S2-04c，未随整网通过关闭。
