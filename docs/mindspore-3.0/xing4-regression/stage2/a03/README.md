# CFG-A03 · AdamW 关闭路由偏置的联合并行续训

**目标**　对照 PTA 和 MSAdapter 各自的 BASE01，从第 5 步恢复到第 6 步。首步检查通过后，再分别从原存档恢复至第 30 步。B01、B02 尚待单项验证，本轮是提前诊断。

|项目|条件|
|---|---|
|启动来源|129/adamw-bias-off/joint，six-layer/adamw-bias-off/joint/config.yaml|
|硬件与通信|Ascend 950DT 单机八卡，CANN 9.2.1，确定性训练，AllGather 与 ReduceScatter 统一使用 Mesh|
|训练版本|MS 9ddab0ae2b60，PTA 2.7.1，归档 HP ff1a4ab0，Python 3.11。主线查询和归档实验分开记录|
|变量|TP2、CP2、EP2、序列并行、损失并行。dp_shard_size 与 edp_shard_size 从 8 变为 4。另启用六层选择性重计算|
|输入|种子 1234，GBS 8，微批 1，序列长度 4096。YAML 摘要 774f8a108edbad2723ff894c90fd249be14adab55774e71fcc20ff657a6c84a3|
|存档|129/adamw-bias-off/fsdp8。PTA、MS 各有八个非空 safetensors 分片、八份额外状态及元数据，每条路线检查了 4,062 个连续数据区间。此项仅检查结构|

## A03-01 · TP 汇总注意力头时找不到集合通信接口

**复现**　PTA 八个 rank 均在恢复后第 6 步的首次前向失败。稀疏注意力的辅助损失需要跨 TP 组收集教师注意力头，调用 `_gather_tp` 时找不到 `all_gather_single`。纯 FSDP8 的 TP 为 1，直接返回，不触发该路径。启动器退出码 1。尚无这一步的有效精度数据。

**最小接口检查**　在本次 PyTorch 2.7.1 环境运行。第一条检查输出 False、True，下一行复现 AttributeError。此例检查接口存在性，通信结果需用多进程验证。

```python
import torch.distributed._functional_collectives as fc

print(hasattr(fc, "all_gather_single"), hasattr(fc, "all_gather_tensor"))
getattr(fc, "all_gather_single")
```

**处理**　[HyperParallel 主线对应实现](https://github.com/mindspore-ai/hyper-parallel/blob/bbf2dee1493a2f099815260f0f328d1db8523fc5/hyper_parallel/components/modules/attention/deepseek_sparse_attention/deepseek_sparse_attention.py#L395) 已使用 `all_gather_tensor`。保留原张量连续化、维度、TP 进程组和 `wait_tensor`，仅在隔离副本中替换调用名。归档版本与当前运行环境的兼容问题单列，暂不重复提交主线 Issue 或 PR。

**小例实测**　用两个 CPU 进程和 Gloo，构造非连续输入，连续化后按维度 0、1、2 收集，与按 rank 顺序拼接的结果逐元素比较，均一致。第一次自动加载 NPU 后端时，断言完成但退出超时。关闭 CPU 小例的后端自动加载后复测，两个进程通过，退出码 0。此测试不代替八卡整网。

## A03-02 · MS 在恢复联合分片时报告设备不匹配

**复现**　同一份 A03 配方，MS 从本路线 FSDP8 第 5 步存档恢复，八个 rank 均在加载阶段报 `[Dispatch]The tensor device address type is 1. Need to call Tensor.to first`，未进入第 6 步前向。

**当前证据**　调用路径为 DCP 加载、文件读取、目标张量切片、读取 size 和 shape，最终到 CheckAutoH2D。异步执行时，报错位置可能晚于首个失败操作。先在隔离副本中逐条记录参数名、分片范围、源和目标的设备、类型、形状、步幅，并在复制后同步。

**缩小范围**　提取首个异常切片，用合成张量分别对照连续目标、非连续目标和显式同设备复制。比较原版与最新主线，确定属于框架还是调用方后再提单。不能直接将所有存档转到 NPU，也不能把该错误归因于通信超时。

## 验收与证据

1. 分别核对双路线加载后参数和优化器键、形状、类型及摘要。跨并行布局不直接比较同一 rank 的分片。
2. 每步 8 个逻辑样本，预期 32 条物理微批记录。按槽位拼接 CP 切片并核对 TP 副本，比较相同配置两路线首次可见层输出、5 项训练指标、梯度和更新权重。
3. 第 6～30 步共 25 步，每路线 200 个卡步。诊断采集不计性能，不将短跑计为整网通过。

## 运行记录

|日期|版本|结果|
|---|---|---|
|12-29|归档 PTA|已完成加载，进入首次前向，8/8 触发 A03-01。未完成第 6 步|
|12-29|归档 MS|8/8 在加载时出现 A03-02，尚未完成首次前向|
|12-29|隔离诊断|准备同一处 DSA 接口替换，MS 侧另加分片复制诊断。等待两侧结果|
