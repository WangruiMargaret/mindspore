# 待审02、待审03｜KDA 运行时接口修复方案建议

[先跑最小复现](kda-02-03.md) · [查看单卡脚本](kda_repro.sh)

两项都从 **MindSpore 仓内的适配层**入手，不先改 HP 模型、训练配置或现场安装的 `fla_npu`。02 已有可查的原生句柄来源；03 必须先查明底层能否返回真实格式。建议分开评审。下文是设计建议，不是已提交的修复。

## 开工前的版本对照

1. **基线**：在 T1 包用脚本保存两条异常。以下源码位置均相对 [MindSpore 集成提交 ae5fd115ac2](https://github.com/WangruiMargaret/mindspore/tree/ae5fd115ac2c9c63e1b8a87a2d6c68b87c711020)。`fla_npu` 位置相对转测包 `assets/envs/A/lib/python3.11/site-packages/`，不是 MindSpore 源码树。
2. **参照**：在独立路线 1 进程，用相同设备、形状和 dtype，先导入原版 `torch` 和 `torch_npu`，不导入 Adapter。按下方片段记录 API 形态，再对照路线 2。不要跨进程比较指针数值。
3. **主线**：本轮静态核查 [next_gen 快照 f24cb4e67757](https://github.com/mindspore-ai/mindspore/tree/f24cb4e677577509de9394d5244c5044c60da383) 的 `msadapter/cuda`、`msa_thirdparty/torch_npu` 和 Python `runtime`，未找到两个入口的直接定义。动态注册仍需在最新构建包验证。已有等效修复就补回归证据，不重复开发。

```python
# 路线 1：独占获准单卡，映射为逻辑 0；独立环境，不与路线 2 混装
import torch
import torch_npu

x = torch.tensor([1., 2.], device="npu:0")
s = torch.npu.current_stream()
print(type(s), type(s.npu_stream), int(s.npu_stream) == int(torch.npu.current_stream().npu_stream))
fmt = torch_npu.get_npu_format(x)
print(type(fmt), repr(fmt))
```

## stream

### 待审02：把正确的流句柄交给融合算子

**转测包实测**：同一单卡进程中，`int(ms.runtime.current_stream().stream_ptr())` 成功，而读取 `torch.npu.current_stream().npu_stream` 抛出 AttributeError。优先验证属性适配，不必先写新的取流实现。尚未验证切流、跨设备和 ctypes 下发。

**先读哪几处。** `fla_npu/ops/ascendc/_runtime.py:177–188` 先尝试 `torch.npu.current_stream(device_index)`，遇到签名不兼容时在设备上下文取无参版本，再读 `stream.npu_stream` 并转整数；第 458 行作为 `ctypes.c_void_p` 传给底层。

- `mindspore/python/mindspore/msadapter/__init__.py:193` 有 `npu = cuda`；`msadapter/cuda/__init__.py:13` 从 MindSpore 运行时引入流相关入口。另查 `msa_thirdparty/torch_npu/npu/utils.py`，其 `current_stream(device=None)` 直接调用 `ms.runtime.current_stream()`。实际进程应打印 `torch.npu.current_stream.__module__`，不要假定这两条路径串行执行。
- `mindspore/python/mindspore/runtime/stream.py` 定义返回的 Stream 类型；`mindspore/ccsrc/pybind_api/runtime/stream_py.cc:32` 已绑定 `stream_ptr`。
- `mindspore/ccsrc/pynative/utils/runtime/stream.cc:110` 的 `Stream::stream_ptr()` 用该对象的设备上下文和流 ID 找到真正的流指针，转为 `uintptr_t`。**编号是取句柄的索引，不能把编号直接传给算子。**

**推荐最小改法**：先在 Adapter 兼容层查找已有的 Stream 类型适配注册点。若能在不替换对象、不覆盖原生同名属性的条件下给实际返回类型暴露只读属性，则复用现有注册机制。属性语义如下，仅用于说明：

```python
@property
def npu_stream(self) -> int:
    return int(self.stream_ptr())
```

重点是 **self**：保存流 A 后切到 B，再读取 A 的属性必须仍指向 A。不要在属性内部重新取当前流，不缓存指针，不用 `id(stream)`、`stream_id` 或固定 0，不主动销毁句柄。若适配层只能全局打补丁或创建改变对象身份的代理，先与运行时维护者评审只读绑定的放置位置及非 Ascend 行为，避免污染纯 MindSpore。显式设备参数是否真正生效要单列核实，单卡不证明跨卡语义。

**历史线索**：12 月 1 日旧环境曾在 Ascend 预热后，仅在进程内为 ctypes 读取当前设备的 `stream_ptr()`，使 prepare 返回 13 个张量。这说明值得复用原生能力，不代表 T1 已修复或反向正确。不要把该绕过写入产品。

## format

### 待审03：查询设备实际存储格式

**先读哪几处。** `fla_npu/ops/ascendc/_runtime.py` 的 `acl_format` 通过 `sys.modules` 找已加载的 `torch_npu`，查询结果可能按名字映射或转为整数。若查询抛异常会被捕获，随后按维数推断。第 234 行附近若有 `acl_format_override` 则直接使用覆盖值，最终写入 `acl_create_tensor` 的描述符。**只看算子没有抛错，无法判断是否使用了真实格式。**

`mindspore/python/mindspore/msa_thirdparty/torch_npu/npu/_format.py:30–37` 的 `_apply_npu_format_patch()` 第一步就是读取已有的 `torch_npu.get_npu_format`，然后把返回值包装成 Format。因此不能只调用这个补丁，或只把枚举导出到 `torch_npu/__init__.py`。

**推荐按证据决定改动范围：**

1. 从 `msa_thirdparty/torch_npu/__init__.py` 核查导出、初始化顺序及已有绑定。若已有真实查询能力，只补适配与导出，按路线 1 对齐签名、返回类型和异常，避免重复注册或递归调用自身。
2. 若无可用入口，沿 Tensor → 设备地址 → Ascend 存储描述符走读，先确认哪里保存了**当前张量实际使用的格式**。若元数据存在但 Python 不可读，与运行时同事确认最小只读绑定，适配层只做格式映射和参数检查。不要为查询而搬运数据、转换格式或触发同步。
3. 若拿不到权威元数据，先交付缺口和影响样例，列为底层依赖；不要以固定 ND、rank、stride、contiguous 或 `memory_format` 猜测。对无存储、无设备地址和未知格式，先记录原版行为，再明确支持边界，不要默默伪造成功。

**历史线索**：12 月 1 日旧版 `_aclnn_ctypes.py` 的 `chunk_fwd_h` 曾因缺接口中断，诊断时绕开查询或临时使用 ND 才能继续。与当前包的 `_runtime.py` 回退不是同一实现。这里只能说明下游可能继续，不能证明布局或数值正确。

## 建议的用例与验收

| 场景 | 方法与判定 |
| --- | --- |
| 02 默认流与切换 | 读默认流 A、创建 B、切到 B、退出并异常退出。每次与**同进程同设备**原生句柄对照；进入 B 后仍能正确读取保存的 A，退出恢复 A。 |
| 02 真实调用 | 用现场 `current_stream_ptr(device)` 复核 ctypes 参数，在非默认流上执行有前后数据依赖的实际 KDA 小例，等待完成后比对结果。记录实际命中，不靠全局同步掩盖错流。 |
| 03 普通张量 | 双路线分别测试一维、三维、四维及视图，记录实际类型和值；取证查询成功、回退、显式覆盖三种分支，不要只看最终数字。 |
| 03 特殊格式 | 在设备支持时构造同形状不同存储格式的张量，用独立的真实元数据校验，并核对 ACL 描述符。ND=2、FRACTAL_NZ=29 是枚举示例，不是固定期望。设备不支持时记录未覆盖。 |
| 03 异常边界 | 非 Tensor、CPU、meta、未分配存储、未知格式分别对照原版，记录差异；不在 CPU 上执行原地算子。 |
| 共同回归 | 无诊断替换，固定输入、权重和 dtype 运行命中对应路径的 KDA 前反向，与路线 1 比较输出和关键梯度。注明适配、分支命中、差异和未测范围；整网仍须单独按 T1 标准验收。 |

**第一轮交付**：两条独立的复现记录、两条调用链、02 的流切换对照、03 的真实格式来源或缺失证据。建议先提交边界清楚的 02；03 若需新增底层能力，先拿证据评审。未跑真实 KDA 就标注“接口级验证”，不要写“整网已闭环”。
