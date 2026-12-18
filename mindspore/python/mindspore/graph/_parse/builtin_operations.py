# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""builtin_operations"""
from __future__ import absolute_import
import numpy as np
from mindspore.ops import functional as F
from mindspore.ops import composite as C
from mindspore.common.tensor import Tensor
import mindspore.common.dtype as mstype
from mindspore.common.dtype import _dtype_to_nptype, _get_py_obj_dtype
from mindspore._c_expression import TensorPy as CTensor, typing


def ScalarAdd(x, y):
    """Implement `scalar_add`."""
    return x + y


def ScalarMul(x, y):
    """Implement `scalar_mul`."""
    return x * y


def ScalarMod(x, y):
    """Implement `scalar_mul`."""
    return x % y


def ScalarSub(x, y):
    """Implement `scalar_sub`."""
    return x - y


def ScalarUsub(x):
    """Implement `scalar_usub`."""
    return -x


def TupleGetItem(x, index):
    """Implement `tuple_getitem`."""
    if isinstance(x, Tensor):
        x = x.asnumpy()
        y = x[index]
        return Tensor(y)

    if isinstance(x, dict):
        count = 0
        for value in x.values():
            if count == index:
                return value
            count = count + 1

    return x[index]


def scalar_gt(x, y):
    """Implement `scalar_gt`."""
    return x > y


def scalar_ne(x, y):
    """Implement `scalar_ne`."""
    return x != y


def scalar_eq(x, y):
    """Implement `scalar_eq`."""
    return x == y


def scalar_le(x, y):
    """Implement `scalar_le`."""
    return x <= y


def scalar_lt(x, y):
    """Implement `scalar_lt`."""
    return x < y


def identity(x):
    """Implement `identity`."""
    return x


def zeros_like_tensor(x):
    """Implement `zeros_like_tensor`."""
    x = x.asnumpy()
    value = Tensor(np.zeros(x.shape).astype(np.float32))
    return value


def OnesLike(x):
    """Implement `oneslike`."""
    if isinstance(x, (Tensor, CTensor)):
        x = x.asnumpy()
        value = Tensor(np.ones(x.shape).astype(x.dtype))
    else:
        value = Tensor(1.0)
    return value


def FillScalar(size, fill_value, dtype=None, device=None):
    """Implement `FillScalar` for the VM fallback path."""
    if isinstance(size, (Tensor, CTensor)):
        size = tuple(size.asnumpy().tolist())
    elif isinstance(size, (int, np.integer)):
        size = (int(size),)
    else:
        size = tuple(size)
    fill_value_dtype = None
    if isinstance(fill_value, (Tensor, CTensor)):
        fill_value_dtype = fill_value.dtype
        fill_value = fill_value.asnumpy().reshape(-1)[0].item()
    elif isinstance(fill_value, (list, tuple)):
        fill_value = fill_value[0]
        if isinstance(fill_value, (Tensor, CTensor)):
            fill_value_dtype = fill_value.dtype
            fill_value = fill_value.asnumpy().reshape(-1)[0].item()
    if dtype is None:
        if fill_value_dtype is not None:
            dtype = fill_value_dtype
        elif isinstance(fill_value, (bool, np.bool_)):
            dtype = mstype.bool_
        elif isinstance(fill_value, (int, np.integer)):
            dtype = mstype.int64
        elif isinstance(fill_value, (complex, np.complexfloating)):
            dtype = mstype.complex64
        else:
            dtype = mstype.float32
    elif isinstance(dtype, int):
        dtype = typing.type_id_to_type(dtype)

    device_name = None
    if isinstance(device, str):
        device_name = device.lower()
    elif isinstance(device, int):
        device_name = {0: "ascend", 1: "ascend", 2: "cpu", 3: "cpu", 4: "meta"}.get(device)
    if device_name == "meta":
        return Tensor(shape=size, dtype=dtype, device="meta")

    np_dtype = _dtype_to_nptype(dtype)
    value = Tensor(np.full(size, fill_value, dtype=np_dtype))
    if device_name == "ascend":
        value = value.to("Ascend")
    elif device_name == "cpu":
        value = value.to("CPU")
    return value


def _scalar_value(value):
    """Extract a Python scalar from a Tensor or sequence value."""
    if isinstance(value, (Tensor, CTensor)):
        return value.asnumpy().reshape(-1)[0].item()
    if isinstance(value, (list, tuple)):
        return _scalar_value(value[0])
    return value


def _resolve_creation_dtype(dtype, default_dtype):
    """Resolve a Python TypeId or default dtype into a MindSpore dtype."""
    if dtype is None:
        return default_dtype
    if isinstance(dtype, int):
        return typing.type_id_to_type(dtype)
    return dtype


def _resolve_creation_device(device):
    """Resolve a device enum or string into a canonical device name."""
    if isinstance(device, str):
        return device.lower()
    if isinstance(device, int):
        return {0: "ascend", 1: "ascend", 2: "cpu", 3: "cpu", 4: "meta"}.get(device)
    return None


def _make_creation_tensor(shape, dtype, device, builder):
    """Create a meta or real creation-op tensor from shape, dtype and device."""
    device_name = _resolve_creation_device(device)
    if device_name == "meta":
        return Tensor(shape=shape, dtype=dtype, device="meta")
    np_dtype = _dtype_to_nptype(dtype)
    value = Tensor(builder(shape, np_dtype))
    if device_name == "ascend":
        value = value.to("Ascend")
    elif device_name == "cpu":
        value = value.to("CPU")
    return value


def Arange(start, end, step, dtype=None, device=None):
    """Implement `Arange` for the VM fallback path."""
    start = _scalar_value(start)
    end = _scalar_value(end)
    step = _scalar_value(step)
    if dtype is None:
        if any(isinstance(v, (float, np.floating)) for v in (start, end, step)):
            dtype = mstype.float32
        else:
            dtype = mstype.int64
    else:
        dtype = _resolve_creation_dtype(dtype, mstype.int64)
    if step == 0:
        raise ValueError("For 'Arange', step must not be zero.")
    if (step > 0 and start > end) or (step < 0 and start < end):
        raise ValueError("For 'Arange', step and range bounds are inconsistent.")
    shape = (max(0, int(np.ceil((end - start) / step))),)
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.arange(start, end, step, dtype=np_dtype))


def LinSpaceExt(start, end, steps, dtype=None, device=None):
    """Implement `LinSpaceExt` for the VM fallback path."""
    start = _scalar_value(start)
    end = _scalar_value(end)
    steps = int(_scalar_value(steps))
    if steps < 0:
        raise ValueError("For 'LinSpaceExt', the steps must be non-negative.")
    dtype = _resolve_creation_dtype(dtype, mstype.float32)
    shape = (steps,)
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.linspace(start, end, steps, dtype=np_dtype))


def Eye(n, m, dtype=None, device=None):
    """Implement `Eye` for the VM fallback path."""
    n = int(_scalar_value(n))
    m = n if m is None else int(_scalar_value(m))
    if n < 0 or m < 0:
        raise ValueError("For 'Eye', n and m must be non-negative.")
    dtype = _resolve_creation_dtype(dtype, mstype.float32)
    shape = (n, m)
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.eye(n, m, dtype=np_dtype))


def RandpermExt(n, generator=None, dtype=None, device=None, pin_memory=False):
    """Implement `RandpermExt` for the VM fallback path."""
    if generator is not None or pin_memory:
        raise NotImplementedError("The VM fallback does not support explicit generators or pinned randperm storage.")
    n = int(_scalar_value(n))
    if n < 0:
        raise ValueError("For 'RandpermExt', the input 'n' must be >= 0.")
    dtype = _resolve_creation_dtype(dtype, mstype.int64)
    shape = (n,)
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.random.permutation(n).astype(np_dtype))


def FullLike(input_tensor, fill_value, dtype=None, device=None):
    """Implement `FullLike` for the VM fallback path."""
    fill_value = _scalar_value(fill_value)
    shape = tuple(input_tensor.shape)
    default_dtype = input_tensor.dtype if hasattr(input_tensor, "dtype") else mstype.float32
    dtype = _resolve_creation_dtype(dtype, default_dtype)
    if device is None and getattr(input_tensor, "is_meta", False):
        device = "meta"
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.full(shape, fill_value, dtype=np_dtype))


def OnesLikeExt(input_tensor, dtype=None, device=None):
    """Implement `OnesLikeExt` for the VM fallback path."""
    shape = tuple(input_tensor.shape)
    default_dtype = input_tensor.dtype if hasattr(input_tensor, "dtype") else mstype.float32
    dtype = _resolve_creation_dtype(dtype, default_dtype)
    if device is None and getattr(input_tensor, "is_meta", False):
        device = "meta"
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.ones(shape, dtype=np_dtype))


def ZerosLikeExt(input_tensor, dtype=None, device=None):
    """Implement `ZerosLikeExt` for the VM fallback path."""
    shape = tuple(input_tensor.shape)
    default_dtype = input_tensor.dtype if hasattr(input_tensor, "dtype") else mstype.float32
    dtype = _resolve_creation_dtype(dtype, default_dtype)
    if device is None and getattr(input_tensor, "is_meta", False):
        device = "meta"
    return _make_creation_tensor(shape, dtype, device,
                                 lambda _, np_dtype: np.zeros(shape, dtype=np_dtype))


def Switch(c, x, y):
    """Implement `switch`."""
    return x if c else y


def list_getitem(data, item):
    """Implement `list_getitem`."""
    return data[item]


def bool_not(x):
    """Implement `bool_not`."""
    return not x


def bool_and(x, y):
    """Implement `bool_and`."""
    return x and y


def bool_or(x, y):
    """Implement `bool_or`."""
    return x or y


def make_list(*xs):
    """Implement `make_list`."""
    return list(xs)


def list_len(x):
    """Implement `list_len`."""
    return len(x)


def Depend(value, expr):
    """Implement `Depend`."""
    return value


def UpdateState(monad, *exprs):
    """Implement `UpdateState`."""
    return monad


def Load(value, u=None):
    """Implement `Load`."""
    return value


def scalar_cast(x, t):
    """Implement scalar_cast."""
    np_type = _dtype_to_nptype(t)  # pylint:disable=protected-access
    value = np_type(x)
    cast_value = np.ndarray.item(value)
    return cast_value


def typeof(x):
    """Implement typeof."""
    return _get_py_obj_dtype(x)  # pylint:disable=protected-access


def tuple_to_array(x):
    """Implement `tuple_to_array`."""
    return Tensor(np.array(x))


def StopGradient(x):
    """Implement `StopGradient`."""
    return x


def TensorShape(x):
    """Implement `TensorShape`."""
    return Tensor(F.shape(x))


def DynamicBroadcastGradientArgs(x, y):
    """Implement `DynamicBroadcastGradientArgs`."""
    return -1, -1


def StridedSlice(x, begin, end, stride):
    """Implement `StridedSlice`."""
    if isinstance(x, Tensor):
        x = x.asnumpy()
        ret = x
        for i in range(len(x)):
            ret[i:] = x[begin[i], end[i], stride[i]]
        return Tensor(ret)
    ret = x
    for i in range(len(x)):
        ret[i:] = x[begin[i], end[i], stride[i]]
    return ret


hyper_map = C.HyperMap()


def mixed_precision_cast(dst_type, x):
    """Implement `mixed_precision_cast`."""

    def cast_inner(data):
        if isinstance(data, Tensor) and data.dtype in (mstype.float32, mstype.float16,
                                                       mstype.float64, mstype.bfloat16):
            return F.cast(data, dst_type)
        return data

    return hyper_map(cast_inner, x)
