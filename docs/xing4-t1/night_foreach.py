# Copyright 2026 Huawei Technologies Co., Ltd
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

"""Separate Adapter availability from native foreach arithmetic on one free Ascend device."""
import importlib
import json
import os
import sys


def main():
    """Check identical gradient lists, including an offset view into a communication buffer."""
    route = sys.argv[1]
    assert len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")) == 1
    if route == "r1":
        importlib.import_module("torch_npu")
        torch = importlib.import_module("torch")
        torch.npu.set_device(0)
        backend = torch
    else:
        ms = importlib.import_module("mindspore")
        ms.set_device("Ascend", 0)
        importlib.import_module("mindspore.msadapter")
        torch = importlib.import_module("torch")
        backend = torch if route == "A" else ms.mint
    print("providers", torch.__file__, backend.__file__)
    values = [[3., -4.], [1.25]]
    gradients = [torch.tensor(v, device="npu", dtype=torch.float32) for v in values]
    buffer = torch.zeros(6, device="npu", dtype=torch.float32)
    print("devices", [(str(t.device), t.device.type) for t in gradients + [buffer]])
    if any(t.device.type == "cpu" for t in gradients):
        print("DIAGNOSTIC: explicit transfer to NPU before arithmetic")
        gradients = [t.to("npu:0") for t in gradients]
        print("after transfer", [str(t.device) for t in gradients])
    assert all(t.device.type.lower() in ("npu", "ascend") for t in gradients + [buffer])
    views = [buffer[3:5], buffer[5:]]
    result = {}
    for name, args in (("_foreach_copy_", (views, gradients)), ("_foreach_norm", (gradients, 2.0)),
                       ("_foreach_mul_", (gradients, 0.5)), ("_foreach_add", (gradients, gradients)),
                       ("_foreach_add_", (gradients, gradients))):
        try:
            out = getattr(backend, name)(*args)
            tensors = [buffer] if name == "_foreach_copy_" else gradients if name.endswith("_") else out
            result[name] = [t.tolist() for t in tensors]
        except (AttributeError, RuntimeError, TypeError, NotImplementedError, ValueError) as exc:
            print(name, type(exc).__name__, str(exc)[:160])
    print("RESULT", route, json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
