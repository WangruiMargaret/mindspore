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
"""Run isolated T1 API checks. A successful lookup does not imply a working kernel."""

import importlib
from pathlib import Path
import sys

if "--r1" in sys.argv:
    import torch_npu  # noqa: F401
else:
    import mindspore.msadapter  # noqa: F401
import torch


def check(label, probe):
    """Keep independent findings visible even if an earlier check failed."""
    try:
        print(label, "OK", probe())
        return True
    except Exception as exc:  # pylint: disable=broad-exception-caught
        print(label, type(exc).__name__, str(exc)[:220])
        return False


def new_empty(split):
    """Exercise the two HP shape conventions without real data."""
    tensor = torch.empty((1, 4, 8), device="meta")
    shape = (*tensor.shape[:2], 0, tensor.shape[-1])
    out = tensor.new_empty(*shape) if split else tensor.new_empty(shape)
    assert out.is_meta and tuple(out.shape) == shape
    return shape


def empty_context():
    """Check HP context entry and restoration without constructing parameters."""
    hp = importlib.import_module("hyper_parallel")
    with hp.init_empty_weights():
        assert not torch.utils.deterministic.fill_uninitialized_memory
    return torch.utils.deterministic.fill_uninitialized_memory


def main() -> None:
    """Run the same probes for R1 or the isolated A/B runtime."""
    root = sys.base_prefix if "--r1" in sys.argv else sys.prefix
    if not Path(torch.__file__).resolve().is_relative_to(Path(root).resolve()):
        raise RuntimeError("unexpected torch provider")
    print("provider", torch.__file__, torch.__version__)
    tests = {
        "stride": lambda: importlib.import_module("torch._prims_common").make_contiguous_strides_for((2, 3)),
        "register_pg": lambda: getattr(importlib.import_module("torch.distributed.distributed_c10d"),
                                       "_register_process_group").__name__,
        "deterministic": lambda: torch.utils.deterministic.fill_uninitialized_memory,
        "promote_types": lambda: torch.promote_types(torch.float32, torch.bfloat16),
        "BF16": lambda: torch.npu.matmul.allow_bf16_reduced_precision_reduction,
        "split": lambda: new_empty(True),
        "tuple": lambda: new_empty(False),
        "hp_empty": empty_context,
    }
    for name in ("_foreach_copy_", "_foreach_mul_", "_foreach_norm", "_foreach_add", "_foreach_add_"):
        tests[name] = lambda op=name: getattr(torch, op).__name__
    checks = [check(label, probe) for label, probe in tests.items()]
    print("completed", sum(checks), "/", len(checks))
    sys.exit(int(not all(checks)))


if __name__ == "__main__":
    main()
