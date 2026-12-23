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
"""Single Ascend card: check real HP copy helpers, not a collective or checkpoint save."""

import os
from pathlib import Path
import sys

import mindspore as ms
import mindspore.msadapter as msa
import torch
from frontend import load_one

if "--stride" in sys.argv:
    load_one("msadapter._prims_common", Path(sys.argv[sys.argv.index("--stride") + 1]))

from hyper_parallel.core.distributed_checkpoint.broadcast import copy_each
from hyper_parallel.core.fully_shard.param_group import all_gather_copy_in


def copy_pairs(destinations, sources):
    """Diagnostic substitute for these two same-device, equal-length calls only."""
    for dst, src in zip(destinations, sources, strict=True):
        dst.copy_(src)


def main() -> None:
    """Check the fused buffer and the two independent destinations."""
    if len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")) != 1:
        raise RuntimeError("Expected one idle card")
    ms.set_device("Ascend", 0)
    ms.set_context(pynative_synchronize=True)
    mode = sys.argv[1]
    if mode == "pairs":
        msa._foreach_copy_ = copy_pairs
    elif mode == "mint":
        msa._foreach_copy_ = ms.mint._foreach_copy_
    elif mode != "plain":
        raise ValueError(mode)
    src = [torch.tensor([1., 2.], device="npu"), torch.tensor([3.], device="npu")]
    buf = torch.zeros(6, device="npu")
    print("start", mode, buf.device, "mint", hasattr(ms.mint, "_foreach_copy_"))
    if buf.device.type not in ("npu", "Ascend"):
        raise RuntimeError("Expected NPU buffer")
    try:
        all_gather_copy_in(src, buf, [2, 1], 3, 1)
        print("gather", buf.tolist())
        assert buf.tolist() == [0., 0., 0., 1., 2., 3.]
    except AttributeError as exc:
        print("gather error", exc)
    dest = [torch.zeros(2, device="npu"), torch.zeros(1, device="npu")]
    copy_each(dest, src)
    print("broadcast", [d.tolist() for d in dest])
    assert [d.tolist() for d in dest] == [[1., 2.], [3.]]
    assert buf.tolist() == [0., 0., 0., 1., 2., 3.]
    print("PASS", mode)


if __name__ == "__main__":
    main()
