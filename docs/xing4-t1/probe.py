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
"""Exercise the installed T1 frontend without allocating a model or initializing a process group."""

import importlib
import os
from pathlib import Path
import sys

import mindspore
import mindspore.msadapter
import torch


def main() -> None:
    """Report import boundaries separately from hardware and numerical tests."""
    prefix = Path(sys.prefix).resolve()
    for module in (mindspore, mindspore.msadapter, torch):
        print(module.__name__, module.__file__)
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            raise RuntimeError("Unexpected external runtime")
    mode = sys.argv[1]
    if mode == "api":
        for name in ("promote_types", "set_vital", "as_strided", "_foreach_copy_", "_foreach_add",
                     "_foreach_norm", "_foreach_mul_", "use_deterministic_algorithms"):
            print(name, callable(getattr(torch, name, None)))
        for package in ("torch_npu", "cann_ops_transformer", "cann_ops_transformer_cmhc", "fla_npu"):
            print(package, importlib.util.find_spec(package))
        return
    hp = importlib.import_module("hyper_parallel")
    expected = Path(os.environ["T1_ASSETS"]) / "src" / "hp-2859effd62cf"
    if Path(hp.__file__).resolve().parents[1] != expected.resolve():
        raise RuntimeError("Unexpected HP origin")
    print("HP", hp.__file__)
    if mode == "model":
        importlib.import_module("hyper_parallel.models.xing4.modeling_xing4")
    elif mode == "trainer":
        parser = importlib.import_module("hyper_parallel.trainer.config.parser")
        importlib.import_module("hyper_parallel.trainer.text_trainer")
        cfg = parser.parse_training_args(["t1-full-wiki-3steps.yaml"])
        print("configured steps", cfg.training.train_iters)
    print("PASS", mode)


if __name__ == "__main__":
    main()
