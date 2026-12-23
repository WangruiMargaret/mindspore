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
"""Isolate T1 trainer dependencies in a fresh process, without starting distributed training."""

import argparse
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys

import mindspore.msadapter as msa
import yaml


class DeferredCompiler(importlib.machinery.SourceFileLoader):
    """Move only the inactive compiler import for this diagnostic process."""

    def get_code(self, fullname):
        source = self.get_source(fullname)
        old = "from hyper_parallel.compile.compiler import GraphCompiler"
        target = "        self.graph_compiler = GraphCompiler("
        if source.count(old) != 1 or source.count(target) != 1:
            raise RuntimeError("Unexpected HP source; recheck before running control")
        updated = source.replace(old, "").replace(target, "        " + old + "\n" + target)
        return compile(updated, self.path, "exec")


class TrainerFinder(importlib.abc.MetaPathFinder):
    """Intercept only the pinned HP base trainer."""

    def find_spec(self, fullname, path, target=None):
        if fullname != "hyper_parallel.trainer.base":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        spec.loader = DeferredCompiler(fullname, spec.origin)
        return spec


def load_one(name: str, path: Path) -> None:
    """Load only the named dependency, never the full candidate package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def main() -> None:
    """Parse the full recipe and exercise the initialization context, not training."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["plain", "stride", "defer", "defer-fill"])
    parser.add_argument("--candidate", type=Path, help="B source checkout, only for stride/defer-fill")
    args = parser.parse_args()
    if not Path(msa.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Unexpected Adapter path")
    if args.mode in ("stride", "defer-fill"):
        if not args.candidate:
            parser.error("candidate checkout required")
        root = args.candidate.resolve() / "mindspore/python/mindspore/msadapter"
        if args.mode == "stride":
            load_one("msadapter._prims_common", root / "_prims_common.py")
        else:
            load_one("msadapter.utils.deterministic", root / "utils/deterministic.py")
    if args.mode.startswith("defer"):
        sys.meta_path.insert(0, TrainerFinder())
    config_file = "t1-full-wiki-3steps.yaml"
    parser_module = importlib.import_module("hyper_parallel.trainer.config.parser")
    importlib.import_module("hyper_parallel.trainer.text_trainer")
    cfg = parser_module.parse_training_args([config_file])
    if cfg.compile.selects_graph_compiler():
        raise RuntimeError("Unexpected compiler selection")
    print("steps", cfg.training.train_iters, "global batch", cfg.training.global_batch_size)
    family = importlib.import_module("hyper_parallel.models.xing4.modeling_xing4")
    with open(config_file, encoding="utf-8") as stream:
        spec = yaml.safe_load(stream)["model"]
    conf = family.create_config(family.load_xing4_config(spec["config_path"], spec["config"], None))
    print("MODEL", type(conf).__name__, conf.num_hidden_layers)
    auto = importlib.import_module("hyper_parallel.models._transformers.auto_model")
    with auto._model_init_context(True):  # pylint: disable=protected-access
        print("INIT OK")


if __name__ == "__main__":
    main()
