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
"""Check a fixed API inventory against Python sources or a separately installed wheel."""

import argparse
import ast
import csv
import importlib
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from openpyxl import load_workbook

INVENTORY = Path(__file__).with_name("MindSpore_3.0_API日落测试清单.xlsx")
CONFIG = {"mindspore.dataset.config": "mindspore.dataset.core.config"}
PROVIDERS = {
    "mindspore": ["common", "tools"],
    "mindspore.ops": ["ops.operations", "ops.function", "ops.functional", "ops.communication", "ops.composite"],
    "mindspore.dataset": ["dataset.engine"],
    "mindspore.nn": ["nn.layer", "nn.layer.basic", "nn.optim", "nn.loss", "nn.wrap"],
}


def _entries(book):
    seen = set()
    for sheet in ("全量对照", "补充入口"):
        rows = book[sheet].iter_rows(values_only=True)
        header = next(rows)
        for values in rows:
            row = dict(zip(header, values))
            api = row["API 全名"]
            if not api or not re.fullmatch(r"mindspore(\.[A-Za-z_]\w*)+", api) or api in seen:
                raise ValueError(f"重复或非法路径: {api}")
            seen.add(api)
            yield row["编号"], api, row["检查目标"], row["PR"]


@lru_cache(maxsize=None)
def _bindings(file):
    names, exports, removed, groups = {}, {}, set(), {}
    tree = ast.parse(file.read_text(encoding="utf-8-sig"))
    for stmt in tree.body:
        if isinstance(stmt, (ast.ImportFrom, ast.Import)):
            for alias in stmt.names:
                names[alias.asname or alias.name] = stmt.lineno
        elif isinstance(stmt, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            names[stmt.name] = stmt.lineno
        elif isinstance(stmt, ast.Assign):
            for dest in stmt.targets:
                if isinstance(dest, ast.Name):
                    names[dest.id] = stmt.lineno
                    groups[dest.id] = stmt.value
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Name) and call.func.id == "_remove_exports":
                arg = call.args[1]
                if isinstance(arg, ast.Name):
                    arg = groups[arg.id]
                removed.update(ast.literal_eval(arg))
        if isinstance(stmt, (ast.Expr, ast.Assign, ast.AugAssign)) and ast.unparse(stmt).startswith("__all__"):
            for node in ast.walk(stmt):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    exports[node.value] = stmt.lineno
    return names, exports, removed


def _module(root, path):
    base = root.joinpath(*path.split("."))
    return base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py"


def _static(root, api):
    parent, name = api.rsplit(".", 1)
    path = _module(root, CONFIG.get(parent, parent))
    if _module(root, api).is_file():
        return "模块存在", str(_module(root, api).relative_to(root).as_posix())
    if parent == "mindspore.Tensor":
        path = root / "mindspore/common/tensor.py"
        if re.search(rf"def\s+{name}\s*\(", path.read_text(encoding="utf8")):
            return "命中方法", "mindspore/common/tensor.py"
        return "未见显式方法", "mindspore/common/tensor.py"
    if not path.is_file():
        if parent.split(".")[-1][0].isupper():
            return "类成员需实测", parent
        return "未见父模块文件", parent
    source = path.relative_to(root).as_posix()
    names, exports, removed = _bindings(path)
    if name in removed:
        return "显式撤销", source
    if name in names or name in exports:
        return "发现入口线索", f"{source}:{names.get(name) or exports[name]}"
    for provider in PROVIDERS.get(parent, []):
        src = _module(root, "mindspore." + provider)
        if src.is_file():
            bindings, public, hidden = _bindings(src)
            if provider == "ops.function" and name in bindings and name not in hidden:
                return "发现导入线索", f"{src.relative_to(root).as_posix()}:{bindings[name]}"
            if name in public and name not in hidden:
                return "发现重导出线索", f"{src.relative_to(root).as_posix()}:{public[name]}"
    return "未见显式入口", source

def _probe(package, api, target):
    obj = package
    parts = api.split(".")
    for i, name in enumerate(parts[1:], 1):
        leaf = i == len(parts) - 1
        full_name = ".".join(parts[:i + 1])
        declared = name in getattr(obj, "__all__", ())
        try:
            child = getattr(obj, name)
        except AttributeError:
            child = None
            if isinstance(obj, ModuleType) and hasattr(obj, "__path__"):
                try:
                    child = importlib.import_module(full_name)
                except ModuleNotFoundError as exc:
                    if exc.name != full_name:
                        raise
            if child is None:
                if declared:
                    return "异常", f"声明未绑定: {full_name}"
                if target == "应移除" and (leaf or full_name in REMOVED_PACKAGES):
                    return "符合", f"不可访问: {full_name}"
                if target == "应移除":
                    return "阻塞", f"父入口异常: {full_name}"
                return "复核" if target == "观察" else "异常", f"未找到: {full_name}"
        if child is None:
            return "异常", f"入口绑定为 None: {full_name}"
        if leaf and target == "仅显式导入" and declared:
            return "异常", "不应出现在 __all__"
        obj = child
    return ("异常" if target == "应移除" else "可访问"), f"可访问，__all__ 声明: {declared}"


REMOVED_PACKAGES = {
    "mindspore.numpy", "mindspore.scipy", "mindspore.boost", "mindspore.dataset.audio",
    "mindspore.dataset.text", "mindspore.nn.probability", "mindspore.experimental.optim.lr_scheduler",
    "mindspore.hal.contiguous_tensors_handle", "mindspore.nn.dynamic_lr", "mindspore.experimental.map_parameter",
}


def main() -> int:
    """Write CSV evidence. Source hints never count as wheel acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="MindSpore repository root")
    mode.add_argument("--runtime", action="store_true", help="Check the installed wheel")
    args = parser.parse_args()
    root = args.source / "mindspore/python" if args.source else None
    if root and not (root / "mindspore/__init__.py").is_file():
        parser.error("找不到源码，请指定 MindSpore 仓库根目录")
    book = load_workbook(args.inventory, read_only=True, data_only=True)
    try:
        entries = list(_entries(book))
    finally:
        book.close()
    if not entries:
        parser.error("清单为空")
    if args.runtime:
        package = importlib.import_module("mindspore")
        version = f"{package.__version__} {package.__file__}"
        print(version)
    else:
        version = "源码静态扫描"
    counts = Counter()
    with args.out.open("x", newline="", encoding="utf-8-sig") as fp:
        writer = csv.writer(fp)
        writer.writerow(["编号", "API 全名", "检查目标", "PR", "结果", "证据", "环境"])
        for key, api, goal, pr in entries:
            if args.runtime:
                try:
                    result, evidence = _probe(package, api, goal)
                except (ImportError, RuntimeError, OSError, ValueError, TypeError, AttributeError) as exc:
                    result, evidence = "阻塞", f"{type(exc).__name__}: {exc}"
            else:
                result, evidence = _static(root, api)
            writer.writerow([key, api, goal, pr, result, evidence, version])
            counts[result] += 1
    print(dict(counts))
    return int(bool(counts["异常"] or counts["阻塞"] or counts["复核"]))


if __name__ == "__main__":
    sys.exit(main())
