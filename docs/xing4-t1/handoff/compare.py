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
"""Compare two independent T1 runs. Missing evidence is a failure."""
import argparse
import hashlib
import json
import math
import statistics
import struct
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise SystemExit(f"FAIL: {detail}")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    check(path.stat().st_size > 0, path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.digest()


def accuracy(a, b):
    for rank in range(8):
        for root in (a, b):
            path = root / f"rank{rank}-finished.json"
            check(read(path) == {"micro": 6, "steps": 3}, path)
        for name in ["init"] + [f"input{i}" for i in range(1, 7)]:
            path = f"rank{rank}-{name}.json"
            check(read(a/path) and read(a/path) == read(b/path), path)
    for layer in range(24):
        path = f"first-model.layers.{layer}.bin"
        check(digest(a/path) == digest(b/path), path)
    for step in range(1, 4):
        for rank in range(8):
            path = f"rank{rank}-bits{step}.json"
            x, y = read(a/path), read(b/path)
            for k, fmt, dtype, endian in [("loss", ">d", "python_float64", "big"),
                                           ("grad_norm", "<f", "float32", "little")]:
                check(x[k] == y[k] and x[k][:3] == [dtype, [], endian], (path, k, x[k], y[k]))
                value = struct.unpack(fmt, bytes.fromhex(x[k][-1]))[0]
                check(math.isfinite(value), (path, k))
                print(step, rank, k, value, x[k][-1])
            for kind in ("grad", "weight"):
                name = f"rank{rank}-{kind}{step}.json"
                check(read(a/name) and read(a/name) == read(b/name), name)
    print("PASS init 8, input 48, layers 24, grad/weight/loss/grad_norm 24 each")


def timing(root, route):
    rows = []
    for i in range(8):
        p = root/f"rank{i}-perf.json"
        x = read(p)
        check((x["rank"], x["route"], x["warm"], x["steps"]) == (i, route, 10, 30), p)
        check(len(x["ns"]) == 40 and all(isinstance(t, int) and t > 0 for t in x["ns"]), p)
        rows.append(x["ns"][10:])
    times = [max(t)/1e6 for t in zip(*rows)]
    avg = statistics.mean(times)
    print(route, "ms mean/median/P95, tokens/s:", avg, statistics.median(times),
          statistics.quantiles(times, n=100, method="inclusive")[94], 65536000/avg)
    return avg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["acc", "perf"])
    parser.add_argument("r1", type=Path)
    parser.add_argument("r2", type=Path)
    args = parser.parse_args()
    check(not args.r1.samefile(args.r2), "same directory")
    for folder in (args.r1, args.r2):
        check((folder/"run.exit").read_text().strip() == "0", folder)
    check(digest(args.r1/"inputs.sha") == digest(args.r2/"inputs.sha"), "input manifests")
    if args.mode == "acc":
        accuracy(args.r1, args.r2)
    else:
        print("relative throughput %", 100*timing(args.r1, "r1")/timing(args.r2, "A"))
