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

"""Compare a completed three-step T1 A run against a fresh route 1 run."""
import json
import math
from pathlib import Path
import sys


def compare(reference, candidate):
    """Reject missing ranks or data, and distinguish control mismatch from output differences."""
    for root in (reference, candidate):
        assert (root / "run.exit").read_text().strip() == "0", root
    for name in ("inputs.sha", "night_worker.py"):
        assert (reference / name).read_bytes() == (candidate / name).read_bytes(), name

    def pair(label):
        return [json.loads((root / f"rank{rank}-{label}.json").read_text()) for root in (reference, candidate)]

    counts = {}
    for rank in range(8):
        finished, other = pair("finished")
        assert finished == other and finished["steps"] == 3 and finished["micro"] >= 3
        for label in ["init"] + [f"input{i+1}" for i in range(finished["micro"])]:
            left, right = pair(label)
            assert left and left == right and all(left.values()), (rank, label, "not comparable")
    print("All eight initial states and every input match")
    for step in range(1, 4):
        for rank in range(8):
            left, right = pair(f"metric{step}")
            for k in ("loss", "grad_norm"):
                assert math.isfinite(left[k]) and math.isfinite(right[k])
                print(step, rank, k, left[k], right[k], "abs_diff", abs(left[k] - right[k]))
                counts[k] = counts.get(k, 0) + int(left[k] != right[k])
            for kind in ("grad", "weight"):
                left, right = pair(f"{kind}{step}")
                assert left.keys() == right.keys() and any(left.values()) and any(right.values()), (rank, kind)
                missing = [k for k in left if left[k] is None or right[k] is None]
                diff = [k for k in left if left[k] != right[k]]
                print(step, rank, kind, len(left), "missing", len(missing), "different", len(diff), diff[:3])
                counts[kind] = counts.get(kind, 0) + len(set(diff + missing))
    print("Mismatch or incomplete", counts)
    if any(counts.values()):
        sys.exit("Not bitwise verified: inspect affected tensors; hashes alone cannot measure numeric error.")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
