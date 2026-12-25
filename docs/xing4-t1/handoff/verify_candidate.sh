#!/usr/bin/env bash
# Run once from a private, staged candidate, not the historical package.
set -eo pipefail
umask 077
cd "$(dirname "$0")/.."
root=$PWD
test -s manifests/artifacts.sha256
bash scripts/t1.sh check > /dev/null
work=$(mktemp -d "$root/runs/verify.XXXXXXXX")
echo "EVIDENCE=$work"
(
    unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE RANK DEVICE_ID RANK_ID
    export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    source "${T1_CANN:-/usr/local/Ascend/cann-9.2.0}/set_env.sh"
    cd "$work"
    vendor="$root/assets/opp/vendors/customize_transformer"
    export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export PYTHONPATH="$root:$root/assets/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
    export MS_OP_PLUGIN_PATH="$root/packages/libms_op_plugin.so" MS_OPTIMIZE_OP_IMPL=0
    export LD_LIBRARY_PATH="${T1_TORCH_LIB:-/opt/miniconda3/envs/lsx/lib/python3.11/site-packages/torch/lib}:$root/mindspore/lib:$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    export TMPDIR="$work" XDG_CACHE_HOME="$work/cache"
    "$root/assets/envs/A/bin/python" -Bu - "$root" <<'PY'
import importlib
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
import mindspore as ms
print(ms.__version__, ms.__file__)
assert Path(ms.__file__).resolve().is_relative_to(root / "mindspore")
adapter = importlib.import_module("mindspore.msadapter")
print(adapter.__file__)
assert Path(adapter.__file__).resolve().is_relative_to(root)
assert ms._op_plugin.is_enabled()
assert importlib.import_module("msadapter.configs").HAS_OP_PLUGIN
plugin = os.path.realpath(os.environ["MS_OP_PLUGIN_PATH"])
assert plugin in Path("/proc/self/maps").read_text()
count = ms._op_plugin._handle.GetRegisteredOpCount()
assert count > 0
print("PLUGIN_OK", plugin, count)
import torch
import hyper_parallel as hp
print(torch.__file__, hp.__file__)
assert Path(hp.__file__).resolve().parents[1] == root
importlib.import_module("hyper_parallel.trainer.text_trainer")
print("IMPORT_OK")
PY
) 2>&1 | tee "$work/import.log"
for route in r1 A; do
    if [[ $route == A ]]; then
        # Allow NPU resources to drain; never retry a failed training run.
        deadline=$((SECONDS + 120))
        until python3 -B scripts/idle.py 0,1,2,3,4,5,6,7; do
            rc=$?
            if (( rc != 75 || SECONDS >= deadline )); then
                echo "Route 2 preflight failed ($rc); keep route 1: $work/r1.log" >&2
                exit "$rc"
            fi
            echo "Waiting for all eight devices before route 2..." >&2
            sleep 5
        done
    fi
    bash scripts/t1.sh "$route-acc" | tee "$work/$route.log"
done
r1=$(sed -n 's/^RESULT=//p' "$work/r1.log")
r2=$(sed -n 's/^RESULT=//p' "$work/A.log")
python3 -B scripts/compare.py acc "$r1" "$r2" | tee "$work/precision.log"
