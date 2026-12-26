#!/usr/bin/env bash
# Run in an authorized, unpacked T1 kit. No training, patching or global installs.
set -eo pipefail
umask 077
if [[ $# -ne 2 || ! $2 =~ ^[0-7]$ ]]; then
    echo 'Usage: bash kda_repro.sh /path/to/t1-ready physical_card_0_to_7' >&2
    exit 64
fi
D=$(cd -- "$1" && pwd -P)
card=$2
: "${T1_LOCK:?Set T1_LOCK to the existing shared site lock}"
: "${T1_TORCH_LIB:?Set T1_TORCH_LIB to the matching torch/lib directory}"
[[ $T1_LOCK = /* && -f $T1_LOCK && $T1_TORCH_LIB = /* && -d $T1_TORCH_LIB &&
   -f $D/scripts/idle.py && -x $D/assets/envs/A/bin/python &&
   -f $D/packages/libms_op_plugin.so && -d $D/runs ]] || {
    echo 'Check the shared lock, library path and T1 kit first.' >&2
    exit 64
}
unset PYTHONHOME PYTHONPATH RANK RANK_ID RANK_SIZE LOCAL_RANK LOCAL_WORLD_SIZE WORLD_SIZE DEVICE_ID ASCEND_DEVICE_ID ASCEND_RT_VISIBLE_DEVICES
source "${T1_CANN:-/usr/local/Ascend/cann-9.2.0}/set_env.sh"
exec 7<"$T1_LOCK"
flock -n 7 || { echo 'Shared lock busy; skipped.' >&2; exit 75; }
python3 -B "$D/scripts/idle.py" "$card" || { rc=$?; echo "Card check failed or reserved: $rc" >&2; exit "$rc"; }
work=$(mktemp -d "$D/runs/kda.XXXXXXXX")
echo "Work directory: $work"
cd "$work"
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" ASCEND_CACHE_PATH="$work/ascend"
export ASCEND_PROCESS_LOG_PATH="$work/logs"
export ASCEND_RT_VISIBLE_DEVICES="$card" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$D:$D/assets/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$D/assets/opp/vendors/customize_transformer"
export LD_LIBRARY_PATH="$T1_TORCH_LIB:$D/mindspore/lib:$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export MS_OP_PLUGIN_PATH="$D/packages/libms_op_plugin.so" MS_OPTIMIZE_OP_IMPL=0
timeout 120 "$D/assets/envs/A/bin/python" -B -u - "$D" <<'PY' 2>&1 | tee probe.log
"""Probe two KDA runtime APIs independently, without monkey patches."""
import sys
import traceback
from pathlib import Path

import mindspore as ms

ms.set_device("Ascend", 0)
import mindspore.msadapter
import torch
import torch_npu

root = Path(sys.argv[1]).resolve() / "mindspore"
print("MindSpore", ms.__version__)
for module, expected in ((ms, root), (torch, root / "msadapter"), (torch_npu, root / "msa_thirdparty")):
    origin = Path(module.__file__).resolve()
    print(module.__name__, origin)
    if expected.resolve() not in origin.parents:
        sys.exit("Unexpected import path; check the T1 environment.")

sample = torch.tensor([1.0, 2.0], device="npu")
print("sample:", sample.device, sample.dtype, tuple(sample.shape))
failures = []
try:
    active = ms.runtime.current_stream()
    print("02 native stream_ptr convertible:", isinstance(int(active.stream_ptr()), int))
except Exception:
    print("02 native stream lookup failed (diagnostic only)")
    traceback.print_exc()
try:
    stream = torch.npu.current_stream()
    print("02 stream class:", type(stream))
    handle = int(stream.npu_stream)
    if handle != int(ms.runtime.current_stream().stream_ptr()):
        raise ValueError("handle differs from the active MindSpore stream")
    print("02 MATCH (current stream only)")
except Exception:
    failures.append("02")
    traceback.print_exc()
try:
    fmt = torch_npu.get_npu_format(sample)
    if fmt is None:
        raise ValueError("no format returned")
    print("03 RETURNED (not yet verified):", type(fmt), repr(fmt))
except Exception:
    failures.append("03")
    traceback.print_exc()
if failures:
    sys.exit("FAILED: " + ", ".join(failures))
PY
