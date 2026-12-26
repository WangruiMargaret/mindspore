#!/usr/bin/env bash
# Probe the two DSA entry points in an unpacked T1 kit. No device computation.
set -eo pipefail
umask 077
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash dsa_repro.sh /absolute/path/to/unpacked-t1' >&2
    exit 64
fi
D=$(cd -- "$1" && pwd -P)
: "${T1_TORCH_LIB:?Set T1_TORCH_LIB to the matching torch/lib directory}"
[[ $T1_TORCH_LIB = /* && -f $T1_TORCH_LIB/libtorch_cpu.so &&
   -x $D/assets/envs/A/bin/python && -f $D/packages/libms_op_plugin.so && -d $D/runs ]] || {
    echo 'Check T1_TORCH_LIB, the extracted kit and runs/.' >&2
    exit 64
}
unset PYTHONHOME PYTHONPATH RANK RANK_ID RANK_SIZE LOCAL_RANK LOCAL_WORLD_SIZE WORLD_SIZE DEVICE_ID ASCEND_DEVICE_ID
source "${T1_CANN:-/usr/local/Ascend/cann-9.2.0}/set_env.sh"
work=$(mktemp -d "$D/runs/dsa.XXXXXXXX")
echo "Work directory: $work"
cd "$work"
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" ASCEND_CACHE_PATH="$work/ascend"
export ASCEND_PROCESS_LOG_PATH="$work/logs" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$D:$D/assets/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$D/assets/opp/vendors/customize_transformer"
export LD_LIBRARY_PATH="$T1_TORCH_LIB:$D/mindspore/lib:$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export MS_OP_PLUGIN_PATH="$D/packages/libms_op_plugin.so" OMP_NUM_THREADS=1
timeout 120 "$D/assets/envs/A/bin/python" -B -u - "$D" <<'PY' 2>&1 | tee probe.log
"""Compare HP-style Python call signatures only; never launch a kernel."""
import inspect
import sys
from pathlib import Path

import mindspore as ms

ms.set_device("CPU")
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

# Stand-ins for tensors. Bind names and arity, not values, shapes or dtypes.
q, kv, indices, qr, kr, lengths = (object() for _ in range(6))
qi, ki, weights, maxima, sums = (object() for _ in range(5))
cases = (
    ("07", "npu_sparse_flash_attention", (q, kv, kv, indices, 0.125),
     dict(query_rope=qr, key_rope=kr, sparse_block_size=1, layout_query="TND", layout_kv="TND",
          sparse_mode=3, attention_mode=2, return_softmax_lse=True,
          actual_seq_lengths_query=lengths, actual_seq_lengths_kv=lengths)),
    ("08", "npu_sparse_lightning_indexer_grad_kl_loss", (q, kv, qi, ki, weights, indices, maxima, sums, 0.125),
     dict(query_rope=qr, key_rope=kr, actual_seq_qlen=[16], actual_seq_klen=[16], layout="TND", sparse_mode=3)),
)
failed = []
for case, name, args, kwargs in cases:
    for layer in ("native", "adapter"):
        try:
            if layer == "native":
                op = getattr(ms.mint.npu, name)
            elif case == "07":
                op = torch_npu.npu_sparse_flash_attention
            else:
                from torch_npu import npu_sparse_lightning_indexer_grad_kl_loss as op
            inspect.signature(op).bind(*args, **kwargs)
            print(case, layer, name, "BIND_OK")
        except (AttributeError, ImportError, TypeError, ValueError) as exc:
            print(case, layer, name, type(exc).__name__, str(exc))
            failed.append(case + "/" + layer)
if failed:
    sys.exit("FAILED: " + ", ".join(failed))
print("Signatures only; no execution or numerical comparison.")
PY
