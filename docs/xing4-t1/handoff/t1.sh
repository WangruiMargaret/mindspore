#!/usr/bin/env bash
# T1 internal, provisioned eight-device kit. Run from a private writable copy.
set -eo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
cd "$D"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH PYTHONHOME MS_OP_PLUGIN_PATH RANK DEVICE_ID RANK_ID PYTHONOPTIMIZE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HCCL_DETERMINISTIC=true MAX_JOBS=2
source "${T1_CANN:-/usr/local/Ascend/cann-9.2.0}/set_env.sh"
cd "$D"
R="$D/assets/envs/r1/bin/python"
P="$D/assets/envs/A/bin/python"
T="${T1_TORCH_LIB:-/opt/miniconda3/envs/lsx/lib/python3.11/site-packages/torch/lib}"
vendor="$D/assets/opp/vendors/customize_transformer"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export HP_SITE="$D" T1_DIAG="$D" T1_SIDE="$D"
export PYTHONPATH="$D/assets/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
case "$1" in
check)
    test -f "$T/libtorch_cpu.so"
    test -d "$vendor/op_api/lib"
    for name in A-acc A-perf r1-acc r1-perf; do
        python3 -B -c 'import ast,sys,pathlib;ast.parse(pathlib.Path(sys.argv[1]).read_bytes())' "scripts/$name.py"
    done
    sha256sum --quiet -c manifests/kit.sha256
    "$R" -B -c 'import importlib.metadata as m;print("route1",m.version("torch"),m.version("torch_npu"))'
    "$P" -B -c 'import importlib.metadata as m;print("route2 transformers",m.version("transformers"))'
    python3 -B scripts/compare.py acc reference/r1 reference/A
    python3 -B scripts/compare.py perf reference/p1 reference/p2
    exit 0;;
r1-acc|r1-perf) py="$R";;
A-acc|A-perf)
    py="$P"
    export PYTHONPATH="$D:$PYTHONPATH"
    export LD_LIBRARY_PATH="$T:$D/mindspore/lib:$LD_LIBRARY_PATH"
    export MS_OP_PLUGIN_PATH="$D/packages/libms_op_plugin.so"
    export MS_SCHED_HOST=127.0.0.1 MS_OPTIMIZE_OP_IMPL=0
    MS_SCHED_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
    export MS_SCHED_PORT;;
*) echo "usage: bash scripts/t1.sh check|r1-acc|A-acc|r1-perf|A-perf"; exit 2;;
esac
cards=0,1,2,3,4,5,6,7
exec 7>>"${T1_LOCK:-$D/runs/site.lock}"
flock -n 7 || exit 75
python3 -B scripts/idle.py "$cards"
work=$(mktemp -d "$D/runs/$1.XXXXXXXX")
echo "RESULT=$work"
cp "scripts/$1.py" "$work/night_worker.py"
cp assets/t1-wiki-v1/t1-full-wiki-3steps.yaml "$work/"
cp assets/inputs/model.json "$work/model.candidate.json"
cp -r assets/t1-wiki-v1/indexed "$work/"
cd "$work"
if [[ $1 == r1-* ]]; then
    mkdir native
    ln -s "$D/hyper_parallel" native/hyper_parallel
    export PYTHONPATH="$work/native:$D/assets/overlay:$PYTHONPATH"
    "$R" -B -c 'import importlib.util as u, pathlib, sys
assert u.find_spec("mindspore") is None
assert pathlib.Path(u.find_spec("cann_ops_transformer").origin).resolve().parent == pathlib.Path(sys.argv[1]).resolve()' "${T1_CANN:-/usr/local/Ascend/cann-9.2.0}/python/site-packages/cann_ops_transformer"
fi
mkdir tmp cache
sha256sum model.candidate.json t1-full-wiki-3steps.yaml indexed/zh.{bin,idx} > inputs.sha
cmp inputs.sha "$D/reference/r1/inputs.sha"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" ASCEND_CACHE_PATH="$work/cache" TORCH_EXTENSIONS_DIR="$work/cache/jit"
export PATH="$(dirname "$py"):$PATH"
python3 -B "$D/scripts/idle.py" "$cards"
export ASCEND_RT_VISIBLE_DEVICES="$cards"
rc=0
timeout -k 30s "${T1_TIMEOUT:-900}" "$R" -B -m torch.distributed.run --standalone --nnodes=1 \
    --nproc-per-node=8 --max-restarts=0 --no-python "$py" -Bu "$work/night_worker.py" "${1%-*}" >launcher.log 2>&1 || rc=$?
echo "$rc" > run.exit
exit "$rc"
