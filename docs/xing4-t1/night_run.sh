#!/usr/bin/env bash
set -eo pipefail
umask 077
N=$(cd "$(dirname "$0")" && pwd)
cd "$N"
X=${T1_ASSETS:?}
export T1_SIDE="$N"
route=${1:?r1 or A}
case "$route" in
    r1) py="$X/envs/r1/bin/python";;
    A) py="$N/runtime/bin/python"; test -s "$N/logs/installed.sha";;
    *) exit 2;;
esac
exec 7>>"$X/locks/site.lock"
flock -n 7 || exit 75
idle="$X/tools/perf19/bundle20/recheck21/idle.py"
cards=0,1,2,3,4,5,6,7
python3 -B "$idle" "$cards"
work=$(mktemp -d "$N/runs/$route.XXXXXXXX")
echo "$work"
cd "$work"
mkdir tmp cache indexed
cp "$N/night_worker.py" .
cp "$X"/t1-wiki-v1/indexed/zh.{bin,idx} indexed/
cp "$X/t1-wiki-v1/t1-full-wiki-3steps.yaml" .
ln -s "$X/inputs/model.json" model.candidate.json
sha256sum model.candidate.json t1-full-wiki-3steps.yaml indexed/zh.{bin,idx} > inputs.sha
test "$(cut -d' ' -f1 inputs.sha | paste -sd,)" = "35182561660bf46cde8f456e3d94a4e51fc1f70fedd78ce50878f0b1127ca224,3e3709b31c25fcb899b4f55e643077c7095f00a388e4b36b3c5cdbf9a8af2b22,0e811572ffa89600f41273012a82e4f70ad2851ca7620e0e53f822ac370846a8,1e2d1bc19726fa211b27e25c5231442f1d927b4636d786ff9744e45fc9dcf115"
unset PYTHONPATH PYTHONHOME MS_OP_PLUGIN_PATH RANK DEVICE_ID RANK_ID
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" ASCEND_CACHE_PATH="$work/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PYTHONPATH="$X/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HCCL_DETERMINISTIC=true MAX_JOBS=2
export HP_SITE="$X/src/hp-2859effd62cf" TORCH_EXTENSIONS_DIR="$work/cache/jit"
vendor="$X/cmhc-920-a4ce4650/opp/vendors/customize_transformer"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$LD_LIBRARY_PATH"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PATH="$(dirname "$py"):$PATH"
if [[ "$route" == r1 ]]; then
    export PYTHONPATH="$X/cmhc-920-a4ce4650/overlay:$PYTHONPATH"
else
    export MS_OP_PLUGIN_PATH="$N/runtime/lib/python3.11/site-packages/ms_op_plugin/lib/libms_op_plugin.so"
    export MS_SCHED_HOST=127.0.0.1 MS_OPTIMIZE_OP_IMPL=0
    MS_SCHED_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    export MS_SCHED_PORT
fi
left=$(( $(date -d '2026-12-24 08:00:00 +0800' +%s) - $(date +%s) - 45 ))
test "$left" -ge 360 || exit 75
if (( left > 1800 )); then left=1800; fi
python3 -B "$idle" "$cards"
export ASCEND_RT_VISIBLE_DEVICES="$cards"
date -Is
rc=0
timeout -k 30s "$left" "$X/envs/r1/bin/python" -B -m torch.distributed.run --standalone --nnodes=1 \
    --nproc-per-node=8 --max-restarts=0 --no-python "$py" -Bu "$work/night_worker.py" "$route" >launcher.log 2>&1 || rc=$?
echo "$rc" > run.exit
date -Is
exit "$rc"
