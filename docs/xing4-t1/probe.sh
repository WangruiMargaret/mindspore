#!/usr/bin/env bash
# Read-only front-end diagnostics. Requires a dedicated runtime and T1 assets.
set -eo pipefail
umask 077
: "${T1_ASSETS:?set the absolute asset root}"
: "${T1_SIDE:?set the absolute run root containing runtime/bin/python}"
here=$(cd "$(dirname "$0")" && pwd)
py="$T1_SIDE/runtime/bin/python"
work=$(mktemp -d "$T1_SIDE/probe.XXXXXXXX")
echo "$work"
cd "$work"
mkdir tmp cache
unset PYTHONPATH PYTHONHOME MS_OP_PLUGIN_PATH RANK DEVICE_ID RANK_ID
export TMPDIR=$work/tmp XDG_CACHE_HOME=$work/cache ASCEND_CACHE_PATH=$work/cache
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
source "${CANN_HOME:?set CANN_HOME}/set_env.sh"
export PYTHONPATH="$T1_ASSETS/envs/cann-python${PYTHONPATH:+:$PYTHONPATH}"
export MS_OP_PLUGIN_PATH="$T1_SIDE/runtime/lib/python3.11/site-packages/ms_op_plugin/lib/libms_op_plugin.so"
export ASCEND_RT_VISIBLE_DEVICES="" MS_OPTIMIZE_OP_IMPL=0
ln -s "$T1_ASSETS/inputs/model.json" model.candidate.json
cp "$T1_ASSETS/t1-wiki-v1/t1-full-wiki-3steps.yaml" .
cp -r "$T1_ASSETS/t1-wiki-v1/indexed" .
rc=0
for test in entry api trainer model; do
    status=0
    timeout 100 "$py" -Bu "$here/probe.py" "$test" > "$test.log" 2>&1 || status=$?
    echo "$test $status"
    tail -n 6 "$test.log"
    if ((status)); then rc=1; fi
done
exit "$rc"
