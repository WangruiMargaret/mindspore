#!/usr/bin/env bash
# Stage a new wheel in a sibling directory; never overwrite the historical kit.
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")/.." && pwd)
wheel=$(realpath "${1:?provide a built MindSpore wheel}")
plugin=$(realpath "${2:?provide a matching CPU plugin}")
dest=${3:?new directory outside the reference kit}
test -s "$plugin" && test -s "$wheel" || exit 2
mkdir "$dest"
dest=$(realpath "$dest")
cd "$dest"
mkdir packages runs manifests
cp -a "$D"/{assets,scripts,reference,hyper_parallel} .
cp "$plugin" packages/libms_op_plugin.so
sha256sum "$wheel" "$plugin" > manifests/artifacts.sha256
python3 -m zipfile -e "$wheel" .
test -d mindspore/msadapter
test -d mindspore/msa_thirdparty
test -f msadapter/__init__.py
for name in msa_thirdparty cann_ops_transformer; do
    test ! -e "$name" || { echo "Unexpected wheel alias $name: verify packaging"; exit 1; }
done
# Only the wheel's own namespaces may resolve. No reference frontend overlays.
ln -s mindspore/msa_thirdparty/cann_ops_transformer cann_ops_transformer
test -f cann_ops_transformer/__init__.py
find assets scripts packages mindspore msadapter hyper_parallel reference -type f ! -path '*/__pycache__/*' -print0 |
    sort -z | xargs -0 sha256sum > manifests/kit.sha256
bash scripts/t1.sh check
echo 'Staged only. Rerun both routes before signing off.'
