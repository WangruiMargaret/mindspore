#!/usr/bin/env bash
# Local, detached source preparation only. Never push generated merge commits.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
lock=${2:-candidate.lock}
repo=https://github.com/mindspore-ai/mindspore.git
[[ -s $lock ]] || { echo "Missing lock: $lock" >&2; exit 1; }
fail() { echo "ERROR: $*" >&2; exit 1; }
case "$mode" in
  check|A|B) ;;
  *) fail "usage: bash prepare.sh [check|A|B] [lock] [absolute-new-worktree]" ;;
esac
[[ $(git rev-parse --is-shallow-repository) == false ]] || fail "full history required"
if [[ $mode != check ]]; then
  target=${3:?expected new absolute worktree path}
  [[ $target == /* && ! -e $target && ! -L $target ]] || fail "need unused absolute path"
fi
# Stable synthetic commits, never dependent on the operator's identity or clock.
export GIT_AUTHOR_NAME='T1 local validation' GIT_COMMITTER_NAME='T1 local validation'
export GIT_AUTHOR_EMAIL='t1@local.invalid' GIT_COMMITTER_EMAIL='t1@local.invalid'
declare -A seen=()
tip=
count=0
post=mindspore/python/mindspore/msa_thirdparty/cann_ops_transformer/ops/mhc/mhc_post/mhc_post.py
creation=mindspore/python/mindspore/msadapter/ops/creation.py
resolve_known() (
  cd "$(git rev-parse --show-toplevel)" || return 1
  case "$id:$sha" in
    993:136097e04b9e2ef5b3f7004cee2d274c2d9d1f7c)
      path=$post
      before=2e6eb57d626f88bee3fd1905b2562551aa402623 ;;
    987:1d1be1d7064a8dabf4e95cd01911b804e3699b53)
      path=$creation
      before=78509c8d8703fb3010604beb8b751a354d761cc3 ;;
    *) return 1 ;;
  esac
  [[ $(git rev-parse "$tip:$path") == "$before" ]] || return 1
  [[ $(git merge-tree --write-tree --name-only --no-messages "$tip" "$sha" | tail -n +2) == "$path" ]] || return 1
  tmp=$(mktemp -d) || return 1
  trap 'rm -f "$tmp/index"; rmdir "$tmp"' EXIT
  export GIT_INDEX_FILE="$tmp/index"
  git read-tree "${tree%%$'\n'*}" || return 1
  if [[ $path == "$post" ]]; then
    git restore --staged --source="$sha" -- "$post" || return 1
  else
    # On top of #987, replace the old gather body with #841's storage view.
    git restore --staged --source="$sha" -- "$creation" || return 1
    git diff --no-ext-diff -U0 "$(git merge-base "$tip" "$sha")" "$tip" -- "$creation" |
      git apply --cached --unidiff-zero || return 1
  fi
  [[ $(git rev-parse ":$creation") == efdb073e9b4f6bc6b597e7f812308303408ab58d || $path == "$post" ]] || return 1
  git write-tree
)
while read -r id sha scope deps extra || [[ -n $id ]]; do
  [[ -z $id || $id == '#'* ]] && continue
  [[ $sha =~ ^[0-9a-f]{40}$ && -n $scope && -n $deps && -z $extra ]] || fail "bad row: $id"
  if [[ -z $tip ]]; then
    [[ $id == base && $scope == next_gen ]] || fail "expected next_gen base"
  else
    [[ $id =~ ^[1-9][0-9]*$ ]] || fail "bad PR number $id"
    [[ -z ${seen[$id]:-} ]] || fail "duplicate PR $id"
    if [[ $deps != - ]]; then
      [[ $deps =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "bad dependencies for $id"
      for dep in ${deps//,/ }; do
        [[ -n ${seen[$dep]:-} ]] || fail "#$id needs #$dep first"
      done
    fi
  fi
  if ! git cat-file -e "$sha^{commit}" 2>/dev/null; then
    git fetch --no-tags --no-write-fetch-head "$repo" "$sha" </dev/null || fail "cannot fetch pinned $id $sha"
  fi
  if [[ $id == base ]]; then
    tip=$sha
    stamp=$(git show -s --format=%cI "$sha")
    export GIT_AUTHOR_DATE=$stamp GIT_COMMITTER_DATE=$stamp
    echo "A=$tip"
    if [[ $mode == A ]]; then break; fi
    continue
  fi
  echo "try #$id $sha ($scope)"
  tree=$(git merge-tree --write-tree "$tip" "$sha" </dev/null) || {
    [[ $? == 1 ]] || fail "merge-tree failed at #$id"
    if resolved=$(resolve_known); then
      echo "resolved reviewed overlap for #$id"
      tree=$resolved
    else
      echo "$tree" >&2
      fail "conflict or merge error at #$id; previous tip=$tip; B not prepared"
    fi
  }
  [[ $tree != "$(git rev-parse "$tip^{tree}")" ]] || fail "#$id has no delta, check duplicate or merged PR"
  tip=$(git commit-tree "$tree" -p "$tip" -p "$sha" -m "test: stage T1 candidate #$id" </dev/null)
  seen[$id]=1
  count=$((count+1))
done < <(tr -d '\r' < "$lock")
[[ -n $tip ]] || fail "missing base"
if [[ $mode != A ]]; then
  [[ $count -gt 0 ]] || fail "empty patch set"
  if [[ $lock == candidate.lock ]]; then
    [[ $(git rev-parse "$tip^{tree}") == a81752f151f12d3d115fffda438de1fe258070b9 ]] || fail "unexpected candidate tree"
  fi
  echo "B=$tip PRs=$count"
fi
echo "tree=$(git rev-parse "$tip^{tree}")"
if [[ $mode != check ]]; then
  git worktree add --detach "$target" "$tip"
fi
