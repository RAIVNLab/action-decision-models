#!/bin/bash
# Build the a2 evaluation harness: OSWorld at 091f5ef1 with the files in overlay/ copied over it.
# usage: harness/install.sh OSWORLD_DIR   (cloned if absent)
# The result is checked against git tree $TREE: the paper's harness without the parts the paper run did not use
# (see HARNESS_CHANGES.md).
set -euo pipefail
BASE=091f5ef1d5544bc74953c77875d5feb5bed30108
TREE=1f671909714c36e551100cb749494c7b80c0484d
DIR=${1:?usage: install.sh OSWORLD_DIR}
OVERLAY=$(cd "$(dirname "$0")/overlay" && pwd)
[ -d "$DIR/.git" ] || git clone https://github.com/xlang-ai/OSWorld "$DIR"
cd "$DIR"
git checkout -q "$BASE"
cp -R "$OVERLAY"/. .
git add -A
got=$(git write-tree)
[ "$got" = "$TREE" ] || { echo "tree $got != $TREE: the checkout was not clean at $BASE" >&2; exit 1; }
echo "OSWorld harness ready in $DIR (tree $TREE)"
