#!/bin/sh
# Cut DSpark drafter shards on the rank-0 node and copy each other rank's
# shard next to that node's target shard. Same cluster key as distribute.sh.
# usage: draft-shards.sh <shard dir> <ranks> <host for rank 1> <host for rank 2> ...
# Rank 0's draft-{0}-of-N.dqsh is left in <shard dir>, beside rank0-of-N.qsh.
# Drafter GGUF: $QUILL_DRAFT_GGUF or ~/models/inkling/dspark-Inkling-2-Mini-Q8_0.gguf
# Binary: $QUILL_BIN or <repo>/target/release/quill
# Does not delete anything.
set -e
if [ $# -lt 2 ]; then
  echo "usage: draft-shards.sh <shard dir> <ranks> <host for rank 1> ..." >&2
  exit 2
fi
DIR="$1"
N="$2"
shift 2
GGUF="${QUILL_DRAFT_GGUF:-$HOME/models/inkling/dspark-Inkling-2-Mini-Q8_0.gguf}"
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
BIN="${QUILL_BIN:-$ROOT/target/release/quill}"
KEY="${QUILL_SSH_KEY:-$HOME/.ssh/id_cluster}"
if [ ! -x "$BIN" ]; then
  echo "draft-shards: missing $BIN" >&2
  exit 1
fi
if [ ! -f "$GGUF" ]; then
  echo "draft-shards: missing $GGUF" >&2
  exit 1
fi
mkdir -p "$DIR"
"$BIN" shard "$GGUF" --ranks "$N" --out "$DIR" --draft
case "$DIR" in
  "$HOME"/*) REL="${DIR#"$HOME"/}" ;;
  *) REL="quill-shards" ;;
esac
r=1
for host in "$@"; do
  ssh -i "$KEY" -o BatchMode=yes "$host" "mkdir -p ~/$REL"
  scp -i "$KEY" -o BatchMode=yes -q "$DIR/draft-$r-of-$N.dqsh" "$host:$REL/" && echo "draft rank $r -> $host done"
  r=$((r + 1))
done
echo ALL_DRAFT_SHARDS
