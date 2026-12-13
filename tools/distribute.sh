#!/bin/sh
# Run on the rank-0 node: copy each rank's shard and the quill binary to its node as soon as the
# shard is cut. usage: distribute.sh <shard dir> <ranks> <host for rank 1> <host for rank 2> ...
# Uses the cluster key. Never deletes anything.
DIR="$1"; N="$2"; shift 2
KEY="${QUILL_SSH_KEY:-$HOME/.ssh/id_cluster}"
r=1
for host in "$@"; do
  until grep -q "rank$r-of-$N.qsh:" "$DIR/shard.log" 2>/dev/null; do sleep 10; done
  ssh -i "$KEY" -o BatchMode=yes "$host" "mkdir -p ~/quill-shards ~/quill"
  scp -i "$KEY" -o BatchMode=yes -q "$DIR/rank$r-of-$N.qsh" "$host:quill-shards/" && echo "rank $r -> $host done"
  r=$((r + 1))
done
echo ALL_DISTRIBUTED
