#!/bin/sh
# Launch a Quill tensor-parallel run from the rank-0 node.
# usage: cluster.sh "<host0> <host1> ..." <extra args for rank 0: --tokens ... --gen N ...>
# Hosts are listed in rank order; rank 0 must be this machine. Each worker needs
# ~/quill-shards/rank<R>-of-<N>.qsh. Worker logs: ~/quill/rank<R>.log on each worker.
# Environment: QUILL_PORT (default 7710), QUILL_THREADS (default 4), QUILL_ARGS (extra args for
# every rank, e.g. "--pin"), QUILL_BIN (default $HOME/src/Quill/target/release/quill),
# QUILL_SHARD_DIR (default ~/quill-shards; a directory of rank<R>-of-<N>.qsh, v1 or v2).
# QUILL_DROP_CACHES=1 drops page cache on every node before launch (sudo -n; failure is printed).
# QUILL_DD=1 measures sequential read of each rank's shard. QUILL_DD_ONLY=1 exits after that.
set -e
HOSTS="$1"; shift
KEY="${QUILL_SSH_KEY:-$HOME/.ssh/id_cluster}"
PORT="${QUILL_PORT:-7710}"
THREADS="${QUILL_THREADS:-4}"
SHARDS="${QUILL_SHARD_DIR:-$HOME/quill-shards}"
case "$SHARDS" in
  "~") SHARDS="$HOME" ;;
  # ${SHARDS#~/} leaves the tilde (dash and bash both expand ~ in the pattern).
  "~/"*) SHARDS="$HOME/${SHARDS#??}" ;;
esac
BIN="${QUILL_BIN:-$HOME/src/Quill/target/release/quill}"
FIRST=${HOSTS%% *}
N=0; PEERS=""
for h in $HOSTS; do
  PEERS="${PEERS:+$PEERS,}$h:$PORT"; N=$((N + 1))
done

# Rank 0 is this machine. Other hosts are reached with the cluster key.
on_host() {
  host=$1
  cmd=$2
  if [ "$host" = "$FIRST" ]; then
    sh -c "$cmd"
  else
    ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=20 "$host" "$cmd"
  fi
}

if [ "${QUILL_DROP_CACHES:-0}" = 1 ]; then
  echo "cluster: drop_caches"
  for h in $HOSTS; do
    on_host "$h" "sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null && echo DROP_OK $h || echo DROP_FAIL $h"
  done
fi
if [ "${QUILL_DD:-0}" = 1 ]; then
  echo "cluster: dd floor $SHARDS"
  r=0
  for h in $HOSTS; do
    f="$SHARDS/rank${r}-of-${N}.qsh"
    on_host "$h" "if [ ! -f '$f' ]; then echo DD_MISSING $h $f; exit 0; fi; dd if='$f' of=/dev/null bs=8M; echo DD_DONE $h"
    r=$((r + 1))
  done
  if [ "${QUILL_DD_ONLY:-0}" = 1 ]; then
    exit 0
  fi
fi

r=0
for h in $HOSTS; do
  if [ "$r" -gt 0 ]; then
    scp -i "$KEY" -o BatchMode=yes -q "$BIN" "$h:quill/quill.new"
    # stop a previous worker by its pid file (pkill -f would match this very shell's command line)
    ssh -i "$KEY" -o BatchMode=yes "$h" "mv ~/quill/quill.new ~/quill/quill; [ -f ~/quill/worker.pid ] && kill \$(cat ~/quill/worker.pid) 2>/dev/null; sleep 0.5; nohup env $QUILL_ENV ~/quill/quill node --rank $r --peers $PEERS --model $SHARDS/rank$r-of-$N.qsh --threads $THREADS $QUILL_ARGS > ~/quill/rank$r.log 2>&1 & echo \$! > ~/quill/worker.pid"
  fi
  r=$((r + 1))
done
set +e
env $QUILL_ENV "$BIN" node --rank 0 --peers "$PEERS" --model "$SHARDS/rank0-of-$N.qsh" --threads "$THREADS" $QUILL_ARGS "$@"
rc=$?
set -e
sleep 1
r=0
for h in $HOSTS; do
  if [ "$r" -gt 0 ]; then
    ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 "$h" "grep -h 'weights loaded' \$HOME/quill/rank$r.log | tail -1" || true
  fi
  r=$((r + 1))
done
exit "$rc"
