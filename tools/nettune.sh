#!/bin/sh
# Reversible low-latency network settings for the cluster, run from the rank-0 node.
# usage: nettune.sh on|off|show "<host0> <host1> ..."
# on:  NIC RX/TX interrupt moderation off (macb default is ~50 us per frame), TCP autocorking off
# off: back to the defaults these boards booted with (rx/tx-usecs 49, autocorking 1)
# Not persistent: an interface restart or reboot restores the defaults.
# Environment: QUILL_IFACE (default eth0), QUILL_SSH_KEY (default ~/.ssh/id_cluster).
MODE="$1"; HOSTS="$2"
KEY="${QUILL_SSH_KEY:-$HOME/.ssh/id_cluster}"
IFACE="${QUILL_IFACE:-eth0}"
case "$IFACE" in
  ""|*[!A-Za-z0-9_.-]*) echo "nettune.sh: QUILL_IFACE must be an interface name"; exit 1 ;;
esac
case "$MODE" in
  on)   CMD="sudo -n ethtool -C $IFACE rx-usecs 0 tx-usecs 0 && sudo -n sysctl -q -w net.ipv4.tcp_autocorking=0" ;;
  off)  CMD="sudo -n ethtool -C $IFACE rx-usecs 49 tx-usecs 49 && sudo -n sysctl -q -w net.ipv4.tcp_autocorking=1" ;;
  show) CMD="true" ;;
  *) echo "usage: nettune.sh on|off|show \"hosts\""; exit 1 ;;
esac
# mtu is reported only. Jumbo frames are measure-only: this script never changes MTU.
# throttled= is the Raspberry Pi firmware's under-voltage/throttle flag word (empty elsewhere).
SHOW='echo "$(hostname): $(sudo -n ethtool -c @IFACE@ | grep -E "^(rx|tx)-usecs:" | tr "\n" " ") autocork=$(cat /proc/sys/net/ipv4/tcp_autocorking) mtu=$(cat /sys/class/net/@IFACE@/mtu 2>/dev/null || echo na) throttled=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)"'
SHOW=$(printf '%s' "$SHOW" | sed "s/@IFACE@/$IFACE/g")
r=0
for h in $HOSTS; do
  if [ "$r" -eq 0 ]; then
    sh -c "$CMD; $SHOW"
  else
    ssh -i "$KEY" -o BatchMode=yes "$h" "$CMD; $SHOW"
  fi
  r=$((r + 1))
done
