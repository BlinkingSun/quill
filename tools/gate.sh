#!/bin/sh
# Quill correctness gate. Run from a worktree root (any cwd: paths are relative to this repo).
#   tools/gate.sh [--quick|--full] [--fp-ref FILE] [--save-fp FILE]
# Exit 0 only when every gate prints PASS. Summary lines go to stdout.
# Full-model sims load the whole model (~19 GB). On a shared machine, set QUILL_LOCK to a lock
# tool that takes `acquire|release|status --node local --name NAME [--wait S]` and the gate holds
# it (name gate-PID) around those sims; unset, the gate runs without a lock.
# Needs the model: QUILL_MODEL (default ~/models/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf).
set -u

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1

LOCK=${QUILL_LOCK:-}
MODEL=${QUILL_MODEL:-$HOME/models/inkling/Inkling-2-Mini-UD-Q4_K_XL.gguf}
MODE=quick
FP_REF=""
SAVE_FP=""
LOCK_NAME="gate-$$"
LOCK_HELD=0

usage() {
  echo "usage: tools/gate.sh [--quick|--full] [--fp-ref FILE] [--save-fp FILE]" >&2
  echo "  --quick   build, test, short-prompt exactness (default)" >&2
  echo "  --full    quick gates, plus batch-1 vs batch-64 fingerprint on the first 200" >&2
  echo "            tokens of tools/prompt_code.ids. --fp-ref compares the 547-token" >&2
  echo "            fingerprint; --save-fp writes that fingerprint." >&2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE=quick; shift ;;
    --full) MODE=full; shift ;;
    --fp-ref)
      FP_REF=${2:-}
      [ -n "$FP_REF" ] || { echo "gate: --fp-ref needs a file" >&2; exit 2; }
      shift 2 ;;
    --save-fp)
      SAVE_FP=${2:-}
      [ -n "$SAVE_FP" ] || { echo "gate: --save-fp needs a file" >&2; exit 2; }
      shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "gate: unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [ -n "$FP_REF" ] || [ -n "$SAVE_FP" ]; then
  if [ "$MODE" != "full" ]; then
    echo "gate: --fp-ref and --save-fp require --full" >&2
    exit 2
  fi
fi

if [ -n "${CARGO_TARGET_DIR:-}" ]; then
  QUILL="$CARGO_TARGET_DIR/release/quill"
else
  QUILL="$ROOT/target/release/quill"
fi

LOGDIR="$ROOT/target/gate/logs"
TMPDIR_GATE="$ROOT/target/gate/tmp"
mkdir -p "$LOGDIR" "$TMPDIR_GATE"
RESULTS="$TMPDIR_GATE/results.txt"
: > "$RESULTS"

note() { printf '%s\n' "$*" >&2; }

record() {
  # $1 PASS|FAIL  $2 gate  $3 detail (single line)
  printf '%s %s %s\n' "$1" "$2" "$3" >> "$RESULTS"
  note "gate: $1 $2 $3"
}

release_lock() {
  if [ "$LOCK_HELD" = 1 ] && [ -n "$LOCK" ]; then
    "$LOCK" release --node local --name "$LOCK_NAME" >/dev/null 2>&1 || true
    LOCK_HELD=0
  fi
}
trap release_lock EXIT INT TERM

acquire_lock() {
  if [ "$LOCK_HELD" = 1 ] || [ -z "$LOCK" ]; then
    return 0
  fi
  st=$("$LOCK" status --node local --name "$LOCK_NAME" 2>/dev/null || true)
  case "$st" in
    free|"") ;;
    *) note "WAITING local sim lock: $st" ;;
  esac
  note "gate: acquiring local lock $LOCK_NAME (wait 3600)"
  if "$LOCK" acquire --node local --name "$LOCK_NAME" --wait 3600 >&2; then
    LOCK_HELD=1
    return 0
  fi
  record FAIL lock "could not acquire $LOCK name=$LOCK_NAME"
  return 1
}

# Exact token ids llama.cpp generates for this prompt with the same GGUF (greedy, --gen 16).
EXACT_EXPECT="198,149862,150003,149934,197012,220,16,25,198,149860,149862,150583,149934,198,149862,150506"

run_sim() {
  # $1 log file, remaining args are quill sim args.
  # $FP_MODE is "1" to set QUILL_FP, otherwise the variable is removed
  # (an empty QUILL_FP still counts as set inside quill).
  log="$1"
  shift
  if [ ! -x "$QUILL" ]; then
    echo "missing binary $QUILL" > "$log"
    return 127
  fi
  if [ "${FP_MODE:-0}" = 1 ]; then
    QUILL_FP=1 "$QUILL" sim "$MODEL" "$@" >"$log" 2>&1
  else
    env -u QUILL_FP "$QUILL" sim "$MODEL" "$@" >"$log" 2>&1
  fi
}

first_fp() {
  # print the first fp: line (prompt logits; a later line is the generated token)
  sed -n '/^fp: /{p;q;}' "$1"
}

note "gate: mode=$MODE binary=$QUILL model=$MODEL"

note "gate: cargo build --release"
if cargo build --release; then
  record PASS build "cargo build --release -> $QUILL"
else
  record FAIL build "cargo build --release exited $?"
fi

note "gate: cargo test --release"
if cargo test --release; then
  record PASS test "cargo test --release"
else
  record FAIL test "cargo test --release exited $?"
fi

if [ ! -f "$MODEL" ]; then
  record FAIL exact "model not found: $MODEL"
else
  if acquire_lock; then
    elog="$LOGDIR/gate-exact.log"
    note "gate: short-prompt exactness"
    if FP_MODE=0 run_sim "$elog" --ranks 4 --threads 3 --batch 7 \
        --tokens 1719,220,46389,7,77,8,25 --gen 16; then
      got=$(sed -n 's/^generated: //p' "$elog" | head -1)
      if [ "$got" = "$EXACT_EXPECT" ]; then
        record PASS exact "generated $got"
      else
        record FAIL exact "got ${got:-<none>} expected $EXACT_EXPECT"
      fi
    else
      record FAIL exact "sim exited $? (see $elog)"
    fi
  fi
fi

if [ "$MODE" = "full" ] && [ -f "$MODEL" ]; then
  tok200="$TMPDIR_GATE/prompt200.ids"
  awk -F, 'NF<200 { print "short" > "/dev/stderr"; exit 1 }
           { for (i=1; i<=200; i++) printf "%s%s", $i, (i<200 ? "," : "\n"); exit }' \
           "$ROOT/tools/prompt_code.ids" > "$tok200"
  ntok=$(awk -F, '{print NF; exit}' "$tok200")
  if [ "$ntok" != "200" ]; then
    record FAIL batch-invariance "could not write 200 tokens to $tok200 (got ${ntok:-0})"
  elif acquire_lock; then
    b1="$LOGDIR/gate-fp-batch1.log"
    b64="$LOGDIR/gate-fp-batch64.log"
    note "gate: batch invariance (200 tokens, batch 1 vs 64)"
    ok=1
    if ! FP_MODE=1 run_sim "$b1" --ranks 4 --threads 2 --batch 1 \
        --tokens "@$tok200" --gen 1 --top 5; then
      ok=0
      record FAIL batch-invariance "batch 1 sim exited $? (see $b1)"
    fi
    if [ "$ok" = 1 ] && ! FP_MODE=1 run_sim "$b64" --ranks 4 --threads 2 --batch 64 \
        --tokens "@$tok200" --gen 1 --top 5; then
      ok=0
      record FAIL batch-invariance "batch 64 sim exited $? (see $b64)"
    fi
    if [ "$ok" = 1 ]; then
      fp1=$(first_fp "$b1")
      fp64=$(first_fp "$b64")
      printf '%s\n' "$fp1" > "$TMPDIR_GATE/fp-batch1.txt"
      printf '%s\n' "$fp64" > "$TMPDIR_GATE/fp-batch64.txt"
      if [ -n "$fp1" ] && [ "$fp1" = "$fp64" ]; then
        record PASS batch-invariance "first-200 identical $fp1"
      else
        record FAIL batch-invariance "batch1 [$fp1] batch64 [$fp64]"
      fi
    fi
  fi

  if [ -n "$FP_REF" ] || [ -n "$SAVE_FP" ]; then
    if acquire_lock; then
      flog="$LOGDIR/gate-fp-547.log"
      note "gate: 547-token fingerprint"
      if FP_MODE=1 run_sim "$flog" --ranks 4 --threads 2 --batch 64 \
          --tokens "@$ROOT/tools/prompt_code.ids" --gen 1 --top 5; then
        fp=$(first_fp "$flog")
        if [ -z "$fp" ]; then
          record FAIL fingerprint "no fp: line in $flog"
        else
          if [ -n "$SAVE_FP" ]; then
            mkdir -p "$(dirname "$SAVE_FP")"
            printf '%s\n' "$fp" > "$SAVE_FP"
            note "gate: wrote $SAVE_FP"
          fi
          if [ -n "$FP_REF" ]; then
            if [ ! -f "$FP_REF" ]; then
              record FAIL fingerprint "reference missing: $FP_REF"
            else
              ref=$(first_fp "$FP_REF")
              if [ -n "$ref" ] && [ "$ref" = "$fp" ]; then
                record PASS fingerprint "matches $FP_REF $fp"
              else
                record FAIL fingerprint "got [$fp] ref [$ref]"
              fi
            fi
          else
            record PASS fingerprint "saved $SAVE_FP $fp"
          fi
        fi
      else
        record FAIL fingerprint "sim exited $? (see $flog)"
      fi
    fi
  fi
fi

release_lock

cat "$RESULTS"
fails=$(grep -c '^FAIL ' "$RESULTS" || true)
if [ "$fails" -eq 0 ]; then
  exit 0
fi
exit 1
