#!/bin/sh
# Dump per-tensor sums from llama.cpp's eval-callback for a prompt (reference activations).
# usage: ref_dump.sh <model.gguf> "<prompt>" [regex of tensor names]
M="$1"; P="$2"; RE="${3:-.}"
"${LLAMA_EVAL_CALLBACK:-llama-eval-callback}" -m "$M" -p "$P" -n 1 -t 12 --no-warmup --log-disable 2>&1 | awk -v re="$RE" '
  /ggml_debug:/ { name=$2; next }
  /sum = / { if (name ~ re) { s=$0; sub(/.*sum = /, "", s); print name, s } }
'
