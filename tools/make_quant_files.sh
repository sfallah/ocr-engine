#!/bin/sh
# The quantized files the tests and measurements use, next to their bf16 files: <name>-q4.gguf and so on.
# usage: make_quant_files.sh <ocr-quantize> <model dir> [<preset>... (default: q8 q6 q5 q4m q4)]; NAMES picks the models
set -e
tool=$1; dir=$2; shift 2
[ $# -gt 0 ] || set -- q8 q6 q5 q4m q4
for name in ${NAMES:-baidu/unlimited-ocr deepseek-ai/deepseek-ocr deepseek-ai/deepseek-ocr-2 baidu/unlimited-ocr-2}; do
  for p in "$@"; do
    out=$("$tool" "$dir/$name-bf16.gguf" "$dir/$name-$p.gguf" --preset "$p")   # not into a pipe, which would drop a failure
    echo "$out" | tail -1
  done
done
