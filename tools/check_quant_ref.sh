#!/bin/sh
# core/quant.cpp against the unchanged ggml/src/ggml-quants.c of a llama.cpp tree, both built without contraction.
# usage: check_quant_ref.sh <llama.cpp tree, v1.1.0> [<bf16.gguf>...]
set -e
here=$(cd "$(dirname "$0")/.." && pwd); ggml=$1/ggml; shift
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
flags="-O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections"
case $(uname) in Darwin) link="-Wl,-dead_strip";; *) link="-Wl,--gc-sections -pthread";; esac
${CC:-cc} $flags -std=c11 -D_GNU_SOURCE -w -I"$ggml/include" -I"$ggml/src" -c "$ggml/src/ggml-quants.c" -o "$tmp/ref.o"
${CXX:-c++} $flags -std=c++17 -Wall -I"$here/core" "$here/tools/check_quant_ref.cpp" "$here/core/quant.cpp" "$here/core/gguf.cpp" "$tmp/ref.o" $link -o "$tmp/check"
"$tmp/check" "$@"
