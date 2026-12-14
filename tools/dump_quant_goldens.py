#!/usr/bin/env python3
"""Oracle for core/quant.cpp: random blocks of every type and what gguf-py's dequantizer makes of them, and the Q8_0
blocks gguf-py's quantizer makes of random rows (it has none for the K types: tools/check_quant_ref.sh).
usage: dump_quant_goldens.py <goldens dir>"""
import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf import quants

BLOCKS = 2000
# type: the byte offsets of its f16 fields
HALF = {T.Q8_0: (0,), T.Q4_K: (0, 2), T.Q5_K: (0, 2), T.Q6_K: (208,), T.Q5_0: (0,), T.Q5_1: (0, 2)}

rng = np.random.default_rng(9)
out = os.path.join(sys.argv[1], "quant")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "cases.bin"), "wb") as f:
    f.write(struct.pack("<i", len(HALF)))
    for t, halves in HALF.items():
        n, size = quants.GGML_QUANT_SIZES[t]
        b = rng.integers(0, 256, (BLOCKS, size), dtype=np.uint8)
        for h in halves:
            b[:, h + 1] &= 0xBF   # no infinity and no NaN: exponents below 16, subnormals included
        y = quants.dequantize(b, t).astype("<f4")
        assert y.shape == (BLOCKS, n) and np.isfinite(y).all()
        f.write(struct.pack("<iiii", int(t), BLOCKS, n, size) + b.tobytes() + y.tobytes())
    x = (rng.standard_normal((BLOCKS, 32)) * np.exp2(rng.integers(-20, 2, (BLOCKS, 1)))).astype("<f4")
    q = quants.quantize(x, T.Q8_0)
    f.write(struct.pack("<i", BLOCKS) + x.tobytes() + q.tobytes())
print(os.path.join(out, "cases.bin"))
