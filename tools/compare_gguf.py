#!/usr/bin/env python3
"""Compare two GGUF files: every key (type and value) and every tensor (name, type, shape, bytes).

    compare_gguf.py A B [--allow llamacpp|quantize]

Exit 0 when nothing differs except the keys of the chosen allow list. Each entry says why the difference is fine.
"""
import argparse
import hashlib
import sys

import numpy as np
from gguf import GGUFReader

# our converter (A) against llama.cpp's convert_hf_to_gguf.py (B)
ALLOW = {
    "llamacpp": {
        "GGUF.kv_count": "follows from the entries below",
        "general.size_label": "model-card metadata, the engine does not read it",
        "general.organization": "model-card metadata",
        "general.basename": "model-card metadata",
        "general.version": "model-card metadata",
        "general.license": "model-card metadata",
        "general.tags": "model-card metadata",
        "general.languages": "model-card metadata",
        "general.base_model.count": "model-card metadata",
        "general.base_model.0.name": "model-card metadata",
        "general.base_model.0.organization": "model-card metadata",
        "general.base_model.0.repo_url": "model-card metadata",
        "tokenizer.chat_template": "llama.cpp's default jinja template; the engine builds the prompt itself",
        "tokenizer.ggml.clean_spaces": "newer llama.cpp versions write it, false for these models; the engine never cleans",
        "clip.vision.feed_forward_length": "llama.cpp writes heads x 4 = 64 (its get_vision_config); we write the "
                                           "width of fc1, 4096; the engine does not read it",
    },
    # ocr-quantize --preset q8 (A) against a llama-quantize Q8_0 file (B) of the same bf16 file
    "quantize": {
        "GGUF.kv_count": "follows from the entries below",
        "ocr_engine.quantize.version": "ours",
        "ocr_engine.quantize.preset": "ours",
        "ocr_engine.quantize.rules": "ours",
        "ocr_engine.quantize.input_sha256": "ours",
    },
}


def fields(r):
    out = {}
    for k, f in r.fields.items():
        t = [x.name for x in f.types]
        if t[0] == "ARRAY":
            if t[-1] == "STRING":
                v = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
            else:
                v = [f.parts[i].tolist() for i in f.data]
                v = [x[0] if isinstance(x, list) and len(x) == 1 else x for x in v]
        elif t[0] == "STRING":
            v = bytes(f.parts[f.data[0]]).decode("utf-8")
        else:
            v = f.parts[f.data[0]].tolist()
            v = v[0] if isinstance(v, list) and len(v) == 1 else v
        out[k] = (tuple(t), v)
    return out


def shape(t):
    dims = [int(d) for d in t.shape]
    while len(dims) > 1 and dims[-1] == 1:   # llama.cpp v1.2.0 writes every tensor with four
        dims.pop()
    return dims


def short(v):
    s = repr(v)
    return s if len(s) < 120 else s[:117] + "..."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--allow", choices=sorted(ALLOW), default=None)
    args = ap.parse_args()
    allow = ALLOW.get(args.allow, {})
    ra, rb = GGUFReader(args.a), GGUFReader(args.b)
    fa, fb = fields(ra), fields(rb)
    bad, allowed = [], []
    for k in sorted(set(fa) | set(fb)):
        if k == "GGUF.tensor_count" or (k in fa and k in fb and fa[k] == fb[k]):
            continue
        if k in fa and k in fb and k.startswith("tokenizer.ggml.") and fa[k][0][0] == "ARRAY":
            va, vb = fa[k][1], fb[k][1]
            idx = [i for i in range(max(len(va), len(vb))) if i >= len(va) or i >= len(vb) or va[i] != vb[i]]
            line = f"{k}: {len(idx)} entries differ, first {idx[:5]}"
        else:
            line = f"{k}: A {short(fa.get(k, ('-', 'missing'))[1])}  B {short(fb.get(k, ('-', 'missing'))[1])}"
        (allowed if k in allow else bad).append(line + (f"  [allowed: {allow[k]}]" if k in allow else ""))
    ta, tb = {t.name: t for t in ra.tensors}, {t.name: t for t in rb.tensors}
    for n in sorted(set(ta) | set(tb)):
        if n not in ta or n not in tb:
            bad.append(f"tensor {n}: only in {'A' if n in ta else 'B'}")
            continue
        x, y = ta[n], tb[n]
        if x.tensor_type != y.tensor_type or shape(x) != shape(y):
            bad.append(f"tensor {n}: A {x.tensor_type.name} {shape(x)}  B {y.tensor_type.name} {shape(y)}")
            continue
        if hashlib.sha256(np.asarray(x.data).tobytes()).digest() != hashlib.sha256(np.asarray(y.data).tobytes()).digest():
            bad.append(f"tensor {n}: bytes differ")
    print(f"keys A {len(fa)} B {len(fb)}, tensors A {len(ta)} B {len(tb)}")
    for line in allowed:
        print("  allowed", line)
    for line in bad:
        print("  DIFF", line)
    print("EQUAL" if not bad else f"{len(bad)} differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
