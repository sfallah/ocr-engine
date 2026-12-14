#!/usr/bin/env python3
"""The decoder weights of a GGUF file as the HF checkpoint names and shapes them: the converter's rules in reverse, the
expert stacks split, block types dequantized by gguf-py, the padding of their rows cut off.

    gguf_weights.py GGUF HF_MODEL_DIR    # compare with the checkpoint, tensor for tensor

A bf16 file has to give back every decoder tensor of the checkpoint (the proof that each lands in its place). From a
quantized file the tensors it keeps have to, and the others are reported with their rms error. numpy only.

The dump tools use replace_decoder() for --lm-gguf: the official code in fp32 with these weights.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np

if os.environ.get("ENG_GGUF_PY"):
    sys.path.insert(0, os.environ["ENG_GGUF_PY"])
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf import GGUFReader, quants  # noqa: E402
import convert_hf_to_gguf as C  # noqa: E402

BLOCKS = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q5_0", "Q5_1")


class GgufDecoder:
    def __init__(self, path):
        self.path = Path(path)
        self.reader = GGUFReader(str(path))
        self.t = {t.name: t for t in self.reader.tensors}
        self.read = {}        # gguf name -> the experts read, or None

    def kv(self, key):
        f = self.reader.fields.get(key)
        return None if f is None else f.contents()

    def get(self, name, shape):
        """HF tensor name and shape -> (float32 array, stored in a block type?), or None: no tensor of the decoder"""
        hits = [(r, m) for r in C.LM_RULES + C.LM_RULES_V2 if (m := re.fullmatch(r[0], name))]
        if not hits:
            return None
        assert len(hits) == 1, f"{name}: {len(hits)} rules match"
        (_, tmpl, _, tf), m = hits[0]
        gname = tmpl.format(*m.groups())
        t, kind = self.t[gname], self.t[gname].tensor_type.name
        rows = np.asarray(t.data)
        if tf == "experts":
            x = int(m.group(2))
            assert int(t.shape[2]) > x
            self.read.setdefault(gname, set()).add(x)
            per = int(t.shape[1])
            rows = rows.reshape(int(t.shape[2]), per, -1)[x]
        else:
            self.read[gname] = None
        if kind in BLOCKS:
            a = quants.dequantize(rows.reshape(shape[0], -1), t.tensor_type)
            assert a.shape[1] >= shape[1] and not a[:, shape[1]:].any(), f"{gname}: the padding is not zero"
            a = a[:, :shape[1]]
        elif kind == "BF16":
            a = C.widen(np.ascontiguousarray(rows).reshape(-1).view(np.uint16), "BF16")
        else:
            assert kind == "F32", f"{gname}: {kind}"
            a = np.ascontiguousarray(rows).reshape(-1).view(np.float32)
        assert a.size == np.prod(shape), f"{name}: {a.shape} for {shape}"
        return np.ascontiguousarray(a.reshape(shape)), kind in BLOCKS, tf == "plus1"

    def unread(self):
        """tensors, or experts of a stack, nobody asked for"""
        return [n for n, t in self.t.items() if n not in self.read or
                (self.read[n] is not None and len(self.read[n]) != int(t.shape[2]))]


def as_stored(a, plus1):
    return np.float32(1.0) + a if plus1 else a


def replace_decoder(model, path):
    """Puts the block-quantized tensors of the file into an fp32 model and checks that the model already holds the
    others. Returns what a manifest says about it."""
    import torch
    g = GgufDecoder(path)
    replaced = kept = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            hit = g.get(name, tuple(p.shape))
            if hit is None:
                continue
            a, quantized, plus1 = hit
            assert p.dtype == torch.float32
            if quantized:
                p.copy_(torch.from_numpy(a))
                assert np.array_equal(p.cpu().numpy(), a), name
                replaced += 1
            else:
                assert np.array_equal(as_stored(p.cpu().numpy(), plus1), a), f"{name}: the file is not of this model"
                kept += 1
    assert not g.unread(), f"tensors of the file without a place in the model: {g.unread()[:5]}"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return {"file": g.path.name, "sha256": h.hexdigest(), "hf_tensors_replaced": replaced, "hf_tensors_kept": kept,
            **{k: g.kv(f"ocr_engine.quantize.{k}") for k in ("version", "preset", "rules", "input_sha256")}}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    g, st = GgufDecoder(sys.argv[1]), C.Safetensors(Path(sys.argv[2]))
    same = bad = 0
    errs, other = {}, set()
    for name in st.names():
        hit = g.get(name, st.shape(name))
        if hit is None:
            other.add(".".join(name.split(".")[:2]))
            continue
        a, quantized, plus1 = hit
        want = as_stored(C.widen(st.raw(name), st.dtype(name)), plus1)
        if quantized:
            e = errs.setdefault(re.sub(r"\d+", "*", name), [0, 0.0, 0.0])
            e[0] += 1
            e[1] += float(((a.astype(np.float64) - want) ** 2).sum())
            e[2] += float((want.astype(np.float64) ** 2).sum())
        elif np.array_equal(a.view(np.uint32), np.ascontiguousarray(want).view(np.uint32)):
            same += 1
        else:
            bad += 1
            print("DIFF", name)
    for k, (n, e, w) in errs.items():
        print(f"  {k}: {n} tensors, rms error / rms weight {(e / w) ** 0.5:.4f}")
    print(f"{same} decoder tensors equal, {bad} differ, {sum(e[0] for e in errs.values())} quantized; "
          f"in the file only: {g.unread() or 'none'}; in the checkpoint only: {sorted(other)}")
    sys.exit(bool(bad or g.unread()))


if __name__ == "__main__":
    main()
