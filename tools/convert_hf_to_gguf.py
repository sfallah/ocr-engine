#!/usr/bin/env python3
"""Convert DeepSeek-OCR(-2) or Unlimited-OCR(-2) (HF safetensors) to the engine's two GGUF files.

    convert_hf_to_gguf.py MODEL_DIR --outdir DIR

Writes <name>-bf16.gguf (language model) and mmproj-<name>-bf16.gguf (vision), name deepseek-ocr, deepseek-ocr-2,
unlimited-ocr or unlimited-ocr-2.
numpy and the gguf package only (tools/convert_requirements.txt), no torch. BF16 weights are copied as stored, F32
ones are the bf16 value widened (exact). Every value written comes from config.json without a fallback; the ones
the checkpoint does not carry are the constants below, each with the reference line it comes from. A tensor
without a rule is an error.

The output is meant to equal llama.cpp's files of the same model (tools/compare_gguf.py lists the differences that
are allowed). llama.cpp has no Unlimited-OCR-2: it gets general.architecture = "unlimited-ocr-2" and the
attention.dash.* and rope.page2d.* keys.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import gguf

# ---------------------------------------------------------------- constants not in the checkpoint
# vision (files of the HF repo at the commit converted)
SAM_EPS = 1e-6           # deepencoder.py:1035 norm_layer=partial(LayerNorm, eps=1e-6)
SAM_WINDOW = 14          # deepencoder.py:1041 window_size=14
IMAGE_MEAN = IMAGE_STD = [0.5, 0.5, 0.5]   # modeling_unlimitedocr.py:544 BasicImageTransform(mean=0.5, std=0.5)
MIN_TILES = 2            # modeling_unlimitedocr.py:229 dynamic_preprocess(min_num=2), the same in the DeepSeek models
MAX_TILES = {
    "deepseek-ocr": 9,       # modeling_deepseekocr.py:172 dynamic_preprocess(max_num=9)
    "deepseek-ocr-2": 6,     # modeling_deepseekocr2.py:173 dynamic_preprocess(max_num=6)
    "unlimited-ocr": 32,     # llama.cpp's UnlimitedOCRVisionModel.preproc_max_tiles (reference max_crops=32)
    "unlimited-ocr-2": 16,   # modeling_unlimitedocr.py:1043 infer(max_crops=16), :229 max_num=16
}
PROJ_SCALE_FACTOR = 1    # llama.cpp writes (224 // 14) // sqrt(256); the engine does not read it
# DeepSeek-OCR-2's second encoder, deepencoderv2.py:468 build_qwen2_decoder_as_encoder(); config.json has its width only
QWEN = {"layers": 24, "heads": 14, "kv_heads": 2, "ffn": 4864}
SAM_PATCH = 16           # deepencoderv2.py:987 vit_patch_size
# language model
RMS_EPS = 1e-6           # configuration_deepseek_v2.py default; only Unlimited-OCR-2 has rms_norm_eps in config.json
DASH_TOP_M = 16          # modeling_unlimitedocr.py:1043 infer(dash_topm=16)
PRE_TOKENIZER = "deepseek-v3"
# sha256 (first 16 hex) of the tokenizer.json sections the token list was checked with; all models share them
TOKENIZER_SECTIONS = {"normalizer": "a044f671002c0869", "pre_tokenizer": "eb5c348de6004a90",
                      "decoder": "7683cdde49e9c127", "post_processor": "85de93df3c24e081"}
ADD_SEP = False          # what llama.cpp's SpecialVocab reads from the TemplateProcessing pair (BOS between A and B)

F32, BF16 = gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.BF16

# ---------------------------------------------------------------- tensor rules
# (source regex, GGUF name, type, transform). Type "auto": BF16 for 2D and more, F32 for 1D (llama.cpp's rule).
# Transforms: unsq0 adds a leading axis, plus1 stores 1 + w in float32 (the router norms, dash_attention.py:854).
LM_RULES = [
    (r"lm_head\.weight", "output.weight", BF16, None),
    (r"model\.embed_tokens\.weight", "token_embd.weight", BF16, None),
    (r"model\.norm\.weight", "output_norm.weight", F32, None),
    (r"model\.layers\.(\d+)\.input_layernorm\.weight", "blk.{0}.attn_norm.weight", F32, None),
    (r"model\.layers\.(\d+)\.post_attention_layernorm\.weight", "blk.{0}.ffn_norm.weight", F32, None),
    (r"model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.weight", "blk.{0}.attn_{1}.weight", BF16, None),
    (r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight", "blk.{0}.attn_output.weight", BF16, None),
    (r"model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight", "blk.{0}.ffn_{1}.weight", BF16, None),
    (r"model\.layers\.(\d+)\.mlp\.gate\.weight", "blk.{0}.ffn_gate_inp.weight", F32, None),
    (r"model\.layers\.(\d+)\.mlp\.shared_experts\.(gate|up|down)_proj\.weight", "blk.{0}.ffn_{1}_shexp.weight", BF16, None),
    (r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight", "blk.{0}.ffn_{2}_exps.weight", BF16, "experts"),
]
LM_RULES_V2 = [
    (r"model\.layers\.(\d+)\.self_attn\.dash_router\.([qk])_proj\.weight", "blk.{0}.dash_{1}.weight", BF16, None),
    (r"model\.layers\.(\d+)\.self_attn\.dash_router\.([qk])_norm\.weight", "blk.{0}.dash_{1}_norm.weight", F32, "plus1"),
    (r"model\.layers\.(\d+)\.self_attn\.dash_router\.head_cls", "blk.{0}.dash_head.weight", F32, None),
]
SAM = r"model\.sam_model\."
CLIP = r"model\.vision_model\."
QWEN2 = r"model\.qwen2_model\."
VISION_RULES = [
    (SAM + r"blocks\.(\d+)\.attn\.proj\.(weight|bias)", "v.sam.blk.{0}.attn.out.{1}", "auto", None),
    (SAM + r"blocks\.(\d+)\.attn\.qkv\.(weight|bias)", "v.sam.blk.{0}.attn.qkv.{1}", "auto", None),
    (SAM + r"blocks\.(\d+)\.attn\.rel_pos_([hw])", "v.sam.blk.{0}.attn.pos_{1}.weight", F32, None),
    (SAM + r"blocks\.(\d+)\.mlp\.(lin[12])\.(weight|bias)", "v.sam.blk.{0}.mlp.{1}.{2}", "auto", None),
    (SAM + r"blocks\.(\d+)\.norm1\.(weight|bias)", "v.sam.blk.{0}.pre_ln.{1}", F32, None),
    (SAM + r"blocks\.(\d+)\.norm2\.(weight|bias)", "v.sam.blk.{0}.post_ln.{1}", F32, None),
    (SAM + r"neck\.(\d+)\.(weight|bias)", "v.sam.neck.{0}.{1}", F32, None),
    (SAM + r"(net_[23])\.weight", "v.sam.{0}.weight", F32, None),
    (SAM + r"patch_embed\.proj\.(weight|bias)", "v.sam.patch_embd.{0}", F32, None),
    (SAM + r"pos_embed", "v.sam.pos_embd.weight", F32, None),
    (CLIP + r"embeddings\.class_embedding", "v.class_embd", F32, None),
    (CLIP + r"embeddings\.patch_embedding\.weight", "v.patch_embd.weight", F32, None),
    (CLIP + r"embeddings\.position_embedding\.weight", "v.position_embd.weight", F32, None),
    (CLIP + r"pre_layrnorm\.(weight|bias)", "v.pre_ln.{0}", F32, None),
    (CLIP + r"transformer\.layers\.(\d+)\.layer_norm([12])\.(weight|bias)", "v.blk.{0}.ln{1}.{2}", F32, None),
    (CLIP + r"transformer\.layers\.(\d+)\.mlp\.fc1\.(weight|bias)", "v.blk.{0}.ffn_up.{1}", "auto", None),
    (CLIP + r"transformer\.layers\.(\d+)\.mlp\.fc2\.(weight|bias)", "v.blk.{0}.ffn_down.{1}", "auto", None),
    (CLIP + r"transformer\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)", "v.blk.{0}.attn_out.{1}", "auto", None),
    (CLIP + r"transformer\.layers\.(\d+)\.self_attn\.qkv_proj\.(weight|bias)", "v.blk.{0}.attn_qkv.{1}", "auto", None),
    (QWEN2 + r"model\.model\.layers\.(\d+)\.input_layernorm\.weight", "v.blk.{0}.ln1.weight", F32, None),
    (QWEN2 + r"model\.model\.layers\.(\d+)\.post_attention_layernorm\.weight", "v.blk.{0}.ln2.weight", F32, None),
    (QWEN2 + r"model\.model\.layers\.(\d+)\.self_attn\.([qkv])_proj\.(weight|bias)", "v.blk.{0}.attn_{1}.{2}", "auto", None),
    (QWEN2 + r"model\.model\.layers\.(\d+)\.self_attn\.o_proj\.weight", "v.blk.{0}.attn_out.weight", BF16, None),
    (QWEN2 + r"model\.model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight", "v.blk.{0}.ffn_{1}.weight", BF16, None),
    (QWEN2 + r"model\.model\.norm\.weight", "v.post_ln.weight", F32, None),
    (QWEN2 + r"query_(768|1024)\.weight", "v.resample_query_{0}.weight", BF16, None),
    (r"model\.projector\.layers\.(weight|bias)", "mm.model.fc.{0}", "auto", None),
    (r"model\.image_newline", "v.image_newline", F32, None),
    (r"model\.view_seperator", "v.view_seperator", F32, "unsq0"),
]
# left out on purpose: the indexer is training-only (plan 4.7), position_ids is a buffer
SKIP = [r"model\.layers\.\d+\.self_attn\.indexer\..*", CLIP + r"embeddings\.position_ids"]


def fail(msg):
    sys.exit(f"convert_hf_to_gguf: {msg}")


def need(d, key, where="config.json"):
    if key not in d:
        fail(f"{where} has no {key!r}")
    return d[key]


def expect(cond, msg):
    if not cond:
        fail(f"checkpoint differs from what the engine implements: {msg}")


# ---------------------------------------------------------------- safetensors with numpy
class Safetensors:
    DTYPES = {"BF16": np.uint16, "F32": np.float32}

    def __init__(self, model_dir):
        self.t = {}
        files = sorted(model_dir.glob("*.safetensors"))
        if not files:
            fail(f"no safetensors in {model_dir}")
        for f in files:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            mm = np.memmap(f, dtype=np.uint8, mode="r")
            for name, v in head.items():
                if name == "__metadata__" or any(re.fullmatch(p, name) for p in SKIP):
                    continue
                if v["dtype"] not in self.DTYPES:
                    fail(f"{name}: dtype {v['dtype']} not handled")
                a, b = v["data_offsets"]
                self.t[name] = (v["dtype"], tuple(v["shape"]), mm, 8 + n + a, 8 + n + b)

    def names(self):
        return list(self.t)

    def dtype(self, name):
        return self.t[name][0]

    def shape(self, name):
        return self.t[name][1]

    def raw(self, name):
        dt, shape, mm, a, b = self.t[name]
        return mm[a:b].view(self.DTYPES[dt]).reshape(shape)


def widen(a, src_dtype):
    """bf16 bits (uint16) or float32 -> float32, exact"""
    if src_dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(a, dtype=np.float32)


def plan_tensors(st, rules):
    """-> {gguf name: (shape, ggml type, producer)}; every source tensor is matched by one rule or by SKIP"""
    out, experts = {}, {}
    for name in st.names():
        if any(re.fullmatch(p, name) for p in SKIP):
            continue
        hits = [(r, m) for r in rules if (m := re.fullmatch(r[0], name))]
        if len(hits) != 1:
            fail(f"{name}: {len(hits)} rules match")
        (_, tmpl, kind, tf), m = hits[0]
        if tf == "experts":
            layer, xid, proj = m.groups()
            experts.setdefault(tmpl.format(layer, xid, proj), {})[int(xid)] = name
            continue
        gname = tmpl.format(*m.groups())
        if gname in out:
            fail(f"{gname} produced twice")
        shape = st.shape(name)
        if kind == "auto":
            kind = BF16 if len(shape) >= 2 else F32
        if tf == "unsq0":
            shape = (1,) + shape
        out[gname] = (shape, kind, (lambda n=name, k=kind, t=tf: produce(st, n, k, t)))
    for gname, by_id in experts.items():
        ids = sorted(by_id)
        if ids != list(range(len(ids))):
            fail(f"{gname}: experts {ids[:3]}... not 0..n-1")
        srcs = [by_id[i] for i in ids]
        shape = (len(srcs),) + st.shape(srcs[0])
        out[gname] = (shape, BF16, (lambda s=srcs: np.stack([produce(st, n, BF16, None) for n in s])))
    return out


def produce(st, name, kind, tf):
    src = st.dtype(name)
    a = st.raw(name)
    if kind == BF16:
        if src != "BF16":
            fail(f"{name}: BF16 output from {src} source")
        out = np.array(a)
    else:
        out = widen(a, src)
        if tf == "plus1":
            out = np.float32(1.0) + out          # float32 add, as 1.0 + weight.float() in the reference
    if tf == "unsq0":
        out = out[None]
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------- tokenizer
def tokenizer_keys(model_dir, vocab_size):
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tc = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    for sec, want in TOKENIZER_SECTIONS.items():
        got = hashlib.sha256(json.dumps(need(tj, sec, "tokenizer.json"), sort_keys=True,
                                        ensure_ascii=False).encode()).hexdigest()[:16]
        if got != want:
            fail(f"tokenizer.json section {sec} changed ({got}); the pre-tokenizer {PRE_TOKENIZER!r} was checked "
                 f"against {want}")
    model = need(tj, "model", "tokenizer.json")
    expect(model["type"] == "BPE", "tokenizer model is not BPE")
    by_id = {i: (t, None) for t, i in model["vocab"].items()}
    for a in tj["added_tokens"]:
        prev = by_id.get(a["id"])
        if prev is not None and prev[0] != a["content"]:
            fail(f"added token {a['id']} {a['content']!r} differs from vocab {prev[0]!r}")
        by_id[a["id"]] = (a["content"], a)
    if max(by_id) >= vocab_size:
        fail(f"token id {max(by_id)} >= vocab_size {vocab_size}")

    def looks_special(t):   # llama.cpp conversion/base.py does_token_look_special
        return (t in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (t.startswith("<|") and t.endswith("|>"))
                or (t.startswith("<｜") and t.endswith("｜>")) or (t.startswith("<unused") and t.endswith(">")))

    tokens, types = [], []
    for i in range(vocab_size):
        if i not in by_id:
            tokens.append(f"[PAD{i}]")
            types.append(gguf.TokenType.UNUSED)
            continue
        t, added = by_id[i]
        if added is None:
            types.append(gguf.TokenType.NORMAL)
        elif added["special"] or looks_special(t):
            types.append(gguf.TokenType.CONTROL)
        else:
            t = t.replace("▁", " ")
            types.append(gguf.TokenType.USER_DEFINED)
        tokens.append(t)

    merges = model["merges"]
    if merges and isinstance(merges[0], list):   # pairs; a space inside a part is written as U+0120 (gguf vocab.py)
        merges = [" ".join("".join(chr(ord(c) + 256) if c == " " else c for c in p) for p in pair) for pair in merges]

    ids = {t: i for i, (t, _) in by_id.items()}

    def tok_id(key):
        v = need(tc, key, "tokenizer_config.json")
        v = v["content"] if isinstance(v, dict) else v
        if v not in ids:
            fail(f"{key} {v!r} is not a token")
        return ids[v]

    return tokens, types, merges, {
        "bos": tok_id("bos_token"), "eos": tok_id("eos_token"), "pad": tok_id("pad_token"),
        "add_bos": bool(need(tc, "add_bos_token", "tokenizer_config.json")),
        "add_eos": bool(need(tc, "add_eos_token", "tokenizer_config.json")),
    }, ids


# ---------------------------------------------------------------- model checks and keys
def check_lm(c):
    expect(need(c, "use_mla") is False, "use_mla")
    expect(need(c, "q_lora_rank") is None and need(c, "kv_lora_rank") is None, "q/kv lora ranks")
    # without MLA the head dimension is hidden_size / heads (modeling_deepseekv2.py:1237); the DeepSeek configs have 0
    expect(need(c, "v_head_dim") * need(c, "num_attention_heads") in (0, need(c, "hidden_size")), "v_head_dim x heads")
    expect(need(c, "num_key_value_heads") == c["num_attention_heads"], "grouped heads")
    expect(need(c, "topk_method") == "greedy" and need(c, "n_group") == 1 and need(c, "topk_group") == 1,
           "expert routing other than greedy top-k")
    expect(need(c, "lm_head") is True, "no lm_head")
    for key, want in (("scoring_func", "softmax"), ("norm_topk_prob", False), ("routed_scaling_factor", 1.0),
                      ("tie_word_embeddings", False), ("moe_layer_freq", 1)):
        if key in c:     # only Unlimited-OCR-2's config has them; the code defaults are these values
            expect(c[key] == want, f"{key} = {c[key]!r}")


def check_v2(c, sp, ids):
    head_dim = c["hidden_size"] // c["num_attention_heads"]
    n = c["num_hidden_layers"]
    expect(need(sp, "use_sparse_attention") is True, "use_sparse_attention")
    expect(need(sp, "dash_stage0") == "head_cls", "dash_stage0")
    expect(need(sp, "dash_router") == "entmax_topk_perlayer", "dash_router")
    expect(need(sp, "sparse_main_rope_mode") == "page2d" and need(sp, "sparse_rope_mode") == "page2d", "rope modes")
    expect(need(sp, "sparse_main_rope_tok_freq_mode") == need(sp, "sparse_rope_tok_freq_mode"),
           "main and router token frequency modes differ")
    expect(sp["sparse_rope_tok_freq_mode"] == "resample", "token frequency mode")
    expect(need(sp, "sparse_index_dim") == head_dim, "sparse_index_dim is not the head dimension")
    expect(need(sp, "sparse_num_index_heads") == 1, "sparse_num_index_heads")
    expect(need(sp, "sparse_attention_freq") == [1] * n, "sparse_attention_freq not all 1")
    expect(need(sp, "dash_image_only") is True, "dash_image_only")
    expect(need(sp, "image_bucket_constraint") is True, "image_bucket_constraint")
    expect(need(sp, "sparse_rope_page_span") == 0, "sparse_rope_page_span")
    expect(len(need(sp, "dash_scale_per_layer")) == n and len(need(sp, "dash_floor_per_layer")) == n,
           "per-layer lists")
    expect(need(c, "sliding_window") is None, "sliding_window set")
    expect(ids.get("<image>") == need(sp, "image_token_id"), "image_token_id is not <image>")
    expect(ids.get("<PAGE>") == need(sp, "page_token_id"), "page_token_id is not <PAGE>")


def inv_freqs(sp, head_dim):
    """the reference's float32 expressions (_sparse_base_impl.py:2027-2034), resample mode"""
    pairs = int(sp["sparse_rope_page_pairs"])
    n_tok = head_dim // 2 - pairs
    inv_tok = np.float32(1.0) / (np.float32(sp["sparse_rope_tok_theta"])
                                 ** (np.arange(n_tok, dtype=np.float32) / np.float32(n_tok)))
    inv_page = np.float32(1.0) / (np.float32(sp["sparse_rope_page_theta"])
                                  ** (np.arange(pairs, dtype=np.float32) / np.float32(pairs)))
    return inv_tok.astype(np.float32), inv_page.astype(np.float32)


def write(path, arch, kv, tensors):
    w = gguf.GGUFWriter(str(path), arch=arch, use_temp_file=False)
    for key, (vtype, val) in kv.items():
        if vtype == "array":
            w.add_array(key, val)
        elif vtype == "f32_array":
            w.add_key_value(key, [float(x) for x in val], gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.FLOAT32)
        else:
            getattr(w, f"add_{vtype}")(key, val)
    names = sorted(tensors)
    for name in names:
        shape, kind, _ = tensors[name]
        itemsize = 2 if kind == BF16 else 4
        nbytes = int(np.prod(shape)) * itemsize
        w.add_tensor_info(name, shape, np.dtype(np.uint16 if kind == BF16 else np.float32), nbytes, raw_dtype=kind)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name in names:
        w.write_tensor_data(tensors[name][2]())
    w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    d = args.model_dir
    c = json.loads((d / "config.json").read_text())
    stem = {"DeepseekOCRForCausalLM": "deepseek-ocr", "DeepseekOCR2ForCausalLM": "deepseek-ocr-2",
            "UnlimitedOCRForCausalLM": "unlimited-ocr"}.get(" ".join(need(c, "architectures")))
    expect(stem is not None, "architectures")
    dash = "sparse_attention_config" in c
    if dash:
        expect(stem == "unlimited-ocr", "sparse attention")
        stem = "unlimited-ocr-2"
    qwen = stem == "deepseek-ocr-2"
    arch = "unlimited-ocr-2" if dash else "deepseek2-ocr"
    name = d.resolve().name.replace("-", " ")
    check_lm(c)
    vocab_size = need(c, "vocab_size")
    tokens, types, merges, sv, ids = tokenizer_keys(d, vocab_size)

    st = Safetensors(d)
    lm_names = [n for n in st.names() if not n.startswith(("model.sam_model.", "model.vision_model.",
                                                          "model.qwen2_model.", "model.projector.",
                                                          "model.image_newline",
                                                          "model.view_seperator"))]
    vis_names = [n for n in st.names() if n not in lm_names]

    class View:     # the same reader restricted to a subset of names
        def __init__(self, keep):
            self.keep = keep

        def __getattr__(self, a):
            return getattr(st, a)

        def names(self):
            return self.keep

    lm_t = plan_tensors(View(lm_names), LM_RULES + (LM_RULES_V2 if dash else []))
    vis_t = plan_tensors(View(vis_names), VISION_RULES)

    # language model keys
    a = arch
    kv = {
        "general.type": ("string", "model"), "general.name": ("string", name),
        "general.file_type": ("uint32", int(gguf.LlamaFileType.MOSTLY_BF16)),
        "general.quantization_version": ("uint32", gguf.GGML_QUANT_VERSION),
        f"{a}.block_count": ("uint32", need(c, "num_hidden_layers")),
        f"{a}.context_length": ("uint32", need(c, "max_position_embeddings")),
        f"{a}.embedding_length": ("uint32", need(c, "hidden_size")),
        f"{a}.feed_forward_length": ("uint32", need(c, "intermediate_size")),
        f"{a}.attention.head_count": ("uint32", need(c, "num_attention_heads")),
        f"{a}.attention.head_count_kv": ("uint32", need(c, "num_key_value_heads")),
        f"{a}.attention.layer_norm_rms_epsilon": ("float32", need(c, "rms_norm_eps") if dash else RMS_EPS),
        f"{a}.expert_used_count": ("uint32", need(c, "num_experts_per_tok")),
        f"{a}.expert_group_count": ("uint32", need(c, "n_group")),
        f"{a}.expert_group_used_count": ("uint32", need(c, "topk_group")),
        f"{a}.leading_dense_block_count": ("uint32", need(c, "first_k_dense_replace")),
        f"{a}.vocab_size": ("uint32", vocab_size),
        f"{a}.expert_feed_forward_length": ("uint32", need(c, "moe_intermediate_size")),
        f"{a}.expert_count": ("uint32", need(c, "n_routed_experts")),
        f"{a}.expert_shared_count": ("uint32", need(c, "n_shared_experts")),
        f"{a}.rope.dimension_count": ("uint32", need(c, "qk_rope_head_dim")),
        "tokenizer.ggml.model": ("string", "gpt2"), "tokenizer.ggml.pre": ("string", PRE_TOKENIZER),
        "tokenizer.ggml.tokens": ("array", tokens), "tokenizer.ggml.token_type": ("array", [int(t) for t in types]),
        "tokenizer.ggml.merges": ("array", merges),
        "tokenizer.ggml.bos_token_id": ("uint32", sv["bos"]), "tokenizer.ggml.eos_token_id": ("uint32", sv["eos"]),
        "tokenizer.ggml.padding_token_id": ("uint32", sv["pad"]),
        "tokenizer.ggml.add_bos_token": ("bool", sv["add_bos"]), "tokenizer.ggml.add_sep_token": ("bool", ADD_SEP),
        "tokenizer.ggml.add_eos_token": ("bool", sv["add_eos"]),
    }
    if stem == "unlimited-ocr":
        kv[f"{a}.attention.sliding_window"] = ("uint32", need(c, "sliding_window_size"))
    if dash:
        sp = c["sparse_attention_config"]
        check_v2(c, sp, ids)
        head_dim = c["hidden_size"] // c["num_attention_heads"]
        inv_tok, inv_page = inv_freqs(sp, head_dim)
        p = f"{a}.attention.dash."
        kv.update({
            p + "block_size": ("uint32", need(sp, "sparse_block_size")),
            p + "local_blocks": ("uint32", need(sp, "sparse_local_block")),
            p + "top_m": ("uint32", DASH_TOP_M),
            p + "top_k": ("uint32", need(sp, "dash_topk_blocks")),
            p + "index_dim": ("uint32", need(sp, "sparse_index_dim")),
            p + "scale": ("f32_array", need(sp, "dash_scale_per_layer")),
            p + "floor": ("f32_array", need(sp, "dash_floor_per_layer")),
            p + "sigma": ("float32", need(sp, "dash_sigma")),
            p + "norm_epsilon": ("float32", need(c, "rms_norm_eps")),
            p + "stage0": ("string", sp["dash_stage0"]),
            p + "image_only": ("bool", sp["dash_image_only"]),
            p + "image_token_id": ("uint32", sp["image_token_id"]),
            p + "page_token_id": ("uint32", sp["page_token_id"]),
        })
        r = f"{a}.rope.page2d."
        kv.update({
            r + "token_base": ("float32", need(sp, "sparse_rope_tok_theta")),
            r + "page_base": ("float32", need(sp, "sparse_rope_page_theta")),
            r + "page_pairs": ("uint32", need(sp, "sparse_rope_page_pairs")),
            r + "page_mod": ("uint32", need(sp, "sparse_rope_page_mod")),
            r + "token_freq_mode": ("string", sp["sparse_rope_tok_freq_mode"]),
            r + "inv_freq_token": ("f32_array", inv_tok.tolist()),
            r + "inv_freq_page": ("f32_array", inv_page.tolist()),
        })
        expect(sp["sparse_index_dim"] // 2 == len(inv_tok) + len(inv_page), "rope pairs do not fill the router head")

    # vision keys
    vc = need(c, "vision_config")
    sam = need(need(vc, "width"), "sam_vit_b", "vision_config.width")
    if qwen:
        dim = need(need(vc["width"], "qwen2-0-5b", "vision_config.width"), "dim")
        enc = {"image_size": need(vc, "image_size"), "patch_size": SAM_PATCH, "width": dim,
               "layers": QWEN["layers"], "heads": QWEN["heads"]}
        kv_dim = dim // QWEN["heads"] * QWEN["kv_heads"]
        expect(sum(n.endswith(".attn_k.weight") for n in vis_t) == QWEN["layers"], "layers of the second encoder")
        expect(vis_t["v.blk.0.attn_k.weight"][0] == (kv_dim, dim), "heads of the second encoder")
        expect(vis_t["v.blk.0.ffn_up.weight"][0] == (QWEN["ffn"], dim), "feed-forward width of the second encoder")
        expect(vis_t["v.sam.patch_embd.weight"][0][-1] == SAM_PATCH, "patch size")
    else:
        enc = need(vc["width"], "clip-l-14-224", "vision_config.width")
    proj = need(c, "projector_config")
    expect(need(proj, "projector_type") == "linear", "projector type")
    vkv = {
        "general.type": ("string", "mmproj"), "general.name": ("string", name),
        "general.file_type": ("uint32", int(gguf.LlamaFileType.MOSTLY_BF16)),
        "general.quantization_version": ("uint32", gguf.GGML_QUANT_VERSION),
        "clip.has_vision_encoder": ("bool", True),
        "clip.projector_type": ("string", "deepseekocr2" if qwen else "deepseekocr"),
        "clip.vision.projection_dim": ("uint32", need(proj, "n_embed", "projector_config")),
        "clip.vision.image_size": ("uint32", need(enc, "image_size")),
        "clip.vision.patch_size": ("uint32", need(enc, "patch_size")),
        "clip.vision.embedding_length": ("uint32", need(enc, "width")),
        "clip.vision.feed_forward_length": ("uint32", int(vis_t["v.blk.0.ffn_up.weight"][0][0])),
        "clip.vision.block_count": ("uint32", need(enc, "layers")),
        "clip.vision.attention.head_count": ("uint32", need(enc, "heads")),
        "clip.vision.image_mean": ("f32_array", IMAGE_MEAN),
        "clip.vision.image_std": ("f32_array", IMAGE_STD),
        "clip.vision.attention.layer_norm_epsilon": ("float32", SAM_EPS),
        "clip.use_gelu": ("bool", True),
        "clip.vision.projector.scale_factor": ("uint32", PROJ_SCALE_FACTOR),
        "clip.vision.window_size": ("uint32", SAM_WINDOW),
        "clip.vision.preproc_min_tiles": ("uint32", MIN_TILES),
        "clip.vision.preproc_max_tiles": ("uint32", MAX_TILES[stem]),
        "clip.vision.sam.block_count": ("uint32", need(sam, "layers")),
        "clip.vision.sam.embedding_length": ("uint32", need(sam, "width")),
        "clip.vision.sam.head_count": ("uint32", need(sam, "heads")),
    }
    if qwen:
        del vkv["clip.vision.projector.scale_factor"]   # llama.cpp leaves it out here; the engine does not read it
        vkv["clip.vision.attention.head_count_kv"] = ("uint32", QWEN["kv_heads"])
    args.outdir.mkdir(parents=True, exist_ok=True)
    lm_path, vis_path = args.outdir / f"{stem}-bf16.gguf", args.outdir / f"mmproj-{stem}-bf16.gguf"
    write(lm_path, arch, kv, lm_t)
    write(vis_path, "clip", vkv, vis_t)
    print(f"wrote {lm_path} ({len(lm_t)} tensors) and {vis_path} ({len(vis_t)} tensors)")


if __name__ == "__main__":
    main()
