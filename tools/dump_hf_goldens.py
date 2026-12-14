#!/usr/bin/env python3
"""fp32 goldens from the original HF implementation of DeepSeek-OCR (v1) or, with --model unlimited-ocr, of Baidu's
Unlimited-OCR (the same towers and decoder, other weights, up to 32 tiles, a sliding-window attention in the decoder),
or, with --model deepseek-ocr-2, of DeepSeek-OCR-2 (the same SAM and decoder, a Qwen2 decoder in place of the CLIP
tower, 768 tiles, no line ends in the image sequence).

The shipped code runs unchanged. Tensors are taken with forward hooks on the real modules and with
recording wrappers around module-level helpers of deepencoder.py (window_unpartition,
add_decomposed_rel_pos, get_abs_pos_sam, get_rel_pos, get_abs_pos) and around two functions those files
call (F.interpolate, and torch.topk inside the decoder's expert gates). No model math is reimplemented for
the dumps; only --check restates the weave, to test a dump against itself.

Pass 1 (release):        model.infer() exactly as the eval harness runs it (bf16 weights, bf16 pixels,
                         autocast). Recorded: what infer() hands to generate(), the float32 pixels before
                         the bf16 cast, all stage tensors (for an fp32-vs-release drift table) and the text.
Pass 2 (fp32):           a fresh float32 load of the same weights (bf16 -> f32 is exact), the same generate()
                         call with float32 pixels, no autocast, TF32 off.
Pass 3 (teacher-forced): one full-sequence fp32 forward without KV cache, for the decoder states and logits.

Tiles: a page wider or taller than 640 also gets a batch of 640 tiles. forward() then runs every tower
twice, on the tile batch first and on the global view second. The global view keeps the single-view names,
the tile call writes the same stages under tile_, plus the position tables it resized.

The decoder is a mixture of experts with a hard top-6 choice per token and layer. Where the 6th and 7th
score nearly tie, rounding decides, and the states behind that choice move by far more than rounding:
pass 2 and pass 3 already disagree there. Tiled dumps carry the scores and the choice (lm_layer_*_gate_*)
and the manifest lists the close calls (notes.moe_routing); compare decoder states with that in hand.

DeepSeek-OCR-2: the second tower takes the SAM tokens of a view followed by as many learned queries and returns the
queries' rows. Its stages are qwen_in (that sequence), qwen_layer_*_out, qwen_norm_out and qwen_mask, the attention
mask the model built; --detail-layers picks the layers whose internals are dumped as well.

Unlimited-OCR: generate() keeps the prompt and a ring of the last 128 generated positions in the KV cache
(hf_window_attention.py states the rule and follows the cache through the fp32 generation). Pass 3 applies that
rule as an attention mask, so its states are the ones generation had; three more full passes (window 127, window
129, plain causal) say what the rule is worth and how sharply the logits tell it from its neighbours. infer()
guards with its own n-gram processor here; pass 2 keeps it and notes every step it banned something.
Manifest sections: attention, guard.

Unlimited-OCR, several pages (--pages): pass 1 is infer_multi() with the model card's arguments, one 1024 view a
page and no tiles. forward() runs the towers once per page; the first page keeps the single-view stage names, a later
page i adds page<i>_sam_net3_out and page<i>_proj_out only. pixels and pixels_u8 hold all pages.

    dump_hf_goldens.py --out v1-test1-view         # dump, CUDA, about 85 s and 0.94 GB
    dump_hf_goldens.py --image test-multi-grid.jpg --out v1-grid     # 2x3 tiles, about 80 s and 1.9 GB
    dump_hf_goldens.py --model unlimited-ocr --out unl-test1
    dump_hf_goldens.py --model unlimited-ocr --image paper-tables.png --stage-tiles 2 --detail-tiles -1 --out unl-tables
    dump_hf_goldens.py --model unlimited-ocr --pages p1.png p2.png --out unl-doc2
    dump_hf_goldens.py --model deepseek-ocr-2 --out v2-test1-view
    dump_hf_goldens.py --model deepseek-ocr-2 --image test-1-positive.png --out v2-positive-tiles
    dump_hf_goldens.py --model unlimited-ocr --lm-gguf unlimited-ocr-q4.gguf --out unl-test1-q4
    dump_hf_goldens.py --diff dirA dirB            # compare two dumps by sha256
    dump_hf_goldens.py --check dir                 # a dump against its manifest and against itself

Environment: the release pins in hf_requirements.txt, for Unlimited-OCR in hf_requirements_unlimited.txt
(uv venv --python 3.12; uv pip install -r).
"""
import os

os.environ.setdefault("PYTORCH_JIT", "0")                    # nvrtc rejects GB10; quick_gelu runs eager
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

HF_MODELS = Path(os.environ.get("ENG_HF_MODELS", "hf_models"))
IMAGE = Path(os.environ.get("ENG_HF_IMAGE", "test-1.jpeg"))

# prompt and infer() arguments as the eval harness runs each model (llama-mtmd-eval cases/models.toml);
# guard and max_new_tokens are what a dump of that model defaults to
MODELS = {
    "deepseek-ocr": {"repo": "deepseek-ai/DeepSeek-OCR", "code": "modeling_deepseekocr.py", "prompt": "<image>\nFree OCR. ",
                     "infer": {}, "guard": "none", "max_new_tokens": 2048},
    "unlimited-ocr": {"repo": "baidu/Unlimited-OCR", "code": "modeling_unlimitedocr.py", "prompt": "<image>document parsing.",
                      "infer": {"no_repeat_ngram_size": 35, "ngram_window": 128}, "guard": "release", "max_new_tokens": 0,
                      # infer_multi() as the model card calls it
                      "prompt_pages": "<image>Multi page parsing.",
                      "infer_pages": {"image_size": 1024, "max_length": 32768, "no_repeat_ngram_size": 35, "ngram_window": 1024},
                      # generation_config.json (in the repo since 8249d20b) makes transformers 4.57.1 ban 35-grams over the
                      # whole sequence and count max_new_tokens. The reference is the model card's rule: these are not applied.
                      "generation_config": {"no_repeat_ngram_size": 0, "max_new_tokens": None}},
    "deepseek-ocr-2": {"repo": "deepseek-ai/DeepSeek-OCR-2", "code": "modeling_deepseekocr2.py", "encoder": "deepencoderv2.py",
                       "prompt": "<image>\nFree OCR. ", "infer": {}, "guard": "none", "max_new_tokens": 2048, "image_size": 768},
}


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Recorder:
    """Keeps one tensor per (phase, name), on the CPU, in its original dtype. A second one is an error."""

    def __init__(self):
        self.on = None
        self.data = {}
        self.calls = {}
        self.steps = {}
        self.cut = {}  # name -> tiles kept

    def put(self, name, t, only=None):
        if self.on is None or (only is not None and self.on not in only):
            return
        d = self.data.setdefault(self.on, {})
        assert name not in d, f"{name} recorded twice in phase {self.on}"
        d[name] = t.detach().to("cpu")

    def call(self, entry):
        if self.on is not None:
            self.calls.setdefault(self.on, []).append(entry)

    def step(self, name, t):
        if self.on in ("gen", "tf"):
            self.steps.setdefault(self.on, {}).setdefault(name, []).append(t.detach().to("cpu"))


class Spy:
    """Stands in for a module global of the model code (F, torch): the real thing, with some functions wrapped."""

    def __init__(self, real, **wrapped):
        self._real = real
        for name, make in wrapped.items():
            setattr(self, name, make(getattr(real, name)))

    def __getattr__(self, name):
        return getattr(self._real, name)


class GuardSpy:
    """infer()'s logits processor, run on a copy: it writes -inf into the tensor generate() keeps as the raw logits."""

    def __init__(self, real, rec, n_prompt):
        self.real, self.rec, self.n_prompt, self.events, self.calls = real, rec, n_prompt, [], 0

    def __call__(self, input_ids, scores):
        out = self.real(input_ids, scores.clone())
        banned = (out[0] != scores[0]).nonzero()[:, 0].tolist()
        self.calls += self.rec.on == "gen"
        if banned and self.rec.on == "gen":
            top = int(scores[0].argmax())
            self.events.append({"step": input_ids.shape[1] - self.n_prompt, "banned": banned, "unbanned_argmax": top,
                                "changed_output": top in banned})
        return out


ALL_TILES = ("sam_net3_out", "proj_out")  # --stage-tiles keeps these whole: the weave is built from them


def install_hooks(model, rec, detail_blocks, detail_tiles, stage_tiles=0, detail_layers=()):
    core = model.model
    qwen = getattr(core, "qwen2_model", None)   # DeepSeek-OCR-2: the second tower
    tower = "qwen" if qwen is not None else "clip"
    sam, clip, proj = core.sam_model, qwen if qwen is not None else core.vision_model, core.projector
    enc_mod = sys.modules[type(sam).__module__]
    st = {"blk": None, "gate": None, "pfx": "", "n": 1, "calls": [], "interp": [], "page": 0}
    undo = []

    def put(name, t, detail=False):
        if st["page"]:   # a later page of infer_multi(): the outputs of its towers only
            if name in ALL_TILES:
                rec.put(f"page{st['page']}_{name}", t)
            return
        keep = (detail_tiles if detail else 0 if name in ALL_TILES else stage_tiles) if st["pfx"] else 0
        if keep < 0:
            return
        if 0 < keep < st["n"]:
            assert t.shape[0] % st["n"] == 0  # tile-major: [T, ..], [T*n_win, ..] or [T*n_win*heads, ..]
            t = t[:t.shape[0] // st["n"] * keep]
            rec.cut[st["pfx"] + name] = keep
        rec.put(st["pfx"] + name, t)

    def fwd(name, detail=False):
        def h(_m, _inp, out):
            put(name, out[0] if isinstance(out, tuple) else out, detail)
        return h

    def pre(name, detail=False):
        def h(_m, inp):
            put(name, inp[0], detail)
        return h

    # The towers get the very tensors forward() was handed: identity says which call this is.
    def core_pre(_m, _args, kwargs):
        st["calls"] = []
        if kwargs.get("images") is not None:
            st["tiles"], st["ori"] = kwargs["images"][0]
            st["grid"] = int(kwargs["images_spatial_crop"][0].prod())

    def core_post(_m, _args, _kwargs, _out):
        seq = ["sam", tower, "proj"]
        pages = len(st["ori"]) if "ori" in st else 1
        assert st["calls"] in ([], seq * pages, ["tile_" + x for x in seq] + seq), f"vision calls: {st['calls']}"

    # Unlimited-OCR hands a single view on as the slice image_ori[0:1]: the same memory, another tensor object
    def same(a, b):
        return a.data_ptr() == b.data_ptr() and a.shape == b.shape

    # infer_multi() hands the pages on one by one, as the slices image_ori[i:i+1]
    def page_of(x):
        return next((i for i in range(len(st["ori"])) if same(x, st["ori"][i:i + 1])), None)

    def enter(what):
        def h(_m, inp):
            if what in ("sam", "clip"):
                tile, page = same(inp[0], st["tiles"]), page_of(inp[0])
                assert tile or page is not None, f"{what}: neither the tile batch nor a global view"
                st["pfx"], st["page"] = "tile_" if tile else "", 0 if tile else page
                st["n"], st["g"] = inp[0].shape[0], inp[0].shape[-1] // 64
                assert st["n"] == (st["grid"] if st["pfx"] else 1), f"{st['pfx']}{what}: batch {st['n']}"
                assert what == "sam" or inp[1] is st["sam_out"], "clip: patch_embeds are not this view's SAM output"
            elif what == "qwen":   # takes the SAM output alone: the view is the one of the SAM call before it
                assert inp[0] is st["sam_out"], "qwen: not handed this view's SAM output"
            st["calls"].append(st["pfx"] + what)
        return h

    def leave(what):
        def h(_m, _inp, out):
            n, g = st["n"], st["g"]
            c = proj.layers.in_features if qwen is not None else 1024
            want = {"sam": (n, c, g, g), "clip": (n, 1 + g * g, 1024), "qwen": (n, g * g, c), "proj": (n, g * g, 1280)}[what]
            assert tuple(out.shape) == want, f"{st['pfx']}{what}: {tuple(out.shape)}, expected {want}"
            st["sam_out"] = out if what == "sam" else None
        return h

    core.register_forward_pre_hook(core_pre, with_kwargs=True)
    core.register_forward_hook(core_post, with_kwargs=True)
    for what, mod in (("sam", sam), (tower, clip), ("proj", proj)):
        mod.register_forward_pre_hook(enter(what))
        mod.register_forward_hook(leave(what))

    sam.patch_embed.register_forward_hook(fwd("sam_patch_embed"))
    for i, blk in enumerate(sam.blocks):
        def blk_pre(_m, inp, i=i):
            st["blk"] = i
            put(f"sam_block_{i:02d}_in", inp[0])
        blk.register_forward_pre_hook(blk_pre)
        blk.register_forward_hook(fwd(f"sam_block_{i:02d}_out"))
        if i in detail_blocks:
            p = f"sam_block_{i:02d}_"
            blk.norm1.register_forward_hook(fwd(p + "norm1_out", True))
            blk.attn.register_forward_pre_hook(pre(p + "attn_in", True))
            blk.attn.qkv.register_forward_hook(fwd(p + "qkv_out", True))
            blk.attn.proj.register_forward_pre_hook(pre(p + "sdpa_out", True))
            blk.attn.register_forward_hook(fwd(p + "attn_out", True))
            blk.norm2.register_forward_pre_hook(pre(p + "resid1", True))
            blk.norm2.register_forward_hook(fwd(p + "norm2_out", True))
            blk.mlp.lin1.register_forward_hook(fwd(p + "mlp_lin1_out", True))
            blk.mlp.act.register_forward_hook(fwd(p + "mlp_act_out", True))
            blk.mlp.register_forward_hook(fwd(p + "mlp_out", True))
    sam.neck.register_forward_hook(fwd("sam_neck_out"))
    sam.net_2.register_forward_hook(fwd("sam_net2_out"))
    sam.net_3.register_forward_hook(fwd("sam_net3_out"))

    # module-level helpers of deepencoder.py: record, then return the original result untouched
    def wrap(fn, make):
        orig = getattr(enc_mod, fn)
        setattr(enc_mod, fn, make(orig))
        undo.append(lambda: setattr(enc_mod, fn, orig))

    def unpart(orig):
        def f(*a, **k):
            out = orig(*a, **k)
            if st["blk"] in detail_blocks:
                put(f"sam_block_{st['blk']:02d}_attn_branch", out, True)
            return out
        return f

    def rel(orig):
        def f(*a, **k):
            st["axis"] = iter("hw")  # add_decomposed_rel_pos asks get_rel_pos for the height table first
            rh, rw = orig(*a, **k)
            if st["blk"] in detail_blocks:
                put(f"sam_block_{st['blk']:02d}_rel_h", rh, True)
                put(f"sam_block_{st['blk']:02d}_rel_w", rw, True)
            return rh, rw
        return f

    # the position tables as the code used them; files only where they are resized (tiles, views other than 1024)
    def table(fn, name, keep=lambda: True):
        def make(orig):
            def f(*a):
                n0 = len(st["interp"])
                out = orig(*a)
                nm = name()
                rec.call({"view": st["pfx"][:-1] or "global", "table": nm, "fn": fn,
                          "args": [list(x.shape) if hasattr(x, "shape") else x for x in a],
                          "returned": list(out.shape), "interpolate": st["interp"][n0:]})
                if (st["pfx"] or len(st["interp"]) > n0) and keep():
                    rec.put(st["pfx"] + nm, out)
                return out
            return f
        wrap(fn, make)

    wrap("window_unpartition", unpart)
    wrap("add_decomposed_rel_pos", rel)
    table("get_abs_pos_sam", lambda: "sam_pos_embed")
    table("get_rel_pos", lambda: f"sam_block_{st['blk']:02d}_rel_pos_{next(st['axis'])}", lambda: st["blk"] in detail_blocks)
    if qwen is None:
        table("get_abs_pos", lambda: "clip_pos_embed")

    def interpolate(real):
        def f(x, **k):
            out = real(x, **k)
            st["interp"].append({"input": list(x.shape), "dtype": str(x.dtype), **k, "output": list(out.shape)})
            return out
        return f

    real_f = enc_mod.F
    enc_mod.F = Spy(real_f, interpolate=interpolate)
    undo.append(lambda: setattr(enc_mod, "F", real_f))

    if qwen is None:
        clip.embeddings.register_forward_hook(fwd("clip_embeddings"))
        clip.pre_layrnorm.register_forward_hook(fwd("clip_pre_ln"))
        for i, layer in enumerate(clip.transformer.layers):
            layer.register_forward_hook(fwd(f"clip_layer_{i:02d}_out"))
    else:
        inner = qwen.model.model   # the Qwen2Model: SAM tokens then queries in, every row out

        def qwen_pre(_m, _args, kwargs):
            put("qwen_in", kwargs["inputs_embeds"])

        def mask_spy(orig):
            def f(*a, **k):
                out = orig(*a, **k)
                put("qwen_mask", out)
                return out
            return f

        inner.register_forward_pre_hook(qwen_pre, with_kwargs=True)
        inner._create_custom_4d_mask = mask_spy(inner._create_custom_4d_mask)
        undo.append(lambda: inner.__dict__.pop("_create_custom_4d_mask", None))
        for i, layer in enumerate(inner.layers):
            layer.register_forward_hook(fwd(f"qwen_layer_{i:02d}_out"))
            if i in detail_layers:
                p, att = f"qwen_layer_{i:02d}_", layer.self_attn
                layer.input_layernorm.register_forward_hook(fwd(p + "norm1_out", True))
                att.q_proj.register_forward_hook(fwd(p + "q_out", True))
                att.k_proj.register_forward_hook(fwd(p + "k_out", True))
                att.v_proj.register_forward_hook(fwd(p + "v_out", True))
                att.o_proj.register_forward_pre_hook(pre(p + "sdpa_out", True))
                att.o_proj.register_forward_hook(fwd(p + "attn_out", True))
                layer.post_attention_layernorm.register_forward_pre_hook(pre(p + "resid1", True))
                layer.post_attention_layernorm.register_forward_hook(fwd(p + "norm2_out", True))
                layer.mlp.gate_proj.register_forward_hook(fwd(p + "gate_out", True))
                layer.mlp.up_proj.register_forward_hook(fwd(p + "up_out", True))
                layer.mlp.down_proj.register_forward_pre_hook(pre(p + "act_out", True))
                layer.mlp.register_forward_hook(fwd(p + "mlp_out", True))
        inner.norm.register_forward_hook(fwd("qwen_norm_out"))
    proj.register_forward_pre_hook(pre("proj_in"))
    proj.register_forward_hook(fwd("proj_out"))

    def layer0_pre(_m, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[1] > 1:
            rec.put("lm_inputs_embeds", h)

    def lm(name):
        def h(_m, _inp, out):
            rec.put(name, out[0] if isinstance(out, tuple) else out, ("tf",))
        return h

    # expert routing: the scores a gate ranks and the experts torch.topk picks, every step
    def topk(real):
        def f(x, *a, **k):
            out = real(x, *a, **k)
            if st["gate"] is not None:
                rec.step(f"lm_layer_{st['gate']:02d}_gate_scores", x)
                rec.step(f"lm_layer_{st['gate']:02d}_gate_topk", out.indices)
            return out
        return f

    def at_gate(i):
        def h(*_):
            st["gate"] = i
        return h

    core.layers[0].register_forward_pre_hook(layer0_pre, with_kwargs=True)
    for i, layer in enumerate(core.layers):
        layer.register_forward_hook(lm(f"lm_layer_{i:02d}_out"))
        if hasattr(layer.mlp, "gate"):
            layer.mlp.gate.register_forward_pre_hook(at_gate(i))
            layer.mlp.gate.register_forward_hook(at_gate(None))
            lm_mod = sys.modules[type(layer.mlp.gate).__module__]
    core.norm.register_forward_hook(lm("lm_norm_out"))
    real_torch = lm_mod.torch
    lm_mod.torch = Spy(real_torch, topk=topk)
    undo.append(lambda: setattr(lm_mod, "torch", real_torch))

    return lambda: [u() for u in undo]


def load(model_dir, dtype, generation_config=None):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(
        str(model_dir), trust_remote_code=True, use_safetensors=True,
        attn_implementation="eager", torch_dtype=dtype,
    ).eval().cuda()
    for key, value in (generation_config or {}).items():
        setattr(model.generation_config, key, value)
    return tok, model


def arch_facts(model):
    """Constants read from the live modules, so an own implementation need not trust a reading of the code."""
    core = model.model
    sam, clip = core.sam_model, getattr(core, "vision_model", None)
    att = core.layers[0].self_attn
    inv = att.rotary_emb.inv_freq.double().cpu()
    if clip is None:
        q = core.qwen2_model
        inner, cfg = q.model.model, q.model.model.config
        l0 = inner.layers[0]
        rot = getattr(inner, "rotary_emb", None) or l0.self_attn.rotary_emb
        qinv = rot.inv_freq.double().cpu()
        tower = {"qwen": {
            "layers": len(inner.layers), "hidden": cfg.hidden_size, "heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads,
            "ffn": cfg.intermediate_size, "act": cfg.hidden_act, "rms_norm_eps": inner.norm.variance_epsilon,
            "attn_class": type(l0.self_attn).__name__, "rotary_class": type(rot).__name__, "rope_dim": int(qinv.numel() * 2),
            "rope_base_from_inv_freq": float(qinv[1] ** (-qinv.numel())),
            "bias": {n: getattr(l0.self_attn, n).bias is not None for n in ("q_proj", "k_proj", "v_proj", "o_proj")},
            "mlp_bias": {n: getattr(l0.mlp, n).bias is not None for n in ("gate_proj", "up_proj", "down_proj")},
            "queries": {"query_768": list(q.query_768.weight.shape), "query_1024": list(q.query_1024.weight.shape)},
            "sequence": "the SAM tokens of a view row-major (token type 0), then as many queries (type 1); positions 0..2n-1",
            "mask": "a type-0 row sees every type-0 key; a type-1 row sees every type-0 key and the type-1 keys up to itself",
            "output": "the rows of the queries after the final norm",
        }}
    else:
        tower = {"clip": {"pre_ln_eps": clip.pre_layrnorm.eps, "layer_norm_eps": clip.transformer.layers[0].layer_norm1.eps,
                          "position_embedding": list(clip.embeddings.position_embedding.weight.shape),
                          "heads": clip.transformer.layers[0].self_attn.num_heads, "layers": len(clip.transformer.layers),
                          "ffn": clip.transformer.layers[0].mlp.fc1.out_features, "act": "quick_gelu: x * sigmoid(1.702 * x)"}}
    return {
        "sam_pos_embed": list(sam.pos_embed.shape),
        "sam_patch_embed": {"kernel": list(sam.patch_embed.proj.kernel_size), "bias": sam.patch_embed.proj.bias is not None},
        "sam_blocks": [{"window_size": b.window_size, "rel_pos_h": list(b.attn.rel_pos_h.shape),
                        "rel_pos_w": list(b.attn.rel_pos_w.shape), "norm_eps": b.norm1.eps, "heads": b.attn.num_heads,
                        "qkv_bias": b.attn.qkv.bias is not None, "act": f"{type(b.mlp.act).__name__}(approximate={b.mlp.act.approximate})",
                        "mlp_hidden": b.mlp.lin1.out_features} for b in sam.blocks],
        "sam_neck": [f"{type(m).__name__}" + (f"(k={m.kernel_size[0]},pad={m.padding[0]},bias={m.bias is not None})" if hasattr(m, "kernel_size") else f"(eps={m.eps})")
                     for m in sam.neck],
        "sam_net_2": f"k={sam.net_2.kernel_size[0]},stride={sam.net_2.stride[0]},pad={sam.net_2.padding[0]},bias={sam.net_2.bias is not None}",
        "sam_net_3": f"k={sam.net_3.kernel_size[0]},stride={sam.net_3.stride[0]},pad={sam.net_3.padding[0]},bias={sam.net_3.bias is not None}",
        **tower,
        "projector": {"in": core.projector.layers.in_features, "out": core.projector.layers.out_features,
                      "bias": core.projector.layers.bias is not None},
        "lm": {"attn_class": type(att).__name__, "rotary_class": type(att.rotary_emb).__name__, "rope_dim": int(inv.numel() * 2),
               "rope_base_from_inv_freq": float(inv[1] ** (-inv.numel())), "rms_norm_eps": core.norm.variance_epsilon,
               "layers": len(core.layers), "mlp_classes": sorted({type(l.mlp).__name__ for l in core.layers})},
    }


def strip_eos(tok, ids):
    text = tok.decode(ids)
    stop = "<｜end▁of▁sentence｜>"
    return (text[:-len(stop)] if text.endswith(stop) else text).strip()


AXES = [
    ("pixels_u8", "HWC uint8 RGB: the PIL image handed to ToTensor (after ImageOps.pad to base_size)"),
    ("image_decoded_u8", "HWC uint8 RGB: load_image(path).convert('RGB'), before any resize"),
    ("pixels_tiles_u8", "[T,640,640,3] uint8 RGB: the PIL tiles handed to ToTensor, row-major over the grid"),
    ("pixels_tiles", "[T,3,640,640] float32 RGB, ToTensor then Normalize(mean 0.5, std 0.5); input of sam_model in the tile call"),
    ("images_spatial_crop", "[1,2] int64: (columns, rows) of the tile grid, as infer() hands it to generate()"),
    ("pixels", "NCHW float32 RGB, ToTensor then Normalize(mean 0.5, std 0.5); input of sam_model"),
    ("page", "[1,..]: the stage of that name for a later page of a document (--pages), page 0 has the plain name"),
    ("sam_patch_embed", "NHWC [B,64,64,768], conv output permuted by PatchEmbed, before pos_embed"),
    ("_attn_in", "NHWC; window blocks: [B*n_win,14,14,768] after norm1 + zero pad to 70x70, windows row-major"),
    ("_qkv_out", "[..,H,W,2304]; last axis = (q|k|v) x 12 heads x 64, q first"),
    ("_sdpa_out", "NHWC, heads merged (head-major inside C); input of attn.proj; window layout in window blocks"),
    ("_attn_out", "NHWC, output of attn.proj; window layout [B*n_win,14,14,768] in window blocks"),
    ("_attn_branch", "NHWC [B,64,64,768]: attention branch right before 'shortcut + x' (after window_unpartition)"),
    ("_rel_h", "[B*heads, H*W(query), k_h, 1]; added over key rows; computed from UNSCALED q"),
    ("_rel_w", "[B*heads, H*W(query), 1, k_w]; added over key columns; computed from UNSCALED q"),
    ("_resid1", "NHWC [B,64,64,768]: shortcut + attention branch (input of norm2)"),
    ("sam_block", "NHWC [B,64,64,C]"),
    ("sam_neck_out", "NCHW [B,256,64,64]"),
    ("sam_net2_out", "NCHW [B,512,32,32]"),
    ("sam_net3_out", "NCHW [B,1024,16,16]; SAM output, also CLIP's patch_embeds"),
    ("clip_embeddings", "[B,1+N,1024], CLS first then patches row-major; after class + position embedding, before pre-LN"),
    ("clip_pre_ln", "[B,1+N,1024], after pre_layrnorm; input of layer 0"),
    ("clip_layer", "[B,1+N,1024], CLS first; layer 23 is the CLIP output (no post-LN)"),
    ("proj_in", "[B,N,2048] = cat(CLIP patch tokens without CLS, SAM net_3 flattened row-major) on the last axis; "
                "DeepSeek-OCR-2: [B,N,896], the rows of the queries after the final norm"),
    ("qwen_in", "[B,2N,896]: SAM net_3 flattened row-major, then the N queries of the view size"),
    ("qwen_mask", "[B,1,2N,2N] float32, added to the scores: 0 where the row sees the key, the lowest float32 elsewhere"),
    ("qwen_layer", "[B,2N,896]: layer output, rows as qwen_in"),
    ("qwen_norm_out", "[B,2N,896]: after the final RMSNorm; the last N rows are the tower's output"),
    ("_q_out", "[B,2N,896] = 14 heads x 64, with bias, before the rotation"),
    ("_k_out", "[B,2N,128] = 2 heads x 64, with bias, before the rotation; query head h uses key head h // 7"),
    ("_v_out", "[B,2N,128] = 2 heads x 64, with bias"),
    ("_gate_out", "[B,2N,4864]: gate_proj output, before SiLU"),
    ("_up_out", "[B,2N,4864]"),
    ("_act_out", "[B,2N,4864] = silu(gate) * up; input of down_proj"),
    ("proj_out", "[B,N,1280]"),
    ("image_embeds", "[n_img_tokens,1280] in prompt order: rows of 16 tokens + image_newline, then view_seperator"),
    ("lm_inputs_embeds", "[B,n_prompt,1280]: decoder input after the image embeddings were scattered in"),
    ("_gate_scores", "[n_prompt+n_gen-1,64] float32: the expert scores (softmax) this layer's gate handed to torch.topk, teacher-forced full pass"),
    ("_gate_topk", "[n_prompt+n_gen-1,6] int64: the experts torch.topk picked, in the order it returned them (sorted=False)"),
    ("lm_layer", "[B,n_prompt+n_gen-1,1280]: decoder layer output, teacher-forced full pass"),
    ("lm_norm_out", "[B,n_prompt+n_gen-1,1280]: after the final RMSNorm, teacher-forced full pass"),
    ("logits_teacher_forced", "[n_gen,129280]: row t scores generated token t; full pass without KV cache"),
    ("teacher_forced_argmax", "[n_gen] int64: argmax of the teacher-forced logits at every generated position"),
    ("teacher_forced_margin", "[n_gen] float32: top-1 minus top-2 teacher-forced logit at every generated position"),
    ("prompt_token_ids", "[n_prompt] int64, BOS first; image positions hold id 128815"),
    ("images_seq_mask", "[n_prompt] bool, True at image positions"),
    ("generated_token_ids", "[n_gen] int64, greedy, EOS included when emitted"),
    ("image_newline", "[1280]"),
    ("view_seperator", "[1280]"),
    ("attn_query_position", "[n_gen-1] int64, row s: the decode forward that takes generated token s and scores token s+1; "
                            "the position id attention and RoPE got, n_prompt + s"),
    ("attn_ring_positions", "[n_gen-1,W] int64: the absolute position whose key sat in each ring slot when attention ran "
                            "at that step, -1 = slot not filled yet. The cache is the prompt (slots 0..n_prompt-1, in "
                            "order) followed by these W slots; attention goes over all of it, without a mask"),
    ("attn_ring_pos", "[n_gen-1] int64: the module's _ring_pos after the step (the slot the next token overwrites), "
                      "-1 while the ring fills"),
]


# the tile call at image_size 640: T tiles, 40x40 patches, 3x3 windows of 14 after zero padding to 42x42
TILE_AXES = [
    ("sam_pos_embed", "NHWC [1,40,40,768] as get_abs_pos_sam returned it; added to tile_sam_patch_embed, same for every tile"),
    ("clip_pos_embed", "[1,101,1024] as get_abs_pos returned it: row 0 the class row, then the 10x10 grid row-major; same for every tile"),
    ("image_embeds", "[n_local,1280] = image_embeds[:n_local], the woven tile rows: rows*10 lines of columns*10 tokens + image_newline"),
    ("sam_patch_embed", "NHWC [T,40,40,768], conv output permuted by PatchEmbed, before the position table"),
    ("_rel_pos_h", "[q_h,k_h,64] as get_rel_pos returned it: entry [q,k] is row q - k + k_h - 1 of the table get_rel_pos indexes"),
    ("_rel_pos_w", "[q_w,k_w,64] as get_rel_pos returned it: entry [q,k] is row q - k + k_w - 1 of the table get_rel_pos indexes"),
    ("_attn_in", "NHWC; window blocks: [T*9,14,14,768] after norm1 + zero pad to 42x42, tile-major, windows row-major inside a tile"),
    ("_qkv_out", "[..,H,W,2304]; last axis = (q|k|v) x 12 heads x 64, q first"),
    ("_sdpa_out", "NHWC, heads merged (head-major inside C); input of attn.proj; window layout in window blocks"),
    ("_attn_out", "NHWC, output of attn.proj; window layout [T*9,14,14,768] in window blocks"),
    ("_attn_branch", "NHWC [T,40,40,768]: attention branch right before 'shortcut + x' (after window_unpartition cut the padding off)"),
    ("_rel_h", "[T*n_win*heads, H*W(query), k_h, 1], tile-major, then window, then head; computed from UNSCALED q"),
    ("_rel_w", "[T*n_win*heads, H*W(query), 1, k_w], tile-major, then window, then head; computed from UNSCALED q"),
    ("_resid1", "NHWC [T,40,40,768]: shortcut + attention branch (input of norm2)"),
    ("sam_block", "NHWC [T,40,40,C]"),
    ("sam_neck_out", "NCHW [T,256,40,40]"),
    ("sam_net2_out", "NCHW [T,512,20,20]"),
    ("sam_net3_out", "NCHW [T,1024,10,10]; SAM output, also CLIP's patch_embeds"),
    ("proj_out", "[T,100,1280]: tiles row-major over the grid, tokens row-major inside a tile"),
]


def axes_of(name):
    def find(table, n):
        for key, text in table:
            if n == key or (key.startswith("_") and n.endswith(key)) or (not key.startswith("_") and n.startswith(key)):
                return text
        return ""
    if name.startswith("tile_"):
        return find(TILE_AXES, name[5:]) or find(AXES, name[5:])
    return find(AXES, name)


def dump(args):
    import torch
    import transformers
    import torchvision
    import PIL

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    detail = [int(x) for x in args.detail_blocks.split(",") if x != ""]
    spec = MODELS[args.model]
    notes = {}

    # ---------------- pass 1: release regime, through the real infer() ----------------
    tok, model = load(args.model_dir, torch.bfloat16, spec.get("generation_config"))
    mm = sys.modules[type(model).__module__]
    rec = Recorder()
    detail_layers = [int(x) for x in args.detail_layers.split(",") if x != ""]
    undo_hooks = install_hooks(model, rec, detail, args.detail_tiles, args.stage_tiles, detail_layers)
    notes["release_float_buffers"] = {n: str(b.dtype) for n, b in model.named_buffers() if b.is_floating_point()}

    cap, tf_out = {}, []
    orig_generate = model.generate
    config_before = dict(vars(model.config))

    def gen_spy(*a, **k):
        cap["args"], cap["kwargs"] = a, dict(k)
        # what infer() set on the config for the time of generate() (Unlimited-OCR: the ring window)
        cap["config"] = {n: v for n, v in vars(model.config).items()
                         if (n not in config_before or config_before[n] is not v) and isinstance(v, (int, float, str, type(None)))}
        return orig_generate(*a, **k)

    orig_tf_call = mm.BasicImageTransform.__call__

    def tf_spy(self, x):
        y = orig_tf_call(self, x)
        tf_out.append((np.asarray(x).copy(), y.clone()))
        return y

    model.generate = gen_spy
    mm.BasicImageTransform.__call__ = tf_spy
    rec.on = "release"
    t0 = time.time()
    infer_kwargs = spec["infer_pages"] if args.pages else spec["infer"]
    with tempfile.TemporaryDirectory() as tmp:
        if args.pages:
            release_text = model.infer_multi(tok, prompt=args.prompt, image_files=[str(p) for p in args.pages],
                                             output_path=tmp, **infer_kwargs)[0]
        else:
            release_text = model.infer(
                tok, prompt=args.prompt, image_file=str(args.image), output_path=tmp,
                base_size=args.base_size, image_size=args.image_size, crop_mode=not args.no_crop_mode, eval_mode=True,
                **infer_kwargs,
            ).strip()
    notes["release_infer_s"] = round(time.time() - t0, 1)
    rec.on = None
    del model.generate
    mm.BasicImageTransform.__call__ = orig_tf_call
    undo_hooks()

    a, k = cap["args"], cap["kwargs"]
    input_ids = a[0] if a else k.pop("input_ids")
    assert len(k["images"]) == 1, "one image per prompt"
    crop_rel, ori_rel = k["images"][0]
    seq_mask = k["images_seq_mask"]
    n_ori = ori_rel.shape[0]
    ori32 = torch.stack([y for _, y in tf_out[:n_ori]])
    crop32 = torch.stack([y for _, y in tf_out[n_ori:]]) if len(tf_out) > n_ori else torch.zeros(crop_rel.shape)
    assert ori32.dtype == torch.float32 and crop32.dtype == torch.float32
    assert torch.equal(ori32.to(torch.bfloat16), ori_rel.cpu()) and torch.equal(crop32.to(crop_rel.dtype), crop_rel.cpu()), \
        "float32 pixels do not round to the bf16 pixels infer() used"
    gen_kwargs = {kk: v for kk, v in k.items() if kk not in ("images", "images_seq_mask", "images_spatial_crop")}

    def plain(v):
        if isinstance(v, list):
            return [f"{type(p).__name__}({vars(p)})" for p in v]
        return v if isinstance(v, (int, float, bool, str, type(None))) else str(v)

    notes["release_generate_kwargs"] = {kk: plain(v) for kk, v in gen_kwargs.items()}
    release_config = cap["config"]
    if release_config:
        notes["release_config_during_generate"] = release_config
    notes["release_pixels_dtype"] = str(ori_rel.dtype)
    spatial_crop = k["images_spatial_crop"]
    cols, rows = (int(v) for v in spatial_crop[0])
    tiled = cols * rows > 1
    n_tiles = len(tf_out) - n_ori
    assert n_tiles == (cols * rows if tiled else 0), "tile count is not columns x rows"
    input_ids_cpu, seq_mask_cpu = input_ids.cpu(), seq_mask.cpu()
    release = rec.data.pop("release")
    assert ("tile_proj_out" in release) == tiled
    del model, crop_rel, ori_rel, cap, k, a
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- pass 2: fp32 ----------------
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.sdp == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if not args.no_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    tok, model = load(args.model_dir, torch.float32, spec.get("generation_config"))
    lm_gguf = None
    if args.lm_gguf:
        from gguf_weights import replace_decoder
        lm_gguf = replace_decoder(model, args.lm_gguf)
    rec = Recorder()
    install_hooks(model, rec, detail, args.detail_tiles, args.stage_tiles, detail_layers)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    bf16_ok = lambda t: bool(torch.equal(t.to(torch.bfloat16).to(torch.float32), t))
    notes["fp32_params_all_bf16_representable"] = all(bf16_ok(p.data) for p in model.parameters())
    notes["fp32_float_buffers_bf16_representable"] = {n: bf16_ok(b) for n, b in model.named_buffers() if b.is_floating_point()}

    notes["arch"] = arch_facts(model)

    images32 = [(crop32.cuda(), ori32.cuda())]
    n_prompt = input_ids_cpu.shape[1]
    # the release guards with no_repeat_ngram_size, or with a processor of its own (Unlimited-OCR's ngram_window)
    guard = {kk: gen_kwargs[kk] for kk in ("no_repeat_ngram_size", "logits_processor") if kk in gen_kwargs}
    kw = {kk: v for kk, v in gen_kwargs.items() if kk not in guard}
    if args.max_new_tokens:
        kw["max_new_tokens"] = args.max_new_tokens
    notes["release_guard"] = {kk: notes["release_generate_kwargs"][kk] for kk in guard}
    spies = [GuardSpy(p, rec, n_prompt) for p in guard.get("logits_processor", [])]
    if spies:
        guard["logits_processor"] = spies
    # generate() also takes what generation_config.json of the folder asks for; plain greedy says so
    greedy = {"no_repeat_ngram_size": 0}
    gc_file = Path(args.model_dir) / "generation_config.json"
    notes["generation_config"] = {"file": json.loads(gc_file.read_text()) if gc_file.exists() else None,
                                  "not_applied": spec.get("generation_config", {}),
                                  "in_effect": {kk: v for kk, v in model.generation_config.to_diff_dict().items() if kk != "transformers_version"}}
    kept, other = (guard, greedy) if args.guard == "release" else (greedy, guard)
    window = release_config.get("_ring_window")
    if window:
        import hf_window_attention
        probe = hf_window_attention.Probe(model, rec, n_prompt, window, [int(x) for x in args.window_layers.split(",")])

    def generate(extra, phase):
        rec.on = phase
        held = {n: getattr(model.config, n, None) for n in release_config}
        for n, v in release_config.items():
            setattr(model.config, n, v)
        with torch.no_grad(), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            o = model.generate(input_ids_cpu.cuda(), images=images32, images_seq_mask=seq_mask_cpu.cuda(),
                               images_spatial_crop=spatial_crop, output_logits=phase is not None,
                               output_scores=phase is not None, return_dict_in_generate=True, **{**kw, **extra})
        for n, v in held.items():
            setattr(model.config, n, v)
        rec.on = None
        return o, sorted({str(x.message)[:160] for x in w})

    t0 = time.time()
    o, warns = generate(kept, "gen")
    notes["fp32_generate_s"] = round(time.time() - t0, 1)
    notes["fp32_generate_warnings"] = warns
    gen_ids = o.sequences[0, n_prompt:].cpu()
    n_gen = gen_ids.shape[0]
    inc_logits = torch.cat([x.float().cpu() for x in o.logits], 0)
    # every ban generate() applied, whichever processor it came from: the scores it chose from against the raw logits
    applied = []
    for t, (raw, fin) in enumerate(zip(o.logits, o.scores)):
        banned = (torch.isneginf(fin[0]) & ~torch.isneginf(raw[0])).nonzero()[:, 0].tolist()
        if banned:
            top = int(raw[0].argmax())
            applied.append({"step": t, "banned": banned, "unbanned_argmax": top, "changed_output": top in banned})
    fp32_text = strip_eos(tok, gen_ids)
    notes["n_prompt"], notes["n_gen"] = n_prompt, n_gen
    notes["hit_max_new_tokens"] = bool(n_gen >= (kw.get("max_new_tokens") or kw["max_length"] - n_prompt))
    notes["ended_with_eos"] = bool(gen_ids[-1].item() == tok.eos_token_id)
    del o

    # the other guard setting, ids only: does the release guard change this sequence?
    o2, _ = generate(other, None)
    ids2 = o2.sequences[0, n_prompt:].cpu()
    notes["release_guard_changes_fp32_ids"] = not (ids2.shape == gen_ids.shape and bool(torch.equal(ids2, gen_ids)))
    if notes["release_guard_changes_fp32_ids"]:
        m = min(len(ids2), n_gen)
        ne = (ids2[:m] != gen_ids[:m]).nonzero()
        notes["release_guard_first_diff"] = {"position": int(ne[0]) if len(ne) else m,
                                             "n_gen_unguarded" if args.guard == "release" else "n_gen_guarded": len(ids2)}
    del o2

    # ---------------- pass 3: teacher-forced full pass, no KV cache ----------------
    full = torch.cat([input_ids_cpu[0], gen_ids[:-1]])[None].cuda()
    mask_full = torch.cat([seq_mask_cpu[0], torch.zeros(n_gen - 1, dtype=torch.bool)])[None].cuda()

    def forward(**extra):
        with torch.no_grad():
            res = model(input_ids=full, images=images32, images_seq_mask=mask_full, images_spatial_crop=spatial_crop,
                        use_cache=False, return_dict=True, **extra)
        return res.logits[0, n_prompt - 1:].float().cpu()

    def ruled(w):
        return {"attention_mask": hf_window_attention.mask(full.shape[1], n_prompt, w, full.device)}

    rec.on = "tf"
    tf_logits = forward(**ruled(window)) if window else forward()
    rec.on = None
    assert tf_logits.shape == (n_gen, model.config.vocab_size)
    # masks that are not the rule, to see what the comparison with the incremental logits can tell apart
    controls = {**{f"window_{w}": forward(**ruled(w)) for w in (window - 1, window + 1)}, "plain_causal": forward()} if window else {}
    arg = tf_logits.argmax(-1)
    notes["teacher_forced_argmax_mismatches"] = int((arg != gen_ids).sum())
    notes["teacher_forced_vs_incremental_max_abs"] = float((tf_logits - inc_logits).abs().max())
    top2 = tf_logits.topk(2, -1)
    margin = top2.values[:, 0] - top2.values[:, 1]
    notes["teacher_forced_min_top1_top2_margin"] = float(margin.min())
    n_logits = min(n_gen, args.logits_rows) if args.logits_rows else n_gen
    # a DeepSeek-OCR single view that fits keeps the file set it always had
    extra = tiled or n_logits < n_gen or args.model != "deepseek-ocr"
    if extra:
        low = (margin < 0.01).nonzero()[:, 0]
        notes["teacher_forced_margin_below_0.01"] = {
            "count": len(low), "min_at": int(margin.argmin()),
            "positions": [{"t": int(t), "top1": int(top2.indices[t, 0]), "top2": int(top2.indices[t, 1]),
                           "margin": float(margin[t])} for t in low[:64]]}
        notes["logits_rows"] = (f"logits_teacher_forced holds {'all' if n_logits == n_gen else f'the first {n_logits} of'} "
                                f"{n_gen} generated positions (a row is {model.config.vocab_size * 4 / 2**20:.2f} MiB, the "
                                f"cap is --logits-rows {args.logits_rows}); teacher_forced_argmax and teacher_forced_margin "
                                "cover every position")
        steps = {ph: {n: torch.cat(v) for n, v in rec.steps[ph].items()} for ph in ("gen", "tf")}
        gaps, moved = [], []
        for n in sorted(x for x in steps["tf"] if x.endswith("_gate_scores")):
            layer, picked = int(n.split("_")[2]), n.replace("scores", "topk")
            top = steps["tf"][n].topk(steps["tf"][picked].shape[1] + 1, -1).values
            gaps += [(float(v), layer, t) for t, v in enumerate(top[:, -2] - top[:, -1])]
            other = (steps["gen"][picked].sort(-1).values != steps["tf"][picked].sort(-1).values).any(-1).nonzero()[:, 0]
            moved += [{"layer": layer, "position": int(t)} for t in other]
        gaps.sort()
        notes["moe_routing"] = {
            "what": "per decoder layer with a gate and per sequence position (prompt included), teacher-forced pass: last "
                    "picked score minus best rejected score. Near zero the pick is decided by rounding; another fp32 "
                    "implementation may pick the other expert, and its states from that layer and position on then "
                    "differ at the 1e-2..1e-1 level, the logits behind it by up to about 1",
            "pairs": len(gaps), "min_gap": gaps[0][0],
            "gap_below": {str(lim): sum(v < lim for v, _, _ in gaps) for lim in (1e-7, 1e-6, 1e-5, 1e-4)},
            "closest": [{"layer": layer, "position": t, "gap": v} for v, layer, t in gaps[:32]],
            "incremental_vs_teacher_forced": "pass 2 (KV cache) and pass 3 picked other experts at these (layer, position); "
                                             "this is what teacher_forced_vs_incremental_max_abs measures",
            "incremental_picked_other_experts": moved,
        }

    attention, guarded, attn_arrays = None, None, {}
    if window:
        facts, attn_arrays = probe.result()
        attention = {
            "class": type(model.model.layers[0].self_attn).__name__, "window": window, "n_ref": n_prompt,
            "rule": "query position i attends key position j  <=>  j <= i and (j < n_ref or i - j < window). Positions are "
                    "absolute, 0 is BOS; n_ref is the prompt length (BOS, image and text positions). The current token is "
                    "one of the window: it sees itself, the window - 1 generated positions before it and the whole prompt. "
                    "The first window generated tokens see everything before them. RoPE takes the absolute positions",
            "config_during_generate": release_config,
            "teacher_forced_pass": {"what": "pass 3 with the rule as attention_mask; lm_layer_*, lm_norm_out, the gates and "
                                            "logits_teacher_forced are from it", **facts.pop("teacher_forced")},
            "cache_during_generate": facts,
            "full_pass_vs_incremental": hf_window_attention.compare(inc_logits, gen_ids, tf_logits, controls, moved, n_prompt,
                                                                    window, len(model.model.layers)),
        }
    if spies:
        events = applied
        changed = {e["step"] for e in events if e["changed_output"]}
        off = (arg != gen_ids).nonzero()[:, 0].tolist()
        guarded = {
            "processor": notes["release_guard"]["logits_processor"][0], "in_fp32_generation": args.guard == "release",
            "generation_config": notes["generation_config"],
            "step": "index of the generated token being chosen; a processor sees prompt + generated ids so far",
            "events_are": "every ban generate() applied: the release's processor and what generation_config asks for",
            "steps_seen": spies[0].calls, "steps_with_a_ban": len(events),
            "steps_where_the_unbanned_argmax_was_banned": len(changed),
            # the release's processor runs last: a token another processor banned before it is no ban of its own
            "bans_new_at_the_release_processor": len(spies[0].events),
            "fp32_ids_differ_without_it": notes["release_guard_changes_fp32_ids"], "events": events,
            "teacher_forced_argmax_differs_from_generated_at": off[:256],
            "of_those_not_at_a_changed_step": [t for t in off if t not in changed][:256],
        }

    gen, tf = rec.data["gen"], rec.data["tf"]
    assert ("tile_proj_out" in gen) == tiled and ("tile_proj_out" in tf) == tiled
    assert rec.calls["gen"] == rec.calls["tf"]
    for i in detail:  # global blocks never call window_unpartition
        for pfx in ("", "tile_")[:1 + tiled]:
            branch, attn_out = (f"{pfx}sam_block_{i:02d}_{x}" for x in ("attn_branch", "attn_out"))
            if branch not in gen and attn_out in gen:
                gen[branch] = gen[attn_out]
                if attn_out in rec.cut:
                    rec.cut[branch] = rec.cut[attn_out]
    not_f32 = [n for n, t in {**gen, **tf}.items() if t.dtype != torch.float32]
    assert not not_f32, f"non-float32 tensors in the fp32 pass: {not_f32}"
    vision = [n for n in gen if not n.startswith("lm_")]
    notes["in_process_repeat_bitwise_equal"] = {n: bool(torch.equal(gen[n], tf[n])) for n in vision if n in tf}

    files = {}

    def save(name, arr, stage=None):
        arr = np.ascontiguousarray(arr)
        np.save(out / f"{name}.npy", arr)
        files[name] = {"file": f"{name}.npy", "stage": stage or name, "shape": list(arr.shape), "dtype": str(arr.dtype),
                       "axes": axes_of(name), "sha256": sha(arr), "bytes": int(arr.nbytes)}
        if name in rec.cut:
            files[name]["tiles"] = f"first {rec.cut[name]} of {n_tiles}"

    if args.pages:
        save("pixels_u8", np.stack([x for x, _ in tf_out]))
        files["pixels_u8"]["axes"] = "[pages,1024,1024,3] uint8 RGB: the page views handed to ToTensor (after ImageOps.pad)"
    else:
        save("image_decoded_u8", np.asarray(mm.load_image(str(args.image)).convert("RGB")))
        save("pixels_u8", tf_out[0][0])
    save("pixels", ori32.numpy())
    if tiled:
        save("pixels_tiles_u8", np.stack([x for x, _ in tf_out[n_ori:]]))
        save("pixels_tiles", crop32.numpy())
        save("images_spatial_crop", spatial_crop.numpy())
    for n in sorted(gen):
        pfx = "tile_" if n.startswith("tile_") else ""
        m = n[len(pfx):].split("_")
        if m[:2] == ["sam", "block"] and m[-1] == "in" and len(m) == 4 and int(m[2]) > 0:
            prev = f"{pfx}sam_block_{int(m[2]) - 1:02d}_out"
            assert torch.equal(gen[n], gen[prev])
            if int(m[2]) not in detail:  # detail blocks keep their input as a file of its own
                files[n] = {"same_as": prev, "axes": axes_of(n), "shape": list(gen[n].shape), "dtype": "float32"}
                if n in rec.cut:
                    files[n]["tiles"] = f"first {rec.cut[n]} of {n_tiles}"
                continue
        save(n, gen[n].numpy())
    emb = gen["lm_inputs_embeds"][0]
    newline = int(hasattr(model.model, "image_newline"))   # DeepSeek-OCR-2 has no line ends
    save("image_embeds", emb[seq_mask_cpu[0]].numpy())
    if args.pages:
        files["image_embeds"]["axes"] = ("[pages*273,1280] in prompt order, page after page: 16 rows of 16 tokens + "
                                         "image_newline, then view_seperator")
    if tiled:  # forward() scatters local rows, global rows, separator, in that order
        q, g = math.isqrt(gen["tile_proj_out"].shape[1]), math.isqrt(gen["proj_out"].shape[1])
        n_local = int(seq_mask_cpu.sum()) - g * (g + newline) - 1
        assert n_local == (cols * q + newline) * rows * q, "image positions do not match the tile grid"
        save("tile_image_embeds", emb[seq_mask_cpu[0]][:n_local].numpy())
        files["image_embeds"]["axes"] = ("[n_img_tokens,1280] in prompt order: tile_image_embeds, then the global view "
                                         "(rows of 16 tokens + image_newline), then view_seperator" if newline else
                                         "[n_img_tokens,1280] in prompt order: tile_image_embeds (tile after tile, no line "
                                         "ends), then the global view, then view_seperator")
    if newline:
        save("image_newline", model.model.image_newline.detach().cpu().numpy())
    save("view_seperator", model.model.view_seperator.detach().cpu().numpy())
    save("prompt_token_ids", input_ids_cpu[0].numpy())
    save("images_seq_mask", seq_mask_cpu[0].numpy())
    save("generated_token_ids", gen_ids.numpy())
    for n in sorted(tf):
        if n.startswith("lm_layer_") or n == "lm_norm_out":
            save(n, tf[n].numpy())
    save("logits_teacher_forced", tf_logits[:n_logits].numpy())
    if extra:
        if n_logits < n_gen:
            files["logits_teacher_forced"]["axes"] = f"[{n_logits},129280]: the first {n_logits} of n_gen rows; " \
                "row t scores generated token t; full pass without KV cache"
        save("teacher_forced_argmax", arg.numpy())
        save("teacher_forced_margin", margin.numpy())
        for n in sorted(steps["tf"]):
            save(n, steps["tf"][n].numpy())
    for n, t in attn_arrays.items():
        save(n, t.numpy())
    (out / "generated_text.txt").write_text(fp32_text)
    (out / "release_text.txt").write_text(release_text)

    # fp32 vs release drift, per stage (orientation only)
    drift = {}
    for n in sorted(gen):
        if n in release and release[n].shape == gen[n].shape:
            x, y = gen[n].double(), release[n].double()
            d = (x - y).abs()
            drift[n] = {"max_abs": float(d.max()), "rel_l2": float(d.norm() / x.norm()),
                        "max_rel_floor1e-3": float((d / x.abs().clamp_min(1e-3)).max())}
    rel_emb = release["lm_inputs_embeds"][0][seq_mask_cpu[0]].double()
    x = emb[seq_mask_cpu[0]].double()
    d = (x - rel_emb).abs()
    drift["image_embeds"] = {"max_abs": float(d.max()), "rel_l2": float(d.norm() / x.norm()),
                             "max_rel_floor1e-3": float((d / x.abs().clamp_min(1e-3)).max()),
                             "fp32_abs_max": float(x.abs().max()), "fp32_abs_mean": float(x.abs().mean())}
    text_cmp = {"same": fp32_text == release_text, "fp32_chars": len(fp32_text), "release_chars": len(release_text),
                "cer_fp32_vs_release": round(edit_distance(fp32_text, release_text) / max(1, len(release_text)), 4)}
    (out / "compare_release.json").write_text(json.dumps({"text": text_cmp, "drift": drift}, indent=1))

    code = ["config.json", spec.get("encoder", "deepencoder.py"), spec["code"], "modeling_deepseekv2.py",
            "configuration_deepseek_v2.py", "conversation.py", "tokenizer.json", "tokenizer_config.json"]
    code += sorted(p.name for p in Path(args.model_dir).glob("*.safetensors"))
    rev = None
    meta = Path(args.model_dir) / ".cache/huggingface/download/config.json.metadata"
    pin = Path(args.model_dir) / ".hf_revision"   # a snapshot fetched by hand keeps its revision here
    if meta.exists():
        rev = meta.read_text().split("\n")[0].strip()
    elif pin.exists():
        rev = pin.read_text().strip()
    manifest = {
        "case": {"model": spec["repo"],
                 **({"images": [str(p) for p in args.pages], "images_sha256": [sha_file(p) for p in args.pages]} if args.pages else
                    {"image": str(args.image), "image_sha256": sha_file(Path(args.image))}),
                 "prompt": args.prompt, "base_size": args.base_size, "image_size": args.image_size,
                 "crop_mode": not args.no_crop_mode, "images_spatial_crop": spatial_crop.tolist(),
                 "guard": args.guard, "max_new_tokens": args.max_new_tokens, **({"infer_kwargs": infer_kwargs} if infer_kwargs else {})},
        "pixels": "load_image (PIL open + exif_transpose) -> convert RGB -> ImageOps.pad(image, (base_size, base_size), "
                  "color=(127,127,127)) [PIL default method BICUBIC, aspect kept, centered] -> ToTensor -> Normalize(0.5, 0.5). "
                  "float32 here; the release casts this tensor to bf16 before the encoder.",
        "regime": {"weights": "shipped bf16 loaded as float32", "activations": "float32", "autocast": False,
                   "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                   "sdp": args.sdp, "deterministic_algorithms": not args.no_deterministic, "PYTORCH_JIT": os.environ.get("PYTORCH_JIT")},
        "env": {"torch": torch.__version__, "transformers": transformers.__version__, "torchvision": torchvision.__version__,
                "numpy": np.__version__, "pillow": PIL.__version__, "python": platform.python_version(),
                "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                "platform": platform.platform()},
        "model": {"dir": str(args.model_dir), "hf_revision": rev,
                  "files_sha256": {f: sha_file(Path(args.model_dir) / f) for f in code}},
        "notes": notes, "text_vs_release": text_cmp, "image_embeds_vs_release": drift["image_embeds"],
        "files": files,
    }
    if lm_gguf:
        manifest["lm_gguf"] = lm_gguf
        manifest["regime"]["weights"] = "shipped bf16 loaded as float32; decoder matrices from lm_gguf, dequantized by gguf-py"
    if attention:
        manifest["attention"] = attention
    if guarded:
        manifest["guard"] = guarded
    if tiled:
        ts = crop32.shape[-1]
        by_call = {}
        for c in rec.calls["gen"]:
            by_call.setdefault(json.dumps({kk: v for kk, v in c.items() if kk != "table"}), []).append(c["table"])
        manifest["tiles"] = {
            "grid": {"columns": cols, "rows": rows}, "count": n_tiles,
            "order": "row-major: tile t is column t % columns, row t // columns",
            "pixels": f"dynamic_preprocess(image) -> (columns, rows); image.resize(({ts} * columns, {ts} * rows)) [PIL default "
                      f"BICUBIC, aspect not kept, no padding] -> {ts}x{ts} crops row-major -> ToTensor -> Normalize(0.5, 0.5)",
            "image_tokens": {"local": n_local, "global": g * (g + newline), "separator": 1,
                             "local_line": f"{cols * q} tokens + image_newline, {rows * q} lines" if newline else
                                           f"{q * q} tokens a tile, tile after tile, no line ends"},
            "detail_tiles": "all" if not rec.cut else f"internals of the detail blocks hold the first {args.detail_tiles} "
                            f"of {n_tiles} tiles (entries marked 'tiles'); every other tile_ entry holds all tiles"
                            if not args.stage_tiles else
                            f"tile stages hold the first {args.stage_tiles} of {n_tiles} tiles (entries marked 'tiles'); "
                            f"{', '.join('tile_' + n for n in ALL_TILES)} and the tables hold all; internals of the detail "
                            f"blocks: {'none' if args.detail_tiles < 0 else args.detail_tiles or 'all'}",
            # which table every helper call returned, and the F.interpolate call it made, if any
            "tables": [{"tables": t, **json.loads(c)} for c, t in by_call.items()],
        }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(f.get("bytes", 0) for f in files.values())
    print(f"\nwrote {len(files)} entries, {total / 2**20:.0f} MiB to {out}")
    print(json.dumps({"notes": {kk: v for kk, v in notes.items() if not isinstance(v, dict)}, "text": text_cmp,
                      "image_embeds_vs_release": drift["image_embeds"]}, indent=1))


def diff(a, b):
    fa = json.loads((Path(a) / "manifest.json").read_text())["files"]
    fb = json.loads((Path(b) / "manifest.json").read_text())["files"]
    bad = [n for n in sorted(set(fa) | set(fb)) if fa.get(n, {}).get("sha256") != fb.get(n, {}).get("sha256")]
    n_cmp = sum(1 for n in fa if "sha256" in fa[n])
    print(f"{n_cmp} hashed entries; {len(bad)} differ")
    for n in bad:
        line = n
        pa, pb = Path(a) / f"{n}.npy", Path(b) / f"{n}.npy"
        if pa.exists() and pb.exists():
            x, y = np.load(pa).astype(np.float64), np.load(pb).astype(np.float64)
            if x.shape == y.shape:
                line += f"  max_abs {np.abs(x - y).max():.3e}  n_diff {(x != y).sum()}/{x.size}"
        print("  " + line)
    return 1 if bad else 0


def check(d):
    d = Path(d)
    man = json.loads((d / "manifest.json").read_text())
    files = man["files"]
    load = lambda n: np.load(d / f"{n}.npy")
    res = {"every file matches its sha256": all(sha(load(n)) == f["sha256"] for n, f in files.items() if "sha256" in f),
           "same_as targets exist": all(f["same_as"] in files for f in files.values() if "same_as" in f)}
    if "tiles" in man:
        cols, rows = (int(v) for v in load("images_spatial_crop")[0])
        loc, glo = load("tile_proj_out"), load("proj_out")[0]
        ids, mask = load("prompt_token_ids"), load("images_seq_mask")
        t, c = loc.shape[0], loc.shape[2]
        q, g = math.isqrt(loc.shape[1]), math.isqrt(glo.shape[0])
        v2 = "image_newline" not in files   # DeepSeek-OCR-2: no line ends, the tiles one after the other
        if v2:
            local, glo_seq = loc.reshape(-1, c), glo
        else:
            nl = load("image_newline")
            lines = lambda x: np.concatenate([x, np.broadcast_to(nl, (x.shape[0], 1, c))], 1).reshape(-1, c)
            local = lines(loc.reshape(rows, cols, q, q, c).transpose(0, 2, 1, 3, 4).reshape(rows * q, cols * q, c))
            glo_seq = lines(glo.reshape(g, g, c))
        seq = np.concatenate([local, glo_seq, load("view_seperator")[None]])
        res.update({
            "tile count == columns x rows": t == cols * rows == load("pixels_tiles").shape[0] == man["tiles"]["count"],
            "local sequence rebuilt from tile_proj_out": np.array_equal(local, load("tile_image_embeds")),
            "image sequence rebuilt as local, global, view_seperator": np.array_equal(seq, load("image_embeds")),
            "image positions in the prompt == rebuilt length": len(seq) == int(mask.sum()) == int((ids == 128815).sum()),
            "lm_inputs_embeds holds the sequence at the image positions": np.array_equal(load("lm_inputs_embeds")[0][mask], seq),
            "tile_sam_block_00_in == tile_sam_patch_embed + tile_sam_pos_embed":
                np.array_equal(load("tile_sam_block_00_in"), load("tile_sam_patch_embed") + load("tile_sam_pos_embed")),
        })
        net3 = load("tile_sam_net3_out")
        if v2:
            x = load("tile_qwen_in")   # --stage-tiles: holds the first tiles only
            n = x.shape[1] // 2
            res["tile_qwen_in[:, :n] == tile_sam_net3_out (flattened), the same queries behind every tile"] = \
                np.array_equal(x[:, :n], net3[:len(x)].reshape(len(x), net3.shape[1], -1).transpose(0, 2, 1)) and \
                all(np.array_equal(x[i, n:], x[0, n:]) for i in range(len(x)))
            res["tile_proj_in == the last n rows of tile_qwen_norm_out"] = np.array_equal(load("tile_proj_in")[:len(x)], load("tile_qwen_norm_out")[:, n:])
        else:
            emb = load("tile_clip_embeddings")   # --stage-tiles: holds the first tiles only
            res["tile_clip_embeddings[:,1:] == tile_sam_net3_out (flattened) + tile_clip_pos_embed[:,1:]"] = \
                np.array_equal(emb[:, 1:], net3[:len(emb)].reshape(len(emb), net3.shape[1], -1).transpose(0, 2, 1) + load("tile_clip_pos_embed")[:, 1:])
    if "images" in man["case"]:   # a document: forward() lays the pages out one after the other
        n = len(man["case"]["images"])
        nl, sep, ids, mask = load("image_newline"), load("view_seperator"), load("prompt_token_ids"), load("images_seq_mask")
        seq = []
        for i in range(n):
            p = load("proj_out" if i == 0 else f"page{i}_proj_out")[0]
            g, c = math.isqrt(p.shape[0]), p.shape[1]
            seq += [np.concatenate([p.reshape(g, g, c), np.broadcast_to(nl, (g, 1, c))], 1).reshape(-1, c), sep[None]]
        seq, where = np.concatenate(seq), np.nonzero(mask)[0]
        res.update({
            "one 1024 view a page": load("pixels").shape == (n, 3, 1024, 1024) == load("pixels_u8").transpose(0, 3, 1, 2).shape,
            "image sequence rebuilt page after page as rows + image_newline, view_seperator": np.array_equal(seq, load("image_embeds")),
            "image positions: 273 a page, in one run":
                len(seq) == 273 * n == int(mask.sum()) == int((ids == 128815).sum()) == where[-1] - where[0] + 1,
            "lm_inputs_embeds holds the sequence at the image positions": np.array_equal(load("lm_inputs_embeds")[0][mask], seq),
        })
        if man["case"]["prompt"] == MODELS["unlimited-ocr"]["prompt_pages"]:
            res["prompt == BOS, the image positions, 4 text tokens"] = len(ids) == 273 * n + 5 and ids[0] == 0 and where[0] == 1
    if "attention" in man:
        att, ids = man["attention"], load("generated_token_ids")
        n_ref, w = att["n_ref"], att["window"]
        q, ring = load("attn_query_position"), load("attn_ring_positions")
        j = np.arange(n_ref, n_ref + len(ids))
        want = [set(j[(j <= i) & (i - j < w)].tolist()) for i in q.tolist()]
        res.update({
            "one decode step per generated token after the first, at positions n_ref, n_ref+1, ..":
                np.array_equal(q, n_ref + np.arange(len(ids) - 1)),
            "ring slots at every step == the generated positions the rule allows":
                all(set(r[r >= 0].tolist()) == s for r, s in zip(ring, want)),
            "n_ref == prompt length": n_ref == len(load("prompt_token_ids")),
        })
    if "guard" in man:
        ids, arg = load("generated_token_ids"), load("teacher_forced_argmax")
        ev = man["guard"]["events"]
        res.update({
            "no generated token is one the guard banned at its step": all(int(ids[e["step"]]) not in e["banned"] for e in ev),
            "teacher-forced argmax == generated ids except where the guard banned the argmax or the manifest says so":
                set(np.nonzero(arg != ids)[0].tolist()) <= {e["step"] for e in ev if e["changed_output"]}
                | set(man["guard"]["of_those_not_at_a_changed_step"]),
        })
    for name, ok in res.items():
        print(("ok    " if ok else "FAIL  ") + name)
    return 0 if all(res.values()) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=list(MODELS), default="deepseek-ocr")
    ap.add_argument("--model-dir", type=Path, help="default: the model's directory under " + str(HF_MODELS))
    ap.add_argument("--image", type=Path, default=IMAGE)
    ap.add_argument("--pages", type=Path, nargs="+", help="unlimited-ocr: the page images of one document, through infer_multi()")
    ap.add_argument("--prompt", help="default: the eval harness's prompt for the model")
    ap.add_argument("--base-size", type=int, default=1024)
    ap.add_argument("--image-size", type=int, help="side of a tile (default: 640, for deepseek-ocr-2 768)")
    ap.add_argument("--no-crop-mode", action="store_true")
    ap.add_argument("--out", default="v1-test1-view")
    ap.add_argument("--guard", choices=["none", "release"],
                    help="none: plain greedy; release: keep infer()'s repetition guard "
                         "(default: none for deepseek-ocr, release for unlimited-ocr)")
    ap.add_argument("--max-new-tokens", type=int,
                    help="0: the length limit infer() passes (default: 2048 for deepseek-ocr, 0 for unlimited-ocr)")
    ap.add_argument("--sdp", choices=["math", "default"], default="math")
    ap.add_argument("--no-deterministic", action="store_true")
    ap.add_argument("--detail-blocks", default="0,2", help="SAM blocks whose internals are dumped")
    ap.add_argument("--detail-layers", default="0,23", help="deepseek-ocr-2: layers of the second tower whose internals are dumped")
    ap.add_argument("--detail-tiles", type=int, default=2,
                    help="tile call: tiles whose detail-block internals are kept (0: all, about 0.2 GB a tile; -1: none)")
    ap.add_argument("--stage-tiles", type=int, default=0,
                    help="tile call: tiles whose stages are kept (0: all); tile_sam_net3_out and tile_proj_out stay whole")
    ap.add_argument("--window-layers", default="0,11",
                    help="unlimited-ocr: decoder layers whose cached keys are compared bit for bit while generating")
    ap.add_argument("--logits-rows", type=int, default=512,
                    help="generated positions with full teacher-forced logits (0: all, 0.49 MiB a row)")
    ap.add_argument("--lm-gguf", type=Path, help="pass 2 and 3 run with the decoder weights of this quantized file, "
                                                 "dequantized (gguf_weights.py); pass 1 stays the release")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"))
    ap.add_argument("--check", metavar="DIR")
    args = ap.parse_args()
    spec = MODELS[args.model]
    args.model_dir = args.model_dir or HF_MODELS / spec["repo"]
    if args.pages:
        assert "infer_pages" in spec, "--pages: only unlimited-ocr has infer_multi()"
        args.prompt = args.prompt or spec["prompt_pages"]
        args.image_size, args.no_crop_mode = spec["infer_pages"]["image_size"], True
    for name in ("prompt", "guard", "max_new_tokens", "image_size"):
        if getattr(args, name) is None:
            setattr(args, name, spec.get(name, 640))
    sys.exit(diff(*args.diff) if args.diff else check(args.check) if args.check else dump(args))
