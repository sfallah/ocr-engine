#!/usr/bin/env python3
"""fp32 goldens from the original HF implementation of Baidu's Unlimited-OCR-2 (baidu/Unlimited-OCR-2, HF main).

Unlimited-OCR-2 has its own generation loop (_uocr_generate, not HF generate()), takes several pages in one
prompt and replaces the decoder attention by routed block-sparse attention (DASH) with a 2-axis position
encoding. dump_hf_goldens.py is built around generate() and one image a prompt, so this model gets this tool.
The rules are the same: the shipped code runs unchanged; tensors are taken with forward hooks and with recording
wrappers around module-level functions the code calls by name; no model math is reimplemented for a dump.

Pass 1 (release):        model.infer() as the eval runs it (bf16, Triton prefill if it imports). Recorded: what
                         _uocr_build_inputs returns, the float32 pixels before its bf16 cast, the arguments infer()
                         hands to _uocr_generate, the text and the ids.
Pass 2 (fp32):           a fresh float32 load, _uocr_generate called with those arguments and the float32 pixels,
                         the dense attend path (use_triton off). Per step: the raw logits' top 2, what each guard did,
                         the routing of every layer, the decode candidate row, the (tok, page) the state machine gave.
                         A second run with the other n-gram setting (ids only) says whether the n-gram guard changes
                         the fp32 ids.
Pass 3 (teacher-forced): one fp32 prefill over prompt + generated ids, set up as _uocr_generate sets up its prefill.
                         Layer outputs, final norm, logits, routing of every layer, and the internals of the detail
                         layers (attention input, q/k/v after rotation, router vectors, block scores, candidates,
                         attention output before o_proj), the position tables and page metadata.

    dump_uocr2_goldens.py --image test-1.jpeg --out uocr2-test1
    dump_uocr2_goldens.py --image p1.png p2.png p3.png --out uocr2-doc3
    dump_uocr2_goldens.py --image p1.png p2.png --crop-mode true --out uocr2-doc2-tiles
    dump_uocr2_goldens.py --check dir

Environment: hf_requirements_unlimited2.txt. Runs only with none of the reference's inference-changing environment
variables set.
"""
import os

os.environ.setdefault("PYTORCH_JIT", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import gc
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

# variables the reference reads that change what inference computes (plan 4.8); none may be set
BAD_ENV = ("DASH_STAGE0", "PAGE_SCOPE_PREFILL", "GATHER_ATTN_TRITON", "INDEXER_SCORE_TRITON")
BAD_PREFIX = ("DASH_", "SPARSE_", "WARMUP_")

PAGE_ID, IMAGE_ID = 128827, 128815

# the values inference runs with (plan table 4.8); --check and the dump compare the live model with them
EXPECT = {
    "infer_params": {"idx_scale": 128.0 / math.sqrt(128), "floor": 1e-4, "sigma": 1.0, "K": 12, "topm": 16},
    "router": {"stage0": "head_cls", "block_size": 32, "local_blocks": 4, "local_window": 128, "image_only": True,
               "index_dim": 128, "scale": 1 / math.sqrt(128), "q_norm_eps": 1e-6, "k_norm_eps": 1e-6},
    "rope": {"n_tok": 63, "page_pairs": 1, "base_tok": 10000.0, "base_page": 256.0, "tok_freq_mode": "resample",
             "page_mod": 2},
    "indexer": {"image_bucket_constraint": True, "rope_mode": "page2d", "per_page_image_tokens": 273,
                "page_token_id": PAGE_ID, "image_token_id": IMAGE_ID},
    "attn": {"main_rope_mode": "page2d"},
    "page_scope_prefill_while_on": True,
}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(b)))
    return a == b


def compare_facts(facts):
    """Every live value against EXPECT; returns the list of differences."""
    bad = []
    for li, p in enumerate(facts["infer_params"]):
        bad += [f"layer {li} _infer_params.{k}: {p[k]} != {v}" for k, v in EXPECT["infer_params"].items() if not close(p[k], v)]
    for li, r in enumerate(facts["router"]):
        bad += [f"layer {li} router.{k}: {r[k]} != {v}" for k, v in EXPECT["router"].items() if not close(r[k], v)]
    for which in ("rope_main", "rope_indexer"):
        for li, r in enumerate(facts[which]):
            bad += [f"layer {li} {which}.{k}: {r[k]} != {v}" for k, v in EXPECT["rope"].items() if not close(r[k], v)]
    for li, r in enumerate(facts["indexer"]):
        bad += [f"layer {li} indexer.{k}: {r[k]} != {v}" for k, v in EXPECT["indexer"].items() if not close(r[k], v)]
    for li, r in enumerate(facts["attn"]):
        bad += [f"layer {li} attn.{k}: {r[k]} != {v}" for k, v in EXPECT["attn"].items() if not close(r[k], v)]
    if facts["page_scope_prefill_while_on"] is not True:
        bad.append(f"_PAGE_SCOPE_PREFILL while on: {facts['page_scope_prefill_while_on']}")
    if not facts["inv_main_equals_indexer"]:
        bad.append("main and indexer inv_tok / inv_page differ")
    return bad


def load(model_dir, dtype):
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=dtype).eval().cuda()
    return tok, model


def modules(model):
    mm = sys.modules[type(model).__module__]
    dv2 = sys.modules[mm.configure_dash_inference.__module__]
    base = dv2._base
    return mm, dv2, base


def live_facts(model, dv2, base):
    """Read while configure_dash_inference is on."""
    layers = model.model.layers
    f = {"infer_params": [], "router": [], "rope_main": [], "rope_indexer": [], "indexer": [], "attn": [],
         "use_triton": []}
    inv = {}
    for li, l in enumerate(layers):
        a = l.self_attn
        r, idx = a.dash_router, a.indexer
        f["infer_params"].append({k: (float(v) if isinstance(v, float) else v) for k, v in r._infer_params.items()})
        f["router"].append({"stage0": r.stage0, "block_size": r.block_size, "local_blocks": r.local_blocks,
                            "local_window": r.local_window, "image_only": r.image_only, "index_dim": r.index_dim,
                            "scale": float(r._scale), "q_norm_eps": float(r.q_norm.eps), "k_norm_eps": float(r.k_norm.eps)})
        f["use_triton"].append(bool(r.use_triton))
        for which, mod in (("rope_main", a.rotary_emb_2d_main), ("rope_indexer", idx.rotary_emb_2d)):
            f[which].append({"n_tok": mod.n_tok, "page_pairs": mod.page_pairs, "base_tok": float(mod.base_tok),
                             "base_page": float(mod.base_page), "tok_freq_mode": mod.tok_freq_mode,
                             "page_mod": mod.page_mod})
            inv.setdefault(which, []).append((mod.inv_tok.detach().float().cpu().numpy(),
                                              mod.inv_page.detach().float().cpu().numpy()))
        f["indexer"].append({"image_bucket_constraint": bool(idx.image_bucket_constraint), "rope_mode": idx.rope_mode,
                             "per_page_image_tokens": int(idx.per_page_image_tokens),
                             "page_token_id": idx.page_token_id, "image_token_id": idx.image_token_id})
        f["attn"].append({"main_rope_mode": a.main_rope_mode})
    f["page_scope_prefill_while_on"] = bool(base._PAGE_SCOPE_PREFILL)
    ref_t, ref_p = inv["rope_main"][0]
    f["inv_main_equals_indexer"] = all(np.array_equal(t, ref_t) and np.array_equal(p, ref_p)
                                       for which in inv for t, p in inv[which])
    live = getattr(model.config, "sparse_attention_config", None) or {}
    f["checkpoint_sparse_config"] = dv2._CKPT_SP.get(id(live))
    f["constants"] = {"_ENTMAX_NEG": dv2._ENTMAX_NEG, "_SCORE_NEG": dv2._SCORE_NEG, "_MASK_NEG": dv2._MASK_NEG,
                      "_ACT_CLAMP": dv2._ACT_CLAMP}
    return f, ref_t, ref_p


def dump(args):
    import torch
    import transformers
    import PIL
    from transformers.cache_utils import DynamicCache

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    images = [str(p) for p in args.image]
    crop = {"auto": None, "true": True, "false": False}[args.crop_mode]
    window = args.ngram_window or (1024 if len(images) > 1 else 128)
    detail = [int(x) for x in args.detail_layers.split(",") if x != ""]
    notes, files = {}, {}

    # ---------------- pass 1: release, through the real infer() ----------------
    tok, model = load(args.model_dir, torch.bfloat16)
    mm, dv2, base = modules(model)
    cap, tf_out = {}, []
    real_build, real_tf, real_gen = mm._uocr_build_inputs, mm.BasicImageTransform.__call__, model._uocr_generate

    def build_spy(*a, **k):
        r = real_build(*a, **k)
        cap["build"] = r
        cap["build_kwargs"] = {kk: v for kk, v in k.items() if isinstance(v, (int, float, bool, str, type(None)))}
        return r

    def tf_spy(self, x):
        y = real_tf(self, x)
        tf_out.append((np.asarray(x).copy(), y.clone()))
        return y

    def gen_spy(*a, **k):
        cap["gen_args"], cap["gen_kwargs"] = a, dict(k)
        return real_gen(*a, **k)

    mm._uocr_build_inputs, mm.BasicImageTransform.__call__, model._uocr_generate = build_spy, tf_spy, gen_spy
    t0 = time.time()
    rel = model.infer(tok, image_file=images if len(images) > 1 else images[0], eval_mode=True, return_dict=True,
                      no_repeat_ngram_size=args.ngram, ngram_window=window, crop_mode=crop)
    notes["release_infer_s"] = round(time.time() - t0, 1)
    mm._uocr_build_inputs, mm.BasicImageTransform.__call__ = real_build, real_tf
    del model._uocr_generate
    rel_triton = [bool(l.self_attn.dash_router.use_triton) for l in model.model.layers]
    notes["release"] = {k: rel[k] for k in ("finish_reason", "num_pages_out", "expected_pages", "prompt")}
    notes["release"]["use_triton"] = rel_triton[0] if len(set(rel_triton)) == 1 else rel_triton
    input_ids, (crop_rel, ori_rel), seq_mask, spatial = cap["build"]
    gen_kwargs = cap["gen_kwargs"]
    notes["generate_kwargs"] = {k: (sorted(v) if isinstance(v, set) else v) for k, v in gen_kwargs.items()}
    notes["build_inputs_kwargs"] = cap["build_kwargs"]

    # float32 pixels: per page the global view first, then its tiles (the order _uocr_build_inputs transforms them)
    sp = spatial.tolist()
    glob32, tiles32, glob_u8, tiles_u8, i = [], [], [], [], 0
    for w, h in sp:
        glob_u8.append(tf_out[i][0]); glob32.append(tf_out[i][1]); i += 1
        n = w * h if (w > 1 or h > 1) else 0
        for _ in range(n):
            tiles_u8.append(tf_out[i][0]); tiles32.append(tf_out[i][1]); i += 1
    assert i == len(tf_out), "transform calls do not match the page layout"
    ori32 = torch.stack(glob32)
    crop32 = torch.stack(tiles32) if tiles32 else torch.zeros(crop_rel.shape)
    assert ori32.dtype == torch.float32
    assert torch.equal(ori32.to(torch.bfloat16), ori_rel) and torch.equal(crop32.to(torch.bfloat16), crop_rel), \
        "float32 pixels do not round to the bf16 pixels infer() used"
    rel_ids, rel_text = list(rel["token_ids"]), rel["text"]
    del model, rel, cap, crop_rel, ori_rel
    gc.collect(); torch.cuda.empty_cache()

    # ---------------- fp32 regime ----------------
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    tok, model = load(args.model_dir, torch.float32)
    lm_gguf = None
    if args.lm_gguf:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gguf_weights import replace_decoder
        lm_gguf = replace_decoder(model, args.lm_gguf)
    mm, dv2, base = modules(model)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    layers = model.model.layers
    for l in layers:
        l.self_attn.dash_router.use_triton = False
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from dump_hf_goldens import arch_facts
        notes["arch"] = arch_facts(model)
    except Exception as e:  # the vision part is v1's; a failure here is reported, not fatal
        notes["arch_error"] = repr(e)

    # facts, read with the inference mode on
    state = dv2.configure_dash_inference(model.model, True, topm=gen_kwargs.get("dash_topm", 16))
    facts, inv_tok, inv_page = live_facts(model, dv2, base)
    dv2.configure_dash_inference(model.model, False, state=state)
    facts_bad = compare_facts(facts)

    # ---------------- recording wrappers (pass 2 and 3) ----------------
    st = {"phase": None, "layer": None, "in_router": False}
    rec = {}          # phase -> name -> list of tensors

    def put(name, t):
        if st["phase"] is not None:
            rec.setdefault(st["phase"], {}).setdefault(name, []).append(t.detach().to("cpu"))

    def det():
        return st["phase"] == "tf" and st["layer"] in detail

    undo = []

    def wrap(mod, name, make):
        orig = getattr(mod, name)
        setattr(mod, name, make(orig))
        undo.append(lambda: setattr(mod, name, orig))

    def attn_pre(i):
        def h(*_a, **_k):
            st["layer"] = i
        return h

    for i, l in enumerate(layers):
        l.self_attn.register_forward_pre_hook(attn_pre(i))

    def route_spy(orig):
        def f(sc, cand, p):
            topi, bias, valid = orig(sc, cand, p)
            put(f"route_{st['layer']:02d}_topi", topi[0].to(torch.int32))
            put(f"route_{st['layer']:02d}_bias", bias[0])
            put(f"route_{st['layer']:02d}_valid", valid[0])
            if det():
                put(f"lm_layer_{st['layer']:02d}_block_scores", sc[0])
                put(f"lm_layer_{st['layer']:02d}_cand", (cand[0] if cand is not None else torch.ones_like(sc[0], dtype=torch.bool)))
            return topi, bias, valid
        return f

    def router_spy(orig):
        def f(router, hs, pe):
            st["in_router"] = True
            q, k = orig(router, hs, pe)
            st["in_router"] = False
            if det():
                put(f"lm_layer_{st['layer']:02d}_idx_q", q[0]); put(f"lm_layer_{st['layer']:02d}_idx_k", k[0])
            return q, k
        return f

    def rope_spy(orig):
        def f(q, k, cos, sin, *a, **kw):
            qo, ko = orig(q, k, cos, sin, *a, **kw)
            if det() and not st["in_router"]:
                put(f"lm_layer_{st['layer']:02d}_q_rot", qo[0]); put(f"lm_layer_{st['layer']:02d}_k_rot", ko[0])
            return qo, ko
        return f

    def cand_spy(orig):
        def f(*a, **k):
            c = orig(*a, **k)
            if st["phase"] == "tf" and st["layer"] == 0:
                put("prefill_block_cand", c[0] if c is not None else torch.zeros(0, dtype=torch.bool))
            return c
        return f

    wrap(dv2, "_infer_route_select", route_spy)
    wrap(dv2, "_router_qk", router_spy)
    wrap(dv2, "_llama_apply_rotary_pos_emb", rope_spy)
    wrap(dv2, "_dash_block_cand", cand_spy)

    idx0, att0 = layers[0].self_attn.indexer, layers[0].self_attn

    def coords_spy(orig):
        def f(*a, **k):
            r = orig(*a, **k)
            if r is not None:
                put("coords_tok", r[0][0]); put("coords_page", r[1][0])
                put("pf_cnt", idx0._page_rope_meta["pf_cnt"][0])
            return r
        return f

    def pageids_spy(orig):
        def f(*a, **k):
            itm, ipi, qpi = orig(*a, **k)
            if st["phase"] == "tf" and st["layer"] == 0:
                put("image_page_ids", ipi[0]); put("query_page_ids", qpi[0]); put("image_token_mask", itm[0])
            return itm, ipi, qpi
        return f

    wrap(idx0, "_build_page_rope_pos", coords_spy)
    wrap(idx0, "_build_page_aware_ids", pageids_spy)

    def main_rope_hook(_m, inp, outp):
        put("step_tok", inp[1][0].reshape(-1)); put("step_page", inp[2][0].reshape(-1))
        if st["phase"] == "tf":
            put("rope_cos", outp[0][0]); put("rope_sin", outp[1][0])

    def idx_rope_hook(_m, _inp, outp):
        if st["phase"] == "tf":
            put("idx_rope_cos", outp[0][0]); put("idx_rope_sin", outp[1][0])

    att0.rotary_emb_2d_main.register_forward_hook(main_rope_hook)
    idx0.rotary_emb_2d.register_forward_hook(idx_rope_hook)

    def fwd(name, only_detail=True, i=None):
        def h(_m, _inp, o):
            if st["phase"] == "tf" and (not only_detail or i in detail):
                put(name, o[0] if isinstance(o, tuple) else o)
        return h

    def pre(name, i):
        def h(_m, inp):
            if st["phase"] == "tf" and i in detail:
                put(name, inp[0])
        return h

    def layer0_pre(_m, args_, kwargs):
        h = args_[0] if args_ else kwargs["hidden_states"]
        if st["phase"] == "tf":
            put("lm_inputs_embeds", h[0])

    layers[0].register_forward_pre_hook(layer0_pre, with_kwargs=True)
    for i, l in enumerate(layers):
        p = f"lm_layer_{i:02d}_"
        l.register_forward_hook(fwd(p + "out", False, i))
        l.input_layernorm.register_forward_hook(fwd(p + "attn_in", True, i))
        l.self_attn.v_proj.register_forward_hook(fwd(p + "v", True, i))
        l.self_attn.o_proj.register_forward_pre_hook(pre(p + "attn_core_out", i))
        l.self_attn.register_forward_hook(fwd(p + "attn_out", True, i))
    model.model.norm.register_forward_hook(fwd("lm_norm_out", False))

    # MoE gate: the scores torch.topk ranks and the experts it picks
    gate_mod = sys.modules[type(layers[1].mlp.gate).__module__]
    real_torch = gate_mod.torch

    class TorchSpy:
        def __getattr__(self, n):
            return getattr(real_torch, n)

        @staticmethod
        def topk(x, *a, **k):
            o = real_torch.topk(x, *a, **k)
            if st.get("gate") is not None:
                put(f"lm_layer_{st['gate']:02d}_gate_scores", x)
                put(f"lm_layer_{st['gate']:02d}_gate_topk", o.indices)
            return o

    gate_mod.torch = TorchSpy()
    undo.append(lambda: setattr(gate_mod, "torch", real_torch))

    def at_gate(i):
        def h(*_):
            st["gate"] = i
        return h

    for i, l in enumerate(layers):
        if hasattr(l.mlp, "gate"):
            l.mlp.gate.register_forward_pre_hook(at_gate(i))
            l.mlp.gate.register_forward_hook(at_gate(None))

    # guards and logits, in _uocr_generate
    events, eos_banned = [], [0]

    def ngram_spy(orig):
        def f(logits, gen, *a, **k):
            o = orig(logits.clone(), gen, *a, **k)
            banned = torch.isinf(o) & ~torch.isinf(logits)
            if st["phase"] == "gen" and bool(banned.any()):
                ids = banned.nonzero()[:, 0].tolist()
                events.append({"step": len(gen), "guard": "ngram", "banned": ids, "raw_argmax": int(logits.argmax()),
                               "changed_output": int(logits.argmax()) in ids})
            return o
        return f

    def page_spy(orig):
        def f(logits, gen, *a, **k):
            o = orig(logits.clone(), gen, *a, **k)
            if st["phase"] == "gen":
                fin = torch.isfinite(o)
                if not bool(fin.all()):
                    kept = fin.nonzero()[:, 0].tolist()
                    changed = int(o.argmax()) != int(logits.argmax())
                    if len(kept) <= 2 or changed:
                        events.append({"step": len(gen), "guard": "page", "allowed" if len(kept) <= 2 else "banned":
                                       kept if len(kept) <= 2 else (~fin & torch.isfinite(logits)).nonzero()[:, 0].tolist(),
                                       "raw_argmax": int(logits.argmax()), "changed_output": changed})
                    else:
                        eos_banned[0] += 1   # EOS banned before the last page, argmax unaffected
            return o
        return f

    wrap(mm, "_uocr_no_repeat_ngram", ngram_spy)
    wrap(mm, "_uocr_page_count_guard", page_spy)

    def allow_spy(orig):
        def f(indexer, ids, cache):
            r = orig(indexer, ids, cache)
            if st["phase"] == "gen" and r is not None:
                put("decode_allow", r[0])
                put("decode_qpage", (cache._uocr_pg["mcum"] - 1 - cache._uocr_pg["pp"])[0:1])
            return r
        return f

    wrap(mm, "_uocr_dash_decode_allow", allow_spy)

    def head_hook(_m, _inp, o):
        if st["phase"] == "gen":
            v, ix = o.float()[0, -1].topk(2)
            put("step_top2_values", v); put("step_top2_ids", ix.to(torch.int32))

    model.lm_head.register_forward_hook(head_hook)

    # ---------------- pass 2: fp32 generation ----------------
    imgs32 = (crop32, ori32)
    kw = dict(gen_kwargs)
    kw.pop("stream", None)
    st["phase"] = "gen"
    t0 = time.time()
    with torch.no_grad():
        res = model._uocr_generate(tok, input_ids, imgs32, seq_mask, spatial, stream=False, **kw)
    notes["fp32_generate_s"] = round(time.time() - t0, 1)
    st["phase"] = None
    gen_ids = list(res["token_ids"])
    n_prompt, n_gen = input_ids.numel(), len(gen_ids)
    notes["fp32"] = {k: res[k] for k in ("finish_reason", "num_pages_out", "expected_pages")}
    notes["n_prompt"], notes["n_gen"] = n_prompt, n_gen

    # the other n-gram setting, ids only
    other = dict(kw)
    other["ngram_size"] = 0 if kw.get("ngram_size", 0) else 35
    with torch.no_grad():
        res2 = model._uocr_generate(tok, input_ids, imgs32, seq_mask, spatial, stream=False, **other)
    ids2 = list(res2["token_ids"])
    notes["ngram_guard_changes_fp32_ids"] = ids2 != gen_ids
    if ids2 != gen_ids:
        m = min(len(ids2), n_gen)
        first = next((t for t in range(m) if ids2[t] != gen_ids[t]), m)
        notes["ngram_guard_first_diff"] = {"position": first, "n_gen_other": len(ids2),
                                           "other_ngram_size": other["ngram_size"]}
    del res2

    # ---------------- pass 3: teacher-forced fp32 prefill ----------------
    cfg = model.config
    saved = (getattr(cfg, "_ring_window", None), getattr(cfg, "sliding_window", None))
    cfg._ring_window = None
    cfg.sliding_window = None
    state = dv2.configure_dash_inference(model.model, True, topm=kw.get("dash_topm", 16))
    full = torch.tensor([input_ids.tolist() + gen_ids])
    S = full.shape[1]
    mask_full = torch.cat([seq_mask, torch.zeros(n_gen, dtype=torch.bool)])[None]
    dev = model.lm_head.weight.device
    st["phase"] = "tf"
    with torch.no_grad():
        o = model.model(input_ids=full.to(dev), past_key_values=DynamicCache(), use_cache=True,
                        position_ids=torch.arange(S, device=dev)[None], return_dict=True,
                        images=[(crop32.to(dev), ori32.to(dev), spatial)], images_seq_mask=mask_full.to(dev),
                        images_spatial_crop=spatial)
        st["phase"] = None
        hid = o.last_hidden_state[0, n_prompt - 1:]           # rows that predict gen[0..n_gen-1] and then EOS
        n_rows = hid.shape[0]
        keep = min(n_rows, args.logits_rows) if args.logits_rows else n_rows
        argmax, margin, top1, kept_logits = [], [], [], []
        for c0 in range(0, n_rows, 256):
            lg = model.lm_head(hid[c0:c0 + 256]).float()
            t2 = lg.topk(2, -1)
            argmax.append(t2.indices[:, 0].cpu()); margin.append((t2.values[:, 0] - t2.values[:, 1]).cpu())
            top1.append(t2.values[:, 0].cpu())
            if c0 < keep:
                kept_logits.append(lg[:max(0, keep - c0)].cpu())
    dv2.configure_dash_inference(model.model, False, state=state)
    cfg._ring_window, cfg.sliding_window = saved
    [u() for u in undo]
    tf_argmax, tf_margin, tf_top1 = torch.cat(argmax), torch.cat(margin), torch.cat(top1)
    tf_logits = torch.cat(kept_logits)[:keep]
    target = torch.tensor(gen_ids + [tok.eos_token_id])
    notes["teacher_forced_argmax_mismatches"] = int((tf_argmax != target).sum())
    notes["teacher_forced_mismatch_positions"] = (tf_argmax != target).nonzero()[:, 0].tolist()[:64]
    notes["teacher_forced_min_top1_top2_margin"] = float(tf_margin.min())
    inc_top1 = torch.stack(rec["gen"]["step_top2_values"])[:, 0]
    nn_ = min(len(inc_top1), n_rows)
    notes["teacher_forced_vs_incremental_top1_max_abs"] = float((tf_top1[:nn_] - inc_top1[:nn_]).abs().max())
    low = (tf_margin < 0.01).nonzero()[:, 0]
    notes["teacher_forced_margin_below_0.01"] = {"count": len(low), "positions": [
        {"t": int(t), "margin": float(tf_margin[t])} for t in low[:64]]}

    tf, gn = rec["tf"], rec["gen"]
    one = lambda name: (lambda v: (v[0] if len(v) == 1 else None))(tf[name])

    # routing: pass 3 rows against pass 2 (prefill call + one call a decode step), every layer
    route_cmp, route_tf, route_gen = [], {}, {}
    for li in range(len(layers)):
        p = f"route_{li:02d}_"
        tt, tb, tv = (one(p + x) for x in ("topi", "bias", "valid"))
        assert tt is not None and tt.shape[0] == S, f"layer {li}: teacher-forced routing shape"
        route_tf[li] = (tt, tb, tv)
        gt = gn[p + "topi"]; gv = gn[p + "valid"]; gb = gn[p + "bias"]
        # pass 2: prefill [n_prompt, K] then decode steps [1, K'] for positions n_prompt .. n_prompt + n_gen - 1
        rows_t = [gt[0]] + gt[1:]
        rows_v = [gv[0]] + gv[1:]
        rows_b = [gb[0]] + gb[1:]
        pos = 0
        sc = one(f"lm_layer_{li:02d}_block_scores") if li in detail else None
        for t_, v_, b_ in zip(rows_t, rows_v, rows_b):
            for r in range(t_.shape[0]):
                a_ = sorted(t_[r][v_[r]].tolist()); b2 = sorted(tt[pos][tv[pos]].tolist())
                if a_ != b2:
                    route_cmp.append({"layer": li, "position": pos, "incremental": a_, "teacher_forced": b2})
                pos += 1
        assert pos == S, f"layer {li}: pass-2 routing covers {pos} positions, pass 3 {S}"
        route_gen[li] = None
    notes["routing_incremental_vs_teacher_forced"] = {
        "what": "selected (valid) remote blocks per layer and position: pass 2 (prefill, then one decode step a "
                "position) against pass 3 (one prefill over prompt + generated ids)",
        "differences": len(route_cmp), "first": route_cmp[:64]}

    # cut gaps of the teacher-forced routing (detail layers, where the scores are kept)
    gaps = []
    for li in detail:
        sc, cand = one(f"lm_layer_{li:02d}_block_scores"), one(f"lm_layer_{li:02d}_cand")
        ip = facts["infer_params"][li]
        x = torch.where(cand & (sc > dv2._SCORE_NEG * 0.5), sc * ip["idx_scale"], torch.full_like(sc, float("-inf")))
        srt = x.sort(-1, descending=True).values
        for rank in (ip["K"], ip["topm"]):
            if srt.shape[1] > rank:
                g = srt[:, rank - 1] - srt[:, rank]
                ok = torch.isfinite(g)
                if bool(ok.any()):
                    gm = g.masked_fill(~ok, float("inf"))
                    t = int(gm.argmin())
                    gaps.append({"layer": li, "rank": f"{rank}/{rank + 1}", "min_gap": float(gm[t]), "position": t,
                                 "below_1e-4": int((gm < 1e-4).sum()), "below_1e-3": int((gm < 1e-3).sum())})
    notes["routing_cut_gaps"] = gaps or "none: no query of the detail layers had more candidate blocks than K and M"

    # MoE close calls (teacher-forced)
    mgaps, moved = [], []
    for name in sorted(n for n in tf if n.endswith("_gate_scores")):
        li = int(name.split("_")[2])
        s = torch.cat(tf[name]); kpick = torch.cat(tf[name.replace("scores", "topk")])
        top = s.topk(kpick.shape[1] + 1, -1).values
        mgaps += [(float(v), li, t) for t, v in enumerate(top[:, -2] - top[:, -1])]
        g = torch.cat(gn[name.replace("scores", "topk")])
        if g.shape[0] == kpick.shape[0]:
            diff = (g.sort(-1).values != kpick.sort(-1).values).any(-1).nonzero()[:, 0]
            moved += [{"layer": li, "position": int(t)} for t in diff]
    mgaps.sort()
    notes["moe_routing"] = {"pairs": len(mgaps), "min_gap": mgaps[0][0] if mgaps else None,
                            "closest": [{"layer": l, "position": t, "gap": v} for v, l, t in mgaps[:16]],
                            "incremental_picked_other_experts": moved[:64], "n_moved": len(moved)}
    notes["guard_events"] = events
    notes["page_guard_eos_banned_steps_without_effect"] = eos_banned[0]
    notes["guard_steps_with_action"] = len(events)
    notes["guard_changed_output"] = sum(e["changed_output"] for e in events)

    # coordinates: pass 3 (formula) against the decode state machine of pass 2
    ctok, cpage = one("coords_tok"), one("coords_page")
    stok = torch.cat(gn["step_tok"]); spage = torch.cat(gn["step_page"])
    # pass 2 layer-0 rope calls: the prefill (n_prompt values), then one value a decode step
    m = min(len(stok), S)
    cdiff = ((ctok[:m] != stok[:m]) | (cpage[:m] != spage[:m])).nonzero()[:, 0].tolist()
    notes["coords_formula_vs_state_machine"] = {"positions_differing": cdiff[:64], "count": len(cdiff),
                                                "compared": m}
    cos_eq = torch.equal(one("rope_cos"), one("idx_rope_cos")) and torch.equal(one("rope_sin"), one("idx_rope_sin"))
    notes["router_rope_equals_main_rope"] = bool(cos_eq)

    # ---------------- files ----------------
    def save(name, arr, what=None):
        arr = np.ascontiguousarray(arr)
        np.save(out / f"{name}.npy", arr)
        files[name] = {"file": f"{name}.npy", "shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": sha(arr),
                       "bytes": int(arr.nbytes), **({"what": what} if what else {})}

    def npy(t):
        return t.numpy() if hasattr(t, "numpy") else np.asarray(t)

    save("pixels_global_u8", np.stack(glob_u8))
    save("pixels_global", ori32.numpy(), "[pages,3,1024,1024] float32 before the release's bf16 cast")
    if tiles32:
        save("pixels_tiles_u8", np.stack(tiles_u8))
        save("pixels_tiles", crop32.numpy(), "[all tiles,3,640,640] page after page, row-major in a page")
    save("images_spatial_crop", spatial.numpy(), "[pages,2] (columns, rows); (1,1) = no tiles")
    save("prompt_token_ids", input_ids.numpy())
    save("images_seq_mask", seq_mask.numpy())
    save("generated_token_ids", np.array(gen_ids, dtype=np.int64), "fp32 pass 2, EOS not included")
    save("release_token_ids", np.array(rel_ids, dtype=np.int64))
    save("ngram_other_token_ids", np.array(ids2, dtype=np.int64), f"pass 2 with ngram_size={other['ngram_size']}")
    emb = one("lm_inputs_embeds")
    save("lm_inputs_embeds", emb.numpy(), "[S,1280] teacher-forced pass, S = prompt + generated")
    save("image_embeds", emb[:n_prompt][seq_mask].numpy(), "rows of the image positions in prompt order")
    save("image_newline", model.model.image_newline.detach().cpu().numpy())
    save("view_seperator", model.model.view_seperator.detach().cpu().numpy())
    for i in range(len(layers)):
        save(f"lm_layer_{i:02d}_out", one(f"lm_layer_{i:02d}_out")[0].numpy())
        t, b, v = route_tf[i]
        save(f"route_{i:02d}_topi", t.numpy(), "[S,K] teacher-forced selected block ids, entmax order")
        save(f"route_{i:02d}_bias", b.numpy())
        save(f"route_{i:02d}_valid", v.numpy())
    save("lm_norm_out", one("lm_norm_out")[0].numpy())
    for name in sorted(tf):
        if any(name.startswith(f"lm_layer_{i:02d}_") for i in detail) and not name.endswith(("_out", "_gate_scores", "_gate_topk")) \
                or name.endswith(("attn_out", "attn_core_out")):
            arr = one(name)
            if arr is not None:
                save(name, arr.numpy() if arr.dim() != 3 or arr.shape[0] != 1 else arr[0].numpy())
    for name in sorted(n for n in tf if n.endswith(("_gate_scores", "_gate_topk"))):
        save(name, torch.cat(tf[name]).numpy())
    save("rope_cos", one("rope_cos").numpy(), "[S,128] layer 0 main table, (j, j+64) pairs")
    save("rope_sin", one("rope_sin").numpy())
    save("rope_inv_tok", inv_tok, "live inv_tok buffer, float32 [63]")
    save("rope_inv_page", inv_page, "live inv_page buffer, float32 [1]")
    save("coords_tok", ctok.numpy(), "teacher-forced (formula)"); save("coords_page", cpage.numpy())
    save("pf_cnt", one("pf_cnt").numpy())
    save("step_tok", stok.numpy(), "pass 2 (prefill, then the decode state machine)"); save("step_page", spage.numpy())
    save("image_page_ids", one("image_page_ids").numpy()); save("query_page_ids", one("query_page_ids").numpy())
    save("image_token_mask", one("image_token_mask").numpy())
    if "prefill_block_cand" in tf:
        save("prefill_block_cand", one("prefill_block_cand").numpy(), "[S,nblk] teacher-forced candidate domain")
    allow = gn.get("decode_allow", [])
    if allow:
        w = max(a_.shape[0] for a_ in allow)
        save("decode_allow", np.stack([np.pad(npy(a_), (0, w - a_.shape[0])) for a_ in allow]),
             "[decode steps, nblk] pass 2 candidate row per decode step")
        save("decode_qpage", torch.cat(gn["decode_qpage"]).numpy())
    save("step_top2_values", torch.stack(gn["step_top2_values"]).numpy(), "pass 2 raw logits per step")
    save("step_top2_ids", torch.stack(gn["step_top2_ids"]).numpy())
    save("logits_teacher_forced", tf_logits.numpy(), f"first {keep} of {n_rows} rows; row t predicts generated token t")
    save("teacher_forced_argmax", tf_argmax.numpy()); save("teacher_forced_margin", tf_margin.numpy())
    (out / "generated_text.txt").write_text(res["text"])
    (out / "release_text.txt").write_text(rel_text)

    code = ["config.json", "deepencoder.py", "modeling_unlimitedocr.py", "modeling_deepseekv2.py", "_sparse_base_impl.py",
            "dash_attention.py", "configuration_deepseek_v2.py", "tokenizer.json", "tokenizer_config.json"]
    code += sorted(p.name for p in Path(args.model_dir).glob("*.safetensors"))
    revf = Path(args.model_dir) / ".hf_revision"
    manifest = {
        "case": {"model": "baidu/Unlimited-OCR-2", "images": images, "images_sha256": [sha_file(p) for p in images],
                 "crop_mode": crop, "ngram": args.ngram, "ngram_window": window},
        "pixels": "Image.open(f).convert('RGB') (no EXIF transpose) -> ImageOps.pad(image, (1024,1024), color=(127,127,127)) "
                  "for the global view; tiles via dynamic_preprocess(min 2, max 16, 640) when a side > 640 and cropping; "
                  "ToTensor -> Normalize(0.5,0.5); float32 here, bf16 in the release",
        "regime": {"weights": "shipped bf16 loaded as float32", "activations": "float32", "attend": "dense (use_triton off)",
                   "tf32": False, "sdp": "math", "deterministic_algorithms": True, "PYTORCH_JIT": os.environ.get("PYTORCH_JIT")},
        "env": {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "pillow": PIL.__version__, "python": platform.python_version(), "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0), "platform": platform.platform()},
        "model": {"dir": str(args.model_dir), "hf_revision": revf.read_text().strip() if revf.exists() else None,
                  "files_sha256": {f: sha_file(Path(args.model_dir) / f) for f in code}},
        "facts": facts, "facts_check": facts_bad, "notes": notes,
        "text": {"fp32_equals_release": res["text"] == rel_text, "ids_fp32_equal_release": gen_ids == rel_ids},
        "files": files,
    }
    if lm_gguf:
        manifest["lm_gguf"] = lm_gguf
        manifest["regime"]["weights"] = "shipped bf16 loaded as float32; decoder matrices from lm_gguf, dequantized by gguf-py"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    total = sum(f["bytes"] for f in files.values())
    print(f"wrote {len(files)} files, {total / 2**20:.0f} MiB to {out}")
    print(json.dumps({"facts_check": facts_bad, "text": manifest["text"],
                      **{k: notes[k] for k in ("fp32", "n_prompt", "n_gen", "ngram_guard_changes_fp32_ids",
                                               "teacher_forced_argmax_mismatches", "teacher_forced_min_top1_top2_margin",
                                               "teacher_forced_vs_incremental_top1_max_abs", "guard_steps_with_action",
                                               "guard_changed_output", "router_rope_equals_main_rope")},
                      "routing_diffs": notes["routing_incremental_vs_teacher_forced"]["differences"],
                      "coords_diffs": notes["coords_formula_vs_state_machine"]["count"],
                      "moe_moved": notes["moe_routing"]["n_moved"], "routing_cut_gaps": gaps}, indent=1, default=str))


def check(d):
    d = Path(d)
    m = json.loads((d / "manifest.json").read_text())
    bad = []
    for name, f in m["files"].items():
        a = np.load(d / f["file"])
        if sha(a) != f["sha256"] or list(a.shape) != f["shape"]:
            bad.append(f"{name}: sha256 or shape")
    bad += [f"facts: {x}" for x in compare_facts(m["facts"])]
    if m["facts_check"]:
        bad.append(f"facts_check recorded at dump time: {m['facts_check']}")
    n = m["notes"]
    ids = np.load(d / "generated_token_ids.npy")
    if n["fp32"]["finish_reason"] != "stop":
        bad.append("fp32 run did not end with EOS")
    if n["fp32"]["num_pages_out"] != n["fp32"]["expected_pages"]:
        bad.append("fp32 run wrote another number of <PAGE> than the prompt has")
    if int((ids == PAGE_ID).sum()) != n["fp32"]["num_pages_out"]:
        bad.append("<PAGE> count in generated_token_ids")
    if not n.get("router_rope_equals_main_rope"):
        bad.append("router rope differs from main rope")
    inv = np.load(d / "rope_inv_tok.npy")
    want = (1.0 / (np.float32(10000.0) ** (np.arange(63, dtype=np.float32) / np.float32(63)))).astype(np.float32)
    if not np.array_equal(inv, want):
        bad.append(f"inv_tok differs from the float32 formula in {int((inv != want).sum())} entries")
    print(json.dumps({"dir": str(d), "files": len(m["files"]), "problems": bad}, indent=1))
    return not bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("ENG_HF_MODELS", "hf_models")) / "baidu/Unlimited-OCR-2")
    ap.add_argument("--image", type=Path, nargs="+")
    ap.add_argument("--crop-mode", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--ngram", type=int, default=35, help="no_repeat_ngram_size (plan D1: 35)")
    ap.add_argument("--ngram-window", type=int, default=0, help="default: 128 for one page, 1024 for several (plan D1)")
    ap.add_argument("--detail-layers", default="0,5,11")
    ap.add_argument("--logits-rows", type=int, default=512)
    ap.add_argument("--lm-gguf", type=Path, help="pass 2 and 3 run with the decoder weights of this quantized file")
    ap.add_argument("--out")
    ap.add_argument("--check", metavar="DIR")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check(args.check) else 1)
    bad = [k for k in os.environ if k in BAD_ENV or k.startswith(BAD_PREFIX)]
    if bad:
        sys.exit(f"refusing to run with {bad} set: the reference reads them at inference")
    if not args.image or not args.out:
        ap.error("--image and --out are required")
    dump(args)


if __name__ == "__main__":
    main()
