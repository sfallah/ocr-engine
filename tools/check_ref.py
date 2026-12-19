"""Checks tools/ref_model.py against the HF fp32 dumps in goldens/<case> (default v1-test1-view).

Per stage: the reference runs on the HF dump of the stage input and is compared with the HF dump of the
stage output. End to end: the reference runs from `pixels` to the logits on its own outputs, and the
accumulated error is reported at the same stages. One table, also written to goldens/ref/check.txt.
Exit status 1 if a per-stage relative L2 error exceeds TOL or an argmax differs from the generated id.

A tiled case (v1-positive-tiles, v1-grid, v1-webpage) adds the resized position tables, the pass over the
tile batch (dumps named tile_*), the woven local sequence and the image sequence of the page; its table goes
to goldens/ref/check-<case>.txt. Argmax differences are listed apart where the HF top-2 margin is under
SMALL_MARGIN and do not fail the check there.

An Unlimited-OCR case (unl-test1: one view; unl-tables: 5 x 6 tiles) is checked the same way with the files of that
model, which the manifest of the dump names. Its language model runs under the window rule of R.lm_attn_mask
(W from the file, n_ref = the prompt); the rule is also compared with the cache positions HF dumped. A dump with
the stages of its first tiles only is checked on those, and every tile through the towers (CHAIN_TOL).
unl-test1 (1645 positions) takes 1 to 1.5 minutes and 6 GB, unl-tables (30 tiles, 5286 positions) 4.5 to 6 minutes
and 8 GB, on 16 cores.

An Unlimited-OCR-2 case (uocr2-*, from tools/dump_uocr2_goldens.py) is checked on its decoder over the teacher-forced
pass (prompt + generated ids): page metadata and candidates exactly, every stage of the detail layers and every layer
output from HF's input with HF's routing, the reference's own kept blocks against HF's (ROUTE_TIE), then a chained run
from lm_inputs_embeds to the logits with its own routing; table in goldens/ref/check-<case>.txt. 24 s (test1) to
about a minute (tables, 3446 positions). Its --sensitivity covers the routed attention; run it on a case with
several pages (uocr2-doc3): on one page the page angle's mod 2 never applies.

--sensitivity breaks one convention at a time and reports how far the affected stages move
(goldens/ref/sensitivity.txt, sensitivity-<case>.txt for a tiled case: the conventions of the tile path; for a
case of a model with a window: the window rule); exit status 1 if a broken convention stays within TOL everywhere.

usage: check_ref.py [--case NAME] [--goldens DIR] [--model-dir DIR] [--no-e2e] [--sensitivity] [--tol X]
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_model as R  # noqa: E402

# The weights are the same bits on both sides (bf16 values), so a per-stage difference is the fp32 rounding
# inside HF and nothing else. Measured: 0 for copies, 1e-8 .. 1e-6 for single ops, up to 3.5e-6 for a whole
# block (sam_block_02: softmax over 4096 keys, logit error ~ |logit| * 6e-8). The numbers are deterministic,
# so 1e-5 leaves a factor 3 over the worst stage. Every wrong convention tried with --sensitivity moves at
# least one stage to 4e-4 or more (the mildest are the eps values), 40x above this tolerance.
TOL = 1e-5
# Tiled pages keep TOL. The new ops are three table resizes, which HF runs in fp32 (weights and coordinates too):
# the bicubic tables differ from the float64 ones by 1e-7, the linear rel-pos tables by 1e-6 (the tap weight is
# src - floor(src) with src up to 126 in fp32). Measured on the three tiled cases: tile stages up to 4.2e-6
# (tile_sam_block_02_out), the global view up to 4.7e-6 (sam_block_02_out), a factor 2 under TOL; the mildest
# broken convention of the tile path (resized table rounded to bf16) is at 5.7e-4, the next at 2.8e-3.
# Unlimited-OCR keeps TOL as well. Its sequences are longer (1645 and 5286 positions), and one fp32 effect of HF grows
# with the position: HF rounds the RoPE angle pos * inv_freq to float32, by up to 2.4e-4 rad from position 4096 on,
# where the reference has the exact angle. Measured: lm_layer_00_out at 2.1e-6 and 5.6e-6 (1.4e-5 over the last 975 of
# the 5286 positions alone); with the angles rounded as HF rounds them every decoder layer is at 2e-7 .. 7e-7 (the RoPE
# line of the report). A sequence several times longer would take the decoder layers over TOL by this alone.
# The mildest broken convention of the window rule moves a layer to 6.1e-4 (--sensitivity).
# A page with more tiles than the dump has stages of (Unlimited-OCR, up to 32): the stages are checked on the first
# tiles, and every tile through what the dump holds of all, the SAM output and the projector output. Those are chains
# (17 stage outputs from the pixels to the SAM output, 28 from there to the projector), so they get their own tolerance.
# Measured on the 30 tiles of unl-tables, worst tile: 5.8e-6 at the SAM output, 1.0e-6 over CLIP and the projector,
# 8.9e-6 from the pixels to the projector. The tiles of the three DeepSeek-OCR pages, all of a page together, are at
# 2.5e-6 .. 4.6e-6 at the SAM output and 4.2e-6 .. 4.5e-6 at the projector, from the pixels.
CHAIN_TOL = 3e-5

# A teacher-forced argmax can differ from the generated id where the two best HF logits are closer than the
# logit error of a correct implementation: 2e-5 per stage, up to 1e-2 chained from the pixels (9.4e-3 in the
# single view, under 1e-3 on the tiled cases). Positions under this margin are listed, not failed.
# An expert pick that goes the other way (TIE below) moves logits by up to 1, as it does between HF's own
# incremental and teacher-forced passes; the end-to-end argmax is then judged on the chain with HF's picks.
# DeepSeek-OCR-2 keeps TOL. Its second tower (Qwen2: grouped attention under a mask, RoPE with base 1e6, SwiGLU) is at
# 2e-8 .. 7e-7 per stage on the four pages, with one exception: the attention of its first layer before the output
# projection, 5.9e-6 on a tile and 1.0e-5 on the 1024 view. That is the float32 RoPE angle of HF again (512 positions,
# sharp scores in that layer): with the angles rounded as HF rounds them the stage is at the level of the others, and
# it is not counted then. The mildest broken convention of the tower (--sensitivity) is far above TOL.
SMALL_MARGIN = 0.05
# Unlimited-OCR-2 (dumps uocr2-*, made by tools/dump_uocr2_goldens.py): the decoder's routed attention. A query keeps
# the K best of its candidate blocks by the scaled block score x; where the K-th and the (K+1)-th x of the reference
# are closer than ROUTE_TIE, fp32 rounding in HF decides which block is kept, and a different pick there is listed,
# not failed. The x error of a correct implementation is about |x| * 1e-6 (x up to ~100).
ROUTE_TIE = 1e-3
# The decoder routes every position to its 6 best experts of 64. Where the 6th and 7th router probability differ
# by less than this, fp32 rounding picks, and a layer output that differs from HF only by such picks is not an error.
TIE = 1e-6

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# (mmproj, language model) under --model-dir by the model a dump was made with (manifest); else the files of ref_model
FILES = {'baidu/Unlimited-OCR': ('baidu/mmproj-unlimited-ocr-bf16.gguf', 'baidu/unlimited-ocr-bf16.gguf'),
         'baidu/Unlimited-OCR-2': ('baidu/mmproj-unlimited-ocr-2-bf16.gguf', 'baidu/unlimited-ocr-2-bf16.gguf'),
         'deepseek-ai/DeepSeek-OCR-2': ('deepseek-ai/mmproj-deepseek-ocr-2-bf16.gguf', 'deepseek-ai/deepseek-ocr-2-bf16.gguf')}


class Dumps:
    def __init__(self, d):
        self.d = d

    def has(self, name):
        return os.path.exists(os.path.join(self.d, name + '.npy'))

    def raw(self, name):
        """HF dump in the shape it was written"""
        a = np.load(os.path.join(self.d, name + '.npy'))
        return a.astype(np.float64) if a.dtype.kind == 'f' else a

    def __call__(self, name):
        """HF dump without its leading batch axis of 1"""
        a = self.raw(name)
        return a[0] if a.ndim > 1 and a.shape[0] == 1 else a

    def shape(self, name):
        return np.load(os.path.join(self.d, name + '.npy'), mmap_mode='r').shape

    def pixels(self, pre=''):
        return 'pixels_tiles' if pre else 'pixels'

    # dumps that only a tiled page has
    sam_pos = 'tile_sam_pos_embed'                    # [1, 40, 40, 768] as get_abs_pos_sam returned it
    clip_pos = 'tile_clip_pos_embed'                  # [1, 101, 1024] as get_abs_pos returned it
    rel_pos = 'tile_sam_block_{i:02d}_rel_pos_{a}'    # [q, k, 64] as get_rel_pos returned it; detail blocks only
    local = 'tile_image_embeds'                       # the woven local rows = image_embeds[:n_local]
    all_tiles = 'tile_proj_out of all tiles'          # a row of the table, not a dump: CLIP and projector of every tile
    per_position = ('teacher_forced_argmax', 'teacher_forced_margin')

    def argmax_and_margin(self, n_gen):
        """HF teacher-forced argmax and top-1 minus top-2 logit at every generated position"""
        if all(self.has(n) for n in self.per_position):
            arg, gap = (self.raw(n).reshape(-1) for n in self.per_position)
        else:
            logits = self.raw('logits_teacher_forced')
            two = np.partition(logits, -2, axis=-1)[:, -2:]
            arg, gap = logits.argmax(-1), two[:, 1] - two[:, 0]
        assert len(arg) == len(gap) == n_gen, 'the HF argmax and margins must cover every generated position'
        return arg.astype(np.int64), gap.astype(np.float64)


def err(ref, want):
    """(relative L2, max abs); shapes may differ only by axes of length 1"""
    assert tuple(d for d in ref.shape if d != 1) == tuple(d for d in want.shape if d != 1), (ref.shape, want.shape)
    d = ref.reshape(want.shape) - want
    return float(np.linalg.norm(d) / np.linalg.norm(want)), float(np.abs(d).max())


def vision_stages(hf, V, pre=''):
    """name of an HF dump of one tower pass -> function computing it with the reference from the HF dump of its input.
    pre = 'tile_': the pass over the tile batch. Tensors keep the HF batch axis (the one view, or the tiles)."""
    S, each = {}, R.over_tiles
    X = lambda name: hf.raw(pre + name)
    S['sam_patch_embed'] = lambda: each(lambda x: R.sam_patch_embed(x, V), hf.raw(hf.pixels(pre)))
    S['sam_block_00_in'] = lambda: each(lambda x: R.sam_add_pos(x, V), X('sam_patch_embed'))
    n_sam = R.sam_n_blocks(V)
    for i in range(n_sam):
        p = f'sam_block_{i:02d}_'
        src = 'sam_block_00_in' if i == 0 else f'sam_block_{i - 1:02d}_out'
        S[p + 'out'] = lambda i=i, src=src: each(lambda x: R.sam_block(x, V, i), X(src))
        if not hf.has(pre + p + 'qkv_out'):
            continue
        # internals of this block, each op on the HF input of that op; attention tensors keep [B, H, W, C].
        # A tile dump may hold them for its first tiles only.
        xin = lambda p=p: X(p + 'in')[:hf.shape(pre + p + 'norm1_out')[0]]
        S[p + 'norm1_out'] = lambda i=i, xin=xin: R.sam_norm1(xin(), V, i)
        if R.sam_is_global(i):
            S[p + 'attn_in'] = lambda p=p: X(p + 'norm1_out')
        else:
            S[p + 'attn_in'] = lambda p=p: np.concatenate([R.window_partition(x)[0] for x in X(p + 'norm1_out')])
        S[p + 'qkv_out'] = lambda i=i, p=p: R.sam_qkv(X(p + 'attn_in'), V, i)

        def rel(k, i=i, p=p):
            """rel_h (k = 0) or rel_w (k = 1) in the HF layout [B * heads, H*W, ...]"""
            qkv = X(p + 'qkv_out')
            r = R.sam_rel_pos(R.sam_split_qkv(qkv)[0], V, i, qkv.shape[1], qkv.shape[2])[k]
            return r.reshape(-1, *r.shape[2:])

        def sdpa(p=p):
            qkv = X(p + 'qkv_out')
            b, h, w, _ = qkv.shape
            q, k, v = R.sam_split_qkv(qkv)
            rel_h = X(p + 'rel_h').reshape(b, R.SAM_HEADS, h * w, h)
            rel_w = X(p + 'rel_w').reshape(b, R.SAM_HEADS, h * w, w)
            return R.sam_attn_core(q, k, v, rel_h, rel_w).reshape(b, h, w, -1)

        def unpartition(p=p, xin=xin):
            n, h, w, _ = xin().shape
            pad_hw = R.window_partition(np.zeros((h, w, 1)))[1]
            return np.stack([R.window_unpartition(x, (h, w), pad_hw) for x in np.split(X(p + 'attn_out'), n)])

        S[p + 'rel_h'] = lambda rel=rel: rel(0)
        S[p + 'rel_w'] = lambda rel=rel: rel(1)
        S[p + 'sdpa_out'] = sdpa
        S[p + 'attn_out'] = lambda i=i, p=p: R.sam_attn_proj(X(p + 'sdpa_out'), V, i)
        S[p + 'attn_branch'] = (lambda p=p: X(p + 'attn_out')) if R.sam_is_global(i) else unpartition
        S[p + 'resid1'] = lambda p=p, xin=xin: xin() + X(p + 'attn_branch')
        S[p + 'norm2_out'] = lambda i=i, p=p: R.sam_norm2(X(p + 'resid1'), V, i)
        S[p + 'mlp_lin1_out'] = lambda i=i, p=p: R.sam_mlp_lin1(X(p + 'norm2_out'), V, i)
        S[p + 'mlp_act_out'] = lambda p=p: R.gelu_erf(X(p + 'mlp_lin1_out'))
        S[p + 'mlp_out'] = lambda i=i, p=p: R.sam_mlp_lin2(X(p + 'mlp_act_out'), V, i)
    S['sam_neck_out'] = lambda: each(lambda x: R.sam_neck(x, V), X(f'sam_block_{n_sam - 1:02d}_out'))
    S['sam_net2_out'] = lambda: each(lambda x: R.sam_net2(x, V), X('sam_neck_out'))
    S['sam_net3_out'] = lambda: each(lambda x: R.sam_net3(x, V), X('sam_net2_out'))
    if R.is_v2(V):
        S.update(qwen_stages(hf, V, pre))
        S['proj_out'] = lambda: R.projector(X('proj_in'), V)
        return {pre + k: v for k, v in S.items()}
    S['clip_embeddings'] = lambda: each(lambda x: R.clip_embeddings(x, V), X('sam_net3_out'))
    S['clip_pre_ln'] = lambda: R.clip_pre_ln(X('clip_embeddings'), V)
    n_clip = R.clip_n_layers(V)
    for i in range(n_clip):
        src = 'clip_pre_ln' if i == 0 else f'clip_layer_{i - 1:02d}_out'
        S[f'clip_layer_{i:02d}_out'] = lambda i=i, src=src: each(lambda x: R.clip_layer(x, V, i), X(src))
    S['proj_in'] = lambda: each(R.proj_input, X(f'clip_layer_{n_clip - 1:02d}_out'), X('sam_net3_out'))
    S['proj_out'] = lambda: R.projector(X('proj_in'), V)
    return {pre + k: v for k, v in S.items()}


def qwen_stages(hf, V, pre=''):
    """the Qwen2 tower of DeepSeek-OCR-2, which stands where CLIP does: names without pre, as in vision_stages.
    The inside of a layer is there for the layers the dump has it of, each op from the HF input of that op."""
    S, each = {}, R.over_tiles
    X = lambda name: hf.raw(pre + name)
    heads, kv_heads = R.qwen_heads(V)
    S['qwen_in'] = lambda: each(lambda x: R.qwen_input(x, V), X('sam_net3_out'))
    # what HF adds to the scores: 0 where the row sees the key, the lowest float32 elsewhere
    S['qwen_mask'] = lambda: np.broadcast_to(np.where(R.qwen_attn_mask(hf.shape(pre + 'qwen_mask')[-1]), 0.0, float(np.finfo(np.float32).min)),
                                             hf.shape(pre + 'qwen_mask'))
    n_layers = R.qwen_n_layers(V)
    for i in range(n_layers):
        p = f'qwen_layer_{i:02d}_'
        src = 'qwen_in' if i == 0 else f'qwen_layer_{i - 1:02d}_out'
        S[p + 'out'] = lambda i=i, src=src: each(lambda x: R.qwen_layer(x, V, i), X(src))
        if not hf.has(pre + p + 'norm1_out'):
            continue
        S[p + 'norm1_out'] = lambda i=i, src=src: R.qwen_norm1(X(src), V, i)
        S[p + 'q_out'] = lambda i=i, p=p: R.qwen_q(X(p + 'norm1_out'), V, i)
        S[p + 'k_out'] = lambda i=i, p=p: R.qwen_k(X(p + 'norm1_out'), V, i)
        S[p + 'v_out'] = lambda i=i, p=p: R.qwen_v(X(p + 'norm1_out'), V, i)
        S[p + 'sdpa_out'] = lambda p=p: each(
            lambda q, k, v: R.qwen_attn_core(R.qwen_rope(q, heads), R.qwen_rope(k, kv_heads), v, heads, kv_heads),
            X(p + 'q_out'), X(p + 'k_out'), X(p + 'v_out'))
        S[p + 'attn_out'] = lambda i=i, p=p: R.qwen_attn_out(X(p + 'sdpa_out'), V, i)
        S[p + 'resid1'] = lambda p=p, src=src: X(src) + X(p + 'attn_out')
        S[p + 'norm2_out'] = lambda i=i, p=p: R.qwen_norm2(X(p + 'resid1'), V, i)
        S[p + 'gate_out'] = lambda i=i, p=p: R.qwen_gate(X(p + 'norm2_out'), V, i)
        S[p + 'up_out'] = lambda i=i, p=p: R.qwen_up(X(p + 'norm2_out'), V, i)
        S[p + 'act_out'] = lambda p=p: R.silu(X(p + 'gate_out')) * X(p + 'up_out')
        S[p + 'mlp_out'] = lambda i=i, p=p: R.qwen_down(X(p + 'act_out'), V, i)
    S['qwen_norm_out'] = lambda: R.qwen_final_norm(X(f'qwen_layer_{n_layers - 1:02d}_out'), V)
    S['proj_in'] = lambda: X('qwen_norm_out')[:, X('qwen_norm_out').shape[1] // 2:]
    return S


def lm_stages(hf, L, n_ref=None):
    S = {}
    S['lm_inputs_embeds'] = lambda: R.lm_inputs(hf('prompt_token_ids'), hf('images_seq_mask'), hf('image_embeds'), L)
    for i in range(R.lm_n_layers(L)):
        if hf.has(f'lm_layer_{i:02d}_gate_scores'):
            S[f'lm_layer_{i:02d}_gate_scores'] = lambda i=i: routing(lm_layer_input(hf, L, i), L, i, n_ref)[2]
        S[f'lm_layer_{i:02d}_out'] = lambda i=i: R.lm_layer(lm_layer_input(hf, L, i), L, i, n_ref=n_ref)
    S['lm_norm_out'] = lambda: R.lm_final_norm(hf(f'lm_layer_{R.lm_n_layers(L) - 1:02d}_out'), L)
    # the dump holds the first rows only when the generation is long
    S['logits_teacher_forced'] = lambda: R.lm_head(
        hf('lm_norm_out')[len(hf('prompt_token_ids')) - 1:][:hf.shape('logits_teacher_forced')[0]], L)
    return S


def build_stages(hf, V, L, n_ref=None):
    """single view: name of an HF dump -> function computing it with the reference from the HF dump of its input"""
    S = {}
    if hf.has('sam_pos_embed'):   # a view of another size than 1024: its resized tables
        S = table_stages(hf, V, hf.shape('sam_patch_embed')[1], hf.shape('clip_embeddings')[1], '')
    S.update(vision_stages(hf, V))
    S['image_embeds'] = lambda: R.image_sequence(hf('proj_out'), V)
    if hf.has('image_newline'):
        S['image_newline'] = lambda: V('v.image_newline')
    S['view_seperator'] = lambda: V('v.view_seperator')
    S.update(lm_stages(hf, L, n_ref))
    return S


def tile_stages(hf, V, L, cols, rows, n_ref=None):
    """tiled page: the resized tables, the tile pass, the global pass, the two sequences, the language model"""
    S = {}
    grid = hf.shape('tile_sam_patch_embed')[1]
    n_clip = None if R.is_v2(V) else hf.shape('tile_clip_embeddings')[1]
    for name, fn in table_stages(hf, V, grid, n_clip).items():
        S[name] = fn
    S.update(vision_stages(hf, V, 'tile_'))
    if hf.shape('tile_proj_out')[0] > hf.shape('tile_proj_in')[0]:
        # the dump has the stages of its first tiles only: of the others the SAM output and the projector output
        second = R.qwen_features if R.is_v2(V) else R.clip_features
        S[hf.all_tiles] = lambda: R.over_tiles(lambda x: second(x, V), hf.raw('tile_sam_net3_out'))
    S.update(vision_stages(hf, V))
    if hf.has(hf.local):
        S[hf.local] = lambda: R.local_sequence(hf.raw('tile_proj_out'), cols, rows, V)
    S['image_embeds'] = lambda: R.page_sequence(hf.raw('tile_proj_out'), hf('proj_out'), cols, rows, V)
    if hf.has('image_newline'):
        S['image_newline'] = lambda: V('v.image_newline')
    S['view_seperator'] = lambda: V('v.view_seperator')
    S.update(lm_stages(hf, L, n_ref))
    return S


def table_stages(hf, V, grid, n_clip, pre='tile_'):
    """the position tables of the tile pass (or of a resized single view, pre '') against the ones HF used"""
    S = {}
    S[pre + 'sam_pos_embed'] = lambda: R.sam_pos_table(V, grid)
    for i in range(R.sam_n_blocks(V)):
        for a in 'hw':
            name = pre + f'sam_block_{i:02d}_rel_pos_{a}'
            if hf.has(name):
                S[name] = lambda i=i, a=a, name=name: rel_pos_lookup(
                    R.sam_rel_pos_table(V(f'v.sam.blk.{i}.attn.pos_{a}.weight'), hf.shape(name)[0]))
    if n_clip is not None:
        S[pre + 'clip_pos_embed'] = lambda: R.clip_pos_table(V, n_clip)
    return S


def rel_pos_lookup(tab):
    """table [2 n - 1, hd] -> [n, n, hd], entry [q, k] = row q - k + n - 1: what get_rel_pos returns"""
    n = (tab.shape[0] + 1) // 2
    return tab[np.arange(n)[:, None] - np.arange(n)[None, :] + n - 1]


def rel_pos_rows(lookup):
    """the inverse of rel_pos_lookup: every row of the table is in the first row or the first column"""
    return np.concatenate([lookup[0, ::-1], lookup[1:, 0]])


def lm_layer_input(hf, L, i):
    """HF input of decoder layer i for the teacher-forced pass: the prompt, then every generated token but the last"""
    if i > 0:
        return hf(f'lm_layer_{i - 1:02d}_out')
    return np.concatenate([hf('lm_inputs_embeds'), R.lm_token_embd(hf('generated_token_ids')[:-1], L)])


def routing(x_in, L, i, n_ref=None):
    """top-6 expert sets of MoE layer i for layer input x_in, the gap between the 6th and 7th probability,
    and the router probabilities [n, 64]"""
    h = x_in + R.lm_attn(R.lm_attn_norm(x_in, L, i), L, i, np.arange(x_in.shape[0]), n_ref)
    _, probs, ids, _ = R.lm_moe_route(R.lm_ffn_norm(h, L, i), L, i)
    s = np.sort(probs, axis=-1)
    return np.sort(ids, axis=-1), s[:, -R.MOE_TOP_K] - s[:, -R.MOE_TOP_K - 1], probs


def lm_layer_with_experts(x, L, i, ids, n_ref=None):
    """decoder layer i with the experts ids [n, 6] in place of the reference's own top 6, weights = its probabilities there"""
    h = x + R.lm_attn(R.lm_attn_norm(x, L, i), L, i, np.arange(x.shape[0]), n_ref)
    xn = R.lm_ffn_norm(h, L, i)
    weights = np.take_along_axis(R.lm_moe_route(xn, L, i)[1], ids, axis=-1)
    return h + R.lm_moe_routed(xn, L, i, ids, weights) + R.lm_moe_shared(xn, L, i)


def check(hf, V, L, tol, e2e, out_dir):
    S = build_stages(hf, V, L)
    rows, index, notes = [], {}, []      # row: [name, shape, stage rel, stage max, e2e rel, e2e max]
    t0 = time.time()
    gen = hf('generated_token_ids')
    n_prompt, n_gen, n_lm = len(hf('prompt_token_ids')), len(gen), R.lm_n_layers(L)

    print('per stage (each from the HF dump of its input)')
    for name, fn in S.items():
        ref, want = fn(), hf.raw(name)
        r, m = err(ref, want)
        index[name] = len(rows)
        rows.append([name, 'x'.join(map(str, want.shape)), r, m, None, None])
        print(f'  [{time.time() - t0:6.1f}s] {name:28s} rel L2 {r:.3e}  max abs {m:.3e}', flush=True)
        if name == 'logits_teacher_forced':     # the dump has the first rows only on long pages
            nl = want.shape[0]
            stage_argmax, hf_argmax = int((ref.argmax(-1) == gen[:nl]).sum()), int((want.argmax(-1) == gen[:nl]).sum())
    moe = [i for i in range(n_lm) if not R.lm_is_dense(L, i)]
    route = {i: routing(lm_layer_input(hf, L, i), L, i) for i in moe}
    notes.append(f'MoE layers {moe[0]}..{moe[-1]}, smallest gap between the 6th and 7th router probability: '
                 + ' '.join(f'{route[i][1].min():.1e}' for i in moe))
    excused = set()
    for i in moe:
        name = f'lm_layer_{i:02d}_out'
        at = np.nonzero(route[i][1] < TIE)[0]
        if rows[index[name]][2] <= tol or not len(at):
            continue
        # the 7th expert in place of the 6th at the near ties: the pick fp32 rounding may have made in HF
        ids = route[i][0].copy()
        for t in at:
            o = np.argsort(route[i][2][t])[::-1]
            ids[t] = np.sort(np.r_[o[:R.MOE_TOP_K - 1], o[R.MOE_TOP_K]])
        r, m = err(lm_layer_with_experts(lm_layer_input(hf, L, i), L, i, ids), hf.raw(name))
        notes.append(f'{name}: 6th and 7th router probability within {TIE:.0e} at positions {" ".join(map(str, at))}; '
                     f'with the 7th expert there rel L2 {r:.3e}, max abs {m:.3e}')
        if r <= tol:
            excused.add(name)
    sam_over = [n for n in S if n.startswith('sam_block_') and rows[index[n]][2] > tol]
    if sam_over:
        # HF sums the global attention in float32; over many keys that rounding alone passes the tolerance
        core = R.sam_attn_core
        f32 = lambda *a: core(*(x.astype(np.float32) for x in a)).astype(np.float64)
        with patched(sam_attn_core=f32):
            as_hf = {n: err(S[n](), hf.raw(n))[0] for n in sam_over}
        notes.append('SAM attention summed in float32 as HF does, per stage as shipped -> rounded: '
                     + '; '.join(f'{n} {rows[index[n]][2]:.1e} -> {e:.1e}' for n, e in as_hf.items()))
        excused |= {n for n, e in as_hf.items() if e <= tol}
    notes.append('output.weight bitwise equal to token_embd.weight: %s' % np.array_equal(
        np.asarray(L.t['output.weight'].data), np.asarray(L.t['token_embd.weight'].data)))

    e2e_argmax = None
    if e2e:
        print('end to end (pixels -> logits on the reference outputs)')
        tr = {}
        img = R.encode_image(hf('pixels'), V, tr)
        tr['sam_block_00_in'] = R.sam_add_pos(tr['sam_patch_embed'], V)
        tr['lm_inputs_embeds'] = R.lm_inputs(hf('prompt_token_ids'), hf('images_seq_mask'), img, L)
        x0 = np.concatenate([tr['lm_inputs_embeds'], R.lm_token_embd(gen[:-1], L)])
        logits = R.lm_head(R.decode(x0, L, tr)[n_prompt - 1:], L)
        tr['logits_teacher_forced'] = logits[:nl]
        for name, ref in tr.items():
            r, m = err(ref, hf.raw(name))
            rows[index[name]][4:] = [r, m]
            print(f'  [{time.time() - t0:6.1f}s] {name:28s} rel L2 {r:.3e}  max abs {m:.3e}', flush=True)
        e2e_argmax = int((logits.argmax(-1) == gen).sum())
        top2 = np.sort(logits, axis=-1)[:, -2:]
        notes.append(f'end to end: smallest top-1 minus top-2 logit {float((top2[:, 1] - top2[:, 0]).min()):.4f}, '
                     f'largest logit error {rows[index["logits_teacher_forced"]][5]:.2e}')
        flips = [int((routing(x0 if i == 0 else tr[f'lm_layer_{i - 1:02d}_out'], L, i)[0] != route[i][0]).any(-1).sum())
                 for i in moe]
        notes.append(f'end to end: positions (of {x0.shape[0]}) whose top-6 expert set differs from the per-stage routing, '
                     f'per MoE layer: ' + ' '.join(map(str, flips)))

    fmt = lambda v: '         -' if v is None else f'{v:10.3e}'
    case = os.path.basename(os.path.normpath(hf.d))
    lines = [f'reference (float64 numpy, GGUF weights) against the HF fp32 dumps of {case}',
             f'vision {os.path.basename(V.path)}   language model {os.path.basename(L.path)}',
             '',
             f'{"stage":30s} {"shape":>18s}   {"per-stage":^21s}   {"end-to-end":^21s}',
             f'{"":30s} {"":>18s}   {"rel L2":>10s} {"max abs":>10s}   {"rel L2":>10s} {"max abs":>10s}']
    for name, shape, r, m, er, em in rows:
        lines.append(f'{name:30s} {shape:>18s}   {fmt(r)} {fmt(m)}   {fmt(er)} {fmt(em)}'
                     + ('   > tol (rounding, see below)' if name in excused else '   > tol' if r > tol else ''))
    worst = max(rows, key=lambda x: x[2])
    bad = [x[0] for x in rows if x[2] > tol and x[0] not in excused]
    lines += ['',
              f'per-stage tolerance (rel L2) {tol:.1e}; worst stage {worst[0]} at {worst[2]:.3e}; '
              f'over tolerance: {", ".join(bad) or "none"}',
              f'argmax of the teacher-forced logits equal to the generated id: HF dump {hf_argmax}/{nl}, '
              f'per-stage {stage_argmax}/{nl}, end to end ' + ('not run' if e2e_argmax is None else f'{e2e_argmax}/{n_gen}')]
    lines += notes + [f'{time.time() - t0:.0f} s']
    report(lines, out_dir, 'check.txt' if case == 'v1-test1-view' else f'check-{case}.txt')
    return not bad and stage_argmax == nl and e2e_argmax in (None, n_gen)


def route_matrix(topi, bias, valid, nblk):
    """kept blocks [n, K] -> selected [n, nblk] bool and bias [n, nblk] (NaN where not selected)"""
    n = topi.shape[0]
    sel, b = np.zeros((n, nblk), dtype=bool), np.full((n, nblk), np.nan)
    r, c = np.nonzero(valid)
    sel[r, topi[r, c]] = True
    b[r, topi[r, c]] = bias[r, c]
    return sel, b


def route_compare(own, gold, K):
    """the reference's selection (topi, bias, valid, x) against HF's (topi, bias, valid) of one layer ->
    (rows whose kept set differs, of them the rows not at a tie, max abs bias error on the rows with equal sets)"""
    nblk = max(own[3].shape[1], int(gold[0].max()) + 1)
    s1, b1 = route_matrix(*own[:3], nblk)
    s2, b2 = route_matrix(gold[0].astype(np.int64), gold[1], gold[2].astype(bool), nblk)
    diff = np.nonzero((s1 != s2).any(-1))[0]
    x = np.where(own[3] > R.DASH_NEG / 2, own[3], -np.inf)
    xs = -np.sort(-x, axis=-1)
    gap = xs[:, K - 1] - xs[:, K] if nblk > K else np.full(len(x), np.inf)
    hard = [int(r) for r in diff if not gap[r] < ROUTE_TIE]
    same = np.setdiff1d(np.arange(len(x)), diff)
    db = np.abs(np.nan_to_num(b1[same]) - np.nan_to_num(b2[same]))
    return diff, hard, float(db.max()) if db.size else 0.0, gap


def check_dash(case, hf, L, tol, e2e, out_dir):
    """Unlimited-OCR-2 decoder over the teacher-forced pass of the dump (prompt + generated ids)"""
    t0 = time.time()
    prompt, gen = hf('prompt_token_ids'), hf('generated_token_ids')
    n_prompt, n_gen = len(prompt), len(gen)
    ids = np.concatenate([prompt, gen])
    img = np.concatenate([hf('images_seq_mask').astype(bool), np.zeros(n_gen, dtype=bool)])
    n = len(ids)
    assert hf.shape('lm_inputs_embeds')[0] == n, 'the teacher-forced pass covers the prompt and every generated id'
    ctx = R.DashContext(ids, img, L)
    P, K, n_lm = ctx.P, ctx.P['top_k'], R.lm_n_layers(L)
    rows, bad, notes = [], [], []

    def row(name, ref, want, e2e_ref=None):
        r, m = err(ref, want)
        er = err(e2e_ref, want) if e2e_ref is not None else (None, None)
        rows.append([name, 'x'.join(map(str, want.shape)), r, m, er[0], er[1]])
        print(f'  [{time.time() - t0:6.1f}s] {name:30s} rel L2 {r:.3e}  max abs {m:.3e}', flush=True)

    def exact(name, ref, want):
        ok = np.array_equal(np.asarray(ref), np.asarray(want))
        notes.append(f'{name}: {"equal" if ok else "DIFFERS"}')
        if not ok:
            bad.append(name)

    print(f'{case}: {n_prompt} prompt + {n_gen} generated positions, {-(-n // P["block_size"])} blocks')
    pg = ctx.pages
    exact('coords_tok (formula)', pg['tok'], hf('coords_tok'))
    exact('coords_page (formula)', pg['page'], hf('coords_page'))
    exact('pf_cnt', pg['pf_cnt'], hf('pf_cnt'))
    exact('image_token_mask', img, hf('image_token_mask'))
    exact('image_page_ids', pg['image_page'], hf('image_page_ids'))
    exact('query_page_ids', pg['query_page'], hf('query_page_ids'))
    exact('prefill_block_cand', ctx.cand, hf('prefill_block_cand'))
    tok, page = [int(pg['tok'][n_prompt - 1])], [int(pg['page'][n_prompt - 1])]
    for t in gen:       # position n_prompt + j holds gen[j]
        a, b = R.dash_step(tok[-1], page[-1], int(t), pg['pf_cnt'], pg['n_pg'], P['page_token_id'])
        tok.append(a)
        page.append(b)
    exact('step coords (decode state machine)', np.concatenate([pg['tok'][:n_prompt], tok[1:]]), hf('step_tok'))
    exact('step pages (decode state machine)', np.concatenate([pg['page'][:n_prompt], page[1:]]), hf('step_page'))
    row('rope_cos', np.concatenate([ctx.cos, ctx.cos], -1), hf('rope_cos'))
    row('rope_sin', np.concatenate([ctx.sin, ctx.sin], -1), hf('rope_sin'))

    gold = {i: tuple(hf(f'route_{i:02d}_{x}') for x in ('topi', 'bias', 'valid')) for i in range(n_lm)}
    detail = [i for i in range(n_lm) if hf.has(f'lm_layer_{i:02d}_attn_in')]
    print('per stage, detail layers (HF input, HF routing)')
    for i in detail:
        p = f'lm_layer_{i:02d}_'
        ctx.route, ctx.trace = {i: gold[i]}, {}
        R.dash_attn(hf(p + 'attn_in'), L, i, ctx)
        tr = ctx.trace
        for name in ('q_rot', 'k_rot', 'v', 'idx_q', 'idx_k', 'attn_core_out', 'attn_out'):
            row(p + name, tr[p + name], hf(p + name))
        want = hf(p + 'block_scores')
        remote = want > -1e8
        exact(p + 'remote blocks', ~np.isnan(tr[p + 'block_scores']), remote)
        row(p + 'block_scores (remote)', np.where(remote, np.nan_to_num(tr[p + 'block_scores']), 0), np.where(remote, want, 0))
        exact(p + 'cand', ctx.cand, hf(p + 'cand').astype(bool))

    print('per stage, every layer (HF input, HF routing for the attention, own expert picks)')
    route_lines, hard_all = [], []
    for i in range(n_lm):
        p = f'lm_layer_{i:02d}_'
        x = hf('lm_inputs_embeds') if i == 0 else hf(f'lm_layer_{i - 1:02d}_out')
        ctx.route, ctx.trace = {i: gold[i]}, None
        h = x + R.dash_attn(R.lm_attn_norm(x, L, i), L, i, ctx)
        xn = R.lm_ffn_norm(h, L, i)
        if R.lm_is_dense(L, i):
            out = h + R.lm_ffn_dense(xn, L, i)
        else:
            _, probs, eids, w = R.lm_moe_route(xn, L, i)
            if hf.has(p + 'gate_scores'):
                row(p + 'gate_scores', probs, hf(p + 'gate_scores'))
            out = h + R.lm_moe_routed(xn, L, i, eids, w) + R.lm_moe_shared(xn, L, i)
        row(p + 'out', out, hf(p + 'out'))
        diff, hard, db, gap = route_compare(ctx.routes[i], gold[i], K)
        hard_all += [(i, r) for r in hard]
        route_lines.append(f'  layer {i:2d}: kept sets differ at {len(diff)} of {n} positions ({len(hard)} not at a tie), '
                           + (f'smallest K/K+1 gap {gap[np.isfinite(gap)].min():.2e}, ' if np.isfinite(gap).any() else 'never more than K candidates, ')
                           + f'bias max abs error {db:.2e}' + (f', first {diff[:6].tolist()}' if len(diff) else ''))
        print(route_lines[-1], flush=True)
    row('lm_norm_out', R.lm_final_norm(hf(f'lm_layer_{n_lm - 1:02d}_out'), L), hf('lm_norm_out'))
    nl = hf.shape('logits_teacher_forced')[0]
    row('logits_teacher_forced', R.lm_head(hf('lm_norm_out')[n_prompt - 1:][:nl], L), hf.raw('logits_teacher_forced'))
    hf_arg, hf_gap = hf('teacher_forced_argmax').astype(np.int64), hf('teacher_forced_margin')
    arg, _ = top2(hf('lm_norm_out')[n_prompt - 1:], L)
    st_miss = np.nonzero(arg != hf_arg)[0]
    notes.append(f'per stage argmax equal to HF\'s teacher-forced argmax: {len(arg) - len(st_miss)}/{len(arg)}'
                 + (f', differs at {st_miss[:8].tolist()} (HF margin {hf_gap[st_miss[:8]].round(4).tolist()})' if len(st_miss) else ''))
    if any(hf_gap[st_miss] >= SMALL_MARGIN):
        bad.append('per-stage argmax')
    gen_eos = np.concatenate([gen, [int(L.kv('tokenizer.ggml.eos_token_id'))]])
    notes.append(f'HF teacher-forced argmax equal to the generated ids + EOS: {int((hf_arg == gen_eos).sum())}/{len(gen_eos)} '
                 '(a guard that changed the output makes them differ)')

    e2e_lines = []
    if e2e:
        print('chained (lm_inputs_embeds -> logits, own routing and expert picks everywhere)')
        ctx.route, ctx.trace = {}, {}
        tr = ctx.trace
        hidden = R.decode(hf('lm_inputs_embeds'), L, tr, ctx=ctx)
        names = {r_[0]: k for k, r_ in enumerate(rows)}
        for i in range(n_lm):
            name = f'lm_layer_{i:02d}_out'
            rows[names[name]][4:] = err(tr[name], hf(name))
            diff, hard, db, _ = route_compare(ctx.routes[i], gold[i], K)
            e2e_lines.append(f'  layer {i:2d}: kept sets differ at {len(diff)} positions ({len(hard)} not at a tie), '
                             f'bias max abs error on equal sets {db:.2e}')
        rows[names['lm_norm_out']][4:] = err(hidden, hf('lm_norm_out'))
        e_arg, e_gap = top2(hidden[n_prompt - 1:], L)
        rows[names['logits_teacher_forced']][4:] = err(R.lm_head(hidden[n_prompt - 1:][:nl], L), hf.raw('logits_teacher_forced'))
        miss = np.nonzero(e_arg != hf_arg)[0]
        notes.append(f'chained argmax equal to HF\'s teacher-forced argmax: {len(e_arg) - len(miss)}/{len(e_arg)}'
                     + (f', differs at {miss[:8].tolist()} (HF margin {hf_gap[miss[:8]].round(4).tolist()})' if len(miss) else '')
                     + f'; smallest own top-1 minus top-2 {float(e_gap.min()):.4f}')
        if any(hf_gap[miss] >= SMALL_MARGIN):
            bad.append('chained argmax')

    fmt = lambda v: '         -' if v is None else f'{v:10.3e}'
    lines = [f'reference (float64 numpy, GGUF weights) against the HF fp32 dumps of {case} (dense attention path)',
             f'language model {os.path.basename(L.path)}', '',
             f'{"stage":36s} {"shape":>16s}   {"per-stage":^21s}   {"chained":^21s}',
             f'{"":36s} {"":>16s}   {"rel L2":>10s} {"max abs":>10s}   {"rel L2":>10s} {"max abs":>10s}']
    for name, shape, r, m, er, em in rows:
        lines.append(f'{name:36s} {shape:>16s}   {fmt(r)} {fmt(m)}   {fmt(er)} {fmt(em)}' + ('   > tol' if r > tol else ''))
    over = [x[0] for x in rows if x[2] > tol]
    worst = max(rows, key=lambda x: x[2])
    lines += ['', f'per-stage tolerance (rel L2) {tol:.1e}; worst stage {worst[0]} at {worst[2]:.3e}; '
              f'over tolerance: {", ".join(over) or "none"}',
              f'routing per stage (own selection from the HF layer input against HF\'s; tie: K/K+1 gap under {ROUTE_TIE:g}):']
    lines += route_lines
    if e2e_lines:
        lines += ['routing chained:'] + e2e_lines
    lines += notes + [f'{time.time() - t0:.0f} s']
    if hard_all:
        bad.append(f'routing differs away from a tie at {len(hard_all)} positions, first {hard_all[:6]}')
    lines.append('FAILED: ' + '; '.join(bad + over) if bad or over else 'PASSED')
    report(lines, out_dir, f'check-{case}.txt')
    return not bad and not over


def top2(h, L, chunk=512):
    """hidden states [n, 1280] -> argmax of the logits [n], top-1 minus top-2 logit [n]"""
    arg, gap = [], []
    for i in range(0, h.shape[0], chunk):
        logits = R.lm_head(h[i:i + chunk], L)
        two = np.partition(logits, -2, axis=-1)[:, -2:]
        arg.append(logits.argmax(-1))
        gap.append(two[:, 1] - two[:, 0])
    return np.concatenate(arg), np.concatenate(gap)


def resize_vs_torch(V, grid, n_clip):
    """the three resizes of the reference against the HF calls run by torch in float64 and in float32 on the CPU"""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return ['table resizes against torch: torch is not installed, not run']
    lines = []

    def cmp(label, ref, call, x):
        y64 = call(torch.from_numpy(np.ascontiguousarray(x))).numpy()
        y32 = call(torch.from_numpy(np.ascontiguousarray(x)).float()).double().numpy()
        lines.append(f'{label}: reference against torch {torch.__version__} float64 max abs {np.abs(ref - y64).max():.1e} '
                     f'(rel L2 {err(ref, y64)[0]:.1e}); against the same call in float32 rel L2 {err(ref, y32)[0]:.1e}')

    kw = dict(mode='bicubic', antialias=True, align_corners=False)
    pos = V('v.sam.pos_embd.weight')[None]
    cmp(f'SAM position table {pos.shape[1]}x{pos.shape[2]} -> {grid}x{grid} (bicubic, antialias)', R.sam_pos_table(V, grid),
        lambda t: F.interpolate(t.permute(0, 3, 1, 2), size=(grid, grid), **kw).permute(0, 2, 3, 1)[0], pos)
    if n_clip is not None:
        cp = V('v.position_embd.weight')
        src, g = math.isqrt(cp.shape[0] - 1), math.isqrt(n_clip)
        cmp(f'CLIP position table {src}x{src} -> {g}x{g} (bicubic, antialias)', R.clip_pos_table(V, n_clip)[1:],
            lambda t: F.interpolate(t.view(1, src, src, -1).permute(0, 3, 1, 2), size=(g, g), **kw).permute(0, 2, 3, 1).reshape(g * g, -1),
            cp[1:])
    n = 2 * grid - 1
    for i in R.SAM_GLOBAL:
        for a in 'hw':
            tab = V(f'v.sam.blk.{i}.attn.pos_{a}.weight')
            cmp(f'SAM block {i} rel-pos {a} {tab.shape[0]} -> {n} (linear)', R.sam_rel_pos_table(tab, grid),
                lambda t: F.interpolate(t.reshape(1, t.shape[0], -1).permute(0, 2, 1), size=n, mode='linear').reshape(-1, n).permute(1, 0),
                tab)
    return lines


def rope_fp32_angle(x, pos, base=R.ROPE_BASE):
    """R.rope with the angle as HF has it (LlamaRotaryEmbedding): inv_freq in float32 and pos * inv_freq rounded to
    float32. The rounding of the product grows with the position, to 2.4e-4 rad from position 4096 on."""
    hd = x.shape[-1]
    inv = (1.0 / np.float32(base) ** (np.arange(0, hd, 2).astype(np.float32) / np.float32(hd))).astype(np.float32)
    ang = (np.asarray(pos, dtype=np.float32)[:, None] * inv).astype(np.float64)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def window_notes(hf, man, L, ids, mask, n_gen, window):
    """the window rule of the reference against what HF's cache held at every decode step -> (lines, all equal)"""
    n_ref, lines = len(ids), []
    n = n_ref + n_gen - 1
    att = man.get('attention', {})
    lines.append(f'attention: sliding window W = {window} (deepseek2-ocr.attention.sliding_window of the file), n_ref = {n_ref} '
                 f'(the prompt); HF manifest: window {att.get("window")}, n_ref {att.get("n_ref")}; {n} positions, '
                 f'the first to drop a key is {n_ref + window} (key {n_ref})')
    ok = att.get('window') == window and att.get('n_ref') == n_ref
    tok = L.reader.fields['tokenizer.ggml.tokens']
    text = [int(t) for t in ids[1:][~mask[1:]]]
    after = np.nonzero(mask)[0][-1] + 1
    words = [bytes(tok.parts[tok.data[t]]).decode() for t in text]
    lines.append(f'prompt: BOS, image positions 1..{after - 1}, then the ids {" ".join(map(str, text))} = {"".join(words)!r}; '
                 f'a newline token (\u010a) after the image: {"yes" if words[:1] == [chr(0x10a)] else "no"}')
    ok = ok and ids[0] == L.kv('tokenizer.ggml.bos_token_id') and mask[1:after].all() and not mask[after:].any()
    if not hf.has('attn_ring_positions'):
        return lines, ok
    # row s: the decode step whose query is position n_ref + s; the cache is the prompt and these W slots
    ring, query = hf.raw('attn_ring_positions'), hf.raw('attn_query_position')
    rule = R.lm_attn_mask(np.arange(n), n_ref, window)
    same = slots = 0
    for s in range(len(ring)):
        held = np.zeros(n, dtype=bool)
        held[:n_ref] = True
        held[ring[s][ring[s] >= 0]] = True
        same += int(np.array_equal(held, rule[n_ref + s]))
        kept = np.arange(max(0, s + 1 - window), s + 1)              # generated tokens in the window, by their index
        want = np.full(window, -1)
        want[kept % window] = n_ref + kept
        slots += int(np.array_equal(ring[s], want))
    causal = np.array_equal(rule[:n_ref, :n_ref], np.tril(np.ones((n_ref, n_ref), dtype=bool))) and not rule[:n_ref, n_ref:].any()
    step = np.arange(len(ring))
    ring_pos = np.array_equal(hf.raw('attn_ring_pos'), np.where(step < window - 1, -1, (step + 1) % window))
    lines.append(f'keys of a generated position: the mask of the reference is the cache HF attended over (the prompt and the '
                 f'ring, attn_ring_positions) at {same}/{len(ring)} decode steps; inside the prompt it is the causal mask: {causal}; '
                 f'query position = n_ref + step at every step: {np.array_equal(query, n_ref + step)}')
    lines.append(f'HF ring layout: generated token g (position n_ref + g) sits in slot g mod W at {slots}/{len(ring)} steps; '
                 f'_ring_pos after step s is (s + 1) mod W from s = W - 1 on, -1 before: {ring_pos}')
    return lines, ok and same == len(ring) and causal and bool(np.array_equal(query, n_ref + step))


def check_tiles(case, hf, V, L, tol, e2e, out_dir):
    """a page: its tiles and the global view, or one view alone (the cases of a model with a sliding window)"""
    with open(os.path.join(hf.d, 'manifest.json')) as f:
        man = json.load(f)
    cols, rows = (int(v) for v in np.asarray(man['case']['images_spatial_crop']).reshape(-1)[:2])
    tiled = cols * rows > 1
    ids, mask, gen = hf('prompt_token_ids'), hf('images_seq_mask').astype(bool), hf('generated_token_ids')
    n_prompt, n_gen, n_lm = len(ids), len(gen), R.lm_n_layers(L)
    window = R.lm_window(L)
    n_ref = n_prompt if window else None      # under the window rule the prompt is what every generated position attends
    S = tile_stages(hf, V, L, cols, rows, n_ref) if tiled else build_stages(hf, V, L, n_ref)
    table, index, notes = [], {}, []      # row: [name, shape, stage rel, stage max, e2e rel, e2e max, remark]
    t0 = time.time()
    # the dump of a page with many tiles holds the stages of its first tiles (n_detail) and TILE_ENDS of every tile
    n_tiles = cols * rows if tiled else 0
    n_detail, grid = hf.shape('tile_sam_patch_embed')[:2] if tiled else (0, 0)
    assert not tiled or (n_detail <= n_tiles == hf.shape('tile_proj_out')[0]), (n_detail, cols, rows)
    v2 = R.is_v2(V)
    assert int(mask.sum()) == R.n_image_tokens(cols, rows, tile_grid=12 if v2 else 10, v2=v2), (cols, rows, int(mask.sum()))
    assert (ids[mask] == R.IMAGE_TOKEN_ID).all() and not (ids[~mask] == R.IMAGE_TOKEN_ID).any()
    failed_notes, per_tile = [], {}
    by_tile = lambda ref, want: np.array([err(a, b)[0] for a, b in zip(ref, want)])

    print('per stage (each from the HF dump of its input)')
    for name, fn in S.items():
        dump = 'tile_proj_out' if name == hf.all_tiles else name
        ref, want = fn(), hf.raw(dump)
        remark = ''
        if name == hf.all_tiles:
            per_tile['the second tower and the projector from the HF SAM output'] = by_tile(ref, want)
            remark = f'   the second tower and the projector of the {n_tiles} tiles, chained from the HF tile_sam_net3_out'
        elif name.startswith('tile_') and min(len(ref), len(want)) == n_detail < n_tiles == max(len(ref), len(want)):
            # the HF input of the stage, or its output, exists for the first tiles only
            if len(want) == n_tiles:
                remark = f'   per stage: the first {n_detail} of {n_tiles} tiles'
            ref, want = ref[:n_detail], want[:n_detail]
        r, m = err(ref, want)
        index[name] = len(table)
        table.append([name, 'x'.join(map(str, hf.shape(dump))), r, m, None, None, remark])
        print(f'  [{time.time() - t0:6.1f}s] {name:32s} rel L2 {r:.3e}  max abs {m:.3e}', flush=True)
    known = set(S) | {'pixels', hf.pixels('tile_'), 'pixels_u8', 'pixels_tiles_u8', 'image_decoded_u8', 'images_spatial_crop',
                      'prompt_token_ids', 'images_seq_mask', 'generated_token_ids'} | set(hf.per_position)
    known |= {f'lm_layer_{i:02d}_gate_topk' for i in range(n_lm)}      # read below
    known |= {pre + f'sam_block_{i:02d}_in' for pre in ('', 'tile_') for i in range(R.sam_n_blocks(V))}   # stage inputs
    if window:
        known |= {'attn_ring_positions', 'attn_query_position', 'attn_ring_pos'}      # read by window_notes
    loose = sorted(f[:-4] for f in os.listdir(hf.d) if f.endswith('.npy') and f[:-4] not in known)
    notes.append('dumps that no stage reads or checks: ' + (' '.join(loose) or 'none'))
    if tiled:
        notes += resize_vs_torch(V, grid, None if v2 else hf.shape('tile_clip_embeddings')[1])
    if V.kv('clip.vision.preproc_max_tiles') is not None:
        h_px, w_px = hf.shape('image_decoded_u8')[:2]
        own = R.page_grid(w_px, h_px, V) if man['case'].get('crop_mode', True) else (1, 1)
        notes.append(f'tile grid: {"%d..%d tiles" % R.tile_limits(V)} (clip.vision.preproc_min_tiles, preproc_max_tiles of the file), '
                     f'image {w_px} x {h_px} px -> {own[0]} x {own[1]}; HF {cols} x {rows}')
        if own != (cols, rows):
            failed_notes.append('tile grid')
    if window:
        lines, ok = window_notes(hf, man, L, ids, mask, n_gen, window)
        notes += lines
        if not ok:
            failed_notes.append('window rule against the HF cache')

    # argmax at every generated position; the logits dump has the first rows only
    hf_arg, hf_gap = hf.argmax_and_margin(n_gen)
    arg_s, gap_s = top2(hf('lm_norm_out')[n_prompt - 1:], L)
    moe = [i for i in range(n_lm) if not R.lm_is_dense(L, i)]
    route = {i: routing(lm_layer_input(hf, L, i), L, i, n_ref) for i in moe}
    notes.append(f'MoE layers {moe[0]}..{moe[-1]}, smallest gap between the 6th and 7th router probability: '
                 + ' '.join(f'{route[i][1].min():.1e}' for i in moe))
    # the experts HF picked (torch.topk on fp32 scores); another pick at a near tie moves that position by far more than rounding
    other, excused, hf_picks = [], set(), {}
    if v2:
        # the attention of the Qwen2 tower before its output projection, where the dump has it: the one stage that shows
        # how HF takes the RoPE angle
        with patched(rope=rope_fp32_angle):
            as_hf = {n: err(S[n](), hf.raw(n))[0] for n in S if 'qwen_layer_' in n and n.endswith('_sdpa_out')}
        notes.append('Qwen2 tower RoPE: HF takes the angle pos * inv_freq in float32, the reference in float64. Attention before '
                     'the output projection, per stage as shipped -> with the angles as HF rounds them: '
                     + '; '.join(f'{n} {table[index[n]][2]:.1e} -> {e:.1e}' for n, e in as_hf.items()))
        excused |= {n for n, e in as_hf.items() if table[index[n]][2] > tol >= e}
    for i in moe:
        name = f'lm_layer_{i:02d}_gate_topk'
        if not hf.has(name):
            continue
        picked = hf_picks[i] = np.sort(hf.raw(name), axis=-1)
        at = np.nonzero((picked != route[i][0]).any(-1))[0]
        other.append(len(at))
        if len(at):
            r, m = err(lm_layer_with_experts(lm_layer_input(hf, L, i), L, i, picked, n_ref), hf.raw(f'lm_layer_{i:02d}_out'))
            notes.append(f'lm_layer_{i:02d}_out: the reference picks other experts than HF at positions {" ".join(map(str, at))} '
                         f'(6th minus 7th probability there at most {route[i][1][at].max():.1e}); with the experts HF picked '
                         f'rel L2 {r:.3e}, max abs {m:.3e}')
            if r <= tol and route[i][1][at].max() < TIE:
                excused.add(f'lm_layer_{i:02d}_out')
    if other:
        notes.append(f'per stage: positions (of {n_prompt + n_gen - 1}) whose top-6 expert set differs from the one HF picked, '
                     f'per MoE layer: ' + ' '.join(map(str, other)))
    if window:
        # what is left of the layers when the one known fp32 effect that grows with the position is taken out
        with patched(rope=rope_fp32_angle):
            errs = [err(lm_layer_with_experts(lm_layer_input(hf, L, i), L, i, hf_picks[i], n_ref) if i in hf_picks
                        else R.lm_layer(lm_layer_input(hf, L, i), L, i, n_ref=n_ref), hf.raw(f'lm_layer_{i:02d}_out'))[0] for i in range(n_lm)]
        notes.append('RoPE: HF takes the angle pos * inv_freq in float32, the reference in float64 (the difference grows with the '
                     'position). Per stage with the angles as HF rounds them and the experts HF picked, rel L2 of '
                     f'lm_layer_00..{n_lm - 1:02d}_out: ' + ' '.join(f'{e:.1e}' for e in errs))

    arg_e = gap_e = arg_x = gap_x = None
    if e2e:
        print('end to end (pixels -> logits on the reference outputs)')
        tr = {}
        full = np.concatenate([ids, gen[:-1]])
        mask_full = np.concatenate([mask, np.zeros(n_gen - 1, dtype=bool)])
        h = R.page_hidden(full, hf('pixels'), hf.raw(hf.pixels('tile_')) if tiled else None, cols, rows, V, L, tr, image_mask=mask_full,
                          n_ref=n_ref, detail=n_detail if n_detail < n_tiles else None)
        x0 = tr['lm_inputs_embeds']
        tr['lm_inputs_embeds'] = x0[:n_prompt]
        if tiled:
            local = tr.pop('local_embeds')
            if hf.has(hf.local):
                tr[hf.local] = local
        tr['sam_block_00_in'] = R.sam_add_pos(tr['sam_patch_embed'], V)
        if tiled:
            tr['tile_sam_block_00_in'] = R.over_tiles(lambda x: R.sam_add_pos(x, V), tr['tile_sam_patch_embed'])
        tr['logits_teacher_forced'] = R.lm_head(h[n_prompt - 1:][:hf.shape('logits_teacher_forced')[0]], L)
        for name, ref in tr.items():
            r, m = err(ref, hf.raw(name))
            table[index[name]][4:6] = [r, m]
            print(f'  [{time.time() - t0:6.1f}s] {name:32s} rel L2 {r:.3e}  max abs {m:.3e}', flush=True)
        if n_detail < n_tiles:
            # the tiles HF dumped no stages of: every tile on its own, where the table has one number for all
            for label, name in (('the SAM tower from the pixels', 'tile_sam_net3_out'), ('pixels to projector', 'tile_proj_out')):
                per_tile[label] = by_tile(tr[name], hf.raw(name))
        arg_e, gap_e = top2(h[n_prompt - 1:], L)
        notes.append(f'end to end: largest logit error {table[index["logits_teacher_forced"]][5]:.2e} over the first '
                     f'{tr["logits_teacher_forced"].shape[0]} generated positions')
        flips = [int((routing(x0 if i == 0 else tr[f'lm_layer_{i - 1:02d}_out'], L, i, n_ref)[0] != route[i][0]).any(-1).sum())
                 for i in moe]
        notes.append(f'end to end: positions (of {x0.shape[0]}) whose top-6 expert set differs from the per-stage routing, '
                     f'per MoE layer: ' + ' '.join(map(str, flips)))
        if len(hf_picks) == len(moe) and sum(flips):
            # the same chain with the experts HF picked: what is left is rounding, the rest of the end-to-end error is the picks
            x, errs = x0, []
            for i in range(n_lm):
                x = lm_layer_with_experts(x, L, i, hf_picks[i], n_ref) if i in hf_picks else R.lm_layer(x, L, i, n_ref=n_ref)
                errs.append(err(x, hf.raw(f'lm_layer_{i:02d}_out'))[0])
            hn = R.lm_final_norm(x, L)
            lg = err(R.lm_head(hn[n_prompt - 1:][:hf.shape('logits_teacher_forced')[0]], L), hf.raw('logits_teacher_forced'))
            notes.append('end to end with the experts HF picked, rel L2 of lm_layer_00..11_out: ' + ' '.join(f'{e:.1e}' for e in errs)
                         + f'; lm_norm_out {err(hn, hf.raw("lm_norm_out"))[0]:.1e}; logits {lg[0]:.1e}, largest logit error {lg[1]:.2e}')
            arg_x, gap_x = top2(hn[n_prompt - 1:], L)

    # ---- argmax report: positions with a clear HF margin must agree, the others are listed
    small = hf_gap < SMALL_MARGIN
    want = np.where(hf_arg == gen, gen, hf_arg)       # where HF itself does not reproduce the id, its argmax is the target
    amax = [f'teacher-forced argmax at the {n_gen} generated positions (prompt {n_prompt} tokens, {int(mask.sum())} image positions)',
            f'  HF dump: equal to the generated id {int((hf_arg == gen).sum())}/{n_gen}; smallest top-2 margin '
            f'{hf_gap.min():.4f} at position {int(hf_gap.argmin())}; {int(small.sum())} positions under {SMALL_MARGIN}']
    failed = []
    runs = [('per stage (from the HF final hidden state)', arg_s, gap_s, True)]
    if arg_e is None:
        amax.append('  end to end: not run')
    else:
        runs.append(('end to end (from the pixels)', arg_e, gap_e, arg_x is None))
        if arg_x is not None:
            runs.append(('end to end with the experts HF picked', arg_x, gap_x, True))
    for label, arg, gap, judged in runs:
        bad_clear = np.nonzero((arg != want) & ~small)[0]
        amax.append(f'  {label}: equal to the generated id {int((arg == gen).sum())}/{n_gen}, to the HF argmax '
                    f'{int((arg == hf_arg).sum())}/{n_gen}; margin >= {SMALL_MARGIN}: {int(((arg == want) & ~small).sum())}/{int((~small).sum())}, '
                    f'margin < {SMALL_MARGIN}: {int(((arg == want) & small).sum())}/{int(small.sum())}')
        for t in bad_clear:
            amax.append(f'    DIFFERENT at a clear margin: position {t} generated {gen[t]} HF argmax {hf_arg[t]} (margin {hf_gap[t]:.4f}) '
                        f'reference {arg[t]} (margin {gap[t]:.4f})' + ('' if judged else '   (expert picks differ: see the next line)'))
        if judged:
            failed += list(bad_clear)
    if small.any():
        amax.append(f'  positions with an HF top-2 margin under {SMALL_MARGIN} (position, margin, generated id, HF argmax, '
                    f'per-stage argmax and margin, end-to-end argmax and margin):')
        for t in np.nonzero(small)[0]:
            e = '-' if arg_e is None else f'{arg_e[t]} {gap_e[t]:.4f}'
            flag = '' if arg_s[t] == want[t] and (arg_e is None or arg_e[t] == want[t]) else '   <- differs'
            amax.append(f'    {t:5d} {hf_gap[t]:.4f} {gen[t]:6d} {hf_arg[t]:6d}   {arg_s[t]:6d} {gap_s[t]:.4f}   {e}{flag}')

    fmt = lambda v: '         -' if v is None else f'{v:10.3e}'
    lines = [f'reference (float64 numpy, GGUF weights) against the HF fp32 dumps of {case}: '
             + (f'{cols} x {rows} tiles (columns x rows) of {grid * 16} px and the global view' if tiled else 'one view, no tiles'),
             f'vision {os.path.basename(V.path)}   language model {os.path.basename(L.path)}',
             '',
             f'{"stage":34s} {"shape":>18s}   {"per-stage":^21s}   {"end-to-end":^21s}',
             f'{"":34s} {"":>18s}   {"rel L2":>10s} {"max abs":>10s}   {"rel L2":>10s} {"max abs":>10s}']
    for name, shape, r, m, er, em, remark in table:
        lines.append(f'{name:34s} {shape:>18s}   {fmt(r)} {fmt(m)}   {fmt(er)} {fmt(em)}'
                     + ('   > tol' if r > tol and name != hf.all_tiles else '') + remark)
    apart = excused | {hf.all_tiles}      # that row is a chain, held to CHAIN_TOL tile by tile
    worst = max((x for x in table if x[0] not in apart), key=lambda x: x[2])
    bad = [x[0] for x in table if x[2] > tol and x[0] not in apart]
    lines += ['',
              f'per-stage tolerance (rel L2) {tol:.1e}; worst stage {worst[0]} at {worst[2]:.3e}; '
              f'over tolerance: {", ".join(bad) or "none"}'
              + (f'; not counted, over it by an expert tie or by the fp32 RoPE angle of HF only (see below): {", ".join(sorted(excused))}' if excused else '')]
    if per_tile:
        lines.append(f'chained tolerance {CHAIN_TOL:.0e} for a tower of one tile; worst of the {n_tiles} tiles: '
                     + '; '.join(f'{k} {v.max():.3e} (tile {int(v.argmax())})' for k, v in per_tile.items()))
        if max(v.max() for v in per_tile.values()) > CHAIN_TOL:
            failed_notes.append('a tile over the chained tolerance')
    if failed_notes:
        lines.append('FAILED: ' + ', '.join(failed_notes))
    lines += amax + notes + [f'{time.time() - t0:.0f} s']
    report(lines, out_dir, f'check-{case}.txt')
    return not bad and not failed and not failed_notes


def report(lines, out_dir, name):
    text = '\n'.join(lines)
    print('\n' + text)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), 'w') as f:
        f.write(text + '\n')


@contextlib.contextmanager
def patched(**kw):
    old = {k: getattr(R, k) for k in kw}
    for k, v in kw.items():
        setattr(R, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(R, k, v)


def sensitivity(hf, V, L, tol, out_dir):
    """one wrong convention at a time -> per-stage error of the stages it touches"""
    S = build_stages(hf, V, L)
    o = {k: getattr(R, k) for k in ('sam_rel_pos', 'rope', 'lm_moe_route', 'swiglu')}

    def gelu_tanh(x):
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))

    def rel_pos_scaled_q(q, V_, i, h, w):
        return o['sam_rel_pos'](q * q.shape[-1] ** -0.5, V_, i, h, w)

    def rel_pos_flipped(q, V_, i, h, w):
        # reversed tables: index q - k + size - 1 becomes k - q + size - 1
        return o['sam_rel_pos'](q, lambda name: V_(name)[::-1], i, h, w)

    def rope_interleaved(x, pos, base=R.ROPE_BASE):
        hd = x.shape[-1]
        y = o['rope'](np.concatenate([x[..., 0::2], x[..., 1::2]], axis=-1), pos, base)
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = y[..., :hd // 2], y[..., hd // 2:]
        return out

    def rope_manifest_base(x, pos):
        return o['rope'](x, pos, 9999.978031822406)

    def attn_core_unmasked(q, k, v, mask=None):
        return R.merge_heads(R.softmax((q @ k.transpose(0, 2, 1)) * q.shape[-1] ** -0.5) @ v)

    def route_renormalized(xn, L_, i):
        logits, probs, ids, w = o['lm_moe_route'](xn, L_, i)
        return logits, probs, ids, w / w.sum(-1, keepdims=True)

    def head_tied(x, L_, chunk=16384):
        return np.concatenate([x @ L_('token_embd.weight', slice(s, s + chunk)).T
                               for s in range(0, L_.shape('token_embd.weight')[0], chunk)], axis=1)

    b0, b2, c0, l0, l1 = 'sam_block_00_out', 'sam_block_02_out', 'clip_layer_00_out', 'lm_layer_00_out', 'lm_layer_01_out'
    cases = [
        ('SAM GELU: tanh approximation', dict(gelu_erf=gelu_tanh), ['sam_block_00_mlp_act_out', b0]),
        ('SAM LayerNorm eps 1e-5', dict(SAM_EPS=1e-5), ['sam_block_00_norm1_out', b0, b2, 'sam_neck_out']),
        ('SAM rel-pos bias from the scaled q', dict(sam_rel_pos=rel_pos_scaled_q), ['sam_block_00_rel_h', b0]),
        ('SAM rel-pos index k - q + size - 1', dict(sam_rel_pos=rel_pos_flipped), ['sam_block_00_rel_h', b0]),
        ('CLIP LayerNorm eps 1e-6', dict(CLIP_EPS=1e-6), ['clip_pre_ln', c0]),
        ('CLIP MLP: exact GELU', dict(quick_gelu=R.gelu_erf), [c0]),
        ('RMSNorm eps 1e-5', dict(RMS_EPS=1e-5), [l0, l1, 'lm_norm_out']),
        ('RoPE on interleaved pairs (2j, 2j+1)', dict(rope=rope_interleaved), [l0, l1]),
        ('RoPE base 9999.978 (manifest, from the fp32 inv_freq)', dict(rope=rope_manifest_base), [l0, l1]),
        ('attention without the causal mask', dict(lm_attn_core=attn_core_unmasked), [l0]),
        ('FFN gate and up swapped', dict(swiglu=lambda x, g, u, d: o['swiglu'](x, u, g, d)), [l0, l1]),
        ('MoE top-6 weights renormalized to sum 1', dict(lm_moe_route=route_renormalized), [l1]),
        ('MoE without the shared expert', dict(lm_moe_shared=lambda xn, L_, i: 0.0), [l1]),
        ('output head = token embedding', dict(lm_head=head_tied), ['logits_teacher_forced']),
    ]
    lines = ['per-stage rel L2 with one convention broken (reference as shipped: see check.txt)', '']
    missed = []
    for label, patch, names in cases:
        with patched(**patch):
            errs = [err(S[n](), hf.raw(n))[0] for n in names]
        # the manifest derives its base from HF's fp32 inv_freq; it is listed to show that it is rounding, not a convention
        fp32_artifact = label.startswith('RoPE base') and max(errs) <= tol
        if max(errs) <= tol and not fp32_artifact:
            missed.append(label)
        lines.append(f'{label:54s} ' + '  '.join(f'{n} {e:.2e}' for n, e in zip(names, errs))
                     + ('   (within tolerance: HF rounds inv_freq to fp32, the base is 10000)' if fp32_artifact else ''))
        print(lines[-1], flush=True)
    lines += ['', f'tolerance {tol:.1e}; broken conventions that stay within it on every listed stage: {", ".join(missed) or "none"}']
    report(lines, out_dir, 'sensitivity.txt')
    return not missed


def sensitivity_dash(case, hf, L, tol, out_dir):
    """Unlimited-OCR-2: one convention of the routed attention broken at a time -> per-stage error of the detail
    layers with the reference's own routing, and the positions whose kept blocks change"""
    prompt, gen = hf('prompt_token_ids'), hf('generated_token_ids')
    ids = np.concatenate([prompt, gen])
    img = np.concatenate([hf('images_seq_mask').astype(bool), np.zeros(len(gen), dtype=bool)])
    detail = [i for i in range(R.lm_n_layers(L)) if hf.has(f'lm_layer_{i:02d}_attn_in')]
    o = {k: getattr(R, k) for k in ('dash_params', 'dash_gnorm', 'dash_rope_table', 'dash_page_cand', 'dash_mask',
                                    'entmax15', 'dash_router_qk', 'dash_block_scores')}

    def params(**kw):
        def f(L_):
            P = o['dash_params'](L_)
            for k, v in kw.items():
                P[k] = v(P) if callable(v) else v
            P['window'] = P['block_size'] * P['local_blocks']
            return P
        return f

    def rope_page_unwrapped(tok, page, P):
        return o['dash_rope_table'](tok, page, dict(P, page_mod=1 << 30))

    def softmax_prior(x):
        return R.softmax(x)

    def router_unrotated(xn, L_, i, cos, sin, P):
        return o['dash_router_qk'](xn, L_, i, np.ones_like(cos), np.zeros_like(sin), P)

    class NoHead:          # head_cls = 0: the summary is the plain mean of the block's keys
        def __init__(self, L_):
            self.L_ = L_

        def __getattr__(self, a):
            return getattr(self.L_, a)

        def __call__(self, name, idx=None):
            w = self.L_(name, idx)
            return np.zeros_like(w) if name.endswith('dash_head.weight') else w

    def scores_mean_pooled(iq, ik, L_, i, qpos, P):
        return o['dash_block_scores'](iq, ik, NoHead(L_), i, qpos, P)

    cases = [
        ('router norm scale w instead of 1 + w', dict(dash_gnorm=lambda x, w, eps: o['dash_gnorm'](x, w - 1.0, eps))),
        ('page angle without mod 2', dict(dash_rope_table=rope_page_unwrapped)),
        ('token frequencies 1/10000^(2j/128) (truncate)',
         dict(dash_params=params(inv_tok=lambda P: (np.float32(1) / np.float32(10000) ** (
             np.arange(63, dtype=np.float32) * np.float32(2) / np.float32(128))).astype(np.float32)))),
        ('router vectors not rotated', dict(dash_router_qk=router_unrotated)),
        ('block summary = mean of the keys (no head_cls)', dict(dash_block_scores=scores_mean_pooled)),
        ('score scale 128 (no 1/sqrt(d))', dict(dash_params=params(scale=lambda P: P['scale'] * math.sqrt(P['index_dim'])))),
        ('code default scale 2.0', dict(dash_params=params(scale=lambda P: np.full_like(P['scale'], 2.0)))),
        ('code default floor 1e-2', dict(dash_params=params(floor=lambda P: np.full_like(P['floor'], 1e-2)))),
        ('softmax prior in place of entmax-1.5', dict(entmax15=softmax_prior)),
        ('kept blocks without their bias', dict(dash_mask=lambda t, b, v, n, P: o['dash_mask'](t, b * 0.0, v, n, P))),
        ('no page gating of the candidates', dict(dash_page_cand=lambda ip, qp, n, P: np.ones((n, -(-n // P['block_size'])), dtype=bool))),
        ('code default local blocks 1 (window 32)', dict(dash_params=params(local_blocks=1))),
        ('code default block size 128', dict(dash_params=params(block_size=128))),
        ('keep K = 16 (top M) blocks', dict(dash_params=params(top_k=16))),
    ]
    lines = [f'{case}: per-stage rel L2 of the detail layers {detail} with one convention broken; the routing is the '
             'reference\'s own (as shipped: see check-' + case + '.txt)', '']
    missed = []
    for label, patch in cases:
        with patched(**patch):
            ctx = R.DashContext(ids, img, L)
            errs, moved = {}, 0
            for i in detail:
                pfx = f'lm_layer_{i:02d}_'
                ctx.route, ctx.trace = {}, {}
                R.dash_attn(hf(pfx + 'attn_in'), L, i, ctx)
                for name in ('idx_q', 'attn_out'):
                    errs[pfx + name] = err(ctx.trace[pfx + name], hf(pfx + name))[0]
                gold = tuple(hf(f'route_{i:02d}_{x}') for x in ('topi', 'bias', 'valid'))
                moved += len(route_compare(ctx.routes[i], gold, min(ctx.P['top_k'], 12))[0])
        worst = max(errs, key=errs.get)
        caught = errs[worst] > tol or moved > 0
        if not caught:
            missed.append(label)
        lines.append(f'{label:48s} worst {worst} {errs[worst]:.2e}, attn_out ' +
                     ' '.join(f'{errs[f"lm_layer_{i:02d}_attn_out"]:.1e}' for i in detail) +
                     f', kept sets moved at {moved} (layer, position)' + ('' if caught else '   MISSED'))
        print(lines[-1], flush=True)
    lines += ['', f'tolerance {tol:.1e}; broken conventions that stay within it with the kept blocks unchanged: '
              f'{", ".join(missed) or "none"}']
    report(lines, out_dir, f'sensitivity-{case}.txt')
    return not missed


def sensitivity_qwen(case, hf, V, tol, out_dir):
    """the conventions of the Qwen2 tower of DeepSeek-OCR-2, one broken at a time -> per-stage error of the stages it touches"""
    S = qwen_stages(hf, V)
    o = {k: getattr(R, k) for k in ('rope', 'qwen_attn_mask', 'qwen_attn_core', 'qwen_input', 'split_heads')}
    n = hf.shape('qwen_in')[1] // 2

    def rope_interleaved(x, pos, base=R.ROPE_BASE):
        hd = x.shape[-1]
        y = o['rope'](np.concatenate([x[..., 0::2], x[..., 1::2]], axis=-1), pos, base)
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = y[..., :hd // 2], y[..., hd // 2:]
        return out

    def core_tiled_groups(q, k, v, heads, kv_heads):
        """query head h reads key head h mod kv_heads (the reference: h // (heads / kv_heads))"""
        q, k, v = R.split_heads(q, heads), R.split_heads(k, kv_heads), R.split_heads(v, kv_heads)
        rep = heads // kv_heads
        return R.lm_attn_core(q, np.tile(k, (rep, 1, 1)), np.tile(v, (rep, 1, 1)), R.qwen_attn_mask(q.shape[1]))

    def input_queries_first(sam_out, V_):
        x = o['qwen_input'](sam_out, V_)
        return np.concatenate([x[x.shape[0] // 2:], x[:x.shape[0] // 2]])

    causal = lambda n_seq: np.tril(np.ones((n_seq, n_seq), dtype=bool))
    full = lambda n_seq: np.ones((n_seq, n_seq), dtype=bool)
    queries_blind = lambda n_seq: o['qwen_attn_mask'](n_seq) & ~((np.arange(n_seq)[:, None] >= n_seq // 2) & (np.arange(n_seq)[None, :] >= n_seq // 2)
                                                              & (np.arange(n_seq)[:, None] != np.arange(n_seq)[None, :]))
    l0, l23, a0 = 'qwen_layer_00_out', f'qwen_layer_{R.qwen_n_layers(V) - 1:02d}_out', 'qwen_layer_00_sdpa_out'
    cases = [
        ('RMSNorm eps 1e-5', dict(QWEN_EPS=1e-5), ['qwen_layer_00_norm1_out', l0, l23, 'qwen_norm_out']),
        ('RoPE base 10000', dict(QWEN_ROPE_BASE=10000.0), [a0, l0, l23]),
        ('RoPE on interleaved pairs (2j, 2j+1)', dict(rope=rope_interleaved), [a0, l0, l23]),
        ('mask: causal over the whole sequence', dict(qwen_attn_mask=causal), [a0, l0, l23]),
        ('mask: none', dict(qwen_attn_mask=full), [a0, l0, l23]),
        ('mask: a query sees the image and itself only', dict(qwen_attn_mask=queries_blind), [a0, l0, l23]),
        ('query head h reads key head h mod 2', dict(qwen_attn_core=core_tiled_groups), [a0, l0, l23]),
        ('queries before the image tokens', dict(qwen_input=input_queries_first), ['qwen_in']),
        ('queries of the other view size', dict(QWEN_QUERIES={n: {144: 1024, 256: 768}[n]} if n in (144, 256) else {}), ['qwen_in']),
        ('FFN gate and up swapped', dict(qwen_gate=R.qwen_up, qwen_up=R.qwen_gate), [l0, l23]),
        ('FFN: GELU for SiLU', dict(silu=R.gelu_erf), ['qwen_layer_00_act_out', l0, l23]),
    ]
    lines = [f'per-stage rel L2 with one convention of the Qwen2 tower broken, on the global view of {case} (reference as shipped: check-{case}.txt)', '']
    missed = []
    for label, patch, names in cases:
        try:
            with patched(**patch):
                errs = [err(S[m](), hf.raw(m))[0] for m in names]
        except Exception as e:      # a broken convention may not even fit the shapes
            errs = [float('inf')] * len(names)
            label += f' ({type(e).__name__})'
        if max(errs) <= tol:
            missed.append(label)
        lines.append(f'{label:54s} ' + '  '.join(f'{m} {e:.2e}' for m, e in zip(names, errs)))
        print(lines[-1], flush=True)
    lines += ['', f'tolerance {tol:.1e}; broken conventions that stay within it on every listed stage: {", ".join(missed) or "none"}']
    report(lines, out_dir, f'sensitivity-{case}.txt')
    return not missed


def sensitivity_tiles(case, hf, V, L, tol, out_dir):
    """the conventions of the tile path, one broken at a time -> per-stage error of the stages it touches; for a single
    view of another size than 1024 the same conventions of its resized tables and windows, and its line ends.
    The other interpolation modes are torch's own, in float64."""
    import torch
    import torch.nn.functional as F
    with open(os.path.join(hf.d, 'manifest.json')) as f:
        cols, rows = (int(v) for v in np.asarray(json.load(f)['case']['images_spatial_crop']).reshape(-1)[:2])
    pre = 'tile_' if hf.has(hf.pixels('tile_')) else ''
    S = tile_stages(hf, V, L, cols, rows) if pre else build_stages(hf, V, L)
    o = {k: getattr(R, k) for k in ('sam_pos_table', 'clip_pos_table', 'sam_rel_pos_table', 'sam_attn_core', 'weave_tiles',
                                    'local_sequence', 'image_sequence')}
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    bf16 = lambda a: T(a).to(torch.bfloat16).double().numpy()

    def resize2d(x, size, **kw):
        """[H, W, C] -> [size, size, C]"""
        return F.interpolate(T(x).permute(2, 0, 1)[None], size=(size, size), **kw)[0].permute(1, 2, 0).numpy()

    def sam_pos(fn):
        return lambda V_, grid: fn(V_('v.sam.pos_embd.weight'), grid)

    def clip_pos(fn):
        def table(V_, n_tokens):
            pos, g = V_('v.position_embd.weight'), math.isqrt(n_tokens)
            src = math.isqrt(pos.shape[0] - 1)
            return np.concatenate([pos[:1], fn(pos[1:].reshape(src, src, -1), g).reshape(g * g, -1)])
        return table

    def rel_tab(fn):
        return lambda tab, size: tab if tab.shape[0] == 2 * size - 1 else fn(tab, 2 * size - 1)

    def resize1d(tab, n, **kw):
        return F.interpolate(T(tab).T[None], size=n, **kw)[0].T.numpy()

    def linear_aa(tab, n):
        return F.interpolate(T(tab).T[None, :, None, :], size=(1, n), mode='bilinear', antialias=True)[0, :, 0].T.numpy()

    def partition_top_left(x, ws=R.SAM_WINDOW):
        h, w, c = x.shape
        hp, wp = h + (ws - h % ws) % ws, w + (ws - w % ws) % ws
        xp = np.zeros((hp, wp, c), dtype=x.dtype)
        xp[hp - h:, wp - w:] = x
        return xp.reshape(hp // ws, ws, wp // ws, ws, c).transpose(0, 2, 1, 3, 4).reshape(-1, ws, ws, c), (hp, wp)

    def unpartition_top_left(win, hw, pad_hw, ws=R.SAM_WINDOW):
        hp, wp = pad_hw
        x = win.reshape(hp // ws, wp // ws, ws, ws, -1).transpose(0, 2, 1, 3, 4).reshape(hp, wp, -1)
        return x[hp - hw[0]:, wp - hw[1]:]

    grid = hf.shape(pre + 'sam_patch_embed')[1]
    n_win = -(-grid // R.SAM_WINDOW)
    pad = n_win * R.SAM_WINDOW - grid

    def attn_core_padding_masked(q, k, v, rel_h, rel_w):
        """keys on the zero padding of a window get no attention (HF attends to them)"""
        if rel_h.shape[-1] != R.SAM_WINDOW or pad == 0:
            return o['sam_attn_core'](q, k, v, rel_h, rel_w)
        rel_h, rel_w = rel_h.copy(), rel_w.copy()
        for b in range(q.shape[0]):
            wi = b % (n_win * n_win)
            if wi // n_win == n_win - 1:
                rel_h[b, :, :, R.SAM_WINDOW - pad:] = -np.inf
            if wi % n_win == n_win - 1:
                rel_w[b, :, :, R.SAM_WINDOW - pad:] = -np.inf
        return o['sam_attn_core'](q, k, v, rel_h, rel_w)

    def weave_column_major(feat, cols_, rows_):
        """tile i taken as column i // rows, row i % rows"""
        n, gg, c = feat.shape
        return o['weave_tiles'](feat.reshape(cols_, rows_, gg, c).transpose(1, 0, 2, 3).reshape(n, gg, c), cols_, rows_)

    def weave_tokens_column_major(feat, cols_, rows_):
        n, gg, c = feat.shape
        g = math.isqrt(gg)
        return o['weave_tiles'](feat.reshape(n, g, g, c).transpose(0, 2, 1, 3).reshape(n, gg, c), cols_, rows_)

    def global_first(tile_feat, global_feat, cols_, rows_, V_):
        g = o['image_sequence'](global_feat, V_)
        return np.concatenate([g[:-1], o['local_sequence'](tile_feat, cols_, rows_, V_), g[-1:]])

    def separator_between(tile_feat, global_feat, cols_, rows_, V_):
        g = o['image_sequence'](global_feat, V_)
        return np.concatenate([o['local_sequence'](tile_feat, cols_, rows_, V_), g[-1:], g[:-1]])

    def newline_first(feat, V_):
        """a line end before each row of the view instead of after it"""
        s = o['image_sequence'](feat, V_)
        g, c = math.isqrt(feat.shape[-2]), s.shape[-1]
        return np.concatenate([np.roll(s[:-1].reshape(g, g + 1, c), 1, axis=1).reshape(-1, c), s[-1:]])

    bicubic = dict(mode='bicubic', align_corners=False)
    t_sam, t_clip, t_rel = pre + 'sam_pos_embed', pre + 'clip_pos_embed', pre + 'sam_block_02_rel_pos_h'
    b0_in, b0, b2 = pre + 'sam_block_00_in', pre + 'sam_block_00_out', pre + 'sam_block_02_out'
    b2_rel, emb = pre + 'sam_block_02_rel_h', pre + 'clip_embeddings'
    cases = [
        ('SAM pos table: bilinear (antialias on)', dict(sam_pos_table=sam_pos(lambda x, g: resize2d(x, g, mode='bilinear', antialias=True))), [t_sam, b0_in]),
        ('SAM pos table: bicubic without antialias', dict(sam_pos_table=sam_pos(lambda x, g: resize2d(x, g, **bicubic))), [t_sam, b0_in]),
        ('SAM pos table: align_corners on', dict(sam_pos_table=sam_pos(lambda x, g: resize2d(x, g, mode='bicubic', antialias=True, align_corners=True))), [t_sam, b0_in]),
        ('SAM pos table: not resized, the top left corner', dict(sam_pos_table=sam_pos(lambda x, g: x[:g, :g])), [t_sam, b0_in]),
        ('SAM pos table: resized, then rounded to bf16', dict(sam_pos_table=sam_pos(lambda x, g: bf16(R.resize_bicubic_aa(x, g)))), [t_sam, b0_in]),
        ('rel-pos table: linear with align_corners', dict(sam_rel_pos_table=rel_tab(lambda t, n: resize1d(t, n, mode='linear', align_corners=True))), [t_rel, b2_rel, b2]),
        ('rel-pos table: linear with antialias', dict(sam_rel_pos_table=rel_tab(linear_aa)), [t_rel, b2_rel, b2]),
        ('rel-pos table: nearest', dict(sam_rel_pos_table=rel_tab(lambda t, n: resize1d(t, n, mode='nearest'))), [t_rel, b2_rel, b2]),
        ('rel-pos table: not resized, the middle rows', dict(sam_rel_pos_table=rel_tab(lambda t, n: t[(t.shape[0] - n) // 2:][:n])), [t_rel, b2_rel, b2]),
        ('CLIP pos table: bilinear (antialias on)', dict(clip_pos_table=clip_pos(lambda x, g: resize2d(x, g, mode='bilinear', antialias=True))), [t_clip, emb]),
        ('CLIP pos table: bicubic without antialias', dict(clip_pos_table=clip_pos(lambda x, g: resize2d(x, g, **bicubic))), [t_clip, emb]),
        ('CLIP pos table: align_corners on', dict(clip_pos_table=clip_pos(lambda x, g: resize2d(x, g, mode='bicubic', antialias=True, align_corners=True))), [t_clip, emb]),
        ('CLIP pos table: not resized, the top left corner', dict(clip_pos_table=clip_pos(lambda x, g: x[:g, :g])), [t_clip, emb]),
        ('CLIP pos table: patch grid taken column-major', dict(clip_pos_table=clip_pos(lambda x, g: R.resize_bicubic_aa(x, g).transpose(1, 0, 2))), [t_clip, emb]),
        ('window padding at the top and left', dict(window_partition=partition_top_left, window_unpartition=unpartition_top_left), [pre + 'sam_block_00_attn_in', b0]),
        ('window padding masked out as keys', dict(sam_attn_core=attn_core_padding_masked), [pre + 'sam_block_00_sdpa_out', b0]),
    ]
    cases += [
        ('tiles woven column-major', dict(weave_tiles=weave_column_major), [hf.local, 'image_embeds']),
        ('tokens of a tile column-major', dict(weave_tiles=weave_tokens_column_major), [hf.local, 'image_embeds']),
        ('global rows before the local rows', dict(page_sequence=global_first), ['image_embeds']),
        ('view separator between local and global', dict(page_sequence=separator_between), ['image_embeds']),
    ] if pre else [('line end before each row', dict(image_sequence=newline_first), ['image_embeds'])]
    what = f'{cols} x {rows} tiles' if pre else f'one view of {grid} x {grid} patches'
    lines = [f'{case}, {what}: per-stage rel L2 with one convention of the tile path broken '
             f'(reference as shipped: see check-{case}.txt)', '']
    missed = []
    for label, patch, names in cases:
        names = [n for n in names if n in S]
        blind = (label == 'tiles woven column-major' and min(cols, rows) == 1 or
                 label == 'rel-pos table: linear with antialias' and grid > 64)   # the stored tables: 127 rows, a 64 x 64 grid
        try:
            with patched(**patch):
                errs = [err(S[n](), hf.raw(n))[0] for n in names]
        except (AssertionError, ValueError, IndexError) as e:   # a table of the wrong size does not even fit
            errs = [float('inf')] * len(names)
            label += f' ({type(e).__name__})'
        if max(errs) <= tol and not blind:
            missed.append(label)
        lines.append(f'{label:48s} ' + '  '.join(f'{n} {e:.2e}' for n, e in zip(names, errs))
                     + ('' if not blind else '   (a grid with one row or one column cannot tell)' if label.startswith('tiles')
                        else '   (antialias changes nothing on a table that grows)'))
        print(lines[-1], flush=True)
    lines += ['', f'tolerance {tol:.1e}; broken conventions that stay within it on every listed stage: {", ".join(missed) or "none"}']
    report(lines, out_dir, f'sensitivity-{case}.txt')
    return not missed


def sensitivity_window(case, hf, V, L, tol, out_dir):
    """the window rule broken one way at a time: decoder layers per stage, and the pass chained from the HF prompt
    embeddings against the same pass under the rule (what HF measured for three of the masks is in its manifest)"""
    with open(os.path.join(hf.d, 'manifest.json')) as f:
        measured = json.load(f).get('attention', {}).get('full_pass_vs_incremental', {})
    gen = hf('generated_token_ids')
    n_ref, n_gen, n_lm, w = len(hf('prompt_token_ids')), len(gen), R.lm_n_layers(L), R.lm_window(L)
    n, rule = n_ref + n_gen - 1, R.lm_attn_mask
    x0 = lm_layer_input(hf, L, 0)

    def moved(d_ref=0, d_w=0):
        return lambda p, n_ref_, w_: rule(p, n_ref_ + d_ref, w_ + d_w)

    def window_plus_self(p, n_ref_, w_):
        i, j = np.asarray(p)[:, None], np.asarray(p)[None, :]
        return (j <= i) & ((j < n_ref_) | (i - j <= w_))

    cases = [
        ('the rule as shipped', rule, None),
        (f'W = {w - 1}', moved(d_w=-1), 'window_127'),
        (f'W = {w + 1}', moved(d_w=1), 'window_129'),
        (f'window not counting the current token (the keys of W = {w + 1})', window_plus_self, None),
        ('n_ref one less: the last prompt position leaves', moved(d_ref=-1), None),
        ('n_ref one more: the first generated position stays', moved(d_ref=1), None),
        ('window inside the prompt as well', lambda p, n_ref_, w_: rule(p, 0, w_), None),
        ('plain causal', lambda p, n_ref_, w_: rule(p), 'plain_causal'),
    ]
    layers = (0, 1, n_lm - 1)

    def run(mask_fn):
        with patched(lm_attn_mask=mask_fn):
            stage = [err(R.lm_layer(lm_layer_input(hf, L, i), L, i, n_ref=n_ref), hf.raw(f'lm_layer_{i:02d}_out'))[0] for i in layers]
            return stage, R.decode(x0, L, n_ref=n_ref)[n_ref - 1:]

    lines = [f'{case}: the window rule (W = {w}, n_ref = {n_ref}, {n} positions) with one convention broken '
             f'(reference as shipped: see check-{case}.txt)',
             'per stage: rel L2 of a decoder layer from the HF dump of its input. chained: the 12 layers and the final norm from',
             'the HF prompt embeddings; its logits at the generated positions (row t scores generated token t) against the same',
             'pass under the rule, and in brackets what HF measured for its own pass with that mask, where its manifest has it.',
             f'Against the HF dump the chained pass also carries the expert ties that check-{case}.txt lists.', '']
    missed, mildest, h_rule = [], None, None
    for label, mask_fn, key in cases:
        stage, h = run(mask_fn)
        if h_rule is None:
            h_rule = h
        keys = (mask_fn(np.arange(n), n_ref, w) != rule(np.arange(n), n_ref, w)).any(-1)
        worst, above, flips = (0.0, 0), np.zeros(n_gen, dtype=bool), 0
        for a in range(0, n_gen, 512):
            lg, lg_rule = R.lm_head(h[a:a + 512], L), R.lm_head(h_rule[a:a + 512], L)
            d = np.abs(lg - lg_rule).max(-1)
            worst = max(worst, (float(d.max()), a + int(d.argmax())))
            above[a:a + 512] = d > 1e-2
            flips += int((lg.argmax(-1) != gen[a:a + 512]).sum())
        hf_says = measured.get(key)
        lines.append(f'{label:60s} ' + '  '.join(f'lm_layer_{i:02d}_out {e:.2e}' for i, e in zip(layers, stage)))
        lines.append(f'    keys differ from the rule at {int(keys.sum())} positions' + (f', first {int(keys.argmax())}' if keys.any() else '')
                     + f'; chained lm_norm_out against the HF dump {err(h, hf("lm_norm_out")[n_ref - 1:])[0]:.2e}')
        lines.append(f'    chained logits against the rule: largest difference {worst[0]:.4f} at row {worst[1]}, {int(above.sum())} rows above 1e-2'
                     + (f' (first {int(above.argmax())})' if above.any() else '') + f', argmax differs from the generated id at {flips} rows'
                     + ('' if hf_says is None else f'   [HF: {hf_says["max_abs"]:.4f} at row {hf_says["at_row"]}, {hf_says["rows_above_1e-2"]} rows '
                        f'(first {hf_says["first_row_above_1e-2"]}), argmax at {hf_says["argmax_differs_from_generated"]} rows]'))
        print('\n'.join(lines[-3:]), flush=True)
        if mask_fn is rule:
            continue
        if max(stage) <= tol:
            missed.append(label)
        if mildest is None or max(stage) < mildest[0]:
            mildest = (max(stage), label)
    lines += ['', f'tolerance {tol:.1e}; broken conventions that stay within it on every listed stage: {", ".join(missed) or "none"}; '
                  f'the mildest, {mildest[1]}, is at {mildest[0]:.2e}, {mildest[0] / tol:.0f} times the tolerance']
    report(lines, out_dir, f'sensitivity-{case}.txt')
    return not missed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--goldens', default=os.path.join(ROOT, 'goldens'))
    ap.add_argument('--model-dir', default=R.MODEL_DIR)
    ap.add_argument('--no-e2e', action='store_true')
    ap.add_argument('--sensitivity', action='store_true')
    ap.add_argument('--tol', type=float, default=TOL)
    ap.add_argument('--case', default='v1-test1-view', help='directory of HF dumps under --goldens')
    args = ap.parse_args()
    hf = Dumps(os.path.join(args.goldens, args.case))
    files = ()
    if os.path.exists(os.path.join(hf.d, 'manifest.json')):
        with open(os.path.join(hf.d, 'manifest.json')) as f:
            man = json.load(f)
        files = FILES.get(man['case'].get('model'), (R.MMPROJ, R.LM))
        if 'lm_gguf' in man:   # HF ran with the weights of this file
            files = (files[0], os.path.join(os.path.dirname(files[1]), man['lm_gguf']['file']))
    V, L = R.load(args.model_dir, *files)
    out_dir = os.path.join(args.goldens, 'ref')
    if R.is_dash(L):
        if args.sensitivity:
            return 0 if sensitivity_dash(args.case, hf, L, args.tol, out_dir) else 1
        return 0 if check_dash(args.case, hf, L, args.tol, not args.no_e2e, out_dir) else 1
    if R.lm_window(L):
        if args.sensitivity:
            return 0 if sensitivity_window(args.case, hf, V, L, args.tol, out_dir) else 1
        return 0 if check_tiles(args.case, hf, V, L, args.tol, not args.no_e2e, out_dir) else 1
    if R.is_v2(V):
        if args.sensitivity:
            return 0 if sensitivity_qwen(args.case, hf, V, args.tol, out_dir) else 1
        return 0 if check_tiles(args.case, hf, V, L, args.tol, not args.no_e2e, out_dir) else 1
    if args.sensitivity and hf.has('sam_pos_embed'):   # a single view of another size than 1024
        return 0 if sensitivity_tiles(args.case, hf, V, L, args.tol, out_dir) else 1
    if hf.has(hf.pixels('tile_')):
        if args.sensitivity:
            return 0 if sensitivity_tiles(args.case, hf, V, L, args.tol, out_dir) else 1
        return 0 if check_tiles(args.case, hf, V, L, args.tol, not args.no_e2e, out_dir) else 1
    if args.sensitivity:
        return 0 if sensitivity(hf, V, L, args.tol, out_dir) else 1
    return 0 if check(hf, V, L, args.tol, not args.no_e2e, out_dir) else 1


if __name__ == '__main__':
    sys.exit(main())
