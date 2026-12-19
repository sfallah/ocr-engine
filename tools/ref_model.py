"""Float64 numpy reference of DeepSeek-OCR, DeepSeek-OCR-2 and Unlimited-OCR, computed from the two GGUF files of a model.

Every stage is a function of arrays and a weight accessor, in the layout the original (HF) code uses,
so a stage can be run on the HF dump of its own input. Slow and exact by design.

Layouts (no batch axis unless stated):
  SAM tokens      [H, W, C]            (HF NHWC), windows [n_win, 14, 14, C]
  conv tensors    [C, H, W]            (HF NCHW)
  CLIP / LM       [n_tokens, C]
  weights         numpy order = reversed ggml shape = PyTorch layout: linear [out, in], conv [O, I, kh, kw]

A view is a square image: the 1024 global view (64x64 SAM grid, 16x16 CLIP grid, tables as stored) or a 640 tile
(40x40 and 10x10, the three position tables resized as HF does it, see "table resizes"). The vision stages take
one view; the tile batch of a page is the same functions on every tile (over_tiles), tiles never interact.
A tiled page is columns x rows tiles, tile i at column i % columns and row i // columns, plus the global view.

DeepSeek-OCR and Unlimited-OCR are one architecture with the same tensor names. What differs is read from the
files: the tile limits of a page (tile_limits) and the sliding window of the language-model attention (lm_window,
lm_attn_mask).

DeepSeek-OCR-2 (is_v2) keeps the SAM encoder and the language model and replaces the CLIP tower by a Qwen2 decoder
("Qwen2 tower" below): the SAM tokens of a view (896 wide) followed by as many learned queries go through it, the
rows of the queries are its output and one linear layer projects them. Its tiles are 768 pixels (48x48 and 12x12),
2 to 6 a page, and the image sequence has no newline vectors: the tiles one after the other, the global view, the
view separator.
"""
import math
import os
import sys

import numpy as np

if os.environ.get('ENG_GGUF_PY'):   # llama.cpp's gguf-py, else the installed gguf package
    sys.path.insert(0, os.environ['ENG_GGUF_PY'])
from gguf import GGUFReader, quants  # noqa: E402

MODEL_DIR = os.environ.get('ENG_MODEL_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models'))
MMPROJ = 'deepseek-ai/mmproj-deepseek-ocr-bf16.gguf'
LM = 'deepseek-ai/deepseek-ocr-bf16.gguf'

# in the GGUF metadata; load() checks them against it
SAM_HEADS = 12           # clip.vision.sam.head_count
SAM_WINDOW = 14          # clip.vision.window_size
CLIP_HEADS = 16          # clip.vision.attention.head_count
LM_HEADS = 10            # deepseek2-ocr.attention.head_count
MOE_TOP_K = 6            # deepseek2-ocr.expert_used_count
SAM_EPS = 1e-6           # LayerNorm of the SAM blocks and the neck; clip.vision.attention.layer_norm_epsilon, stored as float32
RMS_EPS = 1e-6           # RMSNorm of the language model; deepseek2-ocr.attention.layer_norm_rms_epsilon, stored as float32
# not in the GGUF files
CLIP_EPS = 1e-5              # pre-LN and both LayerNorms of every CLIP layer (the file only has the 1e-6 above)
SAM_GLOBAL = (2, 5, 8, 11)   # blocks with global attention; the others run on 14x14 windows
QWEN_ROPE_BASE = 1000000.0   # rope_theta of the Qwen2 tower of DeepSeek-OCR-2; pairs (j, j + 32) of a head of 64
QWEN_EPS = 1e-6              # its RMSNorms; equal to the clip.vision.attention.layer_norm_epsilon of the file
QWEN_QUERIES = {144: 768, 256: 1024}   # SAM tokens of a view -> the view size its query table is named for
V2_TILE_LIMITS = (2, 6)      # dynamic_preprocess() of DeepSeek-OCR-2; its file has no preproc keys
ROPE_BASE = 10000.0          # no rope.freq_base key; rope.dimension_count is 0, the rotation covers the whole head
IMAGE_TOKEN_ID = 128815      # id at the image positions of the prompt, replaced by the image embeddings

try:
    from scipy.special import erf as _erf
except ImportError:
    _erf = np.vectorize(math.erf, otypes=[np.float64])


class Gguf:
    """Tensors of one GGUF file as float64 in numpy order. Remembers which names were read (see used)."""

    def __init__(self, path):
        self.path = path
        self.reader = GGUFReader(path)
        self.t = {t.name: t for t in self.reader.tensors}
        self.used = []
        self.arch = self.kv('general.architecture')   # key prefix of the language model: deepseek2-ocr or unlimited-ocr-2

    def kv(self, key, default=None):
        f = self.reader.fields.get(key)
        return default if f is None else f.contents()

    def shape(self, name):
        dims = [int(d) for d in self.t[name].shape]
        while len(dims) > 1 and dims[-1] == 1:   # llama.cpp v1.2.0 writes every tensor with four
            dims.pop()
        return tuple(reversed(dims))

    def __call__(self, name, idx=None):
        """idx selects along the first numpy axis (embedding rows, one expert of a stacked tensor) before widening."""
        t = self.t[name]
        if name not in self.used:
            self.used.append(name)
        a = np.asarray(t.data)
        kind = t.tensor_type.name
        if kind == 'BF16':
            a = a.reshape(-1).view(np.uint16).reshape(self.shape(name))
            if idx is not None:
                a = a[idx]
            a = (a.astype(np.uint32) << 16).view(np.float32)
        elif kind in ('F32', 'F16'):
            a = a.reshape(self.shape(name))
            if idx is not None:
                a = a[idx]
        elif kind in ('Q8_0', 'Q6_K', 'Q5_K', 'Q4_K', 'Q5_0', 'Q5_1'):   # the f32 weights gguf-py reads, without the padding of a row
            a = a.reshape(self.shape(name)[:-1] + (-1,))
            if idx is not None:
                a = a[idx]
            # a down projection takes what the up projection of its layer gives; every other row is stored unpadded
            width = self.shape(name.replace('ffn_down', 'ffn_up'))[-2] if 'ffn_down' in name else self.shape(name)[-1]
            a = quants.dequantize(a, t.tensor_type)[..., :width]
        else:
            raise ValueError(f'{name}: tensor type {kind} is not supported by the reference')
        return a.astype(np.float64)


def is_v2(V):
    """the vision file is DeepSeek-OCR-2's: a Qwen2 tower after the SAM encoder"""
    return V.kv('clip.projector_type') == 'deepseekocr2'


def load(model_dir=MODEL_DIR, mmproj=MMPROJ, lm=LM):
    """-> (vision weights, language model weights)"""
    V, L = Gguf(os.path.join(model_dir, mmproj)), Gguf(os.path.join(model_dir, lm))
    for g, key, want in ((V, 'clip.vision.sam.head_count', SAM_HEADS), (V, 'clip.vision.window_size', SAM_WINDOW),
                         (V, 'clip.vision.attention.head_count', 14 if is_v2(V) else CLIP_HEADS),
                         (V, 'clip.vision.attention.layer_norm_epsilon', np.float32(SAM_EPS)),
                         (L, f'{L.arch}.attention.head_count', LM_HEADS), (L, f'{L.arch}.expert_used_count', MOE_TOP_K),
                         (L, f'{L.arch}.attention.layer_norm_rms_epsilon', np.float32(RMS_EPS))):
        if g.kv(key) != want:
            raise ValueError(f'{os.path.basename(g.path)}: {key} = {g.kv(key)}, the reference assumes {want}')
    return V, L


# ---------------------------------------------------------------- primitives

def layer_norm(x, w, b, eps):
    """over the last axis, biased variance"""
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def layer_norm_chw(x, w, b, eps):
    """LayerNorm2d: over the channel axis of [C, H, W]"""
    return layer_norm(x.transpose(1, 2, 0), w, b, eps).transpose(2, 0, 1)


def rms_norm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def linear(x, w, b=None):
    y = x @ w.T
    return y if b is None else y + b


def gelu_erf(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def quick_gelu(x):
    return x / (1.0 + np.exp(-1.702 * x))


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def conv2d(x, w, b=None, stride=1, pad=0):
    """x [C, H, W], w [O, C, kh, kw] -> [O, Ho, Wo]; cross-correlation with zero padding, as nn.Conv2d"""
    n_out, _, kh, kw = w.shape
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    ho = (x.shape[1] - kh) // stride + 1
    wo = (x.shape[2] - kw) // stride + 1
    y = np.zeros((n_out, ho, wo))
    for i in range(kh):
        for j in range(kw):
            y += np.tensordot(w[:, :, i, j], x[:, i:i + stride * ho:stride, j:j + stride * wo:stride], axes=1)
    if b is not None:
        y += b[:, None, None]
    return y


def split_heads(x, n_head):
    """[..., n, n_head * hd] -> [..., n_head, n, hd]"""
    x = x.reshape(*x.shape[:-1], n_head, -1)
    return np.swapaxes(x, -2, -3)


def merge_heads(x):
    """[..., n_head, n, hd] -> [..., n, n_head * hd], head-major inside the channel axis"""
    x = np.swapaxes(x, -2, -3)
    return x.reshape(*x.shape[:-2], -1)


# ---------------------------------------------------------------- table resizes

def cubic_keys(x, a=-0.5):
    """Keys cubic convolution kernel, a = -0.5 (Catmull-Rom); zero from |x| = 2 on"""
    x = np.abs(x)
    return np.where(x < 1.0, ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0,
                    np.where(x < 2.0, ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a, 0.0))


def resize_weights_cubic_aa(n_in, n_out):
    """[n_out, n_in] weights of one axis of F.interpolate(mode='bicubic', antialias=True, align_corners=False).
    Pixel j covers [j, j + 1), its center is j + 0.5. With scale = n_in / n_out and stretch = max(scale, 1):
    output i has its center at c = scale * (i + 0.5) and takes the input pixels j in
    [max(0, trunc(c - 2 stretch + 0.5)), min(n_in, trunc(c + 2 stretch + 0.5))) with weight
    cubic_keys((j + 0.5 - c) / stretch); the weights of a row are divided by their sum.
    Pixels outside the input are dropped, not replicated, and the sum is over the pixels that are left."""
    scale = n_in / n_out
    stretch = max(scale, 1.0)
    m = np.zeros((n_out, n_in))
    for i in range(n_out):
        c = scale * (i + 0.5)
        lo, hi = max(0, int(c - 2.0 * stretch + 0.5)), min(n_in, int(c + 2.0 * stretch + 0.5))
        w = cubic_keys((np.arange(lo, hi) + 0.5 - c) / stretch)
        m[i, lo:hi] = w / w.sum()
    return m


def resize_weights_linear(n_in, n_out):
    """[n_out, n_in] weights of F.interpolate(mode='linear'), align_corners=False, no antialias at any scale.
    scale = n_in / n_out; output i reads at src = max(scale * (i + 0.5) - 0.5, 0): two pixels i0 = floor(src) and
    i1 = min(i0 + 1, n_in - 1) with weights 1 - t and t, t = src - i0. The pixels between the taps are not read."""
    scale = n_in / n_out
    m = np.zeros((n_out, n_in))
    for i in range(n_out):
        src = max(scale * (i + 0.5) - 0.5, 0.0)
        i0 = int(src)
        m[i, i0] += 1.0 - (src - i0)
        m[i, min(i0 + 1, n_in - 1)] += src - i0
    return m


def resize_bicubic_aa(x, size):
    """[H, W, C] -> [size, size, C]; separable, the width axis first (the order of torch, equal up to rounding)"""
    y = np.einsum('jw,hwc->hjc', resize_weights_cubic_aa(x.shape[1], size), x)
    return np.einsum('ih,hjc->ijc', resize_weights_cubic_aa(x.shape[0], size), y)


def sam_pos_table(V, grid):
    """SAM absolute position table for a grid x grid token grid -> [grid, grid, 768].
    Stored for 64x64 (get_abs_pos_sam); any other grid is the bicubic antialias resize of the whole table."""
    pos = V('v.sam.pos_embd.weight')
    return pos if pos.shape[0] == grid else resize_bicubic_aa(pos, grid)


def sam_rel_pos_table(tab, size):
    """relative position table [L, hd] for an axis of size tokens -> [2 size - 1, hd], row q - k + size - 1.
    L = 2 size - 1 is used as stored (get_rel_pos); any other length is the linear resize along the table axis."""
    n = 2 * size - 1
    return tab if tab.shape[0] == n else resize_weights_linear(tab.shape[0], n) @ tab


def clip_pos_table(V, n_tokens):
    """CLIP position table for the class token and a g x g patch grid -> [1 + g g, 1024], g = isqrt(n_tokens).
    Stored for 16x16 (get_abs_pos); for another g the class row is kept and the 256 patch rows, as a
    row-major 16x16 grid, get the bicubic antialias resize to g x g."""
    pos = V('v.position_embd.weight')
    src, g = math.isqrt(pos.shape[0] - 1), math.isqrt(n_tokens)
    if src == g:
        return pos
    grid = resize_bicubic_aa(pos[1:].reshape(src, src, -1), g)
    return np.concatenate([pos[:1], grid.reshape(g * g, -1)], axis=0)


# ---------------------------------------------------------------- SAM

def sam_patch_embed(pixels, V):
    """normalized pixels [3, S, S] -> [S/16, S/16, 768], before the position embedding"""
    y = conv2d(pixels, V('v.sam.patch_embd.weight'), V('v.sam.patch_embd.bias'), stride=16)
    return y.transpose(1, 2, 0)


def sam_add_pos(x, V):
    return x + sam_pos_table(V, x.shape[0])


def sam_is_global(i):
    return i in SAM_GLOBAL


def window_partition(x, ws=SAM_WINDOW):
    """[H, W, C] -> ([n_win, ws, ws, C] windows row-major, (Hp, Wp)); zero pad at the bottom and right"""
    h, w, c = x.shape
    hp, wp = h + (ws - h % ws) % ws, w + (ws - w % ws) % ws
    xp = np.zeros((hp, wp, c), dtype=x.dtype)
    xp[:h, :w] = x
    win = xp.reshape(hp // ws, ws, wp // ws, ws, c).transpose(0, 2, 1, 3, 4).reshape(-1, ws, ws, c)
    return win, (hp, wp)


def window_unpartition(win, hw, pad_hw, ws=SAM_WINDOW):
    """[n_win, ws, ws, C] -> [H, W, C], dropping the padded rows and columns"""
    hp, wp = pad_hw
    x = win.reshape(hp // ws, wp // ws, ws, ws, -1).transpose(0, 2, 1, 3, 4).reshape(hp, wp, -1)
    return x[:hw[0], :hw[1]]


def sam_qkv(x, V, i):
    """[B, H, W, 768] -> [B, H, W, 2304], last axis (q | k | v), each head-major 12 x 64"""
    return linear(x, V(f'v.sam.blk.{i}.attn.qkv.weight'), V(f'v.sam.blk.{i}.attn.qkv.bias'))


def sam_split_qkv(qkv):
    """[B, H, W, 3C] -> q, k, v [B, n_head, H*W, hd]"""
    b, h, w, c3 = qkv.shape
    q, k, v = np.split(qkv.reshape(b, h * w, c3), 3, axis=-1)
    return split_heads(q, SAM_HEADS), split_heads(k, SAM_HEADS), split_heads(v, SAM_HEADS)


def sam_rel_pos(q, V, i, h, w):
    """decomposed relative position bias from the unscaled q [B, n_head, H*W, hd]
    -> rel_h [B, n_head, H*W, H] (per key row), rel_w [B, n_head, H*W, W] (per key column)"""
    tab_h = sam_rel_pos_table(V(f'v.sam.blk.{i}.attn.pos_h.weight'), h)
    tab_w = sam_rel_pos_table(V(f'v.sam.blk.{i}.attn.pos_w.weight'), w)
    rh = tab_h[np.arange(h)[:, None] - np.arange(h)[None, :] + h - 1]      # [q_h, k_h, hd]
    rw = tab_w[np.arange(w)[:, None] - np.arange(w)[None, :] + w - 1]      # [q_w, k_w, hd]
    b, nh, n, hd = q.shape
    rq = q.reshape(b, nh, h, w, hd)
    rel_h = rq @ rh.transpose(0, 2, 1)                                     # [B, nh, h, w, k_h]
    rel_w = (rq.transpose(0, 1, 3, 2, 4) @ rw.transpose(0, 2, 1)).transpose(0, 1, 3, 2, 4)
    return rel_h.reshape(b, nh, n, h), rel_w.reshape(b, nh, n, w)


def sam_attn_core(q, k, v, rel_h, rel_w):
    """softmax(q k^T / sqrt(hd) + rel_h[key row] + rel_w[key column]) v -> [B, H*W, C], heads merged"""
    b, nh, n, hd = q.shape
    h, w = rel_h.shape[-1], rel_w.shape[-1]
    out = np.empty_like(v)
    for bi in range(b):
        for hi in range(nh):
            s = (q[bi, hi] @ k[bi, hi].T) * hd ** -0.5
            s = s.reshape(n, h, w) + rel_h[bi, hi][:, :, None] + rel_w[bi, hi][:, None, :]
            out[bi, hi] = softmax(s.reshape(n, n)) @ v[bi, hi]
    return merge_heads(out)


def sam_attn_proj(x, V, i):
    return linear(x, V(f'v.sam.blk.{i}.attn.out.weight'), V(f'v.sam.blk.{i}.attn.out.bias'))


def sam_attn(x, V, i):
    """attention of block i on [B, H, W, C] (B windows, or 1 for a global block) -> same shape"""
    b, h, w, c = x.shape
    q, k, v = sam_split_qkv(sam_qkv(x, V, i))
    rel_h, rel_w = sam_rel_pos(q, V, i, h, w)
    return sam_attn_proj(sam_attn_core(q, k, v, rel_h, rel_w), V, i).reshape(b, h, w, c)


def sam_norm1(x, V, i):
    return layer_norm(x, V(f'v.sam.blk.{i}.pre_ln.weight'), V(f'v.sam.blk.{i}.pre_ln.bias'), SAM_EPS)


def sam_norm2(x, V, i):
    return layer_norm(x, V(f'v.sam.blk.{i}.post_ln.weight'), V(f'v.sam.blk.{i}.post_ln.bias'), SAM_EPS)


def sam_mlp_lin1(x, V, i):
    return linear(x, V(f'v.sam.blk.{i}.mlp.lin1.weight'), V(f'v.sam.blk.{i}.mlp.lin1.bias'))


def sam_mlp_lin2(x, V, i):
    return linear(x, V(f'v.sam.blk.{i}.mlp.lin2.weight'), V(f'v.sam.blk.{i}.mlp.lin2.bias'))


def sam_mlp(x, V, i):
    return sam_mlp_lin2(gelu_erf(sam_mlp_lin1(x, V, i)), V, i)


def sam_attn_branch(x, V, i):
    """norm1 -> (window partition) -> attention -> (unpartition); the term added to the block input"""
    y = sam_norm1(x, V, i)
    if sam_is_global(i):
        return sam_attn(y[None], V, i)[0]
    win, pad_hw = window_partition(y)
    return window_unpartition(sam_attn(win, V, i), x.shape[:2], pad_hw)


def sam_block(x, V, i):
    """[H, W, 768] -> [H, W, 768]"""
    x = x + sam_attn_branch(x, V, i)
    return x + sam_mlp(sam_norm2(x, V, i), V, i)


def sam_neck_conv1(x, V):
    """block output [H, W, 768] -> [256, H, W]; 1x1 conv, no bias"""
    return conv2d(x.transpose(2, 0, 1), V('v.sam.neck.0.weight'))


def sam_neck_ln1(x, V):
    return layer_norm_chw(x, V('v.sam.neck.1.weight'), V('v.sam.neck.1.bias'), SAM_EPS)


def sam_neck_conv2(x, V):
    """3x3 conv, pad 1, no bias"""
    return conv2d(x, V('v.sam.neck.2.weight'), pad=1)


def sam_neck_ln2(x, V):
    return layer_norm_chw(x, V('v.sam.neck.3.weight'), V('v.sam.neck.3.bias'), SAM_EPS)


def sam_neck(x, V):
    """[H, W, 768] -> [256, H, W]"""
    return sam_neck_ln2(sam_neck_conv2(sam_neck_ln1(sam_neck_conv1(x, V), V), V), V)


def sam_net2(x, V):
    """[256, H, W] -> [512, H/2, W/2]; 3x3 conv, stride 2, pad 1, no bias"""
    return conv2d(x, V('v.sam.net_2.weight'), stride=2, pad=1)


def sam_net3(x, V):
    """[512, H, W] -> [1024, H/2, W/2]; 3x3 conv, stride 2, pad 1, no bias"""
    return conv2d(x, V('v.sam.net_3.weight'), stride=2, pad=1)


def sam_n_blocks(V):
    return int(V.kv('clip.vision.sam.block_count'))


# ---------------------------------------------------------------- CLIP

def chw_to_tokens(x):
    """[C, H, W] -> [H*W, C], row-major"""
    return x.reshape(x.shape[0], -1).T


def clip_embeddings(sam_out, V):
    """SAM output [1024, g, g] is the patch embedding -> [1 + g g, 1024]: CLS first, plus position embedding"""
    x = np.concatenate([V('v.class_embd')[None], chw_to_tokens(sam_out)], axis=0)
    return x + clip_pos_table(V, x.shape[0])


def clip_pre_ln(x, V):
    return layer_norm(x, V('v.pre_ln.weight'), V('v.pre_ln.bias'), CLIP_EPS)


def clip_ln1(x, V, i):
    return layer_norm(x, V(f'v.blk.{i}.ln1.weight'), V(f'v.blk.{i}.ln1.bias'), CLIP_EPS)


def clip_ln2(x, V, i):
    return layer_norm(x, V(f'v.blk.{i}.ln2.weight'), V(f'v.blk.{i}.ln2.bias'), CLIP_EPS)


def clip_qkv(x, V, i):
    """[n, 1024] -> [n, 3072], last axis (q | k | v), each head-major 16 x 64"""
    return linear(x, V(f'v.blk.{i}.attn_qkv.weight'), V(f'v.blk.{i}.attn_qkv.bias'))


def clip_attn_core(qkv):
    """[n, 3072] -> [n, 1024]: softmax(q k^T / sqrt(hd)) v, no mask, heads merged"""
    q, k, v = (split_heads(t, CLIP_HEADS) for t in np.split(qkv, 3, axis=-1))
    s = (q @ k.transpose(0, 2, 1)) * q.shape[-1] ** -0.5
    return merge_heads(softmax(s) @ v)


def clip_attn_out(x, V, i):
    return linear(x, V(f'v.blk.{i}.attn_out.weight'), V(f'v.blk.{i}.attn_out.bias'))


def clip_fc1(x, V, i):
    return linear(x, V(f'v.blk.{i}.ffn_up.weight'), V(f'v.blk.{i}.ffn_up.bias'))


def clip_fc2(x, V, i):
    return linear(x, V(f'v.blk.{i}.ffn_down.weight'), V(f'v.blk.{i}.ffn_down.bias'))


def clip_layer(x, V, i):
    """[n, 1024] -> [n, 1024]; pre-LN transformer layer, quick-GELU MLP"""
    x = x + clip_attn_out(clip_attn_core(clip_qkv(clip_ln1(x, V, i), V, i)), V, i)
    return x + clip_fc2(quick_gelu(clip_fc1(clip_ln2(x, V, i), V, i)), V, i)


def clip_n_layers(V):
    return int(V.kv('clip.vision.block_count'))


# ---------------------------------------------------------------- projector and image sequence

def proj_input(clip_out, sam_out):
    """CLIP output [1 + g g, 1024] and SAM output [1024, g, g] -> [g g, 2048] = (CLIP patches without CLS | SAM)"""
    return np.concatenate([clip_out[1:], chw_to_tokens(sam_out)], axis=-1)


def projector(x, V):
    """[n, 2048] -> [n, 1280]; one linear layer with bias"""
    return linear(x, V('mm.model.fc.weight'), V('mm.model.fc.bias'))


def image_sequence(feat, V):
    """projected features [h*w, 1280] of the single view -> [h*(w+1)+1, 1280]:
    each grid row followed by the newline vector, then the view separator.
    DeepSeek-OCR-2 has no newline vector: [h*w+1, 1280], the features, then the view separator"""
    n, c = feat.shape
    if is_v2(V):
        return np.concatenate([feat, V('v.view_seperator').reshape(1, c)], axis=0)
    side = int(round(math.sqrt(n)))
    assert side * side == n
    newline = np.broadcast_to(V('v.image_newline'), (side, 1, c))
    rows = np.concatenate([feat.reshape(side, side, c), newline], axis=1).reshape(-1, c)
    return np.concatenate([rows, V('v.view_seperator').reshape(1, c)], axis=0)


# ---------------------------------------------------------------- Qwen2 tower (DeepSeek-OCR-2)

def qwen_heads(V):
    """(query heads, key and value heads); a head is 64 wide, query head h uses key head h // (heads / kv heads)"""
    return int(V.kv('clip.vision.attention.head_count')), int(V.kv('clip.vision.attention.head_count_kv'))


def qwen_input(sam_out, V):
    """SAM output [896, g, g] -> [2 g g, 896]: its tokens row-major, then the g g queries of the view size"""
    x = chw_to_tokens(sam_out)
    return np.concatenate([x, V(f'v.resample_query_{QWEN_QUERIES[x.shape[0]]}.weight')], axis=0)


def qwen_attn_mask(n_seq):
    """[n_seq, n_seq] bool, entry [i, j]: row i attends key j. The first half are the image tokens, which see each
    other; a query sees the image tokens and the queries up to itself. So row i sees the keys before max(n, i + 1)."""
    i, j = np.arange(n_seq)[:, None], np.arange(n_seq)[None, :]
    return j < np.maximum(n_seq // 2, i + 1)


def qwen_norm1(x, V, i):
    return rms_norm(x, V(f'v.blk.{i}.ln1.weight'), QWEN_EPS)


def qwen_norm2(x, V, i):
    return rms_norm(x, V(f'v.blk.{i}.ln2.weight'), QWEN_EPS)


def qwen_q(xn, V, i):
    return linear(xn, V(f'v.blk.{i}.attn_q.weight'), V(f'v.blk.{i}.attn_q.bias'))


def qwen_k(xn, V, i):
    return linear(xn, V(f'v.blk.{i}.attn_k.weight'), V(f'v.blk.{i}.attn_k.bias'))


def qwen_v(xn, V, i):
    return linear(xn, V(f'v.blk.{i}.attn_v.weight'), V(f'v.blk.{i}.attn_v.bias'))


def qwen_rope(x, n_head):
    """[n, n_head * 64] -> the same with every head rotated by its row's position 0..n-1"""
    return merge_heads(rope(split_heads(x, n_head), np.arange(x.shape[0]), QWEN_ROPE_BASE))


def qwen_attn_core(q, k, v, heads, kv_heads):
    """rotated q [n, heads * 64], rotated k and v [n, kv_heads * 64] -> [n, heads * 64] under qwen_attn_mask"""
    q, k, v = split_heads(q, heads), split_heads(k, kv_heads), split_heads(v, kv_heads)
    rep = heads // kv_heads
    return lm_attn_core(q, np.repeat(k, rep, axis=0), np.repeat(v, rep, axis=0), qwen_attn_mask(q.shape[1]))


def qwen_sdpa(xn, V, i):
    """normed input [n, 896] -> the attention before its output projection [n, 896]"""
    heads, kv_heads = qwen_heads(V)
    return qwen_attn_core(qwen_rope(qwen_q(xn, V, i), heads), qwen_rope(qwen_k(xn, V, i), kv_heads), qwen_v(xn, V, i), heads, kv_heads)


def qwen_attn_out(x, V, i):
    return linear(x, V(f'v.blk.{i}.attn_out.weight'))


def qwen_gate(xn, V, i):
    return linear(xn, V(f'v.blk.{i}.ffn_gate.weight'))


def qwen_up(xn, V, i):
    return linear(xn, V(f'v.blk.{i}.ffn_up.weight'))


def qwen_down(x, V, i):
    return linear(x, V(f'v.blk.{i}.ffn_down.weight'))


def qwen_ffn(xn, V, i):
    return qwen_down(silu(qwen_gate(xn, V, i)) * qwen_up(xn, V, i), V, i)


def qwen_layer(x, V, i):
    """pre-norm layer on [n, 896]"""
    x = x + qwen_attn_out(qwen_sdpa(qwen_norm1(x, V, i), V, i), V, i)
    return x + qwen_ffn(qwen_norm2(x, V, i), V, i)


def qwen_final_norm(x, V):
    return rms_norm(x, V('v.post_ln.weight'), QWEN_EPS)


def qwen_n_layers(V):
    return int(V.kv('clip.vision.block_count'))


# ---------------------------------------------------------------- tiles

def over_tiles(fn, *xs):
    """fn on every element of the leading (tile) axis of xs, results stacked"""
    return np.stack([fn(*t) for t in zip(*xs)])


def weave_tiles(feat, cols, rows):
    """projected tile features [rows * cols, g * g, C] -> one grid [rows * g, cols * g, C]:
    tile i lands at grid rows (i // cols) * g .. and grid columns (i % cols) * g .., its tokens row-major"""
    n, gg, c = feat.shape
    g = math.isqrt(gg)
    assert n == rows * cols and g * g == gg, (feat.shape, cols, rows)
    return feat.reshape(rows, cols, g, g, c).transpose(0, 2, 1, 3, 4).reshape(rows * g, cols * g, c)


def local_sequence(feat, cols, rows, V):
    """tile features [rows * cols, g * g, 1280] -> [rows * g * (cols * g + 1), 1280]:
    the woven grid, every grid row (all tiles of a tile row side by side) followed by one newline vector.
    DeepSeek-OCR-2 does not weave: [rows * cols * g * g, 1280], tile after tile"""
    if is_v2(V):
        assert feat.shape[0] == rows * cols
        return feat.reshape(-1, feat.shape[2])
    grid = weave_tiles(feat, cols, rows)
    newline = np.broadcast_to(V('v.image_newline'), (grid.shape[0], 1, grid.shape[2]))
    return np.concatenate([grid, newline], axis=1).reshape(-1, grid.shape[2])


def page_sequence(tile_feat, global_feat, cols, rows, V):
    """image embeddings of a tiled page in prompt order: local rows, then the global view exactly as
    image_sequence gives it (its rows with newlines, then the one view separator)"""
    return np.concatenate([local_sequence(tile_feat, cols, rows, V), image_sequence(global_feat, V)], axis=0)


def n_image_tokens(cols=1, rows=1, base_grid=16, tile_grid=10, v2=False):
    """image positions in the prompt (infer()): 273 for the global view, plus the local rows if the page has tiles.
    DeepSeek-OCR-2 (tile_grid 12): 257, plus 144 a tile"""
    if v2:
        return base_grid * base_grid + 1 + (tile_grid * tile_grid * cols * rows if cols > 1 or rows > 1 else 0)
    n = base_grid * (base_grid + 1) + 1
    return n + (tile_grid * cols + 1) * tile_grid * rows if cols > 1 or rows > 1 else n


def tile_limits(V):
    """(least, most) tiles of a tiled page: clip.vision.preproc_min_tiles and preproc_max_tiles; without the keys
    2 and 9, for DeepSeek-OCR-2 2 and 6"""
    least, most = V2_TILE_LIMITS if is_v2(V) else (2, 9)
    return int(V.kv('clip.vision.preproc_min_tiles', least)), int(V.kv('clip.vision.preproc_max_tiles', most))


def tile_size(V):
    """pixels per side of a tile: 640, for DeepSeek-OCR-2 768"""
    return 768 if is_v2(V) else 640


def page_grid(width, height, V, tile=None):
    """(columns, rows) of the tiles of a width x height image, as infer() and dynamic_preprocess() choose them:
    1 x 1, the single view, if no side is longer than tile (tile_size). Else, of the grids with least <= columns * rows
    <= most (tile_limits), the one whose columns / rows is nearest to width / height. The grids are tried as HF lists them
    (a set, sorted by tile count); at equal distance a later grid wins if the image has more than half of its pixels."""
    tile = tile or tile_size(V)
    if width <= tile and height <= tile:
        return 1, 1
    least, most = tile_limits(V)
    grids = set((i, j) for n in range(least, most + 1) for i in range(1, n + 1) for j in range(1, n + 1)
                if least <= i * j <= most)
    best, best_diff = (1, 1), float('inf')
    for c, r in sorted(grids, key=lambda g: g[0] * g[1]):
        diff = abs(width / height - c / r)
        if diff < best_diff or (diff == best_diff and width * height > 0.5 * tile * tile * c * r):
            best, best_diff = (c, r), diff
    return best


# ---------------------------------------------------------------- language model

def lm_token_embd(ids, L):
    """token ids -> [n, 1280] rows of the embedding table"""
    ids = np.asarray(ids, dtype=np.int64)
    uniq, inv = np.unique(ids, return_inverse=True)
    return L('token_embd.weight', uniq)[inv]


def lm_inputs(ids, image_mask, image_embeds, L):
    """prompt embeddings: table rows, with the image embeddings written over the masked positions in order"""
    x = lm_token_embd(ids, L)
    assert int(image_mask.sum()) == image_embeds.shape[0]
    x[image_mask] = image_embeds
    return x


def rope(x, pos, base=ROPE_BASE):
    """x [n_head, n, hd], pos [n] -> rotated; pairs (j, j + hd/2), angle pos * base^(-2j/hd), over the full head dim"""
    hd = x.shape[-1]
    ang = np.asarray(pos, dtype=np.float64)[:, None] * base ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def lm_qkv(xn, L, i):
    """normed input [n, 1280] -> q, k, v [10, n, 128]; no bias"""
    return tuple(split_heads(linear(xn, L(f'blk.{i}.attn_{c}.weight')), LM_HEADS) for c in 'qkv')


def lm_window(L):
    """W of the sliding window of the attention (deepseek2-ocr.attention.sliding_window); None without the key"""
    w = L.kv(f'{L.arch}.attention.sliding_window')
    return int(w) if w else None


def lm_attn_mask(pos, n_ref=None, window=None):
    """[n, n] bool, entry [i, j]: the query at position pos[i] attends the key at position pos[j].
    Without a window: j <= i, causal. With a window W: j <= i and (j < n_ref or i - j < W). Positions are absolute,
    BOS = 0; n_ref is the length of the prompt (BOS, image and text positions). A generated position attends the
    whole prompt, itself and the W - 1 generated positions before it; inside the prompt the rule is the causal one."""
    pos = np.asarray(pos)
    i, j = pos[:, None], pos[None, :]
    if window is None:
        return j <= i
    if n_ref is None:
        raise ValueError('attention with a sliding window needs n_ref, the number of prompt positions')
    return (j <= i) & ((j < n_ref) | (i - j < window))


def lm_attn_core(q, k, v, mask=None):
    """rotated q, k and v [n_head, n, hd] -> [n, n_head * hd]: softmax over the keys the mask allows [n, n];
    without a mask causal: position t attends to positions <= t. One head at a time: [n, n] scores, not [n_head, n, n]."""
    n = q.shape[1]
    mask = np.tril(np.ones((n, n), dtype=bool)) if mask is None else mask
    out = np.empty_like(v)
    for h in range(q.shape[0]):
        s = (q[h] @ k[h].T) * q.shape[-1] ** -0.5
        out[h] = softmax(np.where(mask, s, -np.inf)) @ v[h]
    return merge_heads(out)


def lm_attn(xn, L, i, pos, n_ref=None):
    """n_ref: the number of prompt positions; read only if the file has a sliding window (lm_window)"""
    q, k, v = lm_qkv(xn, L, i)
    mask = lm_attn_mask(pos, n_ref, lm_window(L))
    return linear(lm_attn_core(rope(q, pos), rope(k, pos), v, mask), L(f'blk.{i}.attn_output.weight'))


def swiglu(x, w_gate, w_up, w_down):
    """down(silu(gate x) * (up x)); no bias anywhere"""
    return linear(silu(linear(x, w_gate)) * linear(x, w_up), w_down)


def lm_is_dense(L, i):
    return i < int(L.kv(f'{L.arch}.leading_dense_block_count'))


def lm_ffn_dense(xn, L, i):
    return swiglu(xn, L(f'blk.{i}.ffn_gate.weight'), L(f'blk.{i}.ffn_up.weight'), L(f'blk.{i}.ffn_down.weight'))


def lm_moe_route(xn, L, i):
    """-> router logits [n, 64], softmax probabilities [n, 64], top-6 expert ids [n, 6] by descending probability
    (ties to the lower id), their weights [n, 6]: the probabilities as they are, neither renormalized nor scaled"""
    logits = linear(xn, L(f'blk.{i}.ffn_gate_inp.weight'))
    probs = softmax(logits)
    ids = np.argsort(-probs, axis=-1, kind='stable')[:, :MOE_TOP_K]
    return logits, probs, ids, np.take_along_axis(probs, ids, axis=-1)


def lm_moe_routed(xn, L, i, ids, weights):
    """sum over the selected experts of weight * expert(xn) -> [n, 1280]"""
    out = np.zeros_like(xn)
    p = f'blk.{i}.ffn_'
    for e in np.unique(ids):
        rows, slot = np.nonzero(ids == e)
        y = swiglu(xn[rows], L(p + 'gate_exps.weight', e), L(p + 'up_exps.weight', e), L(p + 'down_exps.weight', e))
        out[rows] += weights[rows, slot][:, None] * y
    return out


def lm_moe_shared(xn, L, i):
    """the shared expert: one SwiGLU of width 2 x 896, always on, weight 1"""
    p = f'blk.{i}.ffn_'
    return swiglu(xn, L(p + 'gate_shexp.weight'), L(p + 'up_shexp.weight'), L(p + 'down_shexp.weight'))


def lm_moe(xn, L, i):
    _, _, ids, weights = lm_moe_route(xn, L, i)
    return lm_moe_routed(xn, L, i, ids, weights) + lm_moe_shared(xn, L, i)


def lm_attn_norm(x, L, i):
    return rms_norm(x, L(f'blk.{i}.attn_norm.weight'), RMS_EPS)


def lm_ffn_norm(x, L, i):
    return rms_norm(x, L(f'blk.{i}.ffn_norm.weight'), RMS_EPS)


def lm_ffn(xn, L, i):
    return lm_ffn_dense(xn, L, i) if lm_is_dense(L, i) else lm_moe(xn, L, i)


def lm_layer(x, L, i, pos=None, n_ref=None, ctx=None):
    """[n, 1280] -> [n, 1280]; pos defaults to 0..n-1; n_ref as in lm_attn; ctx: a DashContext for Unlimited-OCR-2"""
    pos = np.arange(x.shape[0]) if pos is None else pos
    xn = lm_attn_norm(x, L, i)
    x = x + (dash_attn(xn, L, i, ctx) if ctx is not None else lm_attn(xn, L, i, pos, n_ref))
    return x + lm_ffn(lm_ffn_norm(x, L, i), L, i)


def lm_final_norm(x, L):
    return rms_norm(x, L('output_norm.weight'), RMS_EPS)


def lm_head(x, L, chunk=16384):
    """[n, 1280] -> logits [n, 129280]; its own matrix (output.weight), no bias"""
    n_vocab = L.shape('output.weight')[0]
    out = np.empty((x.shape[0], n_vocab))
    for s in range(0, n_vocab, chunk):
        out[:, s:s + chunk] = x @ L('output.weight', slice(s, s + chunk)).T
    return out


def lm_n_layers(L):
    return int(L.kv(f'{L.arch}.block_count'))


# ---------------------------------------------------------------- Unlimited-OCR-2: routed block-sparse attention
# The attention of every decoder layer sees its local window (i - W, i] and up to K remote blocks of B positions that a
# small router picks per query; positions carry a two-axis rotation (token count within the page, page mod 2).
# Plan section 4.5; the values come from the attention.dash.* and rope.page2d.* keys of the file.

DASH_ACT_CLAMP = 1.0e4   # _ACT_CLAMP, dash_attention.py:746: router norms, head_cls scores and block scores are clipped
DASH_NEG = -1.0e4        # _ENTMAX_NEG, modeling_deepseekv2.py:65: a block that is no candidate inside the top-M window


def is_dash(L):
    return L.arch == 'unlimited-ocr-2'


def dash_params(L):
    p, r = f'{L.arch}.attention.dash.', f'{L.arch}.rope.page2d.'
    P = {k: int(L.kv(p + k)) for k in ('block_size', 'local_blocks', 'top_m', 'top_k', 'index_dim',
                                       'image_token_id', 'page_token_id')}
    P.update(scale=np.asarray(L.kv(p + 'scale'), dtype=np.float64), floor=np.asarray(L.kv(p + 'floor'), dtype=np.float64),
             sigma=float(L.kv(p + 'sigma')), eps=float(L.kv(p + 'norm_epsilon')),
             inv_tok=np.asarray(L.kv(r + 'inv_freq_token'), dtype=np.float32),
             inv_page=np.asarray(L.kv(r + 'inv_freq_page'), dtype=np.float32), page_mod=int(L.kv(r + 'page_mod')))
    for key, want in (('stage0', 'head_cls'), ('token_freq_mode', 'resample')):
        got = L.kv((p if key == 'stage0' else r) + key)
        if got != want:
            raise ValueError(f'{key} = {got!r}: the reference implements {want!r}')
    if not L.kv(p + 'image_only'):
        raise ValueError('image_only false is not implemented')
    P['window'] = P['block_size'] * P['local_blocks']
    return P


def dash_pages(ids, image_mask, page_id):
    """page metadata of a sequence (the prompt, then generated ids fed back), as the reference's prefill formula:
    tok, page [n] the rotation coordinates; pf_cnt [n_pg] positions of each page up to the last image position;
    image_page [n] page of an image position (-1 elsewhere); query_page [n] page a query is routed in (-1: none)"""
    ids, img = np.asarray(ids), np.asarray(image_mask, dtype=bool)
    n = len(ids)
    cum = np.cumsum(ids == page_id)
    if not img.any():
        raise ValueError('no image position')
    last = int(np.nonzero(img)[0].max())
    N = int(cum[last])
    if N == 0:
        raise ValueError('no <PAGE> before the last image position (the reference falls back to 1D RoPE)')
    pre = np.arange(n) <= last
    page = np.where(pre, cum, np.maximum(cum - N, 0))
    tok = np.empty(n, dtype=np.int64)
    for v in np.unique(page):
        sel = page == v
        tok[sel] = np.arange(int(sel.sum()))
    qp = np.where(pre, cum - 1, cum - 1 - N)
    return dict(tok=tok, page=page, pf_cnt=np.bincount(page[pre], minlength=N + 1), n_pg=N + 1, last_img=last,
                image_page=np.where(img, cum - 1, -1), query_page=np.where(qp < 0, -1, qp))


def dash_step(tok, page, new_id, pf_cnt, n_pg, page_id):
    """coordinates of the next generated position from those of the one before (_main_rope_coords): <PAGE> moves to
    the next page (clamped to the prompt's last) and continues that page's count; any other token counts on"""
    if new_id == page_id:
        page = min(page + 1, n_pg - 1)
        return int(pf_cnt[page]), page
    return tok + 1, page


def dash_page_cand(image_page, query_page, n, P):
    """[n, n_blocks] bool: block b holds an image position of the query's page; a query without a page, or without
    any such block, gets every block (the first fallback of _build_kl_candidate_mask)"""
    bs = P['block_size']
    nblk = -(-n // bs)
    kp = np.full(nblk * bs, -1, dtype=np.int64)
    kp[:len(image_page)] = image_page[:nblk * bs]
    n_pg = max(int(kp.max()), int(np.max(query_page))) + 1
    has = np.zeros((nblk, max(n_pg, 1)), dtype=bool)
    b, t = np.nonzero(kp.reshape(nblk, bs) >= 0)
    has[b, kp.reshape(nblk, bs)[b, t]] = True
    qp = np.asarray(query_page[:n])
    cand = np.where((qp >= 0)[:, None], has[:, np.maximum(qp, 0)].T, False)
    cand[~cand.any(-1)] = True
    return cand


def dash_rope_table(tok, page, P):
    """cos, sin [n, 64] of the 63 token pairs and the page pair: the angle formed in float32 as the reference forms
    it, cos and sin of that angle rounded to float32"""
    t = np.asarray(tok).astype(np.float32)[:, None]
    p = (np.asarray(page) % P['page_mod']).astype(np.float32)[:, None]
    ang = np.concatenate([t * P['inv_tok'][None], p * P['inv_page'][None]], axis=-1).astype(np.float64)
    return np.cos(ang).astype(np.float32).astype(np.float64), np.sin(ang).astype(np.float32).astype(np.float64)


def dash_rope(x, cos, sin):
    """x [..., n, 128]: pairs (j, j + 64) rotated by the angles of row n (rotate_half)"""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def dash_gnorm(x, w, eps):
    """the router's norm: x / rms(x), clipped, times w (the file stores 1 + the checkpoint's offset), clipped"""
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return np.clip(np.clip(y, -DASH_ACT_CLAMP, DASH_ACT_CLAMP) * w, -DASH_ACT_CLAMP, DASH_ACT_CLAMP)


def dash_router_qk(xn, L, i, cos, sin, P):
    """normed layer input [n, 1280] -> router query and key vectors [n, 128], rotated"""
    q, k = (dash_gnorm(linear(xn, L(f'blk.{i}.dash_{c}.weight')), L(f'blk.{i}.dash_{c}_norm.weight'), P['eps'])
            for c in 'qk')
    return dash_rope(q, cos, sin), dash_rope(k, cos, sin)


def dash_block_scores(iq, ik, L, i, qpos, P):
    """-> [n_q, n_blocks] z(i, b) = q_i . kbar_b / sqrt(d) for the remote blocks b <= i // B - local_blocks, NaN for
    the others. kbar_b: the block's keys averaged with softmax(k_t . head_cls / sqrt(d)) over its positions"""
    n, d = ik.shape
    bs = P['block_size']
    nblk = -(-n // bs)
    kk = np.zeros((nblk * bs, d))
    kk[:n] = ik
    kk = kk.reshape(nblk, bs, d)
    real = (np.arange(nblk * bs) < n).reshape(nblk, bs)
    aw = np.clip(kk @ L(f'blk.{i}.dash_head.weight') / math.sqrt(d), -DASH_ACT_CLAMP, DASH_ACT_CLAMP)
    aw = np.where(real, aw, -np.inf)
    w = np.exp(aw - aw.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    kbar = np.einsum('bt,btd->bd', w, kk)
    z = np.clip(iq @ kbar.T / math.sqrt(d), -DASH_ACT_CLAMP, DASH_ACT_CLAMP)
    remote = np.arange(nblk)[None, :] <= (np.asarray(qpos)[:, None] // bs - P['local_blocks'])
    return np.where(remote, z, np.nan)


def entmax15(x):
    """1.5-entmax over the last axis (sort-based threshold, dash_attention.py:772-801)"""
    x = (x - x.max(-1, keepdims=True)) / 2
    xs = -np.sort(-x, axis=-1)
    rho = np.arange(1, x.shape[-1] + 1)
    mean = np.cumsum(xs, -1) / rho
    ss = rho * (np.cumsum(xs * xs, -1) / rho - mean * mean)
    tau = mean - np.sqrt(np.maximum((1 - ss) / rho, 0))
    support = np.maximum((tau <= xs).sum(-1), 1)
    tau_star = np.take_along_axis(tau, support[..., None] - 1, -1)
    return np.maximum(x - tau_star, 0) ** 2


def dash_select(z, cand, i, P):
    """block scores [n, n_blocks] (NaN: not remote) and page candidates -> per query the kept blocks topi [n, K]
    (descending score), their bias [n, K], valid [n, K] (a candidate; others are never attended), and the scaled
    scores x [n, n_blocks] the order is taken on"""
    remote = ~np.isnan(z)
    c = remote & cand
    c = np.where(c.any(-1, keepdims=True), c, remote)
    x = np.where(c, np.nan_to_num(z) * (P['scale'][i] / math.sqrt(P['index_dim'])), DASH_NEG)
    nblk = x.shape[-1]
    M = max(1, min(P['top_m'], nblk))
    K = max(1, min(P['top_k'], M))
    order = np.argsort(-x, axis=-1, kind='stable')[:, :M]
    prior = entmax15(np.take_along_axis(x, order, -1))[:, :K]
    topi = order[:, :K]
    valid = np.take_along_axis(c, topi, -1)
    logp = np.log(np.maximum(prior, P['floor'][i]))
    mu = np.where(valid, logp, 0).sum(-1, keepdims=True) / np.maximum(valid.sum(-1, keepdims=True), 1)
    return topi, np.where(valid, (logp - mu) / P['sigma'], 0.0), valid, x


def dash_mask(topi, bias, valid, n, P):
    """[n, n] additive mask: 0 in the local window, the block's bias in a selected block, -inf elsewhere"""
    bs, W = P['block_size'], P['window']
    nblk = -(-n // bs)
    blk = np.full((n, nblk), -np.inf)
    r, s = np.nonzero(valid)
    blk[r, topi[r, s]] = bias[r, s]
    kpos = np.arange(n)
    m = blk[:, kpos // bs]
    local = (kpos[None, :] <= kpos[:, None]) & (kpos[None, :] > kpos[:, None] - W)
    m[local] = 0.0
    m[kpos[None, :] > kpos[:, None]] = -np.inf
    return m


def dash_attn_core(q, k, v, mask):
    """rotated q, k and v [heads, n, hd], additive mask [n, n] -> [n, heads * hd]"""
    out = np.empty_like(v)
    for h in range(q.shape[0]):
        out[h] = softmax((q[h] @ k[h].T) * q.shape[-1] ** -0.5 + mask) @ v[h]
    return merge_heads(out)


class DashContext:
    """what every layer of one sequence shares: coordinates, rotation table, page candidates. route: optional
    {layer: (topi, bias, valid)} used in place of the reference's own selection; trace: optional dict of stage outputs
    under the dump names; routes: the reference's own selection per layer, filled as the layers run"""

    def __init__(self, ids, image_mask, L, route=None, trace=None):
        self.P = dash_params(L)
        self.pages = dash_pages(ids, image_mask, self.P['page_token_id'])
        self.n = len(ids)
        self.pos = np.arange(self.n)
        self.cos, self.sin = dash_rope_table(self.pages['tok'], self.pages['page'], self.P)
        self.cand = dash_page_cand(self.pages['image_page'], self.pages['query_page'], self.n, self.P)
        self.route, self.trace, self.routes = route or {}, trace, {}


def dash_attn(xn, L, i, ctx):
    """attention of decoder layer i for the normed input [n, 1280] -> [n, 1280]"""
    P, t = ctx.P, ctx.trace
    q, k, v = lm_qkv(xn, L, i)
    qr, kr = dash_rope(q, ctx.cos, ctx.sin), dash_rope(k, ctx.cos, ctx.sin)
    iq, ik = dash_router_qk(xn, L, i, ctx.cos, ctx.sin, P)
    z = dash_block_scores(iq, ik, L, i, ctx.pos, P)
    own = ctx.routes[i] = dash_select(z, ctx.cand, i, P)
    topi, bias, valid = ctx.route.get(i, own[:3])
    core = dash_attn_core(qr, kr, v, dash_mask(topi, bias, valid, xn.shape[0], P))
    out = linear(core, L(f'blk.{i}.attn_output.weight'))
    if t is not None:
        p = f'lm_layer_{i:02d}_'
        t.update({p + 'q_rot': qr, p + 'k_rot': kr, p + 'v': merge_heads(v), p + 'idx_q': iq, p + 'idx_k': ik,
                  p + 'block_scores': z, p + 'attn_core_out': core, p + 'attn_out': out})
    return out


# ---------------------------------------------------------------- whole chain

def view_features(pixels, V, trace=None):
    """normalized pixels [3, S, S] of one view -> projected features [(S/64)^2, 1280]: SAM, CLIP, projector
    trace: optional dict, filled with every stage output under the name of the matching HF dump"""
    t = {} if trace is None else trace
    t['sam_patch_embed'] = sam_patch_embed(pixels, V)
    x = sam_add_pos(t['sam_patch_embed'], V)
    for i in range(sam_n_blocks(V)):
        x = t[f'sam_block_{i:02d}_out'] = sam_block(x, V, i)
    t['sam_neck_out'] = sam_neck(x, V)
    t['sam_net2_out'] = sam_net2(t['sam_neck_out'], V)
    t['sam_net3_out'] = sam_net3(t['sam_net2_out'], V)
    return (qwen_features if is_v2(V) else clip_features)(t['sam_net3_out'], V, t)


def clip_features(sam_out, V, trace=None):
    """SAM output [1024, g, g] of one view -> projected features [g g, 1280]: CLIP, projector; the second half of view_features"""
    t = {} if trace is None else trace
    t['clip_embeddings'] = clip_embeddings(sam_out, V)
    x = t['clip_pre_ln'] = clip_pre_ln(t['clip_embeddings'], V)
    for i in range(clip_n_layers(V)):
        x = t[f'clip_layer_{i:02d}_out'] = clip_layer(x, V, i)
    t['proj_in'] = proj_input(x, sam_out)
    t['proj_out'] = projector(t['proj_in'], V)
    return t['proj_out']


def qwen_features(sam_out, V, trace=None):
    """SAM output [896, g, g] of one view -> projected features [g g, 1280]: the Qwen2 tower of DeepSeek-OCR-2 over
    the SAM tokens and the queries, the rows of the queries after the final norm, the projector"""
    t = {} if trace is None else trace
    x = t['qwen_in'] = qwen_input(sam_out, V)
    for i in range(qwen_n_layers(V)):
        x = t[f'qwen_layer_{i:02d}_out'] = qwen_layer(x, V, i)
    t['qwen_norm_out'] = qwen_final_norm(x, V)
    t['proj_in'] = t['qwen_norm_out'][x.shape[0] // 2:]
    t['proj_out'] = projector(t['proj_in'], V)
    return t['proj_out']


def encode_image(pixels, V, trace=None):
    """normalized pixels [3, 1024, 1024] -> image embedding sequence [273, 1280]; trace as in view_features"""
    t = {} if trace is None else trace
    t['image_embeds'] = image_sequence(view_features(pixels, V, t), V)
    return t['image_embeds']


TILE_ENDS = ('sam_net3_out', 'proj_out')     # what a trace keeps of every tile


def tile_features(tiles, V, trace=None, detail=None):
    """tile pixels [B, 3, 640, 640] -> projected features [B, 100, 1280], one tile at a time
    trace: every stage output stacked over the tiles, under 'tile_' + the name of the single view.
    detail: the trace holds the stages of the first detail tiles only, and TILE_ENDS of every tile (a page of
    32 tiles has 5 GB of stage outputs); None: every stage of every tile."""
    traces = [{} for _ in tiles]
    out = []
    for b, (p, t) in enumerate(zip(tiles, traces)):
        out.append(view_features(p, V, t))
        if detail is not None and b >= detail:
            traces[b] = {k: t[k] for k in TILE_ENDS}
    if trace is not None:
        trace.update({'tile_' + k: np.stack([t[k] for t in traces if k in t]) for k in traces[0]})
    return np.stack(out)


def encode_page(pixels, tiles, cols, rows, V, trace=None, detail=None):
    """global view [3, 1024, 1024] and tiles [rows * cols, 3, 640, 640] -> image embedding sequence
    [n_image_tokens(cols, rows), 1280]; HF runs the towers on the tile batch first, then on the global view.
    detail as in tile_features."""
    least, most = tile_limits(V)
    if not least <= len(tiles) <= most:
        raise ValueError(f'{len(tiles)} tiles: the model takes {least} to {most}')
    t = {} if trace is None else trace
    local = tile_features(tiles, V, t, detail)
    t['local_embeds'] = local_sequence(local, cols, rows, V)
    t['image_embeds'] = page_sequence(local, view_features(pixels, V, t), cols, rows, V)
    return t['image_embeds']


def decode(x, L, trace=None, n_ref=None, ctx=None):
    """input embeddings [n, 1280] -> hidden states after the final norm [n, 1280]: one pass over the whole sequence,
    no cache. Attention is causal, or the window rule of lm_attn_mask if the file has a window: then the first
    n_ref positions are the prompt and the others are generated tokens fed back."""
    t = {} if trace is None else trace
    for i in range(lm_n_layers(L)):
        x = t[f'lm_layer_{i:02d}_out'] = lm_layer(x, L, i, n_ref=n_ref, ctx=ctx)
    t['lm_norm_out'] = lm_final_norm(x, L)
    return t['lm_norm_out']


def page_hidden(ids, pixels, tiles, cols, rows, V, L, trace=None, image_mask=None, n_ref=None, detail=None):
    """token ids [n] (the prompt, then any tokens fed back) and the pixels of a page -> hidden states after the
    final norm [n, 1280]. tiles None or empty: the single view. image_mask defaults to ids == IMAGE_TOKEN_ID.
    n_ref: the length of the prompt, as in decode. detail as in tile_features."""
    t = {} if trace is None else trace
    ids = np.asarray(ids, dtype=np.int64)
    mask = ids == IMAGE_TOKEN_ID if image_mask is None else np.asarray(image_mask, dtype=bool)
    tiled = tiles is not None and len(tiles) > 0
    img = encode_page(pixels, tiles, cols, rows, V, t, detail) if tiled else encode_image(pixels, V, t)
    t['lm_inputs_embeds'] = lm_inputs(ids, mask, img, L)
    return decode(t['lm_inputs_embeds'], L, t, n_ref)


def page_logits(ids, pixels, tiles, cols, rows, V, L, trace=None, image_mask=None, n_ref=None, detail=None):
    """as page_hidden -> logits [n, 129280]; row t scores the token at position t + 1"""
    return lm_head(page_hidden(ids, pixels, tiles, cols, rows, V, L, trace, image_mask, n_ref, detail), L)
