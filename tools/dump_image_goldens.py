"""Oracle for image preprocessing: PIL / torch outputs for decode, resize, pad, grid choice, normalize and the
full pixel path of infer() in modeling_deepseekocr.py. The HF lines are copied, not reimplemented.
modeling_unlimitedocr.py has the same lines but for max_num=32 in dynamic_preprocess(): the grid choice and the
tiled mode are dumped under its limits too.
Writes <goldens dir>/image/index.txt (one case per line) and the .npy / image files it names.
<goldens dir>/image/anchor/ must already hold image_decoded_u8.npy, pixels_u8.npy and pixels.npy from
a release run of the reference pipeline on test-1.jpeg (one 1024 view).
usage: dump_image_goldens.py <goldens dir> [<eval images dir>]"""
import io, os, shutil, struct, sys, zlib
import numpy as np
import torch
from PIL import Image, ImageOps, PngImagePlugin, features

try:
    from torchvision import transforms
except Exception:
    transforms = None

if tuple(int(v) for v in Image.__version__.split(".")[:2]) < (12, 2):
    # The release environment has Pillow 12.3.0. From 12.2.0 on, Image.resize() resamples a very tall image that
    # gets shorter height first, then width (its condition is copied here); an older Pillow gets the same two steps.
    _resize = Image.Image.resize

    def _resize_tall(self, size, resample=None, box=None, reducing_gap=None):
        if box is None and reducing_gap is None and self.mode == "RGB":
            if self.size[1] > self.size[0] * 100 and size[1] < self.size[1]:
                return _resize(_resize(self, (self.size[0], size[1]), resample), size, resample)
        return _resize(self, size, resample, box, reducing_gap)

    Image.Image.resize = _resize_tall

# the modes the release README documents: name, base_size, image_size, crop_mode
MODES = [("tiny", 512, 512, False), ("small", 640, 640, False), ("base", 1024, 1024, False),
         ("large", 1280, 1280, False), ("gundam", 1024, 640, True)]
# min_num, max_num of dynamic_preprocess() in Unlimited-OCR; a case without limits has DeepSeek-OCR's 2 and 9
UNLIMITED = (2, 32)


def suffix(limits):
    return "_%d_%d" % limits if limits else ""


def load_image(image_path):
    # modeling_deepseekocr.py load_image()
    try:
        image = Image.open(image_path)

        corrected_image = ImageOps.exif_transpose(image)

        return corrected_image

    except Exception as e:
        print(f"error: {e}")
        try:
            return Image.open(image_path)
        except:
            return None


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    # modeling_deepseekocr.py find_closest_aspect_ratio()
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=2, max_num=9, image_size=640, use_thumbnail=False):
    # modeling_deepseekocr.py dynamic_preprocess()
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images, target_aspect_ratio


def image_transform(x):
    # BasicImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), normalize=True)
    if transforms is not None:
        return transforms.Compose([transforms.ToTensor(),
                                   transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))])(x)
    # torchvision does not import here: the torch calls of torchvision.transforms.functional.to_tensor()
    # and torchvision.transforms._functional_tensor.normalize(), in their order
    img = torch.from_numpy(np.array(x, np.uint8, copy=True))
    img = img.view(x.size[1], x.size[0], 3)
    img = img.permute((2, 0, 1)).contiguous()
    tensor = img.to(dtype=torch.float32).div(255)
    mean = torch.as_tensor((0.5, 0.5, 0.5), dtype=tensor.dtype).view(-1, 1, 1)
    std = torch.as_tensor((0.5, 0.5, 0.5), dtype=tensor.dtype).view(-1, 1, 1)
    return tensor.sub_(mean).div_(std)


def hf_views(image, base_size, image_size, crop_mode, min_num=2, max_num=9):
    # DeepseekOCRForCausalLM.infer(), the pixel statements only; the casts to bfloat16 are left out.
    # infer() calls dynamic_preprocess(image): min_num and max_num stand for the defaults of the model's own.
    mean = (0.5, 0.5, 0.5)
    images_list, images_crop_list = [], []
    if crop_mode:
        if image.size[0] <= 640 and image.size[1] <= 640:
            crop_ratio = [1, 1]
        else:
            images_crop_raw, crop_ratio = dynamic_preprocess(image, min_num, max_num)
        global_view = ImageOps.pad(image, (base_size, base_size),
                                   color=tuple(int(x * 255) for x in mean))
        images_list.append(image_transform(global_view))
        width_crop_num, height_crop_num = crop_ratio
        if width_crop_num > 1 or height_crop_num > 1:
            for i in range(len(images_crop_raw)):
                images_crop_list.append(image_transform(images_crop_raw[i]))
    else:
        if image_size <= 640:
            image = image.resize((image_size, image_size))
        global_view = ImageOps.pad(image, (image_size, image_size),
                                   color=tuple(int(x * 255) for x in mean))
        images_list.append(image_transform(global_view))
        width_crop_num, height_crop_num = 1, 1
    return images_list[0], images_crop_list, (width_crop_num, height_crop_num)


class size_only:
    """Stands in for a PIL image so that dynamic_preprocess() can run on sizes alone."""
    def __init__(self, size):
        self.size = size

    def resize(self, size):
        return size_only(size)

    def crop(self, box):
        return None


class writer:
    def __init__(self, root):
        self.root, self.lines, self.bytes, self.written = root, [], 0, set()

    def path(self, rel):
        os.makedirs(os.path.dirname(os.path.join(self.root, rel)), exist_ok=True)
        return os.path.join(self.root, rel)

    def npy(self, rel, a):
        assert rel not in self.written, rel   # an input overwritten after its output was dumped
        self.written.add(rel)
        np.save(self.path(rel), a)
        self.bytes += a.nbytes
        return rel

    def case(self, *tokens):
        self.lines.append(" ".join(str(t) for t in tokens))


def content(kind, w, h, rng):
    if kind == "noise":
        return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    if kind == "edges":   # hard black / white transitions, the worst case for overshoot
        cell = int(rng.integers(1, 4))
        a = rng.integers(0, 2, ((h + cell - 1) // cell, (w + cell - 1) // cell, 3), dtype=np.uint8) * 255
        return np.ascontiguousarray(a.repeat(cell, 0).repeat(cell, 1)[:h, :w])
    if kind == "const":
        return np.broadcast_to(np.array(rng.choice([0, 1, 127, 128, 254, 255], 3), np.uint8), (h, w, 3)).copy()
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx * 255 // max(w - 1, 1), yy * 255 // max(h - 1, 1),
                     (xx + yy) * 255 // max(w + h - 2, 1)], -1).astype(np.uint8)


KINDS = ["noise", "edges", "const", "gradient"]


def resize_cases(out, rng):
    n = 0

    def emit(src_rel, im, w, h):
        nonlocal n
        if w < 1 or h < 1:
            return
        out.case("resize", src_rel, w, h, out.npy(f"resize/out_{n:04d}.npy", np.asarray(im.resize((w, h)))))
        n += 1

    sizes = [(1, 1), (2, 2), (3, 5), (1, 13), (13, 1), (1, 257), (257, 1), (16, 16), (31, 17), (64, 48),
             (100, 37), (37, 100), (255, 256), (333, 999), (1000, 3), (3, 1000), (640, 488), (1, 2000),
             # around height = 100 * width, where Pillow changes the order of its passes
             (2, 200), (2, 201), (3, 301), (5, 800), (7, 700), (7, 701)]
    for i, (w, h) in enumerate(sizes):
        for kind in (KINDS[i % 4], KINDS[(i + 1) % 4]):
            a = content(kind, w, h, rng)
            src = out.npy(f"resize/src_{w}x{h}_{kind}.npy", a)
            im = Image.fromarray(a, "RGB")
            targets = [(w, h), (w + 1, h), (w, h + 1), (w - 1, h - 1), (2 * w, 2 * h), (w // 2, h // 2),
                       (3 * w + 1, h), (w, 3 * h + 1), (1, 1), (1, h), (w, 1), (round(w * 0.9), round(h * 0.9)),
                       (round(w * 1.1), round(h * 1.1)), (w * 10, h * 10), (w // 10, h // 10),
                       (max(1, w // 7), h * 3), (w * 5, max(1, h // 9)), (64, 64)]
            for tw, th in dict.fromkeys(targets):
                if tw * th <= 300_000:
                    emit(src, im, tw, th)
    # the scales the pipeline works at
    big = [((640, 488), [(1024, 781), (1280, 976), (640, 640)]), ((333, 999), [(640, 1920), (341, 1024)]),
           ((255, 256), [(1280, 1280)]), ((1000, 3), [(640, 640)]), ((1, 2000), [(1024, 1024)]),
           ((2000, 1500), [(1024, 768), (640, 640), (1280, 640), (200, 150), (1, 1)])]
    for i, ((w, h), targets) in enumerate(big):
        a = content(KINDS[i % 2], w, h, rng)
        src = out.npy(f"resize/big_{w}x{h}.npy", a)
        for tw, th in targets:
            emit(src, Image.fromarray(a, "RGB"), tw, th)
    for i in range(260):   # random pairs, sizes spread evenly over the scales
        w, h = (int(round(np.exp(rng.uniform(0, np.log(300))))) for _ in range(2))
        tw, th = (int(round(np.exp(rng.uniform(0, np.log(500))))) for _ in range(2))
        a = content(KINDS[i % 4], w, h, rng)
        emit(out.npy(f"resize/rnd_{i:03d}.npy", a), Image.fromarray(a, "RGB"), tw, th)
    return n


def pad_cases(out, rng):
    n = 0

    def emit(src_rel, a, size):
        nonlocal n
        try:
            # infer(): the global view
            view = ImageOps.pad(Image.fromarray(a, "RGB"), (size, size), color=tuple(int(x * 255) for x in (0.5, 0.5, 0.5)))
            out.case("pad", src_rel, size, out.npy(f"pad/out_{n:04d}.npy", np.asarray(view)))
        except ValueError:   # a side rounds to 0: the release raises here
            out.case("pad", src_rel, size, "error")
        n += 1

    big = [(640, 488), (488, 640), (300, 300), (1024, 1024), (1024, 1023), (1023, 1024), (1024, 1021),
           (1019, 1024), (1025, 1024), (2000, 1500), (1500, 2000), (1, 1), (4000, 30), (3000, 1), (1, 3000),
           (10, 1500), (12, 1200), (12, 1201), (30, 6000)]
    for i, (w, h) in enumerate(big):
        a = content(KINDS[i % 4], w, h, rng)
        src = out.npy(f"pad/src_{w}x{h}.npy", a)
        emit(src, a, 1024)
        if i % 5 == 0:
            emit(src, a, 1280)
    a = content("noise", 1280, 1280, rng)
    emit(out.npy("pad/src_1280x1280.npy", a), a, 1280)
    small = [1, 2, 3, 5, 9, 16, 31, 47, 63, 64, 65, 100, 129, 300]   # every pair, against a 64 px target
    for i, w in enumerate(small):
        for j, h in enumerate(small):
            a = content(KINDS[(i + j) % 4], w, h, rng)
            emit(out.npy(f"pad/small_{w}x{h}.npy", a), a, 64)
    for w, h in [(2, 200), (2, 201), (2, 230), (2, 256), (3, 300), (3, 301), (3, 384), (5, 501), (5, 640)]:   # very tall
        a = content("noise", w, h, rng)
        emit(out.npy(f"pad/tall_{w}x{h}.npy", a), a, 64)
    return n


def grid_cases(out, limits=None):
    # dynamic_preprocess() is called by infer() without arguments: 2 to 9 tiles of 640, or the limits given
    values = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 100, 144, 200, 233, 300, 320, 377, 400, 480, 500, 512, 600, 610,
              639, 640, 641, 650, 700, 720, 768, 800, 854, 900, 905, 906, 960, 987, 1000, 1024, 1080, 1100, 1200,
              1250, 1279, 1280, 1281, 1300, 1357, 1358, 1400, 1440, 1500, 1536, 1597, 1600, 1700, 1800, 1810, 1812,
              1900, 1920, 2000, 2048, 2160, 2200, 2400, 2500, 2560, 2584, 2800, 2880, 3000, 3200, 3500, 3840, 4000,
              4096, 4181, 4500, 5000, 5120, 5500, 6000]
    sizes = [(w, h) for w in values for h in values]
    # exact small-integer aspect ratios at several scales: the ties between two candidate grids
    sizes += [(a * k, b * k) for a in range(1, 21) for b in range(1, 21) for k in (1, 7, 64, 100, 160, 320, 333)]
    rows = [(w, h) + tuple(dynamic_preprocess(size_only((w, h)), *(limits or ()))[1]) for w, h in dict.fromkeys(sizes)]
    out.case("grid" + suffix(limits), out.npy(f"grid/sweep{suffix(limits)}.npy", np.array(rows, np.int32)), *(limits or ()))
    return len(rows)


def pipeline_case(out, name, src_rel, image, modes, limits=None):
    for mode, base_size, image_size, crop_mode in modes:
        view, tiles, (cols, rows) = hf_views(image, base_size, image_size, crop_mode, *(limits or ()))
        mode += suffix(limits)
        tiles_rel = out.npy(f"pipeline/{name}_{mode}_tiles.npy", torch.stack(tiles).numpy()) if tiles else "-"
        out.case("pipeline" + suffix(limits), src_rel, base_size, image_size, int(crop_mode), cols, rows,
                 out.npy(f"pipeline/{name}_{mode}_global.npy", view.numpy()), tiles_rel, *(limits or ()))
    return len(modes)


def pipeline_cases(out, rng, images_dir):
    n = 0
    for f in sorted(os.listdir(images_dir)):
        # load_pil_images()
        pil_img = load_image(os.path.join(images_dir, f))
        pil_img = pil_img.convert("RGB")
        name = os.path.splitext(f)[0]
        src = out.npy(f"pipeline/{name}_src.npy", np.asarray(pil_img))
        n += pipeline_case(out, name, src, pil_img, MODES)
        n += pipeline_case(out, name, src, pil_img, MODES[-1:], UNLIMITED)
    # a small input in every mode, the 640 px threshold of the tiled mode from both sides, a very tall strip
    for i, (w, h) in enumerate([(100, 37), (640, 640), (641, 300), (300, 641), (30, 6000)]):
        a = content(KINDS[i % 4], w, h, rng)
        modes = MODES if i == 0 else [MODES[0], MODES[-1]] if h == 6000 else MODES[-1:]
        n += pipeline_case(out, f"syn_{w}x{h}", out.npy(f"pipeline/syn_{w}x{h}_src.npy", a), Image.fromarray(a, "RGB"), modes)
    return n


def normalize_case(out, rng):
    a = np.stack([rng.permutation(256) for _ in range(3)], -1).astype(np.uint8).reshape(16, 16, 3)
    out.case("normalize", out.npy("normalize/u8.npy", a),
             out.npy("normalize/f32.npy", image_transform(Image.fromarray(a, "RGB")).numpy()))
    return 1


def anchor_cases(out, images_dir):
    d = os.path.join(out.root, "anchor")
    if not os.path.exists(os.path.join(d, "pixels.npy")):
        sys.exit(f"missing {d}: fetch the anchor files first (see the top of this file)")
    decoded, pixels_u8, pixels = (np.load(os.path.join(d, f)) for f in ("image_decoded_u8.npy", "pixels_u8.npy", "pixels.npy"))
    # the oracle of this machine must reproduce the release run before any golden is trusted
    view, tiles, grid = hf_views(Image.fromarray(decoded, "RGB"), 1024, 640, True)
    padded = ImageOps.pad(Image.fromarray(decoded, "RGB"), (1024, 1024), color=(127, 127, 127))
    if not np.array_equal(np.asarray(padded), pixels_u8) or view.numpy().tobytes() != pixels.tobytes() or tiles:
        sys.exit("this Pillow / torch does not reproduce the release anchor: goldens from here are not valid")
    jpeg = os.path.join(images_dir, "test-1.jpeg")
    here = np.array_equal(np.asarray(load_image(jpeg).convert("RGB")), decoded)
    print(f"anchor reproduced by this Pillow {Image.__version__} / torch {torch.__version__}; "
          f"its decode of test-1.jpeg {'equals' if here else 'DIFFERS from'} the release decode")
    out.case("anchor", "decode", jpeg, "anchor/image_decoded_u8.npy")
    out.case("anchor", "pad", "anchor/image_decoded_u8.npy", 1024, "anchor/pixels_u8.npy")
    out.case("anchor", "pipeline", "anchor/image_decoded_u8.npy", 1024, 640, 1, 1, 1, "anchor/pixels.npy", "-")
    return 3


def png_chunk(cid, data):
    return struct.pack(">I", len(data)) + cid + data + struct.pack(">I", zlib.crc32(cid + data))


def png_bytes(im, **kw):
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()


def png_insert(png, chunk, before):
    at = png.index(before) - 4
    return png[:at] + chunk + png[at:]


def raw_png(a, color_type, depth, interlace=False):
    """The PNG variants PIL cannot write: 16-bit colour, low-depth gray, Adam7. Filter 0 on every row."""
    h, w = a.shape[:2]

    def scanlines(sub):
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            return b""
        if depth == 16:
            rows = sub.astype(">u2").reshape(sub.shape[0], -1).view(np.uint8)
        elif depth == 8:
            rows = sub.astype(np.uint8).reshape(sub.shape[0], -1)
        else:
            bits = np.unpackbits(sub.astype(np.uint8)[:, :, None], axis=2)[:, :, 8 - depth:]
            rows = np.packbits(bits.reshape(sub.shape[0], -1), axis=1)
        return b"".join(b"\0" + r.tobytes() for r in rows)

    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    raw = b"".join(scanlines(a[y0::dy, x0::dx]) for x0, y0, dx, dy in passes) if interlace else scanlines(a)
    return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color_type, 0, 0, interlace))
            + png_chunk(b"IDAT", zlib.compress(raw)) + png_chunk(b"IEND", b""))


def tiff_orientation(value, endian="<", kind=3, count=1, far=False):
    """A minimal EXIF block: one IFD holding the Orientation tag as BYTE (1), SHORT (3) or LONG (4), the first of
    count values being the orientation. With far the values sit behind the IFD, as they must when they exceed 4 bytes."""
    fmt = endian + {1: "B", 3: "H", 4: "I"}[kind]
    values = struct.pack(fmt, value) + bytes(struct.calcsize(fmt) * max(count - 1, 0))
    field = struct.pack(endian + "I", 26) if far else values.ljust(4, b"\0")
    return ((b"II" if endian == "<" else b"MM") + struct.pack(endian + "HIH", 42, 8, 1)
            + struct.pack(endian + "HHI", 0x0112, kind, count) + field + struct.pack(endian + "I", 0) + (values if far else b""))


XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" %s</rdf:Description></rdf:RDF></x:xmpmeta>')
XMP_ATTR = XMP % 'tiff:Orientation="6">'
XMP_ELEM = XMP % '><tiff:Orientation>8</tiff:Orientation>'


def decode_cases(out, rng, images_dir):
    counts = {"decode_png": 0, "decode_jpeg": 0, "decode_xfail": 0}

    def emit(group, path, reason=""):
        try:
            # load_pil_images()
            pil_img = load_image(path)
            pil_img = pil_img.convert("RGB")
            ref = out.npy("decode/" + os.path.basename(path) + ".npy", np.asarray(pil_img))
        except Exception:
            ref = "error"   # the release raises
        out.case(group, path if os.path.isabs(path) else os.path.relpath(path, out.root), ref, reason)
        counts[group] += 1

    def save(name, data):
        with open(out.path("decode/" + name), "wb") as f:
            f.write(data)
        return out.path("decode/" + name)

    for f in sorted(os.listdir(images_dir)):
        emit("decode_png" if f.endswith(".png") else "decode_jpeg", os.path.join(images_dir, f))

    w, h = 37, 23
    rgb = Image.fromarray(content("noise", w, h, rng), "RGB")
    rgba = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8), "RGBA")
    gray = Image.fromarray(rng.integers(0, 256, (h, w), dtype=np.uint8), "L")
    png = {
        "rgb8": png_bytes(rgb),
        "rgba8": png_bytes(rgba),
        "gray8": png_bytes(gray),
        "gray_alpha8": png_bytes(rgba.convert("LA")),
        "bilevel": png_bytes(gray.convert("1")),
        "pal8": png_bytes(rgb.quantize(256)),
        "pal4": png_bytes(rgb.quantize(16)),
        "pal2": png_bytes(rgb.quantize(4)),
        "pal1": png_bytes(rgb.quantize(2)),
        "pal8_trns": png_bytes(rgb.quantize(200), transparency=bytes(rng.integers(0, 256, 200, dtype=np.uint8))),
        "rgb8_colorkey": png_bytes(rgb, transparency=tuple(np.asarray(rgb)[3, 5])),
        "gray8_colorkey": png_bytes(gray, transparency=int(np.asarray(gray)[3, 5])),
        "gray16": png_bytes(Image.fromarray(rng.integers(0, 65536, (h, w), dtype=np.uint16))),
        "gray16_low": png_bytes(Image.fromarray(rng.integers(0, 600, (h, w), dtype=np.uint16))),
        "rgb16": raw_png(rng.integers(0, 65536, (h, w, 3)), 2, 16),
        "rgba16": raw_png(rng.integers(0, 65536, (h, w, 4)), 6, 16),
        "gray_alpha16": raw_png(rng.integers(0, 65536, (h, w, 2)), 4, 16),
        "gray4": raw_png(rng.integers(0, 16, (h, w)), 0, 4),
        "gray2": raw_png(rng.integers(0, 4, (h, w)), 0, 2),
        "rgb8_adam7": raw_png(np.asarray(rgb), 2, 8, interlace=True),
        "gray16_adam7": raw_png(rng.integers(0, 65536, (h, w)), 0, 16, interlace=True),
        "rgba16_adam7": raw_png(rng.integers(0, 65536, (h, w, 4)), 6, 16, interlace=True),
        "rgb8_gamma": png_insert(png_bytes(rgb), png_chunk(b"gAMA", struct.pack(">I", 45455)), b"IDAT"),
        "exif_after_idat": png_insert(png_bytes(rgb), png_chunk(b"eXIf", tiff_orientation(6)), b"IEND"),
        "exif_long_5": png_bytes(rgb, exif=tiff_orientation(5, "<", 4)),
        "exif_be_7": png_bytes(rgb, exif=tiff_orientation(7, ">")),
        "exif_be_long_8": png_bytes(rgb, exif=tiff_orientation(8, ">", 4)),
        "exif_9": png_bytes(rgb, exif=tiff_orientation(9)),
        # what PIL makes of unusual or damaged tags
        "exif_two_values_6": png_bytes(rgb, exif=tiff_orientation(6, count=2)),
        "exif_far_values_8": png_bytes(rgb, exif=tiff_orientation(8, count=3, far=True)),
        "exif_far_values_cut": png_bytes(rgb, exif=tiff_orientation(8, count=3, far=True)[:28]),
        "exif_byte_6": png_bytes(rgb, exif=tiff_orientation(6, kind=1)),
        "exif_no_values": png_bytes(rgb, exif=tiff_orientation(6, count=0)),
        "exif_bad_header_xmp_6": png_insert(png_bytes(rgb, exif=b"XX" + tiff_orientation(1)[2:]),
                                            png_chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP_ATTR.encode()), b"IDAT"),
        "exif_no_values_xmp_6": png_insert(png_bytes(rgb, exif=tiff_orientation(1, count=0)),
                                           png_chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP_ATTR.encode()), b"IDAT"),
        "rgba8_exif_6": png_bytes(rgba, exif=tiff_orientation(6)),
        "gray16_exif_8": png_bytes(Image.fromarray(rng.integers(0, 600, (h, w), dtype=np.uint16)), exif=tiff_orientation(8)),
        "xmp_attr_6": png_insert(png_bytes(rgb), png_chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP_ATTR.encode()), b"IDAT"),
        "xmp_elem_8": png_insert(png_bytes(rgb), png_chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP_ELEM.encode()), b"IDAT"),
        "exif_1_xmp_6": png_insert(png_bytes(rgb, exif=tiff_orientation(1)),
                                   png_chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP_ATTR.encode()), b"IDAT"),
    }
    for k in range(1, 9):
        png[f"exif_{k}"] = png_bytes(rgb, exif=tiff_orientation(k))
    for name, data in png.items():
        emit("decode_png", save(name + ".png", data))

    # orientation sources the engine does not read
    info = PngImagePlugin.PngInfo()
    info.add_itxt("XML:com.adobe.xmp", XMP_ATTR, zip=True)
    emit("decode_xfail", save("xmp_compressed_6.png", png_bytes(rgb, pnginfo=info)), "orientation only in a compressed iTXt XMP packet")
    exif = b"Exif\0\0" + tiff_orientation(6)
    info = PngImagePlugin.PngInfo()
    info.add_text("Raw profile type exif", "\nexif\n%8d\n%s\n" % (len(exif), exif.hex()), zip=True)
    emit("decode_xfail", save("raw_profile_exif_6.png", png_bytes(rgb, pnginfo=info)), "orientation only in an ImageMagick 'Raw profile type exif' text chunk")

    def jpeg(im, **kw):
        b = io.BytesIO()
        im.save(b, "JPEG", **kw)
        return b.getvalue()

    sources = {"noise": Image.fromarray(content("noise", 97, 61, rng), "RGB"),
               "gradient": Image.fromarray(content("gradient", 251, 131, rng), "RGB"),
               "edges": Image.fromarray(content("edges", 130, 77, rng), "RGB")}
    full = {}
    for f in sorted(os.listdir(images_dir)):
        if f.endswith(".png"):
            name = os.path.splitext(f)[0]
            full[name] = load_image(os.path.join(images_dir, f)).convert("RGB")
            x, y = full[name].width // 5, full[name].height // 3
            sources[name + "_crop"] = full[name].crop((x, y, x + 331, y + 253))
    for name, im in sources.items():
        for q in (30, 75, 95):
            for ss in ("4:4:4", "4:2:2", "4:2:0"):
                for prog in (False, True):
                    tag = f"{name}_q{q}_{ss.replace(':', '')}_{'prog' if prog else 'base'}"
                    emit("decode_jpeg", save(tag + ".jpg", jpeg(im, quality=q, subsampling=ss, progressive=prog)))
    for name, im in full.items():
        for q, ss, prog in ((75, "4:2:0", False), (95, "4:4:4", True), (30, "4:2:2", False)):
            emit("decode_jpeg", save(f"{name}_full_q{q}_{ss.replace(':', '')}.jpg",
                                     jpeg(im, quality=q, subsampling=ss, progressive=prog)))
    crop = sources["paper-tables_crop"] if "paper-tables_crop" in sources else sources["gradient"]
    for q in (30, 75, 95):
        for prog in (False, True):
            emit("decode_jpeg", save(f"gray_q{q}_{'prog' if prog else 'base'}.jpg", jpeg(crop.convert("L"), quality=q, progressive=prog)))
    for sw, sh in [(1, 1), (1, 17), (17, 1), (7, 9), (8, 8), (15, 17), (16, 16), (33, 31), (250, 1), (1, 250)]:
        im = Image.fromarray(content("noise", sw, sh, rng), "RGB")
        for ss in ("4:2:0", "4:2:2"):
            emit("decode_jpeg", save(f"odd_{sw}x{sh}_{ss.replace(':', '')}.jpg", jpeg(im, quality=75, subsampling=ss)))
    emit("decode_jpeg", save("optimize.jpg", jpeg(sources["noise"], quality=75, optimize=True)))
    emit("decode_jpeg", save("restart_rows.jpg", jpeg(sources["edges"], quality=75, restart_marker_rows=1)))
    emit("decode_jpeg", save("restart_blocks.jpg", jpeg(sources["edges"], quality=75, restart_marker_blocks=3)))
    emit("decode_jpeg", save("keep_rgb.jpg", jpeg(sources["noise"], quality=75, keep_rgb=True)))
    emit("decode_jpeg", save("cmyk_q95.jpg", jpeg(Image.fromarray(rng.integers(0, 256, (61, 97, 4), dtype=np.uint8), "CMYK"), quality=95)))
    emit("decode_jpeg", save("cmyk_q75_prog.jpg", jpeg(crop.convert("CMYK"), quality=75, progressive=True)))
    for k in range(1, 9):
        emit("decode_jpeg", save(f"exif_{k}.jpg", jpeg(sources["gradient"], quality=75, exif=b"Exif\0\0" + tiff_orientation(k))))
    emit("decode_jpeg", save("exif_be_6.jpg", jpeg(sources["gradient"], quality=75, exif=b"Exif\0\0" + tiff_orientation(6, ">"))))
    second = b"Exif\0\0" + tiff_orientation(6)   # PIL joins the EXIF segments, so the first one holds the tags
    two = jpeg(sources["gradient"], quality=75, exif=b"Exif\0\0" + tiff_orientation(3))
    emit("decode_jpeg", save("exif_two_segments_6.jpg", two[:2] + b"\xff\xe1" + struct.pack(">H", len(second) + 2) + second + two[2:]))
    emit("decode_jpeg", save("gray_exif_5.jpg", jpeg(crop.convert("L"), quality=75, exif=b"Exif\0\0" + tiff_orientation(5))))
    emit("decode_jpeg", save("cmyk_exif_7.jpg", jpeg(crop.convert("CMYK"), quality=75, exif=b"Exif\0\0" + tiff_orientation(7))))
    emit("decode_jpeg", save("xmp_attr_6.jpg", jpeg(sources["gradient"], quality=75, xmp=XMP_ATTR.encode())))
    emit("decode_jpeg", save("exif_1_xmp_6.jpg", jpeg(sources["gradient"], quality=75, exif=b"Exif\0\0" + tiff_orientation(1), xmp=XMP_ATTR.encode())))
    # cut files: the release raises unless every row was decoded
    base, prog = jpeg(sources["gradient"], quality=75), jpeg(sources["gradient"], quality=75, progressive=True)
    emit("decode_jpeg", save("cut_base_60.jpg", base[:len(base) * 6 // 10]))
    emit("decode_jpeg", save("cut_prog_60.jpg", prog[:len(prog) * 6 // 10]))
    emit("decode_jpeg", save("cut_base_no_eoi.jpg", base[:-2]))
    emit("decode_jpeg", save("cut_prog_no_eoi.jpg", prog[:-2]))
    emit("decode_jpeg", save("tail_no_eoi_padded.jpg", base[:-2] + bytes(64)))
    emit("decode_jpeg", save("tail_bad_marker.jpg", base[:-2] + b"\xff\x02\xff\xd9"))
    emit("decode_jpeg", save("tail_garbage.jpg", base + bytes(rng.integers(0, 256, 300, dtype=np.uint8))))
    return counts


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    images_dir = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("ENG_EVAL_IMAGES", "images")
    root = os.path.abspath(os.path.join(sys.argv[1], "image"))
    for sub in ("resize", "pad", "grid", "pipeline", "normalize", "decode", "eval"):
        shutil.rmtree(os.path.join(root, sub), ignore_errors=True)
    # the goldens carry their own copy of the eval images, so the index holds no machine paths
    images_dir = shutil.copytree(os.path.abspath(images_dir), os.path.join(root, "eval"))
    out = writer(root)
    rng = np.random.default_rng(20261127)
    print(f"Pillow {Image.__version__} (libjpeg-turbo {features.version('libjpeg_turbo')}), torch {torch.__version__}, "
          f"transform: {'torchvision' if transforms else 'torch calls copied from torchvision'}, "
          f"resize pass order: {'patched to Pillow 12.2' if Image.Image.resize.__name__ == '_resize_tall' else 'native'}")
    counts = {"anchor": anchor_cases(out, images_dir)}
    counts["resize"] = resize_cases(out, rng)
    counts["pad"] = pad_cases(out, rng)
    counts["grid sizes"] = grid_cases(out)
    counts["grid sizes, 2 to 32 tiles"] = grid_cases(out, UNLIMITED)
    counts["pipeline"] = pipeline_cases(out, rng, images_dir)
    counts["normalize"] = normalize_case(out, rng)
    counts.update(decode_cases(out, rng, images_dir))
    with open(os.path.join(root, "index.txt"), "w") as f:
        f.write("\n".join(out.lines).replace(root + os.sep, "") + "\n")
    print(", ".join(f"{k}: {v}" for k, v in counts.items()), f"; {out.bytes / 1e6:.0f} MB of arrays")


if __name__ == "__main__":
    main()
