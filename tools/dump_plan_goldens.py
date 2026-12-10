"""Oracle for the prompt layout. The id construction is copied from infer() and the feature assembly from
forward() in modeling_deepseekocr.py; the assembly runs on (kind, index) pairs instead of feature vectors.
Documents of several pages (pages.bin): infer_multi() and the forward() branch without tiles of modeling_unlimitedocr.py.
usage: dump_plan_goldens.py <goldens dir>"""
import math, os, random, struct, sys
import torch

IMG = 128815
K_TOKEN, K_GLOBAL, K_LOCAL, K_NEWLINE, K_SEP = range(5)


def hf_ids(text_before, text_after, base_size, image_size, crop_mode, crop_ratio):
    # from DeepseekOCRForCausalLM.infer()
    patch_size = 16
    downsample_ratio = 4
    image_token_id = IMG
    tokenized_str = list(text_before)
    images_seq_mask = [False] * len(text_before)
    if crop_mode:
        width_crop_num, height_crop_num = crop_ratio
        num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
        num_queries_base = math.ceil((base_size // patch_size) / downsample_ratio)
        tokenized_image = ([image_token_id] * num_queries_base + [image_token_id]) * num_queries_base
        tokenized_image += [image_token_id]
        if width_crop_num > 1 or height_crop_num > 1:
            tokenized_image += ([image_token_id] * (num_queries * width_crop_num) + [image_token_id]) * (
                        num_queries * height_crop_num)
    else:
        num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
        tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
        tokenized_image += [image_token_id]
    tokenized_str += tokenized_image
    images_seq_mask += [True] * len(tokenized_image)
    tokenized_str += text_after
    images_seq_mask += [False] * len(text_after)
    bos_id = 0
    tokenized_str = [bos_id] + tokenized_str
    images_seq_mask = [False] + images_seq_mask
    return tokenized_str, images_seq_mask


def coded(kind, n):
    return torch.stack([torch.full((n,), float(kind)), torch.arange(n, dtype=torch.float32)], -1)


def hf_features(n_global, n_local, crop_shape, has_tiles):
    # from DeepseekOCRModel.forward()
    image_newline = torch.tensor([K_NEWLINE, 0.0])
    view_seperator = torch.tensor([K_SEP, 0.0])
    global_features = coded(K_GLOBAL, n_global * n_global)[None]
    _, hw, n_dim = global_features.shape
    h = w = int(hw ** 0.5)
    global_features = global_features.view(h, w, n_dim)
    global_features = torch.cat(
        [global_features, image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
    )
    global_features = global_features.view(-1, n_dim)
    if not has_tiles:
        return torch.cat([global_features, view_seperator[None, :]], dim=0)
    width_crop_num, height_crop_num = crop_shape[0], crop_shape[1]
    local_features = coded(K_LOCAL, width_crop_num * height_crop_num * n_local * n_local).view(-1, n_local * n_local, 2)
    _2, hw2, n_dim2 = local_features.shape
    h2 = w2 = int(hw2 ** 0.5)
    local_features = local_features.view(height_crop_num, width_crop_num, h2, w2, n_dim2).permute(0, 2, 1, 3, 4).reshape(height_crop_num*h2, width_crop_num*w2, n_dim2)
    local_features = torch.cat(
        [local_features, image_newline[None, None, :].expand(height_crop_num * h2, 1, n_dim2)], dim=1
    )
    local_features = local_features.view(-1, n_dim2)
    return torch.cat([local_features, global_features, view_seperator[None, :]], dim=0)


def hf_ids_multi(text_before, text_after, image_size, n_images):
    # from UnlimitedOCRForCausalLM.infer_multi()
    patch_size = 16
    downsample_ratio = 4
    image_token_id = IMG
    images_seq_mask = []
    tokenized_str = []
    num_queries = math.ceil((image_size // patch_size) / downsample_ratio)
    tokenized_sep = list(text_before)
    tokenized_str += tokenized_sep
    images_seq_mask += [False] * len(tokenized_sep)
    for idx in range(n_images):
        tokenized_image = ([image_token_id] * num_queries + [image_token_id]) * num_queries
        tokenized_image += [image_token_id]  # separator token between images
        tokenized_str += tokenized_image
        images_seq_mask += [True] * len(tokenized_image)
    tokenized_sep = list(text_after)
    tokenized_str += tokenized_sep
    images_seq_mask += [False] * len(tokenized_sep)
    bos_id = 0
    tokenized_str = [bos_id] + tokenized_str
    images_seq_mask = [False] + images_seq_mask
    return tokenized_str, images_seq_mask


def hf_features_multi(n_global, num_imgs):
    # from UnlimitedOCRModel.forward(), the branch without tiles; feature j of image i is coded i * n_global^2 + j
    image_newline = torch.tensor([K_NEWLINE, 0.0])
    view_seperator = torch.tensor([K_SEP, 0.0])
    image_ori = coded(K_GLOBAL, num_imgs * n_global * n_global).view(num_imgs, n_global * n_global, 2)
    images_in_this_batch = []
    for img_idx in range(num_imgs):
        global_features = image_ori[img_idx:img_idx+1]
        _, hw, n_dim = global_features.shape
        h = w = int(hw ** 0.5)
        global_features = global_features.view(h, w, n_dim)
        global_features = torch.cat(
            [global_features, image_newline[None, None, :].expand(h, 1, n_dim)], dim=1
        )
        global_features = global_features.view(-1, n_dim)
        global_local_features = torch.cat([global_features, view_seperator[None, :]], dim=0)
        images_in_this_batch.append(global_local_features)
    return torch.cat(images_in_this_batch, dim=0)


def main():
    out = os.path.join(sys.argv[1], 'plan')
    os.makedirs(out, exist_ok=True)
    rng = random.Random(1)
    layouts = [(1024, 640, True, c, r) for c in range(1, 7) for r in range(1, 7) if c * r <= 12]
    layouts += [(s, s, False, 1, 1) for s in (512, 640, 1024, 1280)]
    cases = []
    for base, image, crop, c, r in layouts:
        for _ in range(3):
            before = [rng.randrange(1, 100000) for _ in range(rng.choice([0, 0, 1, 5]))]
            after = [rng.randrange(1, 100000) for _ in range(rng.choice([0, 1, 4, 12]))]
            ids, mask = hf_ids(before, after, base, image, crop, [c, r])
            q = lambda s: math.ceil((s // 16) / 4)
            tiles = crop and (c > 1 or r > 1)
            feats = hf_features(q(base) if crop else q(image), q(image), [c, r], tiles)
            assert feats.shape[0] == sum(mask)
            it = iter(feats.tolist())
            slots = [tuple(int(v) for v in next(it)) if m else (K_TOKEN, i) for i, m in zip(ids, mask)]
            cases.append((base, image, int(crop), c, r, before, after, ids, mask, slots))
    with open(os.path.join(out, 'cases.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(cases)))
        for base, image, crop, c, r, before, after, ids, mask, slots in cases:
            f.write(struct.pack('<5i', base, image, crop, c, r))
            for t in (before, after, ids):
                f.write(struct.pack(f'<i{len(t)}i', len(t), *t))
            f.write(bytes(int(m) for m in mask))
            f.write(bytes(k for k, _ in slots))
            f.write(struct.pack(f'<{len(slots)}i', *[i for _, i in slots]))
    print(f'{len(cases)} cases -> {out}/cases.bin')

    # documents: one 1024 view a page, all pages where the prompt's one <image> stands
    rng = random.Random(2)
    docs = []
    for n in (1, 2, 3, 5, 15, 40):
        for _ in range(3):
            before = [rng.randrange(1, 100000) for _ in range(rng.choice([0, 0, 1, 5]))]
            after = [rng.randrange(1, 100000) for _ in range(rng.choice([0, 1, 4, 12]))]
            ids, mask = hf_ids_multi(before, after, 1024, n)
            feats = hf_features_multi(math.ceil((1024 // 16) / 4), n)
            assert feats.shape[0] == sum(mask)
            it = iter(feats.tolist())
            slots = [tuple(int(v) for v in next(it)) if m else (K_TOKEN, i) for i, m in zip(ids, mask)]
            docs.append((1024, n, before, after, ids, mask, slots))
    with open(os.path.join(out, 'pages.bin'), 'wb') as f:
        f.write(struct.pack('<i', len(docs)))
        for image, n, before, after, ids, mask, slots in docs:
            f.write(struct.pack('<2i', image, n))
            for t in (before, after, ids):
                f.write(struct.pack(f'<i{len(t)}i', len(t), *t))
            f.write(bytes(int(m) for m in mask))
            f.write(bytes(k for k, _ in slots))
            f.write(struct.pack(f'<{len(slots)}i', *[i for _, i in slots]))
    print(f'{len(docs)} documents -> {out}/pages.bin')


if __name__ == '__main__':
    main()
