#!/usr/bin/env python3
"""Host goldens for Unlimited-OCR-2: the shipped reference functions called on chosen inputs, no GPU model.

Writes <goldens>/uocr2-host/:
  tok/encode.bin, tok/decode.bin   the format of dump_tok_goldens.py (flags PLAIN, SKIP), with the v2 tokenizer, for
                                   texts around the four added tokens <PAGE> <BLOCK> <FORK> <CHILD>
  guard/cases.bin                  one decode step of _uocr_generate's guard chain: n-gram guard on the generated ids,
                                   then the page count guard, then argmax (all int32 little endian):
                                   count, then per case: ngram_size, window, expected_pages, max_page_tokens,
                                   n_logits, logits (float32 bits), n_gen, gen ids, chosen id, action
                                   action: bit 1 the n-gram ban changed the argmax, bit 2 the page guard banned EOS, bit 4 it left one
                                   token or none (forced <PAGE> or EOS, or only EOS)
  pages/<case>_*.npy               page metadata of an id sequence (prompt + generated): coordinates by the prefill
                                   formula (_build_page_rope_pos), the same for the generated part by the decode state
                                   machine (_main_rope_coords), pf_cnt, image and query page ids
                                   (_build_page_aware_ids, page scope on), the prefill candidate domain
                                   (_build_kl_candidate_mask) and the decode candidate row of every generated position
                                   (_uocr_dash_decode_allow)
  plan/<case>_*.npy                _uocr_build_inputs on blank images of chosen sizes: ids, seq mask, spatial
  manifest.json

usage: dump_uocr2_host_goldens.py <goldens dir> [--model-dir DIR]"""
import argparse, importlib, json, os, random, struct, sys, types
from pathlib import Path

import numpy as np

PAGE, IMAGE, EOS, BOS = 128827, 128815, 1, 0


def ref_modules(model_dir):
    """The reference's own modules, as transformers caches them for trust_remote_code."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    get_class_from_dynamic_module("modeling_unlimitedocr.UnlimitedOCRForCausalLM", model_dir)
    pkg = [n for n in sys.modules if n.endswith(".modeling_unlimitedocr") and "Unlimited-OCR-2" in n][0]
    mm = sys.modules[pkg]
    dv2 = sys.modules[mm.configure_dash_inference.__module__]
    return cfg, mm, dv2, dv2._base


def wstr(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<i", len(b))); f.write(b)


def wints(f, xs):
    f.write(struct.pack(f"<i{len(xs)}i", len(xs), *xs))


def tok_goldens(out, tok):
    words = ["<PAGE>", "<BLOCK>", "<FORK>", "<CHILD>"]
    texts = ["<PAGE><image>Multi page parsing.", "<PAGE><image><PAGE><image><PAGE><image>Multi page parsing.",
             "<PAGE><BLOCK>title<LEVEL1>[60, 262, 908, 362]<FORK>MEN WALK ON MOON",
             "<BLOCK>text[55, 558, 265, 636]<FORK>Voice From Moon: 'Eagle Has Landed'\n<BLOCK>table[66, 47, 479, 231]<FORK><table><tr><td>x</td></tr></table>",
             "a<PAGE>b", " <PAGE> ", "<PAGE><PAGE>", "<PAGE >", "<page>", "<PAGE", "PAGE>", "x<FORK>y<CHILD>z<MERGE>w",
             "<BLOCK>title<LEVEL2>[1,2,3,4]<FORK>Ü ber 中文 <CHILD>", "<|User|><PAGE>", "<PAGE>\n<BLOCK>", "\n<PAGE>\n"]
    rng = random.Random(11)
    pieces = words + ["<image>", "text", " ", "\n", "[1, 2, 3, 4]", "é", "<", ">", "PAGE", "<LEVEL1>", "<MERGE>"]
    for _ in range(200):
        texts.append("".join(rng.choice(pieces) for _ in range(rng.randrange(1, 12))))
    enc = [(t, tok.encode(t, add_special_tokens=False), tok.encode(t, add_special_tokens=False, split_special_tokens=True))
           for t in texts]
    with open(out / "encode.bin", "wb") as f:
        f.write(struct.pack("<i", 1)); wstr(f, "uocr2")
        f.write(struct.pack("<i", len(enc)))
        for t, ids, plain in enc:   # flag 4 PLAIN: the ids with split_special_tokens differ and follow
            f.write(struct.pack("<2i", 0, 4 if plain != ids else 0)); wstr(f, t); wints(f, ids)
            if plain != ids:
                wints(f, plain)
    dec = [ids for _, ids, _ in enc] + [[PAGE], [128828, 128829, 128830], [PAGE, 1, 2], [0, PAGE, 128815, 1]]
    with open(out / "decode.bin", "wb") as f:
        f.write(struct.pack("<i", len(dec)))
        for ids in dec:
            t, t2 = tok.decode(ids, skip_special_tokens=False), tok.decode(ids, skip_special_tokens=True)
            f.write(struct.pack("<i", 1 if t2 != t else 0)); wints(f, ids); wstr(f, t)
            if t2 != t:
                wstr(f, t2)
    return {"encode": len(enc), "decode": len(dec), "plain_differs": sum(p != i for _, i, p in enc)}


def guard_goldens(out, mm, torch):
    rng = random.Random(5)
    torch.manual_seed(5)
    V = 300
    page, eos = 7, 1       # small vocabulary: page and EOS ids stand in for 128827 and 1
    cases = []
    for _ in range(3000):
        expected = rng.choice([0, 1, 2, 3])
        n = rng.choice([0, 1, 2, 3, 5, 8, 35])
        window = rng.choice([128, 1024, 5, 30])
        mpt = rng.choice([0, 3, 10, 20000])
        g = []
        for _ in range(rng.choice([0, 1, 3, 10, 40, 120])):
            r = rng.random()
            if r < 0.08:
                g.append(page)
            elif r < 0.5 and g:
                a = rng.randrange(len(g)); g += g[a:a + rng.randrange(1, 20)]
            else:
                g.append(rng.randrange(2, 12))
        logits = torch.randn(V)
        r = rng.random()
        if r < 0.3 and g:                      # make the raw argmax a token the n-gram guard may ban
            logits[g[-1]] = 10.0
        elif r < 0.4:
            logits[eos] = 10.0
        elif r < 0.5:
            logits[page] = 10.0
        raw = logits.clone()
        ng = mm._uocr_no_repeat_ngram(raw.clone(), g, n, window, set()) if n > 0 else raw.clone()
        pg = ng.clone()
        if expected > 0:
            st = {"marker_cum": 0, "scanned": 0, "page_len": 0}
            pg = mm._uocr_page_count_guard(pg, g, expected, page, eos, mpt, st)
        chosen = int(torch.argmax(pg))         # every logit -inf (a forced token the n-gram guard banned): 0
        action = 0
        if int(ng.argmax()) != int(raw.argmax()):
            action |= 1
        n_ng, n_pg = int(torch.isfinite(ng).sum()), int(torch.isfinite(pg).sum())
        if n_pg <= 1 and n_ng > 1:
            action |= 4
        elif bool(torch.isfinite(ng[eos])) and not bool(torch.isfinite(pg[eos])):
            action |= 2
        cases.append((n, window, expected, mpt, raw.numpy().astype(np.float32), g, chosen, action))
    with open(out / "cases.bin", "wb") as f:
        f.write(struct.pack("<3i", len(cases), page, eos))
        for n, window, expected, mpt, raw, g, chosen, action in cases:
            f.write(struct.pack("<4i", n, window, expected, mpt))
            f.write(struct.pack("<i", len(raw))); f.write(raw.tobytes())
            wints(f, g)
            f.write(struct.pack("<2i", chosen, action))
    forced_banned = sum(1 for c in cases if c[6] == 0)
    return {"cases": len(cases), "page_id": page, "eos_id": eos, "chosen_id_0": forced_banned}


def pages_goldens(out, cfg, base, mm, torch):
    idx = base.DeepseekV2Indexer(cfg, layer_idx=0) if "layer_idx" in base.DeepseekV2Indexer.__init__.__code__.co_varnames \
        else base.DeepseekV2Indexer(cfg)
    base._PAGE_SCOPE_PREFILL = True          # what configure_dash_inference sets
    Attn = base.SlidingWindowLlamaAttention
    instr = [37460, 4366, 76466, 16]

    def page_run(n):
        return [PAGE] + [IMAGE] * n

    cases = {
        "one_page_tiles": [BOS] + page_run(493) + instr,
        "three_pages": [BOS] + page_run(273) * 3 + instr,
        "two_pages_tiles": [BOS] + page_run(903) * 2 + instr,
    }
    gens = {
        "one_page_tiles": [PAGE] + list(range(1000, 1300)),
        "three_pages": [PAGE] + list(range(1000, 1100)) + [PAGE] + list(range(2000, 2050)) + [PAGE] + list(range(3000, 3200)),
        "two_pages_tiles": list(range(500, 540)) + [PAGE] + list(range(1000, 1100)) + [PAGE] + list(range(2000, 2100)),
        # one <PAGE> more than the prompt has: the state machine clamps the page
        "three_pages_extra": [PAGE] + list(range(1000, 1040)) + [PAGE] + list(range(2000, 2040)) + [PAGE]
                             + list(range(3000, 3040)) + [PAGE] + list(range(4000, 4040)),
    }
    gens["three_pages"] = gens["three_pages"]
    prompts = dict(cases); prompts["three_pages_extra"] = cases["three_pages"]
    info = {}
    for name, g in gens.items():
        p = prompts[name]
        full = torch.tensor([p + g])
        S = full.shape[1]
        tok_f, page_f = idx._build_page_rope_pos(full, S)
        meta = dict(idx._page_rope_meta)
        itm, ipi, qpi = idx._build_page_aware_ids(full, IMAGE, PAGE, S)
        nblk = -(-S // 32)
        cand = idx._build_kl_candidate_mask(torch.arange(S)[None], nblk, itm, 1, S,
                                            image_token_page_ids=ipi, query_token_page_ids=qpi)[0, 0]
        # decode: prefill over the prompt, then the state machine and the candidate row a token at a time
        stub = types.SimpleNamespace(indexer=idx, layer_idx=0, main_rope_mode="page2d", _main_rope_pos_2d=None,
                                     _sparse_source_input_ids=None)
        cache = types.SimpleNamespace(n=0)
        cache.get_seq_length = lambda c=cache: c.n
        pt = torch.tensor([p])
        stub._main_rope_pos_2d = idx._build_page_rope_pos(pt, len(p))
        stub._sparse_source_input_ids = pt
        Attn._main_rope_coords(stub, len(p), cache)
        mm._uocr_dash_decode_allow(idx, pt, cache)
        cache.n = len(p)
        st_tok, st_page, allow = [], [], []
        for t in g:
            ids = torch.tensor([[t]])
            stub._sparse_source_input_ids = ids
            a = mm._uocr_dash_decode_allow(idx, ids, cache)
            tk, pg = Attn._main_rope_coords(stub, 1, cache)
            st_tok.append(int(tk[0, 0])); st_page.append(int(pg[0, 0]))
            allow.append(a[0].numpy())
            cache.n += 1
        w = max(len(a) for a in allow)
        arrs = {"ids": full[0].numpy(), "n_prompt": np.array([len(p)]), "tok": tok_f[0].numpy(), "page": page_f[0].numpy(),
                "pf_cnt": meta["pf_cnt"][0].numpy(), "image_page": ipi[0].numpy(), "query_page": qpi[0].numpy(),
                "prefill_cand": cand.numpy(), "decode_tok": np.array(st_tok), "decode_page": np.array(st_page),
                "decode_allow": np.stack([np.pad(a, (0, w - len(a))) for a in allow])}
        cos, sin = idx.rotary_emb_2d(torch.zeros(1), tok_f, page_f)   # HF's float32 rows; the halves are equal
        arrs["rope_cos"], arrs["rope_sin"] = cos[0, :, :64].numpy(), sin[0, :, :64].numpy()
        for k, v in arrs.items():
            np.save(out / f"{name}_{k}.npy", np.ascontiguousarray(v))
        dt = np.array(st_tok) != tok_f[0, len(p):].numpy()
        dp = np.array(st_page) != page_f[0, len(p):].numpy()
        info[name] = {"S": S, "n_prompt": len(p), "n_pg": meta["n_pg"],
                      "decode_vs_formula_differs_at": np.nonzero(dt | dp)[0].tolist()[:16]}
    return info


def plan_goldens(out, mm, tok, torch):
    from PIL import Image
    sizes = {"test1": [(640, 488)], "positive": [(429, 806)], "tables": [(1306, 1584)], "webpage": [(1280, 2880)],
             "doc3": [(2481, 3508)] * 3, "tiny": [(10, 10)], "wide": [(3000, 400)], "mixed": [(640, 640), (641, 640), (2000, 900)]}
    info = {}
    for name, sz in sizes.items():
        imgs = [Image.new("RGB", s, (200, 200, 200)) for s in sz]
        for crop in (None, True, False):
            prompt = "<PAGE><image>" * len(imgs) + "Multi page parsing."
            ids, im, mask, spatial = mm._uocr_build_inputs(tok, prompt, imgs, crop_mode=crop)
            c = {None: "auto", True: "tiles", False: "base"}[crop]
            np.save(out / f"{name}_{c}_ids.npy", ids.numpy())
            np.save(out / f"{name}_{c}_mask.npy", mask.numpy())
            np.save(out / f"{name}_{c}_spatial.npy", spatial.numpy())
            np.save(out / f"{name}_{c}_sizes.npy", np.array(sz, dtype=np.int32))
            info[f"{name}_{c}"] = {"n": int(ids.numel()), "spatial": spatial.tolist()}
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goldens")
    ap.add_argument("--model-dir", default=os.path.join(os.environ.get("ENG_HF_MODELS", "hf_models"), "baidu/Unlimited-OCR-2"))
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer
    root = Path(a.goldens) / "uocr2-host"
    for d in ("tok", "guard", "pages", "plan"):
        (root / d).mkdir(parents=True, exist_ok=True)
    cfg, mm, dv2, base = ref_modules(a.model_dir)
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    man = {"model_dir": a.model_dir,
           "hf_revision": (Path(a.model_dir) / ".hf_revision").read_text().strip() if (Path(a.model_dir) / ".hf_revision").exists() else None,
           "tok": tok_goldens(root / "tok", tok), "guard": guard_goldens(root / "guard", mm, torch),
           "pages": pages_goldens(root / "pages", cfg, base, mm, torch), "plan": plan_goldens(root / "plan", mm, tok, torch)}
    (root / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1)[:4000])


if __name__ == "__main__":
    main()
