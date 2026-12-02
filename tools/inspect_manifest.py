import json, sys
d0 = sys.argv[1] if len(sys.argv) > 1 else "v1-test1-view"
m = json.load(open(f"{d0}/manifest.json"))
n = m["notes"]
print("release float buffers:", n["release_float_buffers"])
print("fp32 buffers bf16-representable:", n["fp32_float_buffers_bf16_representable"])
rep = n["in_process_repeat_bitwise_equal"]
print("in-process repeat: %d stages, not equal: %s" % (len(rep), [k for k, v in rep.items() if not v]))
print("release gen kwargs:", n["release_generate_kwargs"])
print("case:", {k: v for k, v in m["case"].items() if k != "image"})
print("env:", m["env"]); print("regime:", m["regime"]); print("rev:", m["model"]["hf_revision"])
t = m.get("tiles")
if t:
    print("tiles:", {k: v for k, v in t.items() if k != "tables"})
    for c in t["tables"]:
        print("  %-6s %-16s %-22s -> %-14s interpolate %s  [%d tables, first %s]" % (
            c["view"], c["fn"], c["args"], c["returned"], c["interpolate"] or "none", len(c["tables"]), c["tables"][0]))
    print("margin < 0.01:", n["teacher_forced_margin_below_0.01"]["count"], "of", n["n_gen"], "positions; min",
          n["teacher_forced_min_top1_top2_margin"])
a = m.get("attention")
if a:
    print("attention:", a["class"], "window", a["window"], "n_ref", a["n_ref"], "|", a["rule"])
    for k in ("cache_during_generate", "teacher_forced_pass"):
        print("  %s: %s" % (k, {x: v for x, v in a[k].items() if x != "what"}))
    for k, v in a["full_pass_vs_incremental"].items():
        if isinstance(v, dict):
            print("  full pass, %s, vs incremental: %s" % (k, v))
g = m.get("guard")
if g:
    print("guard:", {k: v for k, v in g.items() if k != "events"})
    for e in g["events"][:16]:
        print("  ", e)
brief = "--all" not in sys.argv
for name, v in m["files"].items():
    k = name.removeprefix("tile_")
    if brief and k.startswith("sam_block_") and k[10:12] not in ("00", "02", "11"): continue
    if brief and k.startswith("clip_layer_") and k[11:13] not in ("00", "23"): continue
    if brief and k.startswith("lm_layer_") and k[9:11] not in ("00", "11"): continue
    print("%-34s %-24s %-8s %s" % (name, v.get("shape"), v.get("dtype", ""), v.get("same_as", "") or v.get("tiles", "")))
d = json.load(open(f"{d0}/compare_release.json"))["drift"]
print("--- fp32 vs release drift: rel_l2, max_abs")
for k in ["sam_patch_embed", "sam_block_00_out", "sam_block_02_out", "sam_block_05_out", "sam_block_11_out", "sam_neck_out",
          "sam_net3_out", "clip_embeddings", "clip_pre_ln", "clip_layer_00_out", "clip_layer_11_out", "clip_layer_23_out",
          "proj_in", "proj_out", "image_embeds"]:
    print("%-22s %.4e %.4e" % (k, d[k]["rel_l2"], d[k]["max_abs"]))
