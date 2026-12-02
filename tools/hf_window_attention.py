"""The decoder attention of Unlimited-OCR (SlidingWindowLlamaAttention, "R-SWA"): the rule, and the model made to show it.

During generate() the KV cache holds the prompt (the prefill, n_ref positions) and a ring of the last W generated
positions. On absolute positions, query i attends key j iff

    j <= i  and  (j < n_ref  or  i - j < W)

The current token is one of the W. The first W generated tokens see everything before them. RoPE uses the absolute
position of every token: a key is rotated once, when it enters the cache, and the ring never renumbers it.

attends() is that predicate. Probe follows the real cache through generate(): in every layer the module's own
bookkeeping (cache length, _prefill_length, _ring_pos) says which position's key sits in which slot, and in some
layers the cached keys are also compared, bit for bit, with the keys the module made at those positions. mask() is
the predicate as the 4D mask a full-sequence forward takes; dump_hf_goldens.py runs its teacher-forced pass with it.
compare() puts numbers on it: that pass against the incremental one, and the same pass with a window one shorter,
one longer, and with plain causal attention.
"""
import sys

import torch


def attends(i, j, n_ref, w):
    """Query position i attends key position j. Ints or broadcastable tensors."""
    return (j <= i) & ((j < n_ref) | (i - j < w))


def mask(n, n_ref, w, device):
    """[1,1,n,n] float, 1 = attend; _prepare_4d_causal_attention_mask hands it to the layers as 0 / finfo.min."""
    pos = torch.arange(n, device=device)
    return attends(pos[:, None], pos[None, :], n_ref, w).float()[None, None]


class Probe:
    def __init__(self, model, rec, n_ref, w, content_layers):
        layers = model.model.layers
        att = layers[0].self_attn
        self.rec, self.n_ref, self.w, self.n_layers = rec, n_ref, w, len(layers)
        self.content = sorted(set(content_layers))
        self.slots, self.made, self.cur, self.steps = {}, {}, None, []
        self.facts = {"key_comparisons": 0, "key_comparisons_bit_equal": 0, "decode_calls_with_a_mask": 0}
        for idx, layer in enumerate(layers):
            assert layer.self_attn.config is model.config, "the layers read _ring_window from another config object"
            layer.self_attn.register_forward_pre_hook(self._before(idx), with_kwargs=True)
            layer.self_attn.register_forward_hook(self._after(idx), with_kwargs=True)

        mod = sys.modules[type(att).__module__]
        rope = mod._llama_apply_rotary_pos_emb

        def rotated(*a, **k):
            q, key = rope(*a, **k)
            if self.cur is not None and self.cur["layer"] in self.content:
                self.cur["made"] = key[0].clone()  # [heads,T,dim]
            return q, key

        mod._llama_apply_rotary_pos_emb = rotated

    def _before(self, idx):
        def h(_m, _args, kw):
            if self.rec.on == "gen":
                self.cur = {"layer": idx, "pos": kw["position_ids"][0].cpu(), "mask": kw["attention_mask"],
                            "before": kw["past_key_value"].get_seq_length(idx)}
            elif self.rec.on == "tf" and idx == 0:
                m, pos = kw["attention_mask"][0, 0], kw["position_ids"][0]
                rule = mask(len(pos), self.n_ref, self.w, m.device)[0, 0].bool()
                self.facts["teacher_forced"] = {
                    "positions": len(pos), "kv_cache": kw["past_key_value"] is not None,
                    "rope_positions_are_0_to_n-1": bool(torch.equal(pos, torch.arange(len(pos), device=pos.device))),
                    "mask_at_the_layers_is_the_rule": bool(torch.equal(m == 0, rule))
                                                      and bool((m[~rule] == torch.finfo(m.dtype).min).all())}
        return h

    def _after(self, idx):
        def h(_m, _args, kw, _out):
            if self.rec.on != "gen":
                return
            c, cache = self.cur, kw["past_key_value"]
            pos, n, ref = c["pos"], cache.get_seq_length(idx), cache._prefill_length[idx]
            if n == c["before"] + len(pos):  # prefill and warm-up: appended
                slots = torch.cat([self.slots.get(idx, pos[:0]), pos])
            else:  # the module wrote at prefill + _ring_pos, then advanced _ring_pos
                assert n == c["before"] == ref + self.w, f"layer {idx}: cache {c['before']} -> {n}"
                slots = self.slots[idx]
                for t, p in enumerate(pos):
                    slots[ref + (cache._ring_pos[idx] - len(pos) + t) % self.w] = p
            self.slots[idx] = slots
            if idx in self.content:  # made: the key of every position so far, [heads,positions,dim]
                made = self.made.get(idx, c["made"][:, :0])
                assert int(pos[0]) == made.shape[1], "position ids are not consecutive absolute positions"
                self.made[idx] = made = torch.cat([made, c["made"]], 1)
                held = cache.layers[idx].keys[0]
                self.facts["key_comparisons"] += 1
                self.facts["key_comparisons_bit_equal"] += int(
                    torch.equal(held.view(torch.int32), made[:, slots.to(made.device)].view(torch.int32)))
            if len(pos) == 1 and c["mask"] is not None:
                self.facts["decode_calls_with_a_mask"] += 1
            if idx == self.n_layers - 1:
                self._step(cache, c)
            self.cur = None
        return h

    def _step(self, cache, c):
        s0, ref, pos = self.slots[0], self.n_ref, c["pos"]
        assert all(torch.equal(self.slots[i], s0) for i in range(1, self.n_layers)), "layers hold different positions"
        assert set(cache._prefill_length.values()) == {ref}, f"_prefill_length {cache._prefill_length}, prompt {ref}"
        if len(pos) > 1:
            m = c["mask"][0, 0]
            causal = torch.ones_like(m, dtype=torch.bool).tril()
            self.facts["prefill"] = {
                "positions": len(pos), "cache_after": len(s0),
                "rope_positions_are_0_to_n-1": bool(torch.equal(pos, torch.arange(len(pos)))),
                "mask_is_causal": bool(torch.equal(m == 0, causal)) and bool((m[~causal] == torch.finfo(m.dtype).min).all())}
            return
        i = int(pos[0])
        ok = torch.equal(s0.sort().values, attends(i, torch.arange(i + 1), ref, self.w).nonzero()[:, 0]) \
            and torch.equal(s0[:ref], torch.arange(ref))
        ring = torch.full((self.w,), -1)
        ring[:len(s0) - ref] = s0[ref:]
        self.steps.append((i, len(s0), getattr(cache, "_ring_pos", {}).get(0, -1), ok, ring))

    def result(self):
        """(facts for the manifest, arrays to save)"""
        q, size, ring_pos, ok, ring = (torch.tensor(x) if i < 4 else torch.stack(x) for i, x in enumerate(zip(*self.steps)))
        grew = size[1:] > size[:-1]
        facts = {
            **self.facts,
            "decode_steps": len(q), "layers_followed": self.n_layers, "layers_hold_the_same_positions": True,
            "keys_compared_in_layers": self.content,
            # were two positions to hold the same key, the comparison could not tell which of them a slot has
            "keys_differ_between_positions": {
                str(i): len(m.transpose(0, 1).reshape(m.shape[1], -1).view(torch.int32).unique(dim=0)) == m.shape[1]
                for i, m in self.made.items()},
            "steps_where_cache_equals_rule": int(ok.sum()),
            "query_position_is_n_ref_plus_step": bool(torch.equal(q, self.n_ref + torch.arange(len(q)))),
            "steps_that_append": 1 + int(grew.sum()), "steps_that_overwrite": int((~grew).sum()),
            "cache_length_max": int(size.max()), "first_overwrite": None,
        }
        if not grew.all():
            k = int((~grew).nonzero()[0]) + 1
            facts["first_overwrite"] = {"step": k, "query_position": int(q[k]), "ring_pos_after": int(ring_pos[k]),
                                        "positions_gone": sorted(set(ring[k - 1].tolist()) - set(ring[k].tolist()))}
        return facts, {"attn_query_position": q, "attn_ring_positions": ring, "attn_ring_pos": ring_pos}


def compare(inc, gen_ids, rule, controls, flips, n_ref, w, n_layers):
    """Full-sequence logits against the incremental ones: with the rule's mask, and with masks that are not the rule."""
    def against(logits):
        d = (logits - inc).abs().amax(-1)
        far = (d > 1e-2).nonzero()[:, 0]
        return d, {"max_abs": float(d.max()), "at_row": int(d.argmax()), "median_over_rows": float(d.median()),
                   "rows_above_1e-2": len(far), "first_row_above_1e-2": int(far[0]) if len(far) else None,
                   "argmax_differs_from_incremental": int((logits.argmax(-1) != inc.argmax(-1)).sum()),
                   "argmax_differs_from_generated": int((logits.argmax(-1) != gen_ids).sum())}

    d, ruled = against(rule)
    q = n_ref - 1 + torch.arange(len(d))  # row t is the output at position q[t]
    # another expert pick at (layer, p) reaches q through the attention of the layers above it
    hit = torch.zeros(len(d), dtype=torch.bool)
    for f in flips:
        p, hops = f["position"], n_layers - 1 - f["layer"]
        hit |= (q >= p) & ((q <= p + hops * (w - 1)) | ((p < n_ref) & (hops > 0)))
    ruled.update({"other_expert_picks": len(flips), "rows_reached_by_one": int(hit.sum()),
                  "max_abs_in_rows_not_reached": float(d[~hit].max()) if not hit.all() else None,
                  "max_abs_before_the_ring_turns": float(d[:w + 1].max())})
    out = {"what": "max over the vocabulary of |full-pass logit - incremental logit|, per generated position (row); "
                   "rule: pass 3; the others: the same forward with another mask", "rows": len(d), "rule": ruled}
    for name, logits in controls.items():
        same = (logits - rule).abs().amax(-1) == 0
        out[name] = {**against(logits)[1], "rows_bit_identical_to_rule": int(same.sum()),
                     "first_row_not_identical_to_rule": int((~same).nonzero()[0]) if not same.all() else None}
    return out
