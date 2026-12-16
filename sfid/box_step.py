# SFID release. Pass 2: PID's own address-conditioned box step on every draft, all drafts packed in one sequence.
# Copied, with the edits listed, from mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0), under
# paper_evaluation/Final-Controls-Eval/workspace/:
#   zero_shot_analysis/pixel_pivr_wave.py          AddressedCrop (unchanged); PixelPIVRWaveDecoder.__init__, _messages
#                                                  and _prepare_geometry_inputs -> BoxStep (edit: only the
#                                                  configuration the final PID protocol uses, global_only / shared /
#                                                  box_only, so the 'ref' geometry branch is not copied)
#   zero_shot_analysis/fast_pivr_geometry.py       FastPIVRGeometryDecoder.__init__ and _prepared_global_suffixes
#                                                  (unchanged; compact_head is False as in the paper's runs)
#   zero_shot_analysis/fused_pivr_geometry.py      FusedPIVRGeometryDecoder.__init__ checks (round2 fused_one_pass)
#   Zero_shot_ anlysis_LA/scripts/refwave_packed_geometry.py     packed_inputs (unchanged), packed_hidden (edit: the cache
#                                                  class is prefix_cache.SharedPrefixCache, the same code as PID's
#                                                  _SharedPrefixCache), packed_atomic
#   Zero_shot_ anlysis_LA/scripts/evaluate_refwave_allclass_points.py  decode_all_addresses
#   Zero_shot_ anlysis_LA/scripts/pid_packed_protocol.py         PackedAllRoute.decode_prepared_image (its checks)
#   Zero_shot_ anlysis_LA/scripts/evaluate_pixel_pivr_sequential_wave_balanced100.py  compact_round2_prompt (unchanged)
#   Zero_shot_ anlysis_LA/scripts/evaluate_self_conditioned_point_witness_balanced100.py point_to_norm (unchanged)
# and from the SFID research repository:
#   eval/ola/box_step.py @ 0f6023d     geometry_from_hidden, decode_coordinates (PID's read-out plus the box probability)
#   eval/ola2/box_capture.py @ 5c58202 _geometry_with_capture (lanes 1-4 of every block kept for the verifier)
# Edit common to all: the research runtime swapped methods on PID's decoder objects at run time (PackedAllRoute put
# packed_atomic in place of _decode_shared_atomic_blocks; box_capture.install bound the capturing read-out); here the
# same functions are called directly, in the same order, with the same arguments.
"""Pass 2 of SFID: PID's unchanged packed box step, one segment per draft, lane states kept for the verifier.

Each draft becomes a segment holding its category and its point; a segment attends only to the cached image prefix of
pass 1 and to itself, so all segments of one call are packed into one sequence and decoded in one forward pass. A segment
returns a box in LA's 0-1000 bins or 'None'. The box probability p_box is read at its first coordinate slot."""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .grounder import base_causal_lm
from .prefix_cache import SharedPrefixCache


# ------------------------------------------------------------------------- PID pixel_pivr_wave.py AddressedCrop (unchanged)
@dataclass(frozen=True)
class AddressedCrop:
    address_id: str
    label: str
    crop: Any
    question: str
    point_normalized: Sequence[float] | None = None


# --------------------------------------------------------------------------------------- PID prompt helpers (unchanged)
def point_to_norm(point: Sequence[float], width: int, height: int) -> tuple[int, int]:
    x = int(round(max(0.0, min(float(width), float(point[0]))) / max(1.0, float(width)) * 1000))
    y = int(round(max(0.0, min(float(height), float(point[1]))) / max(1.0, float(height)) * 1000))
    return max(0, min(1000, x)), max(0, min(1000, y))


def compact_round2_prompt(
    label: str, point: Sequence[float], width: int, height: int
) -> str:
    x, y = point_to_norm(point, width, height)
    return (
        f"Locate the single {label} containing point <box><{x}><{y}></box> "
        "in horizontal box format. Return None if absent."
    )


# --------------------------------------------------------------------------------------------------------- the box step
class BoxStep:
    """PID's packed box step (the configuration of the final PID protocol: global image only, shared prefix cache,
    box-only geometry prefix, fused one-pass execution, full LM head)."""

    def __init__(self, grounder: Any, *, image_token_limit: int = 6000) -> None:
        # PixelPIVRWaveDecoder.__init__ (copy) with visual_context='global_only', prefix_cache_mode='shared',
        # geometry_prefix_mode='box_only'
        self.worker = grounder
        self.model = grounder.model
        self.processor = grounder.processor
        self.tokenizer = grounder.tokenizer
        self.device = grounder.device
        self.dtype = grounder.dtype
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is None or not hasattr(image_processor, "in_token_limit"):
            raise RuntimeError("LocateAnything processor has no in_token_limit")
        image_processor.in_token_limit = int(image_token_limit)
        self.tokenizer.padding_side = "left"
        self.mask_id = int(self.model.token_ids["default_mask_token_id"])
        self.n_future_tokens = 6
        self.visual_context = "global_only"
        self.prefix_cache_mode = "shared"
        self.geometry_prefix_mode = "box_only"
        self.image_start_id = int(
            self.tokenizer.convert_tokens_to_ids(self.processor.image_start_token)
        )
        self.image_end_id = int(
            self.tokenizer.convert_tokens_to_ids(self.processor.image_end_token)
        )
        # FastPIVRGeometryDecoder.__init__ and FusedPIVRGeometryDecoder.__init__ (copy)
        self.compact_head = False
        self._head_rows = None
        self.round2_execution = 'fused_one_pass'
        # box_capture: lanes 1-4 of every block are kept while a capture is open
        self._lanes = None

    # ---- PixelPIVRWaveDecoder._messages (copy, global_only)
    def _messages(self, global_image: Any, branch: AddressedCrop) -> list[dict[str, Any]]:
        images = [{"type": "image", "image": global_image}]
        return [
            {
                "role": "user",
                "content": [*images, {"type": "text", "text": branch.question}],
            }
        ]

    # ---- FastPIVRGeometryDecoder._prepared_global_suffixes (unchanged)
    @torch.no_grad()
    def _prepared_global_suffixes(self, prepared_image, branches):
        if self.visual_context != "global_only" or self.prefix_cache_mode != "shared":
            raise ValueError("Fast suffix tokenization requires shared global-only decoding")
        if prepared_image.model is not self.model or prepared_image.processor is not self.processor:
            raise ValueError("Cannot reuse another model/processor's visual prefix")
        projected = prepared_image.projected_global
        placeholder = ("<image 1>" + self.processor.image_start_token
            + self.processor.image_token * int(projected.shape[0]) + self.processor.image_end_token)
        leading, tails = None, []
        for branch in branches:
            text = self.processor.py_apply_chat_template(self._messages(prepared_image.image, branch),
                tokenize=False, add_generation_prompt=True)
            if text.count("<image-1>") != 1:
                raise RuntimeError("Unexpected global-image placeholder layout")
            head, tail = text.split("<image-1>")
            if leading is not None and leading != head:
                raise RuntimeError("Branch text before the image changed")
            leading = head
            tails.append(tail)
        # </img> is an atomic special token: tokenize its prefix once, then only
        # the short textual suffixes. No 1390-token image prefix per address.
        prefix = self.tokenizer(leading + placeholder, add_special_tokens=True)["input_ids"]
        if prefix != prepared_image.prefix or prefix[-1] != self.image_end_id:
            raise RuntimeError("Round-2 image prefix differs from cached Round 1")
        if self.image_end_id not in self.tokenizer.all_special_ids:
            raise RuntimeError("Suffix-only tokenization requires an atomic image-end boundary")
        suffixes = self.tokenizer(tails, add_special_tokens=False)["input_ids"]
        empty = projected.new_empty((0, int(projected.shape[-1])))
        return (torch.tensor(prefix, dtype=torch.long),
                [torch.tensor(s, dtype=torch.long) for s in suffixes], [empty for _ in branches])

    # ---- PixelPIVRWaveDecoder._prepare_geometry_inputs (copy of the box_only branch)
    def _prepare_geometry_inputs(
        self,
        branches: Sequence[AddressedCrop],
        *,
        input_dtype: torch.dtype,
        attention_dtype: torch.dtype,
        device: torch.device,
        prompt_last_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.geometry_prefix_mode != "box_only":
            raise ValueError("SFID's box step uses the box-only geometry prefix")
        if prompt_last_ids is None or tuple(prompt_last_ids.shape) != (len(branches),):
            raise RuntimeError("Box-only PBD6 requires one prompt-final token per branch")
        geometry_ids = torch.cat(
            (
                prompt_last_ids.to(device=device, dtype=input_dtype).unsqueeze(1),
                torch.full(
                    (len(branches), self.n_future_tokens - 1),
                    self.mask_id,
                    dtype=input_dtype,
                    device=device,
                ),
            ),
            dim=1,
        )
        geometry_attention = torch.ones(
            (len(branches), self.n_future_tokens),
            dtype=attention_dtype,
            device=device,
        )
        return geometry_ids, geometry_attention

    # ---- box_capture._geometry_with_capture (copy): keep lanes 1-4, then PID's read-out with the box probability
    def _geometry_from_hidden(self, hidden, branches, *, allow_none):
        store = self._lanes
        if store is not None:
            if hidden.shape[0] != len(branches) or hidden.shape[1] != 6:
                raise RuntimeError(f'box capture: hidden {tuple(hidden.shape)} for {len(branches)} addresses')
            lanes = hidden[:, 1:5, :].detach()
            if not torch.isfinite(lanes).all():
                bad = [b.address_id for b, h in zip(branches, lanes) if not torch.isfinite(h).all()]
                raise FloatingPointError(f'box capture: non-finite lane states for addresses {bad[:5]}')
            for b, h in zip(branches, lanes):
                if b.address_id in store:
                    raise RuntimeError(f'box capture: address {b.address_id} decoded twice')
                store[b.address_id] = h
        return geometry_from_hidden(self, hidden, branches, allow_none=allow_none)

    @contextlib.contextmanager
    def capture(self):
        """with box_step.capture() as lanes: ... decode_prepared_image(...) ...  -> lanes[address_id] = [4, d]."""
        if self._lanes is not None:
            raise RuntimeError('box capture: a capture is already open')
        self._lanes = {}
        try:
            yield self._lanes
        finally:
            self._lanes = None


# ------------------------------------------------------------------------ research box_step.py (PID read-out + p_box)
def geometry_from_hidden(self, hidden, branches, *, allow_none):
    """Copy of FusedPIVRGeometryDecoder._geometry_from_hidden (PID fast_pivr_geometry.py)."""
    ids = self.model.token_ids
    start, end = ids["coord_start_token_id"], ids["coord_end_token_id"]
    weight = base_causal_lm(self.model.language_model).lm_head.weight
    if self.compact_head:
        if self._head_rows is None:
            self._head_rows = torch.cat((weight[start:end + 1],
                weight[ids["none_token_id"]:ids["none_token_id"] + 1])).detach()
        logits = F.linear(hidden, self._head_rows)
        coordinates = logits[:, 1:5, :-1].float()
        none = logits[:, 1, -1].float()
    else:
        logits = F.linear(hidden, weight)
        coordinates = logits[:, 1:5, start:end + 1].float()
        none = logits[:, 1, ids["none_token_id"]].float()
    return decode_coordinates(self, coordinates, none, branches, allow_none=allow_none)


def decode_coordinates(self, coordinates, none, branches, *, allow_none):
    """Copy of FusedPIVRGeometryDecoder._decode_coordinates with one addition: each result also carries
    p_box = sigmoid(logsumexp(coordinate logits at lane 1) - None logit), the two-way ratio of coordinate mass to 'None'.
    The box decision itself is unchanged: empty when the None logit >= the best coordinate logit."""
    ids = self.model.token_ids
    values, indices = torch.topk(coordinates, k=5, dim=-1)
    coords = torch.round((indices.float() * values.softmax(dim=-1)).sum(dim=-1)).long().clamp(0, 1000)
    x = torch.sort(coords[:, (0, 2)], dim=-1).values
    y = torch.sort(coords[:, (1, 3)], dim=-1).values
    coords = torch.stack((x[:, 0], y[:, 0], x[:, 1], y[:, 1]), dim=-1)
    empty = none >= values[:, 0, 0] if allow_none else torch.zeros(len(branches), device=coords.device, dtype=torch.bool)
    p_box = torch.sigmoid(torch.logsumexp(coordinates[:, 0, :], dim=-1) - none)
    packed = torch.cat((empty.long().unsqueeze(-1), coords), dim=-1).cpu().tolist()
    p_box = p_box.cpu().tolist()
    results = []
    for branch, (is_empty, *xyxy), pb in zip(branches, packed, p_box):
        tokens = ([ids["box_start_token_id"], ids["none_token_id"], ids["box_end_token_id"]]
                  if is_empty else [ids["box_start_token_id"],
                      *(ids["coord_start_token_id"] + v for v in xyxy), ids["box_end_token_id"]])
        block = self.tokenizer.decode(tokens, skip_special_tokens=False)
        results.append(dict(address_id=branch.address_id, label=branch.label,
            block_type="empty_box" if is_empty else "coord_box", block_tokens=tokens,
            answer=f"<ref>{branch.label}</ref>{block}", p_box=pb))
    return results


# ------------------------------------------------------------------------ PID refwave_packed_geometry.py (unchanged)
def packed_inputs(suffix_rows, geometry_ids, prefix_length, dtype, *, causal_attn=False):
    """Pack unpadded prompts/PBD6 blocks; reset RoPE positions for every branch."""
    count = len(suffix_rows)
    if not count or geometry_ids.shape != (count, 6):
        raise ValueError('Expected nonempty prompts and exactly six geometry inputs per branch')
    if any(row.ndim != 1 or not row.numel() for row in suffix_rows):
        raise ValueError('Prompts must be nonempty unpadded token rows')
    device = geometry_ids.device
    lengths = [int(row.numel()) + 6 for row in suffix_rows]
    total = sum(lengths)
    mask = torch.zeros((1, 1, total, prefix_length + total), device=device, dtype=dtype)
    mask[:, :, :, :prefix_length] = 1
    rows, positions, indices = [], [], []
    offset = 0
    for row, geometry, length in zip(suffix_rows, geometry_ids, lengths):
        row = row.to(device=device, dtype=geometry_ids.dtype)
        prompt_length = length - 6
        if not torch.equal(row[-1], geometry[0]):
            raise ValueError('PBD6 must repeat the final prompt token')
        rows.append(torch.cat((row, geometry)))
        pos = torch.arange(prefix_length, prefix_length + length, device=device)
        pos[-6:] -= 1
        positions.append(pos)
        local = torch.ones((length, length), device=device, dtype=dtype).tril_()
        if not causal_attn:
            local[-6:, -6:] = 1
        local[-6:, -7] = 0
        mask[0, 0, offset:offset+length, prefix_length+offset:prefix_length+offset+length] = local
        indices.append(torch.arange(offset+prompt_length, offset+length, device=device))
        offset += length
    return (torch.cat(rows)[None], mask, torch.cat(positions)[None], torch.stack(indices))


def packed_hidden(decoder, prefix_ids, suffix_rows, branch_visuals, prefix_key_values, branches):
    """One native Qwen forward, batch size one, all independent segments packed."""
    if len(branches) != len(suffix_rows) or len(branches) != len(branch_visuals):
        raise ValueError('Inconsistent packed branch inputs')
    if not branches:
        raise ValueError('Empty addresses should bypass the decoder')
    if decoder.round2_execution != 'fused_one_pass':
        raise ValueError('Packed mode requires fused one-pass PBD')
    if any(value.numel() for value in branch_visuals):
        raise ValueError('This diagnostic preserves global-only RefWave')
    causal = base_causal_lm(decoder.model.language_model)
    if causal.model.training or causal.model._attn_implementation != 'sdpa':
        raise ValueError('Packed reference requires evaluation-mode native LA SDPA')
    if causal.model.block_size != 6 or causal.model.text_mask_token_id != decoder.mask_id:
        raise ValueError('Unexpected native geometry contract')
    device = torch.device(decoder.device)
    suffix_rows = [row.to(device) for row in suffix_rows]
    if any(row.eq(int(decoder.model.image_token_index)).any() for row in suffix_rows):
        raise ValueError('Global visual tokens must already be in the shared prefix')
    geometry, attention = decoder._prepare_geometry_inputs(branches,
        input_dtype=suffix_rows[0].dtype, attention_dtype=torch.long, device=device,
        prompt_last_ids=torch.stack([row[-1] for row in suffix_rows]))
    if not attention.bool().all():
        raise ValueError('Unexpected padded geometry block')
    ids, mask, positions, indices = packed_inputs(suffix_rows, geometry,
        int(prefix_ids.numel()), causal.model.get_input_embeddings().weight.dtype,
        causal_attn=causal.model.causal_attn)
    outputs = causal.model(input_ids=ids, visual_features=None, image_token_index=None,
        attention_mask=mask, position_ids=positions,
        past_key_values=SharedPrefixCache(prefix_key_values), use_cache=True,
        output_attentions=False, output_hidden_states=False, return_dict=True)
    return outputs.last_hidden_state[0, indices, :]


def packed_atomic(decoder, prefix_ids, suffix_rows, branch_visuals, prefix_key_values,
                  branches, *, temperature, top_p, repetition_penalty, allow_none):
    del temperature, top_p, repetition_penalty
    if not branches:
        return []
    hidden = packed_hidden(decoder, prefix_ids, suffix_rows, branch_visuals, prefix_key_values, branches)
    return decoder._geometry_from_hidden(hidden, branches, allow_none=allow_none)


# ------------------------------------------------- PID decode_all_addresses with the checks of PackedAllRoute (copy)
def decode_prepared_image(decoder, prepared, branches):
    """All addresses of one call in one packed forward of the language model; no width cap, truncation or out-of-memory
    fallback. Returns (results, stats). Raises when the number of outputs or of language-model forwards differs from
    one call per non-empty address list."""
    if decoder.round2_execution != 'fused_one_pass':
        raise ValueError('All-address execution requires fused_one_pass')
    if decoder.visual_context != 'global_only' or decoder.prefix_cache_mode != 'shared':
        raise ValueError('All-address execution requires the existing shared global-only prefix')
    if prepared.model is not decoder.model or prepared.processor is not decoder.processor:
        raise ValueError('Prepared prefix belongs to another model or processor')
    device = torch.device(decoder.device)
    cuda = device.type == 'cuda'
    calls = []
    qwen = base_causal_lm(decoder.model.language_model).model
    handle = qwen.register_forward_hook(lambda *args: calls.append(1))
    try:
        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        if branches:
            prefix, suffixes, visuals = decoder._prepared_global_suffixes(prepared, branches)
            prepared_at = time.perf_counter()
            with torch.no_grad():
                outputs = packed_atomic(decoder, prefix, suffixes, visuals, prepared.key_values, branches,
                                        temperature=0.0, top_p=1.0, repetition_penalty=1.0, allow_none=True)
            if len(outputs) != len(branches):
                raise ValueError('All-address decoder lost an instance')
        else:
            outputs, prepared_at = [], time.perf_counter()
        if cuda:
            torch.cuda.synchronize(device)
        ended = time.perf_counter()
    finally:
        handle.remove()
    expected = int(bool(branches))
    if len(outputs) != len(branches) or len(calls) != expected:
        raise RuntimeError(f'packed box step: {len(outputs)} outputs for {len(branches)} addresses and {len(calls)} '
                           f'language-model forwards (expected {expected})')
    return outputs, dict(addresses=len(branches), qwen_forwards=len(calls), preparation_seconds=prepared_at - started,
                         model_seconds=ended - prepared_at)
