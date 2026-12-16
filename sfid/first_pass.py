# SFID release. Pass 1: the grounder reads the image once and decides, for every requested category, its first answer
# slot. Copied, with the edits listed, from:
#   - the SFID research repository, eval/ola/backbone.py @ 5acbd48 (first_step; edits: imports point at the release
#     copies below; the docstring no longer cites internal notes; one error message drops the research name). first_step is itself a copy, with hidden states kept,
#     of ClassAddressedPointWaveDecoder._prepare_rows and _encode_prefix (class_wave.py) and of the first parallel block of
#     CachedHybridClassWaveDecoder._decode_wave (hybrid_class_wave.py);
#   - mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0), paper_evaluation/Final-Controls-Eval/workspace/Pixel-PIVR/src/pixel_pivr/
#       class_wave.py        ClassPointBranch, PreparedClassImage, _BranchState, _left_pad_rows (unchanged);
#                            ClassAddressedPointWaveDecoder.__init__, _message, _split_rows -> PointPrefix (edit: only the
#                            attributes first_step reads are set; the sampling helpers PID's own decoding fetches from the
#                            model module are not, because SFID samples nothing)
#       hybrid_class_wave.py _HybridState (unchanged)
#       fast_class_wave.py   pack_suffix_views, unpack_suffix_views (unchanged; the paper's point decoder,
#                            FastCachedHybridClassWaveDecoder with cache_views=True, packs and unpacks with them)
#       decoder.py           image_patch_lengths (unchanged)
"""Pass 1 of SFID: PID's own first answer block for every requested category on one shared image prefix.

One image and a list of category specs -> the 14-px patch features, the image-token states at chosen LLM layers, and each
category row's state and presence log-odds at the first-block decision slot (lane 1 of PID's first parallel point
block). Nothing is sampled."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .grounder import base_causal_lm
from .prefix_cache import SharedPrefixCache, legacy_key_values

LAYERS = (9, 18, 27, 36)
POINT_QUESTION = 'Point to all instances that match the following categories: {}.'   # PID's address-step prompt


# ------------------------------------------------------------------------------- PID class_wave.py (unchanged parts)
@dataclass(frozen=True)
class ClassPointBranch:
    """One query-owned point-discovery branch."""

    label: str
    question: str
    seed: int


@dataclass(frozen=True)
class PreparedClassImage:
    """Image-only KV plus tokenized R1 prompts, scoped to one image/model call."""

    model: Any
    processor: Any
    image: Any
    branches: tuple[ClassPointBranch, ...]
    rows: list[list[int]]
    prefix: list[int]
    suffixes: list[list[int]]
    projected_global: torch.Tensor
    key_values: tuple[tuple[torch.Tensor, torch.Tensor], ...]


@dataclass
class _BranchState:
    branch: ClassPointBranch
    full_prompt_ids: list[int]
    suffix_ids: list[int]
    answer_ids: list[int]
    pending_ids: list[int]
    finished: bool = False
    fallback_reason: str | None = None
    forward_steps: int = 0


def _left_pad_rows(
    rows: Sequence[Sequence[int]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if not rows or any(not row for row in rows):
        raise ValueError("Every class branch must have a non-empty suffix")
    maximum = max(len(row) for row in rows)
    ids = torch.full(
        (len(rows), maximum), int(pad_id), dtype=torch.long, device=device
    )
    mask = torch.zeros((len(rows), maximum), dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        values = torch.as_tensor(row, dtype=torch.long, device=device)
        ids[index, -len(row) :] = values
        mask[index, -len(row) :] = 1
    return ids, mask


# ------------------------------------------------------------------------ PID hybrid_class_wave.py (unchanged part)
@dataclass
class _HybridState(_BranchState):
    use_mtp: bool = True
    ar_transitions: int = 0
    suffix_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...] = ()


# -------------------------------------------------------------------------- PID fast_class_wave.py (unchanged parts)
def pack_suffix_views(prefix, states):
    lengths = [int(s.suffix_kv[0][0].shape[-2]) for s in states]
    width = max(lengths)
    cache = SharedPrefixCache(prefix)
    for layer_index, layer in enumerate(cache.layers):
        for lane, name in enumerate(("suffix_keys", "suffix_values")):
            rows = [s.suffix_kv[layer_index][lane] for s in states]
            # F.pad(..., 0) still allocates. Aligned histories need no padding.
            rows = [r if n == width else F.pad(r, (0, 0, width - n, 0))
                    for r, n in zip(rows, lengths)]
            setattr(layer, name, torch.cat(rows))
    device = prefix[0][0].device
    mask = torch.arange(width, device=device).unsqueeze(0) >= (
        width - torch.tensor(lengths, device=device).unsqueeze(1))
    return cache, mask.long(), lengths


def unpack_suffix_views(cache, states, lengths, width, pending_lengths, pending_width=0):
    for index, (state, length, pending) in enumerate(zip(states, lengths, pending_lengths)):
        start = width - length
        rows = []
        for layer in cache.layers:
            pair = []
            for storage in (layer.suffix_keys, layer.suffix_values):
                if not pending or pending == pending_width:
                    # The parent is immutable after this call. Exclude speculative
                    # PBD lanes, retain only the accepted history as a view.
                    value = storage[index:index + 1, :, start:width + pending, :]
                else:
                    value = torch.cat((storage[index:index + 1, :, start:width, :],
                        storage[index:index + 1, :, width + pending_width - pending:
                                width + pending_width, :]), dim=-2)
                pair.append(value)
            rows.append(tuple(pair))
        state.suffix_kv = tuple(rows)


# ---------------------------------------------------------------------------------- PID decoder.py (unchanged part)
def image_patch_lengths(image_grid_hws: Any) -> list[int]:
    grid = torch.as_tensor(image_grid_hws, dtype=torch.long)
    if grid.ndim != 2 or grid.shape[1] not in (2, 3):
        raise ValueError(f"Unexpected image_grid_hws shape: {tuple(grid.shape)}")
    return [int(row.prod().item()) for row in grid]


# ------------------------------------------------------------------- PID ClassAddressedPointWaveDecoder (the parts used)
class PointPrefix:
    """The parts of PID's point decoder (FastCachedHybridClassWaveDecoder) that pass 1 reads: tokenizer, processor,
    special token ids, the visual-prefix split and the suffix-cache packing."""

    def __init__(self, grounder: Any, *, image_token_limit: int = 6000, n_future_tokens: int = 6) -> None:
        # ClassAddressedPointWaveDecoder.__init__ (copy of the attributes first_step reads)
        self.worker = grounder
        self.model = grounder.model
        self.processor = grounder.processor
        self.tokenizer = grounder.tokenizer
        self.device = torch.device(grounder.device)
        self.dtype = grounder.dtype
        self.n_future_tokens = int(n_future_tokens)
        if self.n_future_tokens != 6:
            raise ValueError(
                "LocateAnything point discovery requires its native PBD6 window"
            )
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is None or not hasattr(image_processor, "in_token_limit"):
            raise RuntimeError("LocateAnything processor has no in_token_limit")
        image_processor.in_token_limit = int(image_token_limit)
        self.image_token_id = int(self.model.image_token_index)
        self.image_end_id = int(
            self.tokenizer.convert_tokens_to_ids(self.processor.image_end_token)
        )
        self.pad_id = int(
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.mask_id = int(self.model.token_ids["default_mask_token_id"])

    def _message(self, image: Any, question: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

    def _split_rows(
        self, rows: Sequence[Sequence[int]], projected_global: torch.Tensor
    ) -> tuple[list[int], list[list[int]]]:
        # The persistent cache is the *visual* prefix, not an arbitrary textual
        # longest-common prefix: the boundary is pinned immediately after the global image.
        first_row = [int(value) for value in rows[0]]
        image_positions = [
            index
            for index, value in enumerate(first_row)
            if int(value) == self.image_token_id
        ]
        if len(image_positions) != int(projected_global.shape[0]):
            raise RuntimeError("Class prompt does not contain the full visual grid")
        split = image_positions[-1] + 2
        if (
            not image_positions
            or split > len(first_row)
            or int(first_row[image_positions[-1] + 1]) != self.image_end_id
        ):
            raise RuntimeError(
                "Class prompt does not contain a valid global image boundary"
            )
        prefix = first_row[:split]
        suffixes: list[list[int]] = []
        for row in rows:
            normalized = [int(value) for value in row]
            if normalized[:split] != prefix:
                raise RuntimeError(
                    "Class branches do not share an identical image-bearing prefix"
                )
            suffixes.append(normalized[split:])
        if any(not suffix for suffix in suffixes):
            raise RuntimeError("Class-wave suffix is empty")
        return prefix, suffixes

    # FastCachedHybridClassWaveDecoder with cache_views=True
    def _pack_cache(self, prefix, states):
        return pack_suffix_views(prefix, states)

    def _unpack_cache(self, *args):
        return unpack_suffix_views(*args)


# ------------------------------------------------------------------------------------------ research backbone.first_step
@torch.no_grad()
def first_step(decoder, image, specs, layers=LAYERS, keep_prepared=False):
    """keep_prepared: also return the PreparedClassImage of this image (built from the same rows, prefix, suffixes,
    projected features and prefix KV), so that PID's box step reuses the prefix of pass 1. The prefix KV is never
    written in place: SharedPrefixCache appends suffix entries with torch.cat."""
    if not specs:
        raise ValueError('first_step needs at least one category')
    branches = [ClassPointBranch(s['canonical'], POINT_QUESTION.format(s['prompt']), 0) for s in specs]
    # ---- _prepare_rows (copy), keeping the merged ViT features
    first_message = decoder._message(image, branches[0].question)
    first_text = decoder.processor.py_apply_chat_template(first_message, tokenize=False, add_generation_prompt=True)
    images, videos = decoder.processor.process_vision_info(first_message)
    first = decoder.processor(text=[first_text], images=images, videos=videos, return_tensors='pt')
    lengths = image_patch_lengths(first['image_grid_hws'])
    if len(lengths) != 1:
        raise RuntimeError('first_step expects exactly one image')
    first_ids = [int(v) for v in first['input_ids'][0].tolist()]
    visual_count = first_ids.count(decoder.image_token_id)
    if visual_count != int(lengths[0]) // 4:
        raise RuntimeError(f'Image placeholder mismatch: {visual_count} != {int(lengths[0]) // 4}')
    placeholder = ('<image 1>' + decoder.processor.image_start_token + decoder.processor.image_token * visual_count
                   + decoder.processor.image_end_token)
    rows = []
    for branch in branches:
        text = decoder.processor.py_apply_chat_template(decoder._message(image, branch.question), tokenize=False,
                                                        add_generation_prompt=True)
        if text.count('<image-1>') != 1:
            raise RuntimeError('Unexpected LocateAnything image placeholder layout')
        ids = decoder.tokenizer(text.replace('<image-1>', placeholder), add_special_tokens=True)['input_ids']
        rows.append([int(v) for v in ids])
    if rows[0] != first_ids:
        raise RuntimeError('Synthetic class-wave tokenization differs from the official processor')
    pixels = first['pixel_values'].to(device=decoder.device, dtype=decoder.dtype)
    grids = torch.as_tensor(first['image_grid_hws'], dtype=torch.int32, device=decoder.device)
    features = decoder.model.extract_feature(pixels, grids)
    if len(features) != 1:
        raise RuntimeError('MoonViT returned an unexpected image count')
    merged = features[0]                                   # [n_tokens, 4 * 1152], see address_head.unmerge_patches
    projected = decoder.model.mlp1(merged)
    gh, gw = (int(v) for v in grids[0].tolist())
    # ---- _split_rows (unchanged method) and _encode_prefix (copy) with hidden states
    prefix, suffixes = decoder._split_rows(rows, projected)
    causal = base_causal_lm(decoder.model.language_model)
    ids = torch.as_tensor(prefix, dtype=torch.long, device=decoder.device).unsqueeze(0)
    out = causal.model(input_ids=ids, visual_features=projected, image_token_index=decoder.image_token_id,
                       attention_mask=torch.ones_like(ids), position_ids=torch.arange(len(prefix), device=decoder.device).unsqueeze(0),
                       past_key_values=None, use_cache=True, output_attentions=False, output_hidden_states=True, return_dict=True)
    prefix_kv = legacy_key_values(out.past_key_values)
    img_pos = torch.tensor([i for i, t in enumerate(prefix) if t == decoder.image_token_id], device=decoder.device)
    if len(img_pos) != merged.shape[0]:
        raise RuntimeError(f'{len(img_pos)} image positions for {merged.shape[0]} merged tokens')
    img_states = torch.stack([out.hidden_states[l][0, img_pos] for l in layers])      # [L, n_tokens, d]
    del out
    # ---- _decode_wave (copy): suffix prefill, then the first parallel block with hidden states
    states = [_HybridState(b, list(full), list(sfx), [], []) for b, full, sfx in zip(branches, rows, suffixes)]
    suffix_ids, suffix_mask = _left_pad_rows(suffixes, decoder.pad_id, decoder.device)
    prefix_mask = torch.ones((len(states), len(prefix)), device=decoder.device, dtype=torch.long)
    full_mask = torch.cat((prefix_mask, suffix_mask), dim=1)
    positions = (full_mask.cumsum(-1) - 1).masked_fill(full_mask == 0, 1)
    cache = SharedPrefixCache(prefix_kv)
    outputs = causal.model(input_ids=suffix_ids, visual_features=None, image_token_index=None, attention_mask=full_mask,
                           position_ids=positions[:, -suffix_ids.shape[1]:], past_key_values=cache, use_cache=True,
                           output_attentions=False, output_hidden_states=False, return_dict=True)
    decoder._unpack_cache(cache, states, [len(s) for s in suffixes], suffix_ids.shape[1], [0] * len(states))
    del cache, outputs
    cache, past_suffix_mask, lens = decoder._pack_cache(prefix_kv, states)
    block = torch.full((len(states), 6), decoder.mask_id, device=decoder.device, dtype=torch.long)
    block[:, 0] = torch.tensor([s.suffix_ids[-1] for s in states], device=decoder.device)
    mask = torch.cat((torch.ones((len(states), len(prefix)), device=decoder.device, dtype=torch.long), past_suffix_mask,
                      torch.ones_like(block)), dim=1)
    pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
    pos[:, -6:] -= 1
    outputs = causal.model(input_ids=block, visual_features=None, image_token_index=None, attention_mask=mask,
                           position_ids=pos[:, -6:], past_key_values=cache, use_cache=True, output_attentions=False,
                           output_hidden_states=True, return_dict=True)
    logits = F.linear(outputs.last_hidden_state[:, -6:], causal.lm_head.weight)
    q = torch.stack([outputs.hidden_states[l][:, -5] for l in layers], dim=1)          # lane 1: [n, L, d]
    tok = decoder.model.token_ids
    lane1 = torch.softmax(logits[:, 1].float(), dim=-1)
    coord_mass = lane1[:, tok['coord_start_token_id']:tok['coord_end_token_id'] + 1].sum(-1)
    none_mass = lane1[:, tok['none_token_id']]
    presence = torch.log(coord_mass.clamp_min(1e-12)) - torch.log(none_mass.clamp_min(1e-12))
    del cache, outputs
    out = dict(merged=merged, grid=(gh, gw), img_states=img_states, q=q, presence=presence,
               coord_mass=coord_mass, none_mass=none_mass, labels=[s['canonical'] for s in specs])
    if keep_prepared:
        out['prepared'] = PreparedClassImage(decoder.model, decoder.processor, image, tuple(branches), rows, prefix,
                                             suffixes, projected, prefix_kv)
    return out
