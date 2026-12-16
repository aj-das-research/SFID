# SFID release. The SFID pipeline on one image. Copied, with the edits listed, from the SFID research repository:
#   eval/ola3/runtime.py @ cdc8208      OLA3Runtime.__init__ and infer -> SFID.__init__ and SFID._candidates
#   eval/la_rex_dev/models.py @ 14e9112 Backend.ola4_infer (refiner and selection) and Backend.ola3_infer (selection
#                                       without the refiner) -> SFID.detect
# Edits:
#   - the three trained parts come from the released safetensors (sfid.weights) instead of research training states;
#     the research checks of the drafter's file hash, the training range of draft thresholds and the draft cap read the
#     same values from sfid_heads.json;
#   - the protocol's draft threshold, presence weighting and selection cell come from configs/sfid.json;
#   - the grounder is PID's public export (sfid.grounder) and the box step is called directly (sfid.box_step);
#   - the answer of a corrected box is written by sfid.selection.answer, which writes the same string as
#     OLA3Runtime.answer (the research checked this on all 275,309 candidates of the final runs);
#   - refine=False is an explicit choice of the caller: it applies the selection the paper reports for SFID without the
#     refiner (the many-to-one confidence and its own cell), never as a silent substitute for the refiner.
"""SFID: Space-Factorized Instance Decoding on a frozen grounder.

  pass 1    the grounder reads the image once and decides, for every requested category, its first answer slot;
  drafts    the address head drafts object centres for every 14-px square (at most M of them, the best by score);
  pass 2    the grounder's own box step boxes every draft, all drafts packed in one sequence (calls of at most 256);
  verify    the set verifier rescores the candidates of the image as a set and corrects their boxes;
  refine    the pixel refiner tightens boxes shorter than 128 px from a full-resolution crop and scores every box;
  select    candidates by score, dropping one that a kept box of its category covers; the rest above tau_final.

    from sfid import SFID
    model = SFID.from_pretrained('<folder with the released heads>')
    out = model.detect(image, ['small vehicle', 'ship'], protocol='annotated', dataset='DOTAv2')
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch

from . import address_head as C
from . import selection as SP
from .box_step import AddressedCrop, BoxStep, compact_round2_prompt, decode_prepared_image, point_to_norm
from .config import load_config, protocol_settings
from .decode import decode_marks
from .first_pass import LAYERS, PointPrefix, first_step
from .grounder import load_grounder
from .box_parser import la_native
from .weights import load_heads


def _log(msg: str) -> None:
    print(f'[sfid {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def category_specs(categories: Sequence[Any]) -> list[dict]:
    """Requested categories as the grounder's prompts need them: a name (used as label and as prompt) or a dict with
    'canonical' (the label) and 'prompt' (the text in the request). The benchmarks' requests use the dict form: some
    categories are requested with a prompt that differs from their label (DIOR's 'storagetank' as 'storage tank'), and
    the refiner's vocabulary is keyed by the label. Duplicates raise."""
    specs = []
    for c in categories:
        if isinstance(c, str):
            specs.append(dict(canonical=c, prompt=c))
        elif isinstance(c, dict) and isinstance(c.get('canonical'), str) and isinstance(c.get('prompt'), str):
            specs.append(dict(c))
        else:
            raise TypeError(f"a category is a name or a dict with 'canonical' and 'prompt' strings, got {c!r}")
    if not specs:
        raise ValueError('detect needs at least one category')
    names = [s['canonical'] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f'categories repeat: {names}')
    return specs


class SFID:
    """The frozen grounder, the address head, the set verifier and the pixel refiner on one device."""

    def __init__(self, grounder, heads, cfg: dict):
        if tuple(cfg['first_pass']['layers']) != LAYERS:
            raise ValueError(f"config layers {cfg['first_pass']['layers']} differ from pass 1's {LAYERS}")
        if tuple(heads.meta['address_head']['layers']) != LAYERS:
            raise ValueError(f"the address head was trained on layers {heads.meta['address_head']['layers']}, not {LAYERS}")
        self.grounder, self.heads, self.cfg = grounder, heads, cfg
        limit = int(cfg['grounder']['image_token_limit'])
        # the research Backend built PID's point decoder, then its box decoder (pid_packed_protocol.make_decoders)
        self.point = PointPrefix(grounder, image_token_limit=limit)
        self.box = BoxStep(grounder, image_token_limit=limit)
        self.head, self.second, self.pixref = heads.address_head, heads.verifier, heads.refiner
        # the verifier was trained on candidate sets drawn at draft thresholds of tau_choices, capped at max_marks
        self.max_marks = int(heads.meta['verifier']['max_marks'])
        if self.max_marks != int(cfg['drafts']['max_drafts']):
            raise ValueError(f"config caps drafts at {cfg['drafts']['max_drafts']}, the verifier was trained with "
                             f"at most {self.max_marks}")
        for p in cfg['protocols']:
            tau = float(cfg['protocols'][p]['tau_draft'])
            if tau < min(heads.meta['verifier']['tau_choices']) - 1e-12:
                raise ValueError(f"protocol {p}: draft threshold {tau} is below the verifier's training range "
                                 f"{heads.meta['verifier']['tau_choices']}")
        self.box_chunk = int(cfg['box_step']['max_drafts_per_call'])
        self.platt = (float(cfg['drafts']['platt']['a']), float(cfg['drafts']['platt']['b']))
        self.device = torch.device(grounder.device)

    @classmethod
    def from_pretrained(cls, weights: str | Path, *, grounder: str | Path | None = None,
                        config: str | Path | None = None, device: str = 'cuda',
                        verify_grounder_weights: bool = False) -> 'SFID':
        """weights: a folder written by scripts/export_weights.py (address_head, verifier and refiner safetensors and
        sfid_heads.json). grounder: a local folder of PID's public export; None downloads the configured revision from
        Hugging Face. config: configs/sfid.json by default."""
        cfg = load_config(config)
        g = load_grounder(cfg['grounder'], source=grounder, device=device, verify_weights=verify_grounder_weights)
        heads = load_heads(weights, device)
        _log(f"SFID ready: config {cfg['_path']}, grounder {g.source}, heads {heads.folder}")
        return cls(g, heads, cfg)

    # ------------------------------------------------------------------------- OLA3Runtime.infer (copy, as listed)
    @torch.no_grad()
    def _candidates(self, image, specs, tau_draft, presence_weighting, uid=None):
        """Passes 1 and 2 and the verifier on one image: the candidates with the verifier's confidences and corrected
        boxes, the presence log-odds of every category, and counts and times."""
        W, H = image.size
        t0 = time.perf_counter()
        out = first_step(self.point, image, specs, keep_prepared=True)
        gh, gw = out['grid']
        tw, th = C.input_size(W, H)
        if (gh, gw) != (th // C.PATCH, tw // C.PATCH):
            raise RuntimeError(f"{uid}: model grid {(gh, gw)} vs input size {(tw, th)}")
        vit_sq = C.unmerge_patches(out['merged'].float(), gh, gw).reshape(gh * gw, -1)
        img_states = out['img_states'].float()
        q = out['q'].float().reshape(len(specs), -1)
        f = self.head.squares(vit_sq[None], img_states.permute(1, 0, 2).reshape(1, img_states.shape[1], -1), gh, gw)
        occ, cnt, off = self.head(f.expand(len(specs), -1, -1), q, gh, gw)
        z = out['presence'].float()
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"{uid}: non-finite presence log-odds")
        factor = torch.sigmoid(self.platt[0] * z + self.platt[1]) if presence_weighting else torch.ones_like(z)
        marks = []
        for i, s in enumerate(specs):
            # a draft score >= tau_draft needs m >= tau_draft (the factor is <= 1), so decoding at tau_draft loses none
            for mx, my, ms, slot in decode_marks(occ[i], cnt[i], off[i], gh, gw, tau_draft, (tw / W, th / H)).tolist():
                ds = ms * float(factor[i])
                if ds >= tau_draft:
                    marks.append(dict(row=i, label=s['canonical'], point=(mx, my), mark=ms, slot=int(slot), draft=ds))
        n_drafts = len(marks)
        marks = sorted(marks, key=lambda mk: -mk['draft'])[:self.max_marks]   # the verifier's training cap M
        t_draft = time.perf_counter()
        addresses = [AddressedCrop(str(k), mk['label'], None, compact_round2_prompt(mk['label'], mk['point'], W, H),
                                   point_normalized=point_to_norm(mk['point'], W, H)) for k, mk in enumerate(marks)]
        results, r2 = [], []
        with self.box.capture() as lanes:
            for s0 in range(0, len(addresses), self.box_chunk):
                part, st2 = decode_prepared_image(self.box, out['prepared'], addresses[s0:s0 + self.box_chunk])
                results.extend(part)
                r2.append(st2)
            lanes = dict(lanes)
        by_id = {res['address_id']: res for res in results}
        if len(results) != len(marks) or set(by_id) != {str(k) for k in range(len(marks))} or set(lanes) != set(by_id):
            raise RuntimeError(f"{uid}: {len(results)} box answers / {len(lanes)} lane states for {len(marks)} marks")
        kept, empty, invalid = [], 0, 0
        for k, mk in enumerate(marks):
            res = by_id[str(k)]
            if not math.isfinite(res['p_box']):
                raise FloatingPointError(f"{uid} {mk['label']}: non-finite box probability")
            if res['block_type'] == 'empty_box':
                empty += 1
                continue
            preds, _ = la_native(res['answer'], specs, (W, H), 'boxes', mk['label'])
            boxes = [p for p in preds if 'hbox' in p]
            if len(boxes) != 1:
                invalid += 1
                continue
            kept.append((k, mk, boxes[0]['hbox'], float(res['p_box'])))
        t_box = time.perf_counter()
        cands = []
        if kept:
            # one call of the set verifier on the image's whole candidate set; inputs in training order: lane states,
            # decision states, patch maps, boxes, input scale, image size, mark points, mark scores, box probabilities,
            # presence log-odds, slots, category rows
            dev = vit_sq.device
            t = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)
            rows_i = torch.tensor([mk['row'] for _, mk, _, _ in kept], device=dev)
            vit_map, llm_map = self.second.maps(vit_sq, img_states, gh, gw)
            res = self.second(torch.stack([lanes[str(k)] for k, _, _, _ in kept]).float(), q[rows_i], vit_map, llm_map,
                              t([b for _, _, b, _ in kept]), (tw / W, th / H), W, H,
                              t([list(mk['point']) for _, mk, _, _ in kept]), t([mk['mark'] for _, mk, _, _ in kept]),
                              t([pb for _, _, _, pb in kept]), z[rows_i], t([float(mk['slot']) for _, mk, _, _ in kept]),
                              rows_i)
            c_o2o = torch.sigmoid(res['logit']).tolist()
            c_o2m = torch.sigmoid(res['logit_o2m']).tolist()
            fin = res['refined'].tolist()
            if not all(math.isfinite(v) for v in c_o2o + c_o2m):
                raise FloatingPointError(f"{uid}: non-finite verifier confidence")
            for j, (k, mk, box, pb) in enumerate(kept):
                cands.append(dict(label=mk['label'], point=list(mk['point']), slot=mk['slot'], mark=mk['mark'],
                                  draft=mk['draft'], p_box=pb, presence=float(z[mk['row']]), score_1a=mk['draft'] * pb,
                                  conf=c_o2o[j], conf_o2m=c_o2m[j], pid_box=box, box=fin[j],
                                  answer=SP.answer(mk['label'], fin[j], W, H)))
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
        t_end = time.perf_counter()
        return dict(candidates=cands,
                    presence={s['canonical']: float(z[i]) for i, s in enumerate(specs)},
                    stats=dict(drafts=n_drafts, marks=len(marks), empty_boxes=empty, invalid_boxes=invalid,
                               box_calls=len(r2), rows=len(specs), grid=[gh, gw], seconds_to_drafts=t_draft - t0,
                               seconds_box_pass=t_box - t_draft, seconds_verifier=t_end - t_box))

    # ------------------------------------------------------------- Backend.ola4_infer / ola3_infer (copy, as listed)
    @torch.inference_mode()
    def detect(self, image, categories, *, protocol: str, dataset: str | None = None, refine: bool = True,
               uid: str | None = None) -> dict:
        """Detect every object of the requested categories in one RGB image.

        image: a PIL RGB image (or a path, opened and converted to RGB as the paper's harness did).
        categories: names (each used as label and prompt), or dicts with 'canonical' (label) and 'prompt' (request
            text), as the benchmarks' test records hold them.
        protocol: 'annotated' (the request names the categories present) or 'all' (every category of a vocabulary).
        dataset: the refiner's vocabulary key ('DIOR' or 'DOTAv2' for the released refiner); required when refine=True.
        refine: False decodes without the pixel refiner, with the selection the paper reports for that variant.
        Returns predictions (the list the paper's scorer reads: {'label', 'hbox'} in pixels, or invalid-geometry
        entries), detections (label, box, score, refined, in decreasing score), candidates, presence and stats."""
        from PIL import Image
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                image = im.convert('RGB')
        if not isinstance(image, Image.Image) or image.mode != 'RGB':
            raise ValueError(f'detect needs a PIL RGB image (got {type(image).__name__}, mode '
                             f'{getattr(image, "mode", None)}); convert it with .convert("RGB")')
        if refine and dataset is None:
            raise ValueError("the pixel refiner needs dataset= (its vocabulary is keyed by dataset and category); "
                             "pass refine=False to decode without it")
        specs = category_specs(categories)
        settings = protocol_settings(self.cfg, protocol, refine)
        W, H = image.size
        res = self._candidates(image, specs, float(settings['tau_draft']), bool(settings['presence_weighting']), uid)
        t0 = time.perf_counter()
        if refine:
            box_ref, p_ref = SP.refine(self.pixref, self.heads.vocabulary, dataset,
                                       SP.image_tensor(image, self.device), res['candidates'])
            its = SP.items(res['candidates'], box_ref, p_ref, W, H, float(self.cfg['refiner']['weight']),
                           float(self.cfg['refiner']['gate_px']))
        else:
            # Backend.ola3_infer: the many-to-one confidence ranks the corrected boxes, whose answers are output
            box_ref = p_ref = None
            its = [dict(label=c['label'], box=list(c['box']), score=c['conf_o2m'], refined=False, p_ref=None,
                        answer=c['answer'], pred=None) for c in res['candidates']]
        out = SP.select(its, settings['theta'], settings['kappa'], float(settings['tau_final']))
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_sel = time.perf_counter() - t0
        preds, detections, invalid = [], [], 0
        for it in out:
            if it['pred'] is not None:
                preds.append(dict(it['pred']))
                detections.append(dict(label=it['label'], box=list(it['pred']['hbox']), score=it['score'], refined=True))
                continue
            ps, errors = la_native(it['answer'], specs, image.size, 'boxes', it['label'])
            preds.extend(ps)
            invalid += len(errors)
            for p in ps:
                detections.append(dict(label=p['label'], box=list(p['hbox']) if 'hbox' in p else None,
                                       score=it['score'], refined=False))
        cands = res['candidates'] if not refine else [dict(c, box_ref=b, p_ref=p) for c, b, p in
                                                     zip(res['candidates'], box_ref, p_ref)]
        stats = dict(res['stats'], seconds_refine_select=t_sel, invalid_items=invalid, protocol=protocol,
                     refine=refine, refined=sum(1 for it in its if it['refined']), settings=settings)
        return dict(predictions=preds, detections=detections, candidates=cands, presence=res['presence'], stats=stats)
