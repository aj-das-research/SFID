#!/usr/bin/env python3
# SFID release. Copied from the SFID research repository, eval/ola3/train_second.py @ 5df05c5 (main), and edited minimally.
# Edits: the frozen grounder comes from sfid.grounder (PID's public export) and pass 2 from sfid.box_step, called directly
#   (the research swapped methods on PID's decoder objects); the frozen drafter is the released address head
#   (address_head.safetensors, --address-head) instead of the research training state, and the resume guard hashes that
#   file and the grounder's repository and revision instead of the plan; scorer, parser and monitoring helpers come from
#   sfid.metrics, sfid.la_parser and sfid.training; the code files of the resume guard are the release's; the docstring no
#   longer cites internal notes.
"""Train SFID's set verifier on frozen states of the grounder and the frozen address head.

Per training image (images the address head was not trained on), with PID's own training query (sfid/queries.py):
  1. pass 1 on one shared image prefix (sfid/first_pass.first_step): ViT patches, image-token states, each category row's
     decision state and presence log-odds;
  2. the address head (frozen) drafts centres at a draft threshold drawn per image and epoch from --tau-choices (the range
     a fitted inference threshold takes); the image's --max-marks best drafts are kept;
  3. PID's unchanged packed box step on every draft, with the lane states kept (sfid/box_step.py); empty boxes are dropped,
     as at inference; each box is parsed with LA's native parser;
  4. the verifier (sfid/verifier.py) on the kept boxes, its loss against the image's ground truth.
The loss is computed over the whole batch (verifier.batch_loss: each dataset's terms divided by its own counts, the
datasets averaged), one backward per batch. Optimiser, schedule, learning-rate scaling of wide matrices, checkpointing,
resumption and logging are those of scripts/train_address_head.py. Held-out check every --heldout-every steps and after
each epoch on the pack's 'tau' images at the fixed draft threshold --tau-heldout: losses, AUROC of true against false
boxes and end-to-end F1@0.5/0.75/mF1 with the benchmark scorer.
The paper's verifier: 8,000 LAE-FOD training images (half per benchmark), batches of 8, 2 epochs = 2,000 updates on the
full schedule, seed 20261214, and the released weights are the state after 1,500 of those updates (the registered
choice among the states after 1,000, 1,500 and 2,000 updates). A fresh run with --stop-after-steps 1500 saves that
state and stops (the schedule still spans the 2,000 updates).
Pack layout: as for scripts/train_address_head.py.

  python scripts/train_verifier.py --pack <pack> --address-head <weights>/address_head.safetensors --out <run folder>
Export the trained verifier with scripts/export_weights.py.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIXED = ('epochs', 'batch_images', 'lr', 'warmup_ratio', 'seed', 'limit_images', 'heldout_images', 'base_fan_in',
         'tau_choices', 'tau_heldout', 'max_marks', 'heldout_every')
CODE = ('scripts/train_verifier.py', 'sfid/verifier.py', 'sfid/box_step.py', 'sfid/training.py', 'sfid/address_head.py',
        'sfid/decode.py', 'sfid/first_pass.py', 'sfid/queries.py', 'sfid/metrics.py', 'sfid/la_parser.py')
F1_GRID = tuple(round(0.05 * k, 2) for k in range(1, 15))     # held-out score thresholds 0.05 ... 0.7


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--address-head', type=Path, required=True, help='address_head.safetensors (depth 2) of the drafter')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--grounder', type=Path, default=None, help='local folder of PID\'s public export (default: download)')
    ap.add_argument('--config', type=Path, default=None, help='configs/sfid.json by default')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch-images', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup-ratio', type=float, default=0.03)
    ap.add_argument('--base-fan-in', type=int, default=256)
    ap.add_argument('--seed', type=int, default=20261214)
    ap.add_argument('--tau-choices', type=float, nargs='+', default=[0.05, 0.075, 0.1, 0.15, 0.2],
                    help='draft thresholds; one is drawn per image and epoch')
    ap.add_argument('--tau-heldout', type=float, default=0.15)
    ap.add_argument('--max-marks', type=int, default=288, help='at most this many drafts per image (the best ones)')
    ap.add_argument('--save-every', type=int, default=25)
    ap.add_argument('--deadline', type=float, default=None)
    ap.add_argument('--limit-images', type=int, default=None, help='smoke runs: training images per dataset')
    ap.add_argument('--heldout-images', type=int, default=100)
    ap.add_argument('--heldout-every', type=int, default=500, help='also run the held-out check every this many steps')
    ap.add_argument('--stop-after-steps', type=int, default=None)
    a = ap.parse_args()
    a.tau_choices = tuple(a.tau_choices)

    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from sfid import address_head as C
    from sfid import metrics as scoring
    from sfid import verifier as S
    from sfid.box_step import AddressedCrop, BoxStep, compact_round2_prompt, decode_prepared_image, point_to_norm
    from sfid.config import load_config
    from sfid.decode import decode_marks
    from sfid.first_pass import LAYERS, PointPrefix, first_step
    from sfid.grounder import load_grounder
    from sfid.la_parser import la_native
    from sfid.queries import training_query
    from sfid.training import auroc, greedy_labels, iou as box_iou_py, param_groups, pid_lr_factor, sha256, \
        split_rows, truncate_log
    upstream = scoring.load_upstream()

    if tuple(LAYERS) != S.LLM_LAYERS:
        raise RuntimeError(f'pass 1 layers {LAYERS} differ from the verifier\'s {S.LLM_LAYERS}')
    cfg = load_config(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.pack / 'manifest.jsonl'
    rows = [json.loads(l) for l in manifest.read_text().splitlines()]
    train = split_rows(rows, 'train', a.limit_images)
    heldout = split_rows(rows, 'tau', a.heldout_images)
    n_batches = math.ceil(len(train) / a.batch_images)
    total_steps = a.epochs * n_batches
    fixed = {k: getattr(a, k) for k in FIXED} | dict(code={p: sha256(ROOT / p) for p in CODE},
                                                     manifest_sha256=sha256(manifest),
                                                     grounder={k: cfg['grounder'][k] for k in ('repo_id', 'revision')},
                                                     drafter_sha256=sha256(a.address_head))

    grounder = load_grounder(cfg['grounder'], source=a.grounder, device='cuda')
    limit = int(cfg['grounder']['image_token_limit'])
    point, box = PointPrefix(grounder, image_token_limit=limit), BoxStep(grounder, image_token_limit=limit)
    dev = point.device

    head = C.OLAHead(depth=2).to(dev).eval()
    head.load_state_dict(load_file(str(a.address_head)), strict=True)
    for p in head.parameters():
        p.requires_grad_(False)

    def query_of(r):
        by_canonical = {s['canonical']: s for s in r['class_specs']}
        by_lae = {s['lae_name']: s for s in r['class_specs']}
        present = {g['label'] for g in r['gt']}
        names = training_query(r['dataset'], Path(r['image_path']).name, {by_canonical[c]['lae_name'] for c in present},
                               [s['lae_name'] for s in r['class_specs']])
        return [by_lae[n] for n in names]

    def drafts(r, tau):
        """Frozen passes for one image -> verifier inputs: every draft >= tau, the best a.max_marks of them."""
        specs = query_of(r)
        W, H = int(r['width']), int(r['height'])
        with Image.open(a.pack / r['image_path']) as im:
            image = im.convert('RGB')
        if image.size != (W, H):
            raise RuntimeError(f"{r['uid']}: image size {image.size} differs from the manifest")
        out = first_step(point, image, specs, keep_prepared=True)
        gh, gw = out['grid']
        tw, th = C.input_size(W, H)
        if (gh, gw) != (th // C.PATCH, tw // C.PATCH):
            raise RuntimeError(f"{r['uid']}: model grid {(gh, gw)} vs input size {(tw, th)}")
        vit_sq = C.unmerge_patches(out['merged'].float(), gh, gw).reshape(gh * gw, -1)
        img_states = out['img_states'].float()
        q = out['q'].float().reshape(len(specs), -1)
        with torch.no_grad():
            f = head.squares(vit_sq[None], img_states.permute(1, 0, 2).reshape(1, img_states.shape[1], -1), gh, gw)
            occ, cnt, off = head(f.expand(len(specs), -1, -1), q, gh, gw)
        marks = []
        for i in range(len(specs)):
            for mx, my, ms, slot in decode_marks(occ[i], cnt[i], off[i], gh, gw, tau, (tw / W, th / H)).tolist():
                marks.append((i, mx, my, ms, int(slot), 'draft'))
        n_all = len(marks)
        marks = sorted(marks, key=lambda m: -m[3])[:a.max_marks]
        n_gt_points = 0
        if not marks:
            del out
            return None, dict(rows=len(specs), marks_at_tau=0, marks=0, gt_points=0, empty=0, invalid=0, kept=0, tau=tau)
        addresses = [AddressedCrop(str(k), specs[m[0]]['canonical'], None,
                                   compact_round2_prompt(specs[m[0]]['canonical'], (m[1], m[2]), W, H),
                                   point_normalized=point_to_norm((m[1], m[2]), W, H)) for k, m in enumerate(marks)]
        with box.capture() as lanes:
            results, _ = decode_prepared_image(box, out['prepared'], addresses)
            lanes = dict(lanes)
        by_id = {res['address_id']: res for res in results}
        if len(results) != len(marks) or set(by_id) != {str(k) for k in range(len(marks))} or set(lanes) != set(by_id):
            raise RuntimeError(f"{r['uid']}: {len(results)} box answers / {len(lanes)} lane states for {len(marks)} marks")
        kept, empty, invalid = [], 0, 0
        for k, m in enumerate(marks):
            res = by_id[str(k)]
            if res['block_type'] == 'empty_box':
                empty += 1
                continue
            preds, _ = la_native(res['answer'], specs, (W, H), 'boxes', specs[m[0]]['canonical'])
            boxes = [p for p in preds if 'hbox' in p]
            if len(boxes) != 1:
                invalid += 1                     # LA's native parser rejects the geometry (e.g. zero area)
                continue
            kept.append((k, m, boxes[0]['hbox'], float(res['p_box'])))
        z = out['presence'].float()
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"{r['uid']}: non-finite presence log-odds")
        del out
        info = dict(rows=len(specs), marks_at_tau=n_all, marks=len(marks), gt_points=n_gt_points, empty=empty,
                    invalid=invalid, kept=len(kept), tau=tau)
        if not kept:
            return None, info
        t = lambda v: torch.tensor(v, device=dev, dtype=torch.float32)
        rows_i = torch.tensor([m[0] for _, m, _, _ in kept], device=dev)
        x = dict(
            lanes=torch.stack([lanes[str(k)] for k, _, _, _ in kept]).float(),
            q=q[rows_i], boxes=t([b for _, _, b, _ in kept]), mark_xy=t([[m[1], m[2]] for _, m, _, _ in kept]),
            mark_score=t([m[3] for _, m, _, _ in kept]), p_box=t([pb for _, _, _, pb in kept]),
            presence=z[rows_i], slot=t([float(m[4]) for _, m, _, _ in kept]), rows=rows_i, dataset=r['dataset'],
            labels=[specs[m[0]]['canonical'] for _, m, _, _ in kept], source=[m[5] for _, m, _, _ in kept],
            vit_sq=vit_sq, img_states=img_states, grid=(gh, gw), scale=(tw / W, th / H), W=W, H=H,
            gt_boxes=t([g['hbox'] for g in r['gt']]).reshape(-1, 4), gt_labels=[g['label'] for g in r['gt']])
        return x, info

    def run(x):
        vit_map, llm_map = model.maps(x['vit_sq'], x['img_states'], *x['grid'])
        return model(x['lanes'], x['q'], vit_map, llm_map, x['boxes'], x['scale'], x['W'], x['H'], x['mark_xy'],
                     x['mark_score'], x['p_box'], x['presence'], x['slot'], x['rows'])

    model = S.SecondStage().to(dev).train()
    opt = torch.optim.AdamW(param_groups(model, a.base_fan_in), lr=a.lr, weight_decay=0.01)
    state_path, log_path = a.out / 'state.pt', a.out / 'log.jsonl'
    epoch, cursor, step, heldout_done, dropped_log = 0, 0, 0, [], 0
    resumed = state_path.exists()
    if resumed:
        st = torch.load(state_path, map_location=dev, weights_only=False)
        if st['fixed'] != fixed or st['n_train'] != len(train):
            raise ValueError(f"resuming {state_path} with different settings, code, manifest, grounder or drafter:\n"
                             f"saved {st['fixed']} ({st['n_train']} images)\nnow   {fixed} ({len(train)} images)")
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        epoch, cursor, step, heldout_done = st['epoch'], st['cursor'], st['step'], st['heldout_done']
        del st
        dropped_log = truncate_log(log_path, (epoch, cursor, step))
    elif log_path.exists():
        raise RuntimeError(f'{log_path} exists without {state_path}; remove the folder or point --out elsewhere')
    log = log_path.open('a')

    def emit(rec, show=True):
        log.write(json.dumps(rec) + '\n')
        log.flush()
        if show:
            print(json.dumps(rec), flush=True)

    def save(tag):
        tmp = state_path.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=epoch, cursor=cursor, step=step,
                        heldout_done=heldout_done, fixed=fixed, n_train=len(train), total_steps=total_steps), tmp)
        tmp.replace(state_path)
        emit(dict(event='saved', tag=tag, epoch=epoch, batch=cursor, step=step))

    emit(dict(event='resume' if resumed else 'start', epoch=epoch, batch=cursor, step=step, train_total=len(train),
              heldout_total=len(heldout), batches_per_epoch=n_batches, total_steps=total_steps,
              warmup_steps=max(1, round(total_steps * a.warmup_ratio)), dropped_log_records=dropped_log,
              params=sum(p.numel() for p in model.parameters()),
              lr_groups=[dict(lr_scale=round(g['lr_scale'], 5), tensors=len(g['params']), names=g['names'][:6])
                         for g in opt.param_groups if g['lr_scale'] < 1],
              **{k: v for k, v in fixed.items() if k != 'code'}))

    def best_f1(rows_h, cand, name):
        """The score threshold of F1_GRID with the best held-out F1@0.5 (benchmark scorer) and that threshold's F1@0.75
        and mF1. 'o2o': the one-to-one score, no duplicate filter; 's1a': the address head's score (draft x box
        probability) through the same-class IoU filter at 0.6."""
        best = None
        for tf in F1_GRID:
            outputs = []
            for r in rows_h:
                kept = []
                for sc, b in sorted(cand[r['uid']][name] if cand[r['uid']] else [], key=lambda t: -t[0]):
                    if sc < tf:
                        break
                    if name == 's1a' and any(k['label'] == b['label'] and box_iou_py(k['hbox'], b['hbox']) >= 0.6 for k in kept):
                        continue
                    kept.append(b)
                outputs.append(dict(uid=r['uid'], predictions=kept))
            summ, _ = scoring.score(rows_h, outputs, 'boxes', upstream=upstream)
            ca = summ['scores']['class_aware']
            f = (ca['0.5']['f1'], ca['0.75']['f1'], ca['mean_f1_50_95'])
            if best is None or f[0] > best[1][0]:
                best = (tf, f)
        return dict(threshold=best[0], f1_50=round(100 * best[1][0], 2), f1_75=round(100 * best[1][1], 2),
                    mf1=round(100 * best[1][2], 2))

    @torch.no_grad()
    def heldout_eval():
        model.eval()
        terms, dsets, n_img, pos, neg, pos1, neg1, gains, cand = [], [], 0, [], [], [], [], [], {}
        for r in heldout:
            x, _ = drafts(r, a.tau_heldout)
            cand[r['uid']] = None
            if x is None:
                continue
            out = run(x)
            terms.append(S.image_terms(out, x['labels'], x['gt_boxes'], x['gt_labels'], x['W'], x['H']))
            dsets.append(x['dataset'])
            n_img += 1
            gt = [dict(label=l, hbox=b) for l, b in zip(x['gt_labels'], x['gt_boxes'].tolist())]
            pid_boxes = [dict(label=l, hbox=b) for l, b in zip(x['labels'], x['boxes'].tolist())]
            fin_boxes = [dict(label=l, hbox=b) for l, b in zip(x['labels'], out['refined'].tolist())]
            s1 = (x['mark_score'] * x['p_box']).tolist()
            s2 = torch.sigmoid(out['logit']).tolist()
            # labels by the benchmark's matching with every candidate kept: a duplicate counts as false
            for v, lab in zip(s1, greedy_labels(gt, pid_boxes)):
                (pos1 if lab else neg1).append(v)
            for v, lab in zip(s2, greedy_labels(gt, fin_boxes)):
                (pos if lab else neg).append(v)
            iou0, idx0 = S.match(x['boxes'], x['labels'], x['gt_boxes'], x['gt_labels'])
            sel = iou0 >= 0.5
            if sel.any():
                iou2 = S.box_iou(out['refined'][sel], x['gt_boxes'][idx0[sel]]).diagonal()
                gains += (iou2 - iou0[sel]).tolist()
            cand[r['uid']] = dict(o2o=list(zip(s2, fin_boxes)), s1a=list(zip(s1, pid_boxes)))
        model.train()
        rep = S.batch_loss(terms, dsets)[1] if terms else {}
        e2e = {}
        for ds in sorted({r['dataset'] for r in heldout}):
            rows_h = [r for r in heldout if r['dataset'] == ds]
            e2e[ds] = {name: best_f1(rows_h, cand, name) for name in ('o2o', 's1a')}
        return dict(images=n_img, tau=a.tau_heldout, losses=rep,
                    auroc_o2o_no_filter=round(auroc(pos, neg), 4) if pos and neg else None,
                    auroc_stage1a_no_filter=round(auroc(pos1, neg1), 4) if pos1 and neg1 else None,
                    true_boxes=len(pos), false_boxes=len(neg),
                    mean_iou_gain_of_positives=round(sum(gains) / len(gains), 4) if gains else None, e2e=e2e)

    steps_this_job = 0
    while epoch < a.epochs:
        order = list(range(len(train)))
        random.Random(f'{a.seed}:{epoch}').shuffle(order)
        batches = [order[i:i + a.batch_images] for i in range(0, len(order), a.batch_images)]
        while cursor < len(batches):
            if (a.deadline is not None and time.time() > a.deadline) or steps_this_job == a.stop_after_steps:
                save('deadline' if steps_this_job != a.stop_after_steps else 'stop_after_steps')
                print('resubmit', flush=True)
                return
            t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            lr = a.lr * pid_lr_factor(step, total_steps, a.warmup_ratio)
            agg = dict(images=0, skipped=0, kept=0, empty=0, invalid=0, marks=0, marks_at_tau=0)
            terms, dsets = [], []
            for i in batches[cursor]:
                r = train[i]
                tau = random.Random(f"{a.seed}:{epoch}:{r['uid']}").choice(a.tau_choices)
                x, info = drafts(r, tau)
                for k in ('kept', 'empty', 'invalid', 'marks', 'marks_at_tau'):
                    agg[k] += info[k]
                if x is None:
                    agg['skipped'] += 1
                    continue
                terms.append(S.image_terms(run(x), x['labels'], x['gt_boxes'], x['gt_labels'], x['W'], x['H']))
                dsets.append(x['dataset'])
                agg['images'] += 1
            rep = {}
            if terms:
                loss, rep = S.batch_loss(terms, dsets)
                loss.backward()
            for g in opt.param_groups:
                g['lr'] = lr * g['lr_scale']
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            cursor += 1
            steps_this_job += 1
            rec = dict(event='step', epoch=epoch, batch=cursor, step=step, lr=lr, gnorm=round(gnorm, 4),
                       seconds=round(time.perf_counter() - t0, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       **agg, losses={ds: {k: (round(v, 5) if isinstance(v, float) else v) for k, v in d.items()}
                                      for ds, d in rep.items()})
            emit(rec, show=step % 10 == 0 or step <= 3)
            if a.heldout_every and step % a.heldout_every == 0:
                t1 = time.perf_counter()
                emit(dict(event='heldout_mid', epoch=epoch, step=step, **heldout_eval(),
                          seconds=round(time.perf_counter() - t1, 1)))
            if step % a.save_every == 0:
                save('periodic')
        if epoch not in heldout_done:
            if a.deadline is not None and time.time() + 900 > a.deadline:
                save('deadline')
                print('resubmit', flush=True)
                return
            t0 = time.perf_counter()
            res = heldout_eval()
            emit(dict(event='heldout', epoch=epoch, step=step, seconds=round(time.perf_counter() - t0, 1), **res))
            heldout_done.append(epoch)
        epoch += 1
        cursor = 0
        save(f'epoch{epoch}')
    emit(dict(event='done', step=step))
    print('done', flush=True)


if __name__ == '__main__':
    main()
