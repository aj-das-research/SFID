#!/usr/bin/env python3
# SFID release. Copied from the SFID research repository, eval/ola/train_1a.py @ 3a6af32 (main), and edited minimally.
# Edits: the frozen grounder comes from sfid.grounder (PID's public export) instead of the research harness's Backend,
#   so --plan is replaced by --grounder/--config and the resume guard hashes the grounder's repository and revision
#   instead of the plan; --heads chooses which of the four research heads train (default L2a, the one SFID uses: each
#   head is seeded and optimised on its own, so training only L2a follows the same trajectory); the helpers come from
#   sfid.training; the code files of the resume guard are the release's; the docstring no longer cites internal notes.
"""Train SFID's address head on frozen states of the grounder.

Each training image gets PID's own training query (sfid/queries.py); every row asks for one category, as in PID's class
decoder. One grounder pass per image (sfid/first_pass.first_step) gives the 14-px patch features, the image-token states
at layers 9, 18, 27 and 36 and each row's decision state. Targets: address_head.centre_targets. Loss: CenterNet's
penalty-reduced focal loss on occupancy, a binary cross-entropy on 'two centres', a cross-entropy over each centre's
14 pixel bins (address_head.ola_row_losses), summed over an image's rows and averaged over the images of a batch. Head
L2a (depth 2) is supervised on the image's present categories only ('a'); 'b' heads on every requested row.
Optimiser and schedule as PID's trainer: AdamW, weight decay 0.01, gradient clipping at 1.0 with a non-finite check,
linear warm-up over 3% of the steps, then cosine decay to 0.1 of the peak, at rate 1e-4 with wide weight matrices
scaled down by fan-in (sfid.training.param_groups). The grounder is frozen and runs without gradients.

Monitoring only: the loss on fixed held-out 'tau' images after each epoch, on present rows and on all requested rows.
Resumable: state.pt holds the heads, the optimisers and the position (epoch, batch). A job stops cleanly after
--deadline, printing 'resubmit' as its last line, and continues when run again. A resumed run refuses changed settings,
code, pack manifest or grounder, and cuts log.jsonl back to the saved step. The paper's head: 3 epochs of 2,250 updates
of 8 images (6,000 LAE-FOD training images, half per benchmark), seed 20261209.
Pack layout: <pack>/manifest.jsonl, one JSON object per image with uid, dataset, split ('train' or 'tau'), image_path
(relative to the pack), width, height, class_specs ([{canonical, prompt, lae_name}]) and gt ([{label, hbox}]).

  python scripts/train_address_head.py --pack <pack> --out <run folder> [--grounder <local export>]
Export the trained head with scripts/export_weights.py.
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

from sfid.training import HEADS, param_groups, pid_lr_factor, sha256, split_rows, truncate_log  # noqa: E402

FIXED = ('epochs', 'batch_images', 'lr', 'warmup_ratio', 'seed', 'limit_images', 'heldout_images', 'base_fan_in', 'heads')
CODE = ('sfid/address_head.py', 'scripts/train_address_head.py', 'sfid/first_pass.py', 'sfid/queries.py',
        'sfid/third_party/centernet.py', 'sfid/third_party/sam_transformer.py', 'sfid/third_party/sam_common.py')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pack', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--grounder', type=Path, default=None, help='local folder of PID\'s public export (default: download)')
    ap.add_argument('--config', type=Path, default=None, help='configs/sfid.json by default')
    ap.add_argument('--heads', nargs='+', default=['L2a'], choices=sorted(HEADS), help='heads to train (SFID uses L2a)')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-images', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup-ratio', type=float, default=0.03)
    ap.add_argument('--base-fan-in', type=int, default=256, help='learning-rate scaling of wide matrices (param_groups)')
    ap.add_argument('--seed', type=int, default=20261209)
    ap.add_argument('--save-every', type=int, default=25, help='optimizer steps between checkpoints')
    ap.add_argument('--deadline', type=float, default=None, help='unix time after which the job saves and stops')
    ap.add_argument('--limit-images', type=int, default=None, help='smoke runs: training images per dataset')
    ap.add_argument('--heldout-images', type=int, default=50, help='held-out tau images per dataset (monitoring)')
    ap.add_argument('--stop-after-steps', type=int, default=None, help='smoke tests: stop cleanly after this many steps in this job')
    a = ap.parse_args()
    a.heads = sorted(set(a.heads))

    import numpy as np
    import torch
    from PIL import Image
    from sfid import address_head as C
    from sfid.config import load_config
    from sfid.first_pass import LAYERS, PointPrefix, first_step
    from sfid.grounder import load_grounder
    from sfid.queries import training_query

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
                                                     grounder={k: cfg['grounder'][k] for k in ('repo_id', 'revision')})

    def image_rows(r):
        """The image's rows by PID's training-query rule, with every row's targets as flat arrays."""
        by_canonical = {s['canonical']: s for s in r['class_specs']}
        by_lae = {s['lae_name']: s for s in r['class_specs']}
        present = {g['label'] for g in r['gt']}
        names = training_query(r['dataset'], Path(r['image_path']).name, {by_canonical[c]['lae_name'] for c in present},
                               [s['lae_name'] for s in r['class_specs']])
        specs = [by_lae[n] for n in names]
        W, H = int(r['width']), int(r['height'])
        tw, th = C.input_size(W, H)
        gh, gw = th // C.PATCH, tw // C.PATCH
        heat, count, offs, objects, lost = [], [], [], [], 0
        for s in specs:
            boxes = [g['hbox'] for g in r['gt'] if g['label'] == s['canonical']]
            if boxes:
                t = C.centre_targets(boxes, W, H)
                if t['grid'] != (gh, gw):
                    raise RuntimeError(f"{r['uid']}: target grid {t['grid']} vs {(gh, gw)}")
                heat.append(t['heat'].reshape(-1))
                count.append(t['count'].reshape(-1))
                offs.append(t['offsets'].reshape(gh * gw, C.CAP, 2))
                lost += t['lost']
            else:
                heat.append(np.zeros(gh * gw, np.float32))
                count.append(np.zeros(gh * gw, np.int64))
                offs.append(np.full((gh * gw, C.CAP, 2), -1, np.int64))
            objects.append(len(boxes))
        return dict(r=r, specs=specs, grid=(gh, gw), heat=np.stack(heat), count=np.stack(count), offsets=np.stack(offs),
                    objects=np.array(objects), present=np.array(objects) > 0, lost=lost)

    grounder = load_grounder(cfg['grounder'], source=a.grounder, device='cuda')
    decoder = PointPrefix(grounder, image_token_limit=int(cfg['grounder']['image_token_limit']))
    dev = decoder.device

    def features(x):
        r = x['r']
        with Image.open(a.pack / r['image_path']) as im:
            image = im.convert('RGB')
        if image.size != (int(r['width']), int(r['height'])):
            raise RuntimeError(f"{r['uid']}: image size {image.size} differs from the manifest")
        out = first_step(decoder, image, x['specs'])
        gh, gw = out['grid']
        if (gh, gw) != x['grid']:
            raise RuntimeError(f"{r['uid']}: model grid {(gh, gw)} vs target grid {x['grid']}")
        vit_sq = C.unmerge_patches(out['merged'].float(), gh, gw).reshape(1, gh * gw, -1)
        llm_tok = out['img_states'].float().permute(1, 0, 2).reshape(1, out['img_states'].shape[1], -1)
        q = out['q'].float().reshape(len(x['specs']), -1)
        return vit_sq, llm_tok, q

    def head_losses(h, setting, x, feats):
        """Per-row loss terms of one head on one image (present rows only for setting a) and the row count, or None
        when setting a has no present row."""
        vit_sq, llm_tok, q = feats
        sel = x['present'] if setting == 'a' else np.ones_like(x['present'])
        if not sel.any():
            return None
        idx = torch.from_numpy(np.nonzero(sel)[0]).to(dev)
        gh, gw = x['grid']
        f = h.squares(vit_sq, llm_tok, gh, gw)
        occ, cnt, off = h(f.expand(len(idx), -1, -1), q[idx], gh, gw)
        terms = C.ola_row_losses(occ, cnt, off, torch.from_numpy(x['heat'][sel]).to(dev),
                                 torch.from_numpy(x['count'][sel]).to(dev), torch.from_numpy(x['offsets'][sel]).to(dev),
                                 x['objects'][sel].tolist())
        return terms, int(sel.sum())

    heads = {}
    for k in a.heads:
        d = HEADS[k][0]
        torch.manual_seed(a.seed + d)                     # the two heads of one depth start from identical weights
        heads[k] = C.OLAHead(depth=d).to(dev).train()
    opts = {k: torch.optim.AdamW(param_groups(h, a.base_fan_in), lr=a.lr, weight_decay=0.01) for k, h in heads.items()}
    state_path = a.out / 'state.pt'
    log_path = a.out / 'log.jsonl'
    epoch, cursor, step, heldout_done = 0, 0, 0, []
    resumed = state_path.exists()
    dropped_log = 0
    if resumed:
        st = torch.load(state_path, map_location=dev, weights_only=False)
        if st['fixed'] != fixed or st['n_train'] != len(train):
            raise ValueError(f"resuming {state_path} with different settings, code, manifest or grounder:\nsaved {st['fixed']} "
                             f"({st['n_train']} images)\nnow   {fixed} ({len(train)} images)")
        for k in heads:
            heads[k].load_state_dict(st['heads'][k])
            opts[k].load_state_dict(st['opts'][k])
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
        torch.save(dict(heads={k: h.state_dict() for k, h in heads.items()}, opts={k: o.state_dict() for k, o in opts.items()},
                        epoch=epoch, cursor=cursor, step=step, heldout_done=heldout_done, fixed=fixed, n_train=len(train),
                        total_steps=total_steps, layers=list(LAYERS)), tmp)
        tmp.replace(state_path)
        emit(dict(event='saved', tag=tag, epoch=epoch, batch=cursor, step=step))

    emit(dict(event='resume' if resumed else 'start', epoch=epoch, batch=cursor, step=step, train_total=len(train),
              heldout_total=len(heldout), batches_per_epoch=n_batches, total_steps=total_steps,
              warmup_steps=max(1, round(total_steps * a.warmup_ratio)), layers=list(LAYERS), heads=list(heads),
              dropped_log_records=dropped_log,
              params={k: sum(p.numel() for p in h.parameters()) for k, h in heads.items()},
              lr_groups={k: [dict(lr_scale=round(g['lr_scale'], 5), tensors=len(g['params']), names=g['names'][:6])
                             for g in o.param_groups if g['lr_scale'] < 1] for k, o in opts.items()},
              **{k: v for k, v in fixed.items() if k != 'code'}))

    @torch.no_grad()
    def heldout_loss():
        for h in heads.values():
            h.eval()
        items = [image_rows(r) for r in heldout]
        sums = {(k, kind): [0.0, 0.0, 0.0] for k in heads for kind in ('present', 'all')}
        for x in items:
            feats = features(x)
            for k, h in heads.items():
                for kind, setting in (('present', 'a'), ('all', 'b')):
                    res = head_losses(h, setting, x, feats)
                    if res is not None:
                        for i in range(3):
                            sums[(k, kind)][i] += res[0][i].sum().item()
        for h in heads.values():
            h.train()
        n = len(items)
        return {f'{k}_{kind}': dict(occ=round(v[0] / n, 5), cnt=round(v[1] / n, 5), off=round(v[2] / n, 5),
                                    total=round(sum(v) / n, 5)) for (k, kind), v in sums.items()} | dict(images=n)

    def scales(x, feats):
        vit_sq, llm_tok, q = feats
        L = len(LAYERS)
        lt, qq = llm_tok.reshape(-1, L, llm_tok.shape[-1] // L), q.reshape(-1, L, q.shape[-1] // L)
        rms = lambda t: round(t.pow(2).mean().sqrt().item(), 3)
        return dict(event='input_scales', uid=x['r']['uid'], vit_rms=rms(vit_sq), vit_max=round(vit_sq.abs().max().item(), 2),
                    llm_rms=[rms(lt[:, i]) for i in range(L)], llm_max=[round(lt[:, i].abs().max().item(), 1) for i in range(L)],
                    q_rms=[rms(qq[:, i]) for i in range(L)], q_max=[round(qq[:, i].abs().max().item(), 1) for i in range(L)])

    scales_logged = False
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
            items = [image_rows(train[i]) for i in batches[cursor]]
            lr = a.lr * pid_lr_factor(step, total_steps, a.warmup_ratio)
            stats = {k: [0.0, 0.0, 0.0, 0] for k in heads}
            for x in items:
                feats = features(x)
                if not scales_logged:
                    emit(scales(x, feats))
                    scales_logged = True
                for k, h in heads.items():
                    res = head_losses(h, HEADS[k][1], x, feats)
                    if res is None:
                        continue
                    (l_occ, l_cnt, l_off), n_rows = res
                    loss = (l_occ.sum() + l_cnt.sum() + l_off.sum()) / len(items)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"{x['r']['uid']} head {k}: loss {loss.item()} (rows occ {l_occ.tolist()}, "
                                                 f'cnt {l_cnt.tolist()}, off {l_off.tolist()})')
                    loss.backward()
                    s = stats[k]
                    s[0] += l_occ.sum().item() / len(items)
                    s[1] += l_cnt.sum().item() / len(items)
                    s[2] += l_off.sum().item() / len(items)
                    s[3] += n_rows
            grad_norms = {}
            for k, o in opts.items():
                for g in o.param_groups:
                    g['lr'] = lr * g['lr_scale']
                grad_norms[k] = round(float(torch.nn.utils.clip_grad_norm_(heads[k].parameters(), 1.0,
                                                                           error_if_nonfinite=True)), 4)
                o.step()
                o.zero_grad(set_to_none=True)
            step += 1
            cursor += 1
            steps_this_job += 1
            rec = dict(event='step', epoch=epoch, batch=cursor, step=step, lr=lr, images=len(items),
                       rows=int(sum(len(x['specs']) for x in items)), present_rows=int(sum(x['present'].sum() for x in items)),
                       objects=int(sum(x['objects'].sum() for x in items)), lost=int(sum(x['lost'] for x in items)),
                       seconds=round(time.perf_counter() - t0, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                       **{f'{k}_{m}': round(v[i], 5) for k, v in stats.items() for i, m in enumerate(('occ', 'cnt', 'off'))},
                       **{f'{k}_rows': v[3] for k, v in stats.items()}, **{f'{k}_gnorm': g for k, g in grad_norms.items()})
            emit(rec, show=step % 10 == 0 or step <= 3)
            if step % a.save_every == 0:
                save('periodic')
        if epoch not in heldout_done:
            if a.deadline is not None and time.time() + 300 > a.deadline:
                save('deadline')
                print('resubmit', flush=True)
                return
            t0 = time.perf_counter()
            res = heldout_loss()
            emit(dict(event='heldout', epoch=epoch, step=step, seconds=round(time.perf_counter() - t0, 1), **res))
            heldout_done.append(epoch)
        epoch += 1
        cursor = 0
        save(f'epoch{epoch}')
    emit(dict(event='done', step=step))
    print('done', flush=True)


if __name__ == '__main__':
    main()
