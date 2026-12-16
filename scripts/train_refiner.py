#!/usr/bin/env python3
# SFID release. Copied from the SFID research repository, eval/ola4/train_pixref.py @ dfa32b6 (the version that trained
# the released refiner; later research versions only added a hard-negative variant that was not adopted), and edited
# minimally. Edits: PixRef comes from sfid.refiner; the docstring names the release files and the expected packs; the
# usage line is the release's. The code is otherwise unchanged.
"""Train SFID's pixel refiner (PixRef, sfid/refiner.py) on the training images of the address head's and the verifier's
packs (the paper: 6,000 + 8,000 LAE-FOD training images, 6 epochs of batches of 8, seed 20261215).

Per training image and epoch, N_PER_IMAGE candidate boxes are drawn (seeded by image and epoch):
  positives        a ground-truth box, jittered in centre and size (fine: SD 0.08 of its side, coarse: 0.25), kept when
                   its IoU with the best same-category object is >= POS_IOU; target: that object;
  wrong category   a finely jittered box of an object, asked as another category of its dataset; target: none;
  background       a box of an object's size placed at random, asked as a category of the dataset, kept when its IoU
                   with every object of that category is < NEG_IOU; target: none.
Boxes between NEG_IOU and POS_IOU are never drawn. Crops are flipped at random (left-right, up-down; the edge targets
follow). Loss: quality focal loss on the score (target: IoU of the refined box with its object, 0 for none) + 2 x GIoU +
0.25 x distribution focal loss on positives (GFL defaults). Held-out check after each epoch on the 'tau' images of the
v2s pack: mean IoU of the input and of the refined boxes with their objects by size, the share at IoU >= 0.75, and the
score's AUROC of positives against negatives.
  python scripts/train_refiner.py --packs <address-head pack> <verifier pack (its folder name ends in v2s)> \
      --weights <torchvision resnet18-f37072fd.pth> --out <run folder>
The held-out images are the 'tau' images of the pack whose folder name ends in 'v2s' (as in the research packs).
Pack layout: as for scripts/train_address_head.py. Export the trained refiner with scripts/export_weights.py.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sfid import refiner as P  # noqa: E402

N_PER_IMAGE, POS_IOU, NEG_IOU = 64, 0.25, 0.10
SIZES = (('small', 0, 32 ** 2), ('medium', 32 ** 2, 96 ** 2), ('large', 96 ** 2, float('inf')))


def log(msg):
    print(f'[pixref {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def vocabulary(entries):
    return {k: i for i, k in enumerate(sorted({(e['dataset'], c['canonical']) for e in entries for c in e['class_specs']}))}


def iou_np(a, b):
    """a [4], b [M, 4] -> [M] IoU."""
    if len(b) == 0:
        return np.zeros(0)
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def jitter(b, rng, coarse):
    st = 0.25 if coarse else 0.08
    w, h = b[2] - b[0], b[3] - b[1]
    cx, cy = (b[0] + b[2]) / 2 + rng.normal(0, st) * w, (b[1] + b[3]) / 2 + rng.normal(0, st) * h
    w, h = w * math.exp(rng.normal(0, st)), h * math.exp(rng.normal(0, st))
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def sample(entry, rng, n=N_PER_IMAGE):
    """Candidate boxes of one image: [K, 4] boxes, K labels, [K, 4] target boxes (rows of negatives unused), K flags."""
    gt = np.array([g['hbox'] for g in entry['gt']], dtype=np.float64).reshape(-1, 4)
    labels = [g['label'] for g in entry['gt']]
    cats = [c['canonical'] for c in entry['class_specs']]
    W, H = float(entry['width']), float(entry['height'])
    by_label = {}
    for i, l in enumerate(labels):
        by_label.setdefault(l, []).append(i)
    boxes, labs, tgts, pos = [], [], [], []
    G = len(gt)
    n_pos = min(n // 2, 2 * G)
    n_wrong = min(n // 5, G) if len(cats) > 1 else 0
    tries = 0
    while sum(pos) < n_pos and tries < 10 * n_pos:
        tries += 1
        g = int(rng.integers(G))
        b = jitter(gt[g], rng, coarse=rng.random() < 0.5)
        same = by_label[labels[g]]
        ious = iou_np(b, gt[same])
        k = int(np.argmax(ious))
        if ious[k] >= POS_IOU:
            boxes.append(b); labs.append(labels[g]); tgts.append(gt[same[k]]); pos.append(True)
    tries, got = 0, 0
    while got < n_wrong and tries < 10 * max(n_wrong, 1):
        tries += 1
        g = int(rng.integers(G))
        c = cats[int(rng.integers(len(cats)))]
        if c == labels[g]:
            continue
        b = jitter(gt[g], rng, coarse=False)
        if c in by_label and iou_np(b, gt[by_label[c]]).max() >= NEG_IOU:
            continue
        boxes.append(b); labs.append(c); tgts.append(np.zeros(4)); pos.append(False); got += 1
    sizes = (gt[:, 2:] - gt[:, :2]) if G else None
    tries = 0
    while len(boxes) < n and tries < 20 * n:
        tries += 1
        if G and rng.random() < 0.5:
            c = labels[int(rng.integers(G))]
        else:
            c = cats[int(rng.integers(len(cats)))]
        if G:
            w, h = sizes[int(rng.integers(G))] * np.exp(rng.normal(0, 0.2, 2))
        else:
            w = h = float(np.exp(rng.normal(math.log(40), 0.8)))
        w, h = float(np.clip(w, 4, W)), float(np.clip(h, 4, H))
        x1, y1 = rng.uniform(-0.1 * w, W - 0.9 * w), rng.uniform(-0.1 * h, H - 0.9 * h)
        b = np.array([x1, y1, x1 + w, y1 + h])
        if c in by_label and iou_np(b, gt[by_label[c]]).max() >= NEG_IOU:
            continue
        boxes.append(b); labs.append(c); tgts.append(np.zeros(4)); pos.append(False)
    return np.array(boxes).reshape(-1, 4), labs, np.array(tgts).reshape(-1, 4), np.array(pos, dtype=bool)


class Images(torch.utils.data.Dataset):
    def __init__(self, entries, vocab, seed, fixed=False):
        self.entries, self.vocab, self.seed, self.fixed, self.epoch = entries, vocab, seed, fixed, 0

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        e = self.entries[i]
        img = Image.open(e['path']).convert('RGB')
        if img.size != (int(e['width']), int(e['height'])):
            raise RuntimeError(f"{e['uid']}: image {img.size}, manifest {(e['width'], e['height'])}")
        rng = np.random.default_rng([self.seed, 0 if self.fixed else self.epoch, i])
        boxes, labs, tgts, pos = sample(e, rng)
        cats = [self.vocab[(e['dataset'], l)] for l in labs]
        return dict(uid=e['uid'], image=torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1),
                    boxes=torch.from_numpy(boxes).float(), cats=torch.tensor(cats, dtype=torch.long),
                    targets=torch.from_numpy(tgts).float(), pos=torch.from_numpy(pos))


def batch_to_crops(batch, dev, flip):
    crops, cats, geom, win, tgt, pos, inb = [], [], [], [], [], [], []
    for x in batch:
        if len(x['boxes']) == 0:
            continue
        b = x['boxes'].to(dev)
        w, s = P.crop_windows(b)
        crops.append(P.cut(x['image'].to(dev).float(), w))
        cats.append(x['cats'].to(dev)); geom.append(P.geometry(b, s)); win.append(w)
        tgt.append(x['targets'].to(dev)); pos.append(x['pos'].to(dev)); inb.append(b)
    crops, cats, geom, win, tgt, pos, inb = (torch.cat(v) for v in (crops, cats, geom, win, tgt, pos, inb))
    edges_t = P.edges_of(tgt, win)
    edges_in = P.edges_of(inb, win)
    if flip:
        fh = torch.rand(len(crops), device=dev) < 0.5
        fv = torch.rand(len(crops), device=dev) < 0.5
        crops = torch.where(fh[:, None, None, None], crops.flip(-1), crops)
        crops = torch.where(fv[:, None, None, None], crops.flip(-2), crops)
        for e in (edges_t, edges_in):
            e[fh] = e[fh][:, [2, 1, 0, 3]]
            e[fv] = e[fv][:, [0, 3, 2, 1]]
    return crops, cats, geom, win, edges_t, edges_in, pos


def elementwise_iou(a, b):
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(1)
    ua = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(1) + (b[:, 2:] - b[:, :2]).clamp(min=0).prod(1) - inter
    return inter / ua.clamp(min=1e-9)


def losses(o, win, edges_t, pos):
    n_pos = max(int(pos.sum()), 1)
    pred = P.boxes_of(o['edges'][pos], win[pos])
    tgt = P.boxes_of(edges_t[pos], win[pos])
    l_dfl = P.dfl_loss(o['box_logits'][pos], edges_t[pos].clamp(0, 1)).sum() / n_pos
    l_giou = P.giou_loss(pred, tgt).sum() / n_pos
    q = torch.zeros(len(pos), device=pos.device)
    q[pos] = elementwise_iou(pred.detach().float(), tgt.float()).clamp(0, 1)
    l_q = P.qfl_loss(o['score_logit'], q).sum() / n_pos
    return l_q, l_giou, l_dfl


def auroc(scores, labels):
    """Mann-Whitney AUROC of positives (labels True) against negatives."""
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    ranks = np.empty(len(scores)); ranks[np.argsort(scores, kind='mergesort')] = np.arange(1, len(scores) + 1)
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def heldout(model, loader, dev):
    model.eval()
    rows = []
    for batch in loader:
        crops, cats, geom, win, edges_t, edges_in, pos = batch_to_crops(batch, dev, flip=False)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = model(crops, cats, geom)
        pred = P.boxes_of(o['edges'], win)
        tgt = P.boxes_of(edges_t, win)
        inp = P.boxes_of(edges_in, win)
        area = ((tgt[:, 2] - tgt[:, 0]) * (tgt[:, 3] - tgt[:, 1])).float()
        rows.append(torch.stack([pos.float(), torch.sigmoid(o['score_logit'].float()),
                                 elementwise_iou(inp.float(), tgt.float()), elementwise_iou(pred.float(), tgt.float()),
                                 area], 1).cpu())
    model.train()
    r = torch.cat(rows).numpy()
    p = r[:, 0] > 0.5
    out = dict(candidates=int(len(r)), positives=int(p.sum()), auroc=round(auroc(r[:, 1], p), 4))
    for name, lo, hi in SIZES:
        m = p & (r[:, 4] >= lo) & (r[:, 4] < hi)
        if m.any():
            out[name] = dict(n=int(m.sum()), iou_in=round(float(r[m, 2].mean()), 4), iou_out=round(float(r[m, 3].mean()), 4),
                             share75_in=round(float((r[m, 2] >= 0.75).mean()), 4),
                             share75_out=round(float((r[m, 3] >= 0.75).mean()), 4))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--packs', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--depth', type=int, default=18, choices=(18, 34))
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch-images', type=int, default=8)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--weight-decay', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261215)
    ap.add_argument('--limit', type=int, default=0, help='first N training images only (smoke test)')
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device('cuda')
    train, held = [], []
    for pack in a.packs:
        for line in (pack / 'manifest.jsonl').read_text().splitlines():
            e = json.loads(line)
            e['path'] = str(pack / e['image_path'])
            if e['split'] == 'train':
                train.append(e)
            elif e['split'] == 'tau' and pack.name.endswith('v2s'):
                held.append(e)
    if a.limit:
        train = train[:a.limit]
    vocab = vocabulary(train + held)
    log(f'{len(train)} training images, {len(held)} held-out images, {len(vocab)} categories, packs {[str(p) for p in a.packs]}')
    a.out.mkdir(parents=True, exist_ok=True)
    model = P.PixRef(len(vocab), depth=a.depth, weights=a.weights).to(dev)
    ds_train = Images(train, vocab, a.seed)
    ds_held = Images(held, vocab, a.seed + 1, fixed=True)
    collate = lambda b: b
    dl_held = torch.utils.data.DataLoader(ds_held, batch_size=a.batch_images, shuffle=False, num_workers=a.workers,
                                          collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = math.ceil(len(train) / a.batch_images)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    cfg = dict(vars(a), packs=[str(p) for p in a.packs], weights=str(a.weights), out=str(a.out), CTX=P.CTX,
               S_MIN=P.S_MIN, R=P.R, BINS=P.BINS, N_PER_IMAGE=N_PER_IMAGE, POS_IOU=POS_IOU, NEG_IOU=NEG_IOU)
    logf = open(a.out / 'log.jsonl', 'a')
    logf.write(json.dumps(dict(event='start', config=cfg, train=len(train), held=len(held))) + '\n')
    h0 = heldout(model, dl_held, dev)
    log(f'held-out before training: {h0}')
    logf.write(json.dumps(dict(event='heldout', epoch=0, **h0)) + '\n'); logf.flush()
    step, t0 = 0, time.time()
    for epoch in range(1, a.epochs + 1):
        ds_train.epoch = epoch
        dl = torch.utils.data.DataLoader(ds_train, batch_size=a.batch_images, shuffle=True, num_workers=a.workers,
                                         collate_fn=collate, drop_last=True, persistent_workers=False,
                                         generator=torch.Generator().manual_seed(a.seed + epoch))
        run = np.zeros(4)
        for batch in dl:
            crops, cats, geom, win, edges_t, edges_in, pos = batch_to_crops(batch, dev, flip=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(crops, cats, geom)
            l_q, l_giou, l_dfl = losses(o, win, edges_t, pos)
            loss = l_q + 2.0 * l_giou + 0.25 * l_dfl
            if not torch.isfinite(loss):
                raise FloatingPointError(f'step {step}: loss {loss.item()} (qfl {l_q.item()}, giou {l_giou.item()}, dfl {l_dfl.item()})')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step(); sched.step(); step += 1
            run += np.array([loss.item(), l_q.item(), l_giou.item(), l_dfl.item()])
            if step % 50 == 0:
                r = run / 50; run[:] = 0
                msg = dict(event='train', epoch=epoch, step=step, loss=round(r[0], 4), qfl=round(r[1], 4),
                           giou=round(r[2], 4), dfl=round(r[3], 4), grad_norm=round(float(gn), 3),
                           lr=sched.get_last_lr()[0], crops=len(crops), seconds=round(time.time() - t0, 1))
                logf.write(json.dumps(msg) + '\n'); logf.flush()
                log(f"ep {epoch} step {step}/{total} loss {r[0]:.4f} (qfl {r[1]:.4f} giou {r[2]:.4f} dfl {r[3]:.4f}) "
                    f"gn {float(gn):.2f} {len(crops)} crops, {time.time() - t0:.0f} s")
        h = heldout(model, dl_held, dev)
        log(f'held-out after epoch {epoch}: {h}')
        logf.write(json.dumps(dict(event='heldout', epoch=epoch, **h)) + '\n'); logf.flush()
        torch.save(dict(model=model.state_dict(), vocab=sorted(vocab.items(), key=lambda kv: kv[1]), config=cfg,
                        epoch=epoch, step=step, heldout=h), a.out / 'state.pt')
        log(f'saved {a.out / "state.pt"} (epoch {epoch})')
    logf.write(json.dumps(dict(event='done', step=step, seconds=round(time.time() - t0, 1))) + '\n')
    logf.close()


if __name__ == '__main__':
    main()
