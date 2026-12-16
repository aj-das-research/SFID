#!/usr/bin/env python3
"""Evaluate SFID on the DIOR and DOTAv2 test sets with the paper's metrics.

  run    (GPU) SFID on every test record of one dataset (or one shard of it), one JSON line per image:
         python scripts/evaluate.py run --weights <heads> --records DIOR.jsonl --image-dir <DIOR images> \
             --protocol annotated --out preds/DIOR_annotated.jsonl [--shard 0 --shards 4] [--grounder <export>]
  score  (CPU) the paper's metrics with bootstrap SDs over the test images:
         python scripts/evaluate.py score --records DIOR.jsonl --predictions preds/DIOR_annotated*.jsonl --out m.json

Test records: one JSON object per image with uid, suite (DIOR or DOTAv2), file_name, width, height, class_specs (the
dataset's vocabulary in order, [{canonical, prompt, lae_name}]) and gt ([{label, hbox}] in pixels); the paper used
586 DIOR images (3,379 objects, 20 categories) and 874 DOTAv2 tiles (29,329 objects, 18 categories) from LAE-FOD's
evaluation files. Protocols: 'annotated' requests the categories present in the image (in vocabulary order), 'all'
requests every category of the vocabulary. Metrics (LocateAnything's dense metric, class-aware): F1 at IoU 0.5 and 0.75
and mF1 over IoU 0.50:0.95, each the harmonic mean of image-averaged precision and recall; SDs over --B resamples of the
test images (seed --seed); 'abs' is the number of boxes per image on categories absent from the image.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def log(msg):
    print(f'[evaluate {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cmd_run(a):
    import torch
    from PIL import Image
    from sfid import SFID
    from sfid.benchmark import VOCABULARY, query_only, read_jsonl
    records = read_jsonl(a.records)
    suites = {r['suite'] for r in records}
    if len(suites) != 1:
        raise ValueError(f'{a.records}: records of several datasets {sorted(suites)}')
    mine = [r for i, r in enumerate(records) if i % a.shards == a.shard]
    done = read_jsonl(a.out) if a.out.exists() else []
    if [d['uid'] for d in done] != [r['uid'] for r in mine[:len(done)]]:
        raise ValueError(f'{a.out} holds rows that are not a prefix of shard {a.shard}/{a.shards} of {a.records}')
    log(f'{len(mine)} images in shard {a.shard}/{a.shards} of {a.records}; {len(done)} already in {a.out}')
    if len(done) == len(mine):
        return
    model = SFID.from_pretrained(a.weights, grounder=a.grounder, config=a.config)
    vocabulary = VOCABULARY[a.protocol]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('a') as f:
        for r in mine[len(done):]:
            path = a.image_dir / r['file_name']
            with Image.open(path) as im:
                image = im.convert('RGB')
            if image.size != (int(r['width']), int(r['height'])):
                raise ValueError(f"{r['uid']}: image {image.size}, record {(r['width'], r['height'])}")
            query = query_only(r, vocabulary)
            if a.device_sync:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.detect(image, query['class_specs'], protocol=a.protocol, dataset=r['suite'],
                               refine=not a.no_refine, uid=r['uid'])
            if a.device_sync:
                torch.cuda.synchronize()
            row = dict(uid=r['uid'], suite=r['suite'], query=query, predictions=out['predictions'],
                       detections=out['detections'], stats=out['stats'], seconds=time.perf_counter() - t0)
            if a.keep_candidates:
                row['candidates'] = out['candidates']
            f.write(json.dumps(row, allow_nan=False) + '\n')
            f.flush()
            log(f"{r['uid']}: {len(out['predictions'])} boxes, {row['seconds']:.3f} s")


def cmd_score(a):
    from sfid import metrics as M
    from sfid.benchmark import read_jsonl
    records = read_jsonl(a.records)
    preds = {}
    for p in a.predictions:
        for row in read_jsonl(p):
            if row['uid'] in preds:
                raise ValueError(f"{p}: a second row for {row['uid']}")
            preds[row['uid']] = row
    missing = [r['uid'] for r in records if r['uid'] not in preds]
    extra = sorted(set(preds) - {r['uid'] for r in records})
    if missing or extra:
        raise ValueError(f'predictions cover {len(preds)} images: {len(missing)} test images missing (e.g. '
                         f'{missing[:3]}), {len(extra)} not in the records (e.g. {extra[:3]})')
    outputs = [dict(uid=r['uid'], predictions=preds[r['uid']]['predictions']) for r in records]
    summary, per = M.score(records, outputs, 'boxes')
    P, Rc, A = M.arrays(records, per, outputs)
    boot = M.bootstrap(P, Rc, A, a.B, a.seed)
    result = dict(records=str(a.records), images=len(records), predictions=[str(p) for p in a.predictions],
                  bootstrap=dict(B=a.B, seed=a.seed, unit='test image'), metrics=boot,
                  class_aware=summary['scores']['class_aware'], invalid_geometry_outputs=summary['invalid_geometry_outputs'])
    log(', '.join(f'{k} {v[0]:.2f} +- {v[1]:.2f}' for k, v in boot.items()) + f' ({len(records)} images)')
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1) + '\n')
        log(f'wrote {a.out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--weights', type=Path, required=True)
    r.add_argument('--records', type=Path, required=True)
    r.add_argument('--image-dir', type=Path, required=True)
    r.add_argument('--protocol', choices=('annotated', 'all'), required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--shard', type=int, default=0)
    r.add_argument('--shards', type=int, default=1)
    r.add_argument('--no-refine', action='store_true', help='decode without the pixel refiner (its own selection)')
    r.add_argument('--grounder', type=Path, default=None)
    r.add_argument('--config', type=Path, default=None)
    r.add_argument('--keep-candidates', action='store_true')
    r.add_argument('--device-sync', action='store_true', help='synchronize the GPU around each image (timing)')
    s = sub.add_parser('score')
    s.add_argument('--records', type=Path, required=True)
    s.add_argument('--predictions', type=Path, nargs='+', required=True)
    s.add_argument('--B', type=int, default=2000)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    if a.cmd == 'run':
        if not 0 <= a.shard < a.shards:
            raise ValueError(f'shard {a.shard} of {a.shards}')
        cmd_run(a)
    else:
        cmd_score(a)


if __name__ == '__main__':
    main()
