#!/usr/bin/env python3
"""Check that this package reproduces the predictions recorded by the paper's runs (GPU).

Runs SFID (PID's public export as the grounder, the released heads) on N test images per dataset and compares, image by
image, its predictions with those of a recorded run in the paper's harness layout (<run>/plan.json and
<run>/predictions/pid/boxes/<DIOR|DOTAv2>/shard*.jsonl). An image passes when both hold the same predictions: the same
number, each recorded box matched by a box of the same category whose coordinates differ by at most --tol px (1e-3), the
same invalid-geometry entries. The report also gives whether the order is the same and the largest differences of the
candidates before the selection (the verifier's boxes and confidences, the box step's boxes and box probabilities, the
refiner's boxes and scores), which locate any difference. Each image's sha256 is checked against the run's plan, and
each image's request is the recorded one (checked against the protocol's rule).
--refine on compares with a run of SFID (with the pixel refiner); --refine off with a run of SFID without it.
Images: <image-root>/<DIOR|DOTAv2>/images/<file_name>. Records: <records-dir>/<DIOR|DOTAv2>.jsonl (test records as in
scripts/evaluate.py). Exits with status 1 when any image fails.

  python scripts/verify_against_research.py --weights <heads> --grounder <export> --records-dir <records> \
      --image-root <benchmark images> --run <recorded run>/pid --protocol annotated --refine on --n 50 --out report.json
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = ('DIOR', 'DOTAv2')


def log(msg):
    print(f'[verify_against_research {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def maxdiff(a, b):
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def compare_predictions(ref, got, tol):
    """Same predictions as a multiset within tol (and whether in the same order)."""
    res = dict(n_recorded=len(ref), n_package=len(got))
    valid_r = [p for p in ref if 'hbox' in p]
    valid_g = [p for p in got if 'hbox' in p]
    inv_r = sorted(p['label'] for p in ref if 'hbox' not in p)
    inv_g = sorted(p['label'] for p in got if 'hbox' not in p)
    same_order = len(ref) == len(got) and all(
        r['label'] == g['label'] and (('hbox' in r) == ('hbox' in g)) and
        ('hbox' not in r or maxdiff(r['hbox'], g['hbox']) <= tol) for r, g in zip(ref, got))
    used, unmatched, worst = set(), [], 0.0
    for r in valid_r:
        best, bi = None, None
        for i, g in enumerate(valid_g):
            if i in used or g['label'] != r['label']:
                continue
            d = maxdiff(r['hbox'], g['hbox'])
            if best is None or d < best:
                best, bi = d, i
        if best is not None and best <= tol:
            used.add(bi)
            worst = max(worst, best)
        else:
            unmatched.append(dict(label=r['label'], hbox=r['hbox'], nearest_diff=best))
    res.update(same_order=same_order, matched=len(used), unmatched_recorded=unmatched[:5],
               unmatched_package=[valid_g[i] for i in range(len(valid_g)) if i not in used][:5],
               invalid_recorded=inv_r, invalid_package=inv_g, max_box_diff=worst,
               passed=not unmatched and len(used) == len(valid_g) and inv_r == inv_g)
    return res


def compare_candidates(ref_c, got_c, ref_px, refine):
    """Largest differences of the candidates before selection (same order expected: the order of the drafts)."""
    out = dict(n_recorded=len(ref_c), n_package=len(got_c))
    if len(ref_c) != len(got_c) or any(r['label'] != g['label'] for r, g in zip(ref_c, got_c)):
        out['aligned'] = False
        return out
    out['aligned'] = True
    for key in ('box', 'pid_box'):
        out[f'max_{key}_diff'] = max((maxdiff(r[key], g[key]) for r, g in zip(ref_c, got_c)), default=0.0)
    for key in ('conf_o2m', 'conf', 'p_box', 'mark', 'draft'):
        out[f'max_{key}_diff'] = max((abs(r[key] - g[key]) for r, g in zip(ref_c, got_c)), default=0.0)
    if refine:
        out['max_box_ref_diff'] = max((maxdiff(r['box_ref'], g['box_ref']) for r, g in zip(ref_px, got_c)), default=0.0)
        out['max_p_ref_diff'] = max((abs(r['p_ref'] - g['p_ref']) for r, g in zip(ref_px, got_c)), default=0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--grounder', type=Path, default=None)
    ap.add_argument('--config', type=Path, default=None)
    ap.add_argument('--records-dir', type=Path, required=True)
    ap.add_argument('--image-root', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True, help='a recorded run folder (holding plan.json and predictions/)')
    ap.add_argument('--protocol', choices=('annotated', 'all'), required=True)
    ap.add_argument('--refine', choices=('on', 'off'), required=True)
    ap.add_argument('--n', type=int, required=True, help='images per dataset (a seeded uniform sample, in test order)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tol', type=float, default=1e-3)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    refine = a.refine == 'on'

    import torch
    from PIL import Image
    from sfid import SFID
    from sfid.benchmark import VOCABULARY, query_only, read_jsonl

    plan = json.loads((a.run / 'plan.json').read_text())
    want_vocab = VOCABULARY[a.protocol]
    if plan.get('vocabulary', 'present') != want_vocab:
        raise ValueError(f"{a.run}: the run requested vocabulary {plan.get('vocabulary')!r}, protocol {a.protocol} "
                         f"requests {want_vocab!r}")
    if refine != bool(plan.get('ola4')):
        raise ValueError(f'{a.run}: the run is {"with" if plan.get("ola4") else "without"} the pixel refiner, '
                         f'--refine {a.refine} was asked')
    torch.set_num_threads(4)                      # as the paper's harness worker
    torch.set_grad_enabled(False)
    log(f'torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}; '
        f'TF32 matmul {torch.backends.cuda.matmul.allow_tf32}, cuDNN TF32 {torch.backends.cudnn.allow_tf32}')
    model = SFID.from_pretrained(a.weights, grounder=a.grounder, config=a.config, verify_grounder_weights=True)
    report = dict(run=str(a.run), protocol=a.protocol, refine=refine, n=a.n, seed=a.seed, tol=a.tol, datasets={},
                  images=[], software=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                           gpu=torch.cuda.get_device_name(0)))
    failures = 0
    for ds in DATASETS:
        records = read_jsonl(a.records_dir / f'{ds}.jsonl')
        recorded = {}
        for f in sorted((a.run / 'predictions' / 'pid' / 'boxes' / ds).glob('shard*.jsonl')):
            for row in read_jsonl(f):
                if row['uid'] in recorded:
                    raise RuntimeError(f'{f}: a second row for {row["uid"]}')
                recorded[row['uid']] = row
        if {r['uid'] for r in records} != set(recorded):
            raise RuntimeError(f'{ds}: the run records {len(recorded)} images, the test set has {len(records)}')
        hashes = {Path(p).name: v['sha256'] for p, v in plan['datasets'][ds]['images'].items()
                  if Path(p).parent.parent.name == ds}
        pick = set(r['uid'] for r in random.Random(a.seed).sample(records, min(a.n, len(records))))
        rows = [r for r in records if r['uid'] in pick]
        agg = dict(images=0, passed=0, same_order=0, max_box_diff=0.0, recorded_boxes=0, package_boxes=0)
        for r in rows:
            row = recorded[r['uid']]
            path = a.image_root / ds / 'images' / r['file_name']
            got_sha = sha256_file(path)
            if hashes.get(r['file_name']) != got_sha:
                raise ValueError(f'{path}: sha256 {got_sha}, the run used {hashes.get(r["file_name"])}')
            query = query_only(r, want_vocab)
            if query['class_specs'] != row['query']['class_specs']:
                raise ValueError(f"{r['uid']}: the recorded request {row['query']['class_specs']} is not the protocol's "
                                 f"{query['class_specs']}")
            with Image.open(path) as im:
                image = im.convert('RGB')
            if image.size != (int(r['width']), int(r['height'])):
                raise ValueError(f"{r['uid']}: image {image.size}, record {(r['width'], r['height'])}")
            t0 = time.perf_counter()
            out = model.detect(image, row['query']['class_specs'], protocol=a.protocol, dataset=ds, refine=refine,
                               uid=r['uid'])
            seconds = time.perf_counter() - t0
            cmp_p = compare_predictions(row['predictions'], out['predictions'], a.tol)
            ref_c = row['ola3']['candidates']
            ref_px = row['ola4']['candidates'] if refine else None
            cmp_c = compare_candidates(ref_c, out['candidates'], ref_px, refine)
            item = dict(uid=r['uid'], seconds=round(seconds, 3), predictions=cmp_p, candidates=cmp_c)
            report['images'].append(item)
            agg['images'] += 1
            agg['passed'] += cmp_p['passed']
            agg['same_order'] += cmp_p['same_order']
            agg['max_box_diff'] = max(agg['max_box_diff'], cmp_p['max_box_diff'])
            agg['recorded_boxes'] += cmp_p['n_recorded']
            agg['package_boxes'] += cmp_p['n_package']
            failures += not cmp_p['passed']
            log(f"{r['uid']}: {'PASS' if cmp_p['passed'] else 'FAIL'} {cmp_p['n_package']}/{cmp_p['n_recorded']} boxes, "
                f"max diff {cmp_p['max_box_diff']:.2e} px, same order {cmp_p['same_order']}; candidates "
                f"{cmp_c['n_package']}/{cmp_c['n_recorded']}"
                + (f", box {cmp_c['max_box_diff']:.2e}, conf_o2m {cmp_c['max_conf_o2m_diff']:.2e}" if cmp_c['aligned'] else
                   ', not aligned') + f' ({seconds:.2f} s)')
        report['datasets'][ds] = agg
        log(f'{ds}: {agg}')
    report['passed'] = failures == 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    log(f"wrote {a.out}: {'all images pass' if failures == 0 else f'{failures} images fail'}")
    sys.exit(0 if failures == 0 else 1)


if __name__ == '__main__':
    main()
