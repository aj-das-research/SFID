#!/usr/bin/env python3
"""Run SFID on one image and draw its boxes (GPU).

  python scripts/demo.py --weights <released heads folder> --image <image> --categories 'small vehicle' ship \
      --protocol annotated --dataset DOTAv2 --out boxes.png [--json boxes.json] [--grounder <local export folder>]
--protocol annotated: the request names the categories present in the image; all: every category of a vocabulary.
--prompts gives the request text of each category when it differs from its label (DIOR's 'storagetank' is requested
as 'storage tank'; the refiner's vocabulary is keyed by the label).
--dataset selects the refiner's vocabulary (DIOR or DOTAv2 for the released refiner); --no-refine decodes without the
pixel refiner, with the selection the paper reports for that variant (needed for categories outside the refiner's
vocabulary). The grounder is downloaded from Hugging Face at the pinned revision unless --grounder names a local copy.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--categories', nargs='+', required=True, help='category labels')
    ap.add_argument('--prompts', nargs='+', default=None, help='the request text of each category (default: its label)')
    ap.add_argument('--protocol', choices=('annotated', 'all'), required=True)
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--no-refine', action='store_true')
    ap.add_argument('--grounder', type=Path, default=None)
    ap.add_argument('--config', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None, help='PNG with the boxes drawn')
    ap.add_argument('--json', type=Path, default=None, help='the detections as JSON')
    a = ap.parse_args()

    from PIL import Image, ImageDraw
    from sfid import SFID

    if a.prompts is not None and len(a.prompts) != len(a.categories):
        raise ValueError(f'{len(a.prompts)} prompts for {len(a.categories)} categories')
    categories = [dict(canonical=c, prompt=p) for c, p in zip(a.categories, a.prompts or a.categories)]
    model = SFID.from_pretrained(a.weights, grounder=a.grounder, config=a.config)
    with Image.open(a.image) as im:
        image = im.convert('RGB')
    out = model.detect(image, categories, protocol=a.protocol, dataset=a.dataset, refine=not a.no_refine,
                       uid=a.image.name)
    s = out['stats']
    print(f"{a.image.name}: {len(out['detections'])} boxes from {s['marks']} drafts ({s['drafts']} above the threshold), "
          f"{len(out['candidates'])} candidates, {s['refined']} refined; times: drafts {s['seconds_to_drafts']:.3f} s, "
          f"box step {s['seconds_box_pass']:.3f} s, verifier {s['seconds_verifier']:.3f} s, refine and select "
          f"{s['seconds_refine_select']:.3f} s", flush=True)
    for d in out['detections']:
        box = 'invalid geometry' if d['box'] is None else '[' + ', '.join(f'{v:.1f}' for v in d['box']) + ']'
        print(f"  {d['label']:<24} {d['score']:.3f} {box}{' refined' if d['refined'] else ''}")
    if a.json is not None:
        a.json.write_text(json.dumps(dict(image=str(a.image), detections=out['detections'], presence=out['presence'],
                                          stats=s), indent=1))
        print(f'wrote {a.json}')
    if a.out is not None:
        draw = ImageDraw.Draw(image)
        for d in out['detections']:
            if d['box'] is not None:
                draw.rectangle(d['box'], outline=(255, 170, 0) if d['refined'] else (0, 200, 255), width=2)
        image.save(a.out)
        print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
