#!/usr/bin/env python3
"""Upload SFID's released weights and model card to the Hugging Face Hub. Run it only when the authors decide to publish.

  python hf/upload.py --repo abhijit2k01/SFID-LocateAnything-3B --weights <folder of scripts/export_weights.py> \
      --visibility private|public --token-file <path> [--dry-run]

It uploads:
  the weights: address_head.safetensors, verifier.safetensors, refiner.safetensors, sfid_heads.json
  hf/README.md, as the model card
  configs/sfid.json
  LICENSE
  assets/gifs/list_vs_map.gif and sfid_steps.gif, under assets/

Rules:
  - The visibility has no default, so the caller always chooses it.
  - The token is read from --token-file and never printed.
  - Before uploading, the script checks every weight file against the sha256 recorded in the folder's
    export_report.json.
  - --dry-run lists what would be uploaded and stops.
  - Any failure raises.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_FILES = ('address_head.safetensors', 'verifier.safetensors', 'refiner.safetensors', 'sfid_heads.json')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def plan(weights: Path) -> list[tuple[Path, str]]:
    """The files to upload, with the weights checked against export_report.json (parts.<part>.sha256, meta_sha256)."""
    report = json.loads((weights / 'export_report.json').read_text())
    expected = {report['parts'][part]['file']: report['parts'][part]['sha256']
                for part in ('address_head', 'verifier', 'refiner')}
    expected['sfid_heads.json'] = report['meta_sha256']
    files = []
    for name in WEIGHT_FILES:
        p = weights / name
        if not p.is_file():
            raise FileNotFoundError(f'missing weight file {p}')
        if sha256(p) != expected[name]:
            raise ValueError(f'{p}: sha256 differs from export_report.json')
        files.append((p, name))
    files += [(ROOT / 'hf' / 'README.md', 'README.md'), (ROOT / 'configs' / 'sfid.json', 'configs/sfid.json'),
              (ROOT / 'LICENSE', 'LICENSE'),
              (ROOT / 'assets' / 'gifs' / 'list_vs_map.gif', 'assets/list_vs_map.gif'),
              (ROOT / 'assets' / 'gifs' / 'sfid_steps.gif', 'assets/sfid_steps.gif')]
    for p, _ in files:
        if not p.is_file():
            raise FileNotFoundError(f'missing file {p}')
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--visibility', choices=('private', 'public'), required=True)
    ap.add_argument('--token-file', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    files = plan(a.weights)
    total = sum(p.stat().st_size for p, _ in files)
    print(f'[upload] {a.repo} ({a.visibility}): {len(files)} files, {total / 1e6:.1f} MB')
    for p, dst in files:
        print(f'  {dst:32s} <- {p}')
    if a.dry_run:
        print('[upload] dry run: nothing uploaded')
        return

    from huggingface_hub import HfApi
    token = a.token_file.read_text().strip()
    api = HfApi(token=token)
    api.create_repo(a.repo, repo_type='model', private=(a.visibility == 'private'), exist_ok=True)
    for p, dst in files:
        api.upload_file(path_or_fileobj=str(p), path_in_repo=dst, repo_id=a.repo, repo_type='model',
                        commit_message=f'Add {dst}')
        print(f'[upload] {dst}')
    print(f'[upload] done: https://huggingface.co/{a.repo}')


if __name__ == '__main__':
    sys.exit(main())
