#!/usr/bin/env python3
"""Download the two NVIDIA files that SFID's parser and scorer read, at the pinned commit, and check their SHA-256.

  inference_grounding_ddp.py  (LocateAnything's answer parser)   NVlabs/Eagle @ 783f656, Embodied/evaluation/
  other_metric.py             (LocateAnything's dense metrics)    NVlabs/Eagle @ 783f656, Embodied/evaluation/metrics/
They are cached under $SFID_CACHE (default ~/.cache/sfid)/nvidia/<commit>/. They are not part of this repository: their
headers prohibit redistribution without NVIDIA's agreement, so each user downloads them from NVIDIA's public repository
and they stay subject to NVIDIA's terms. --from-dir caches copies from a local folder instead (hash-checked the same way).
A file whose hash differs is refused. No torch import.

  python scripts/fetch_nvidia_files.py [--from-dir <folder holding both files>]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sfid import nvidia_files  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--from-dir', type=Path, default=None, help='a local folder holding both files')
    a = ap.parse_args()
    if a.from_dir is not None:
        paths = nvidia_files.copy_from(a.from_dir)
    else:
        paths = [nvidia_files.ensure(name) for name in nvidia_files.FILES]
    for p in paths:
        print(f'verified {p}', flush=True)


if __name__ == '__main__':
    main()
