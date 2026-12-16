# SFID release. Fetches the two NVIDIA files that SFID's parser and scorer read, at the commit and SHA-256 the paper's
# runs pinned. Copied from the SFID research repository, eval/la_rex_dev/prepare.py @ 73ea0dd (evidence(): the URLs, the
# download and the hash checks) with the pins of eval/la_rex_dev/common.py @ 73ea0dd (LA_PIN, SCORER_SHA) and
# eval/la_rex_dev/native_parser.py @ 052f31a (SOURCE_SHA); itself adapted from mbzuai-oryx/PID @ 81dd3e89bd8f
# (Apache-2.0), paper_evaluation/LA-Rex-Protocol-Eval-v3/prepare.py.
# Edits: the files go to a user cache folder (SFID_CACHE, default ~/.cache/sfid) instead of the harness folder; they are
# fetched at first use or by scripts/fetch_nvidia_files.py; a local copy can be given explicitly (it is hash-checked
# like a download).
# The NVIDIA files are not part of this repository: their headers prohibit redistribution without NVIDIA's agreement.
# They are downloaded from NVIDIA's public repository on the user's machine and stay subject to NVIDIA's terms (NOTICE).
"""The pinned NVIDIA files of SFID's parser and scorer: download, cache and SHA-256 check. No torch import."""
from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path

REPOSITORY = 'NVlabs/Eagle'
REVISION = '783f656d127ee498137b5ff52603ce36c292d317'
FILES = {
    # name: (path in NVlabs/Eagle, sha256)
    'inference_grounding_ddp.py': ('Embodied/evaluation/inference_grounding_ddp.py',
                                   '0a08b029a2633b6293eb0428a806c08041a352e497a917fea84d32d6472c40ac'),
    'other_metric.py': ('Embodied/evaluation/metrics/other_metric.py',
                        '86999ceb31eafd64da5111c0545bee66a2fe9bca2eb2ca68d993d043d1858a36'),
}


def _log(msg: str) -> None:
    print(f'[sfid.nvidia_files {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def url(name: str) -> str:
    path, _ = FILES[name]
    return f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/{path}'


def cache_dir() -> Path:
    return Path(os.environ.get('SFID_CACHE', Path.home() / '.cache' / 'sfid')).expanduser() / 'nvidia' / REVISION


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_checked(name: str, content: bytes, origin: str) -> Path:
    want = FILES[name][1]
    got = sha256_bytes(content)
    if got != want:
        raise ValueError(f'{name} from {origin}: sha256 {got}, expected {want} (NVlabs/Eagle @ {REVISION}); '
                         f'the file is not the one SFID was evaluated with and is not used')
    target = cache_dir() / name
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f'.{os.getpid()}.tmp')
    tmp.write_bytes(content)
    tmp.replace(target)
    _log(f'{name}: {len(content)} bytes from {origin}, sha256 checked, cached at {target}')
    return target


def ensure(name: str, download: bool = True) -> Path:
    """The verified local path of one NVIDIA file. A cached copy is hash-checked on every call; a missing one is
    downloaded from NVIDIA's repository at the pinned commit when download=True. Any mismatch raises."""
    if name not in FILES:
        raise KeyError(f'unknown NVIDIA file {name!r}; known: {sorted(FILES)}')
    target = cache_dir() / name
    if target.exists():
        got = sha256_bytes(target.read_bytes())
        if got != FILES[name][1]:
            raise ValueError(f'cached {target} has sha256 {got}, expected {FILES[name][1]}; delete it and fetch again')
        return target
    if not download:
        raise FileNotFoundError(f'{target} is missing: run python scripts/fetch_nvidia_files.py')
    source = url(name)
    _log(f'{name}: downloading {source}')
    try:
        content = urllib.request.urlopen(source, timeout=60).read()
    except Exception as exc:
        raise RuntimeError(f'downloading {source} failed: {exc!r}') from exc
    return _write_checked(name, content, source)


def copy_from(folder: str | Path) -> list[Path]:
    """Cache both files from a local folder that holds them (each hash-checked as a download is)."""
    out = []
    for name in FILES:
        path = Path(folder) / name
        if not path.is_file():
            raise FileNotFoundError(f'{path} is missing')
        out.append(_write_checked(name, path.read_bytes(), str(path)))
    return out
