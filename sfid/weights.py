"""The three trained parts of SFID as released: safetensors (inference weights only) plus sfid_heads.json (the values the
runtime needs and checks). New code of the release; it replaces the research states, which also held optimizer state.

  address_head.safetensors  OLAHead(depth=2)
  verifier.safetensors      SecondStage()
  refiner.safetensors       PixRef(n_categories, depth=18), its (dataset, category) vocabulary in sfid_heads.json
Loading checks every file's sha256 against sfid_heads.json, loads every state strictly, checks the parameter counts,
and checks that the verifier was trained on drafts of exactly this address head. Any mismatch raises."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

FORMAT = 'sfid-heads/1'
FILES = {'address_head': 'address_head.safetensors', 'verifier': 'verifier.safetensors',
         'refiner': 'refiner.safetensors'}
META = 'sfid_heads.json'


def _log(msg: str) -> None:
    print(f'[sfid.weights {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build(part: str, meta: dict) -> torch.nn.Module:
    """An untrained module of one part with the architecture recorded in sfid_heads.json."""
    from . import address_head, refiner, verifier
    kwargs = dict(meta['kwargs'])
    if part == 'address_head':
        return address_head.OLAHead(**kwargs)
    if part == 'verifier':
        return verifier.SecondStage(**kwargs)
    if part == 'refiner':
        return refiner.PixRef(len(meta['vocabulary']), **kwargs)
    raise KeyError(f'unknown part {part!r}')


def check_constants(meta: dict) -> None:
    """The refiner's crop and bin constants of the code must equal those it was trained with."""
    from . import refiner
    have = dict(CTX=refiner.CTX, S_MIN=refiner.S_MIN, R=refiner.R, BINS=refiner.BINS)
    if have != meta['constants']:
        raise ValueError(f"refiner constants {have} differ from the trained ones {meta['constants']}")


def save_state_dict(module: torch.nn.Module, path: Path) -> None:
    from safetensors.torch import save_file
    state = {k: v.detach().contiguous().cpu() for k, v in module.state_dict().items()}
    save_file(state, str(path), metadata={'format': 'pt'})


@dataclass
class Heads:
    address_head: torch.nn.Module
    verifier: torch.nn.Module
    refiner: torch.nn.Module
    vocabulary: dict          # (dataset, category) -> refiner category index
    meta: dict
    folder: str


def load_heads(folder: str | Path, device: str | torch.device) -> Heads:
    """The three parts from a folder written by scripts/export_weights.py, in evaluation mode on `device`."""
    from safetensors.torch import load_file
    folder = Path(folder)
    meta_path = folder / META
    if not meta_path.is_file():
        raise FileNotFoundError(f'{meta_path} not found: not an SFID weights folder')
    meta = json.loads(meta_path.read_text())
    if meta.get('format') != FORMAT:
        raise ValueError(f"{meta_path}: format {meta.get('format')!r}, expected {FORMAT!r}")
    modules, shas = {}, {}
    for part, name in FILES.items():
        m = meta[part]
        path = folder / name
        if m['file'] != name:
            raise ValueError(f"{meta_path}: {part} file {m['file']!r}, expected {name!r}")
        shas[part] = sha256_file(path)
        if shas[part] != m['sha256']:
            raise ValueError(f"{path}: sha256 {shas[part]}, sfid_heads.json says {m['sha256']}")
        module = build(part, m)
        state = load_file(str(path))
        module.load_state_dict(state, strict=True)
        n = sum(p.numel() for p in module.parameters())
        if n != m['parameters']:
            raise ValueError(f"{part}: {n} parameters, sfid_heads.json says {m['parameters']}")
        modules[part] = module.to(device).eval()
    if meta['verifier']['drafter_sha256'] != shas['address_head']:
        raise ValueError(f"the verifier was trained on drafts of address head {meta['verifier']['drafter_sha256'][:12]}, "
                         f"not of {shas['address_head'][:12]} ({folder / FILES['address_head']})")
    check_constants(meta['refiner'])
    vocab = {tuple(k): i for i, k in enumerate(meta['refiner']['vocabulary'])}
    if len(vocab) != len(meta['refiner']['vocabulary']):
        raise ValueError('refiner vocabulary has duplicate keys')
    _log(f"heads from {folder}: address head {meta['address_head']['parameters']:,}, verifier "
         f"{meta['verifier']['parameters']:,}, refiner {meta['refiner']['parameters']:,} parameters "
         f"({len(vocab)} refiner categories); hashes checked")
    return Heads(address_head=modules['address_head'], verifier=modules['verifier'], refiner=modules['refiner'],
                 vocabulary=vocab, meta=meta, folder=str(folder))
