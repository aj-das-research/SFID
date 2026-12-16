"""SFID's decoding configuration (configs/sfid.json): loading and validation. New code of the release.

Two protocols, as in the paper:
  annotated  the request names the categories present in the image (the benchmarks' given-list protocol);
             a draft's score is the address head's m;
  all        the request names every category of the vocabulary, present or not; a draft's score is m times the
             grounder's presence probability at its decision slot, calibrated by Platt scaling.
Each protocol has a draft threshold and the selection cell (theta, kappa, tau_final) fitted on development images, with
the pixel refiner ('protocols') and without it ('without_refiner'). Any missing, extra or ill-typed key raises."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'sfid.json'
PROTOCOLS = ('annotated', 'all')

_SCHEMA = {
    'format': str,
    'grounder': {'repo_id': str, 'revision': str, 'export_identity': dict, 'dtype': str, 'vision_attention': str,
                 'image_token_limit': int, 'fp32_rope_cache': bool, 'files_sha256': dict, 'weights_sha256': dict},
    'first_pass': {'layers': list},
    'drafts': {'max_drafts': int, 'platt': {'a': float, 'b': float}},
    'box_step': {'max_drafts_per_call': int},
    'refiner': {'gate_px': (int, float), 'weight': float},
    'protocols': {p: {'tau_draft': float, 'presence_weighting': bool, 'theta': (float, type(None)),
                      'kappa': (float, type(None)), 'tau_final': float} for p in PROTOCOLS},
    'without_refiner': {p: {'theta': (float, type(None)), 'kappa': (float, type(None)), 'tau_final': float}
                        for p in PROTOCOLS},
}


def _check(value, schema, where):
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise TypeError(f'config {where}: expected an object, got {type(value).__name__}')
        missing, extra = sorted(set(schema) - set(value)), sorted(set(value) - set(schema))
        if missing or extra:
            raise KeyError(f'config {where}: missing keys {missing}, unknown keys {extra}')
        for key, sub in schema.items():
            _check(value[key], sub, f'{where}.{key}')
        return
    if schema is float:
        schema = (int, float)
    if isinstance(value, bool) and schema in ((int, float), int):
        raise TypeError(f'config {where}: expected a number, got a boolean')
    if not isinstance(value, schema):
        raise TypeError(f'config {where}: expected {schema}, got {type(value).__name__} ({value!r})')


def load_config(path: str | Path | None = None) -> dict:
    """The validated configuration (default: configs/sfid.json of this repository)."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f'SFID configuration {path} not found; pass config=<path to sfid.json>')
    cfg = json.loads(path.read_text())
    _check(cfg, _SCHEMA, 'root')
    if cfg['format'] != 'sfid-config/1':
        raise ValueError(f"config {path}: format {cfg['format']!r}, expected 'sfid-config/1'")
    for p in PROTOCOLS:
        c = cfg['protocols'][p]
        if not 0.0 < c['tau_draft'] < 1.0 or not 0.0 <= c['tau_final'] <= 1.0:
            raise ValueError(f'config {path}: thresholds of protocol {p} outside (0, 1): {c}')
    if cfg['box_step']['max_drafts_per_call'] < 1 or cfg['drafts']['max_drafts'] < 1:
        raise ValueError(f'config {path}: draft caps must be positive')
    cfg['_path'] = str(path)
    return cfg


def protocol_settings(cfg: dict, protocol: str, refine: bool) -> dict:
    """The draft threshold, presence weighting and selection cell of one protocol, with or without the refiner."""
    if protocol not in PROTOCOLS:
        raise ValueError(f'unknown protocol {protocol!r}; choose one of {PROTOCOLS}')
    p = dict(cfg['protocols'][protocol])
    if not refine:
        p.update(cfg['without_refiner'][protocol])
    return p
