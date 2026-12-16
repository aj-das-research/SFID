# SFID release. LocateAnything's own answer parser, as the paper's runs parsed every box answer. Copied, with the edits
# listed, from the SFID research repository (whose harness is adapted from mbzuai-oryx/PID @ 81dd3e89bd8f,
# paper_evaluation/LA-Rex-Protocol-Eval-v3, Apache-2.0):
#   eval/la_rex_dev/native_parser.py @ 052f31a  released_parser, la_native (edit: the NVIDIA file comes from
#                                                sfid.nvidia_files, which checks its sha256, instead of the harness folder)
#   eval/la_rex_dev/parsing.py @ 043c354        geometry, invalid_prediction (unchanged)
#   eval/la_rex_dev/common.py @ 73ea0dd         norm_label, canonical (unchanged)
# The parse itself is NVIDIA's: four functions of Embodied/evaluation/inference_grounding_ddp.py (NVlabs/Eagle @ 783f656),
# executed from the user's verified download; their code is not part of this repository.
"""LocateAnything's native parser of box answers ('<ref>label</ref><box><x1><y1><x2><y2></box>' in 0-1000 bins)."""
import ast
import math
import re
from functools import lru_cache

from . import nvidia_files


# --------------------------------------------------------------------------------- research common.py (unchanged)
def norm_label(s):
    return ''.join(c.lower() for c in str(s) if c.isalnum())


def canonical(label, specs):
    matches = {s['canonical'] for s in specs if norm_label(label) in
               {norm_label(s[k]) for k in ('canonical', 'prompt', 'lae_name') if k in s}}
    if len(matches) > 1:
        raise ValueError('Ambiguous category alias')
    return next(iter(matches), None)


# -------------------------------------------------------------------------------- research parsing.py (unchanged)
def geometry(coords, size, dimension, normalized=False):
    if (not isinstance(coords, (list, tuple)) or len(coords) != dimension or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in coords)):
        return None
    if normalized:
        if any(x < 0 or x > 1000 for x in coords):
            return None
        coords = [v*size[i % 2]/1000 for i, v in enumerate(coords)]
    elif any(v < 0 or v > size[i % 2] for i, v in enumerate(coords)):
        return None
    if dimension == 4 and (coords[0] >= coords[2] or coords[1] >= coords[3]):
        return None
    return list(coords)


def invalid_prediction(label, raw_geometry, **extra):
    # Preserve an emitted candidate in the FP denominator without inventing usable coordinates.
    return dict(label=label, invalid_geometry=True, raw_geometry=str(raw_geometry), **extra)


# --------------------------------------------------------------------------- research native_parser.py (as listed)
@lru_cache(maxsize=1)
def released_parser():
    source = nvidia_files.ensure('inference_grounding_ddp.py')   # release edit: verified download, not the harness copy
    names = {'parse_bbox_with_labels', 'convert_normalized_point_to_absolute',
             'convert_normalized_bbox_to_absolute', 'parse_prediction'}
    nodes = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != names:
        raise ValueError('Missing released LA parser functions')
    namespace = {'re': re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['parse_prediction']


def la_native(raw, specs, size, kind, address_label=None):
    # PID's extent identity is an input address, not an inferred or GT-assigned label.
    if address_label is not None and '<ref>' not in raw:
        raw = f'<ref>{address_label}</ref>' + raw
    grouped = released_parser()(raw, *size)
    dimension = 4 if kind == 'boxes' else 2
    key = 'hbox' if kind == 'boxes' else 'point'
    predictions, errors = [], []
    for label, values in grouped.items():
        name = canonical(label, specs) or '__unmapped__'
        if name == '__unmapped__':
            errors.append('unknown_or_wrong_label')
        for coords in values:
            # Do not turn point responses into boxes or report collapsed boxes as usable.
            if geometry(coords, size, dimension) is None:
                predictions.append(invalid_prediction(name, coords))
                errors.append('invalid_geometry_after_native_parsing')
            else:
                predictions.append(dict(label=name, **{key: coords}))
    if not predictions and '<box>None</box>' not in raw:
        errors.append('no_native_geometry_or_null')
    return predictions, errors
