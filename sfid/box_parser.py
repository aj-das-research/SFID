# SFID release. The parser of the grounder's answers. parse_answer is new code of this release, written from the answer
# format of LocateAnything; tests/test_box_parser.py pins its behaviour. On every answer string the paper's SFID runs
# recorded it gives the outcome of the parser the paper's harness used (SFID research repository,
# eval/release/check_box_parser.py). The rest is copied, with the edit listed, from the SFID research repository (whose
# harness is adapted from mbzuai-oryx/PID @ 81dd3e89bd8f, paper_evaluation/LA-Rex-Protocol-Eval-v3, Apache-2.0):
#   eval/la_rex_dev/native_parser.py @ 052f31a  la_native (edit: the answer is parsed by parse_answer)
#   eval/la_rex_dev/parsing.py @ 043c354        geometry, invalid_prediction (unchanged)
#   eval/la_rex_dev/common.py @ 73ea0dd         norm_label, canonical (unchanged)
"""The grounder's box answers to boxes in pixels.

Answer format: a category, then its coordinate blocks, written back to back,

    <ref>small vehicle</ref><box><x1><y1><x2><y2></box><box><x1><y1><x2><y2></box>...

with coordinates in bins of 1/1000 of the image side; a block of two numbers is a point and '<box>None</box>' states
that the category is absent. parse_answer reads it as follows.
  - A labelled run is '<ref>LABEL</ref>' followed immediately by one or more '<box>...</box>' blocks; nothing may stand
    between them. LABEL is one or more characters other than '<', kept as written (no stripping, no case folding). A run
    ends at the first character that does not start another block; a block ends at its first '</box>' and does not span
    a line break. Coordinate blocks before the first '<ref>' or after a gap belong to no run and are ignored.
  - In a run, a coordinate block is '<box>' followed by one or more number tokens and '</box>', whitespace allowed
    around each token and inside its brackets. A number is ASCII digits with an optional decimal part ('7', '0.5',
    '007'; not '-1', '+1', '1e3', '.5' or '1.'). Blocks of any other content ('None' included) are skipped; of nested
    openings the innermost counts ('<box><1><2><box><3><4></box>' holds the point 3, 4 only).
  - A block with a number above 10000, or with a count of numbers other than 2 or 4, is skipped.
  - A number v becomes the pixel coordinate max(0, min(v * side / 1000, side - 1)), with the image width as side for x
    and its height for y. A box takes the smaller of its two converted x values as x1 and the larger as x2 (Python's
    min and max, so the first of two equal values), and the same for y.
  - The result maps each label, in the order of the first run that kept a block for it, to its points and boxes. Each
    run adds its points first, then its boxes, each in answer order; a run whose label was seen before adds to that
    label's list.
la_native maps the labels to the requested categories and checks the geometry: boxes with no area are kept as invalid
predictions (false positives), never repaired.
"""
import math
import re

# ------------------------------------------------------------------------------------------------- new: parse_answer
RUN = re.compile(r'<ref>([^<]+)</ref>((?:<box>.*?</box>)+)')
COORDINATE_BLOCK = re.compile(r'<box>((?:\s*<\s*[0-9]+(?:\.[0-9]+)?\s*>)+)\s*</box>')
NUMBER = re.compile(r'[0-9]+(?:\.[0-9]+)?')
BINS = 1000            # coordinates are written in bins of 1/1000 of the image side
MAX_NUMBER = 10000     # a block holding a larger number is skipped


def to_pixels(value, side):
    """A coordinate bin to a pixel coordinate on an axis of length side (clamped to the image)."""
    return max(0, min(value * side / BINS, side - 1))


def parse_answer(raw, width, height):
    """{label: [point [x, y] or box [x1, y1, x2, y2] in pixels, ...]} of one answer string (format: module docstring)."""
    if not isinstance(raw, str):
        raise TypeError(f'an answer is a string, got {type(raw).__name__}')
    out = {}
    for run in RUN.finditer(raw):
        points, boxes = [], []
        for block in COORDINATE_BLOCK.finditer(run.group(2)):
            values = [float(v) for v in NUMBER.findall(block.group(1))]
            if len(values) not in (2, 4) or any(v > MAX_NUMBER for v in values):
                continue
            if len(values) == 2:
                points.append([to_pixels(values[0], width), to_pixels(values[1], height)])
            else:
                xa, ya = to_pixels(values[0], width), to_pixels(values[1], height)
                xb, yb = to_pixels(values[2], width), to_pixels(values[3], height)
                boxes.append([min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)])
        if points or boxes:
            out.setdefault(run.group(1), []).extend(points + boxes)
    return out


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
def la_native(raw, specs, size, kind, address_label=None):
    # PID's extent identity is an input address, not an inferred or GT-assigned label.
    if address_label is not None and '<ref>' not in raw:
        raw = f'<ref>{address_label}</ref>' + raw
    grouped = parse_answer(raw, *size)   # release edit: parse_answer replaces the research harness's parser call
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
