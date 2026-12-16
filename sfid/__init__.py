"""SFID: Space-Factorized Instance Decoding (code release).

SFID decodes with a frozen grounder (LocateAnything-3B fine-tuned by PID) and adds three small trained parts: an address
head that drafts object centres for every square in one read, a set verifier that rescores the candidates of an image as a
set, and a pixel refiner that tightens small boxes from a full-resolution crop.

The grounder's weights are not part of this package: they carry NVIDIA's non-commercial license (see NOTICE).

    from sfid import SFID
    model = SFID.from_pretrained('<folder with the released heads>')
    out = model.detect(image, ['small vehicle'], protocol='annotated', dataset='DOTAv2')

Importing this package does not import torch; SFID is loaded on first access.
"""
__version__ = '0.1.0'
__all__ = ['SFID', '__version__']


def __getattr__(name):
    if name == 'SFID':
        from .pipeline import SFID
        return SFID
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
