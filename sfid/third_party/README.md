# Third-party code used by SFID's address head

Pinned copies; each file names its upstream source in its header.

| File | Upstream source | Commit | License | Changes |
|---|---|---|---|---|
| `sam_transformer.py` | https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/segment_anything/modeling/transformer.py | dca509fe793f601edb92606367a655c15ac00fdf | Apache-2.0 (`LICENSE-segment-anything`) | the import of `MLPBlock` points at `sam_common.py` |
| `sam_common.py` | https://github.com/facebookresearch/segment-anything/blob/dca509fe793f601edb92606367a655c15ac00fdf/segment_anything/modeling/common.py | same | Apache-2.0 (`LICENSE-segment-anything`) | none |
| `centernet.py` | https://github.com/xingyizhou/CenterNet/blob/4c50fd3a46bdf63dbf2082c5cbb3458d39579e6c/src/lib/models/losses.py, models/utils.py, utils/image.py | 4c50fd3a46bdf63dbf2082c5cbb3458d39579e6c | MIT (`LICENSE-CenterNet`) | only the listed functions are copied, unchanged |
