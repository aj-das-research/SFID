---
license: apache-2.0
library_name: pytorch
pipeline_tag: object-detection
base_model: shubhampatle/ParallelInstanceDecoding-LocateAnything-3B
base_model_relation: adapter
datasets:
- ML4Sustain/LAE-1M
metrics:
- f1
tags:
- visual-grounding
- object-detection
- remote-sensing
- vision-language-model
- dense-detection
---

# SFID: Space-Factorized Instance Decoding for LocateAnything-3B

SFID turns a frozen vision–language grounder into a dense detector. It addresses every object of the image in one
read, boxes all of them in one packed pass, and keeps one box per object with a set verifier. Decoding therefore takes
**two passes of the language model, however many objects the scene holds**.

This repository holds SFID's three trained parts for PID's LocateAnything-3B. The code is at
[github.com/aj-das-research/SFID](https://github.com/aj-das-research/SFID).

![A list grounder writes one object per pass while SFID boxes every object in two passes](assets/list_vs_map.gif)

*The same DOTAv2 tile on one clock: a grounder that writes a list (PID) needs 92 passes and 3.18 s, SFID 2 passes and
1.43 s (one RTX PRO 6000; the list's passes are spaced evenly within its measured time).*

## Files

| File | What | Parameters |
|---|---|---:|
| `address_head.safetensors` | address head: centres per 14-pixel square from the grounder's first pass | 6,979,002 |
| `verifier.safetensors` | set verifier: rescores all candidates of an image jointly | 7,078,190 |
| `refiner.safetensors` | pixel refiner: re-reads small boxes at full resolution | 30,604,805 |
| `sfid_heads.json` | architecture, values the runtime checks, hashes | – |
| `configs/sfid.json` | thresholds of both protocols and the pinned grounder revision | – |

The frozen grounder is not in this repository. SFID downloads PID's public export,
[`shubhampatle/ParallelInstanceDecoding-LocateAnything-3B`](https://huggingface.co/shubhampatle/ParallelInstanceDecoding-LocateAnything-3B),
at a pinned revision.

## Usage

```bash
git clone https://github.com/aj-das-research/SFID.git && cd SFID && pip install -e .
hf download abhijit2k01/SFID-LocateAnything-3B --local-dir sfid_weights
```

```python
from sfid import SFID

model = SFID.from_pretrained("sfid_weights")
out = model.detect("tile.png", ["small vehicle", "ship"], protocol="annotated", dataset="DOTAv2")
for det in out["detections"]:
    print(det["label"], det["box"], round(det["score"], 3))
```

The pixel refiner knows the 38 categories of DIOR and DOTAv2. For other categories, pass `refine=False`.

## Results

DIOR (586 images) and DOTAv2 (874 tiles), full test sets, each image asked for its annotated categories.

| Model | DIOR F1@50 | DIOR mF1 | DOTAv2 F1@50 | DOTAv2 mF1 |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 64.7 | 43.1 | 40.3 | 20.2 |
| Rex-Omni-3B | 55.2 | 41.3 | 70.3 | 42.6 |
| LA-ISO | 76.3 | 60.5 | 62.7 | 37.8 |
| PID | 80.9 | 65.0 | 67.4 | 42.9 |
| **SFID** | **85.4** | **69.1** | **75.6** | **50.4** |
| *Skyline: LAE-DINO, all categories* | 89.8 | 76.4 | 82.2 | 58.7 |

The skyline is a detector trained for aerial images and prompted with every category. It is reported as a reference,
not as a grounder. On dense DOTAv2 tiles, SFID needs 1.26 s per image against 2.68 s for PID (one RTX PRO 6000, BF16).

![SFID step by step](assets/sfid_steps.gif)

## Training

The three parts were trained on frozen states of the grounder, on 14,000 training images of LAE-FOD (DIOR and DOTAv2).

| Part | Images | Updates × batch |
|---|---|---|
| Address head | 6,000 | 2,250 × 8 |
| Set verifier | 8,000 further | released after 1,500 of 2,000 updates × 8 |
| Pixel refiner | the 14,000 of both | 10,500 × 8 |

The refiner starts from torchvision's ImageNet ResNet-18. The training scripts are in the code repository.

## Limitations

- At most 288 drafts are boxed per image, so the densest scenes lose objects.
- The refiner's vocabulary is closed (DIOR and DOTAv2).
- SFID is trained for one grounder and evaluated on aerial benchmarks.

## License

The three trained parts in this repository are under the Apache License 2.0. They run on LocateAnything-3B, which NVIDIA
licenses for non-commercial research and evaluation use only. The grounder must be obtained and used under those terms.

## Citation

```bibtex
@article{das2026sfid,
  title  = {{VLM} Grounders Should Factorize over Space},
  author = {Das, Abhijit and Razzak, Imran},
  year   = {2026}
}
```
