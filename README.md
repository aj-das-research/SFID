<div align="center">

# SFID: Space-Factorized Instance Decoding

**Vision–language grounders should factorize over space.**<br>
SFID turns a frozen grounder into a dense detector. It addresses every object of the image in one read, boxes all
of them in one packed pass, and keeps one box per object with a set verifier. Decoding therefore takes **two passes of
the language model, however many objects the scene holds**.

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) ·
[Weights](https://huggingface.co/abhijit2k01/SFID-LocateAnything-3B) · [Citation](#citation)

<img src="assets/gifs/list_vs_map.gif" width="900" alt="A list grounder writes one object per pass while SFID boxes every object in two passes">

<sub>The same DOTAv2 tile on one clock. A grounder that writes a list (PID) needs 92 passes and 3.18 s, and never
writes 22 of the 95 vehicles. SFID needs 2 passes and 1.43 s. Both totals are measured on one RTX PRO 6000; the list's
passes are spaced evenly within its measured time.</sub>

</div>

## Highlights

- **Constant decoding depth.** Pass 1 of the frozen grounder drafts an object centre in every 14-pixel square. Pass 2
  boxes all drafts at once with the grounder's own box step, packed into one sequence.
- **The most accurate VLM grounder on DIOR and DOTAv2.** SFID leads the strongest other grounder by 4.1 and 7.5 points
  of mF1. The 95% interval of every paired bootstrap margin excludes zero.
- **Faster where it matters.** On dense DOTAv2 tiles (more than 20 objects), SFID needs 1.26 s per image against 2.68 s
  for PID, on one RTX PRO 6000 in BF16 with the same frozen weights.
- **Small and modular.** Three trained networks with 44.7M parameters in total sit on a frozen 3B grounder whose
  weights and interface stay unchanged.

## How it works

<img src="assets/figures/fig2_arch_sfid.png" width="900" alt="SFID architecture">

1. **Address head.** It reads the patch features and the hidden states of the frozen grounder after its first pass.
   For every 14-pixel square, it predicts how many object centres the square holds and where they lie. Every likely
   centre becomes a *draft*.
2. **Packed box step.** Every draft becomes a short segment that holds its category and its point and attends only to
   the shared image prefix and to itself. All drafts are therefore boxed in one forward pass by the grounder's own,
   unchanged box step.
3. **Set verifier.** A small set transformer scores the candidates of an image jointly. Its many-to-one confidence
   rates how well each box fits its object.
4. **Pixel refiner.** It re-reads boxes whose longer side is below 128 pixels at full resolution and predicts each edge as a
   distribution over 17 positions. Selection then keeps the best box of each group of duplicates.

<div align="center">
<img src="assets/gifs/sfid_steps.gif" width="560" alt="SFID step by step on a crowded crop">
</div>

## Results

DIOR (586 images) and DOTAv2 (874 tiles), full test sets, each image asked for its annotated categories. F1 is the
harmonic mean of image-averaged precision and recall, and mF1 averages it over IoU 0.50:0.95. All numbers are our runs.

| Model | DIOR F1@50 | DIOR F1@75 | DIOR mF1 | DOTAv2 F1@50 | DOTAv2 F1@75 | DOTAv2 mF1 |
|---|---:|---:|---:|---:|---:|---:|
| *Vision–language grounders* | | | | | | |
| Qwen3-VL-4B | 65.5 | 45.7 | 44.7 | 42.0 | 18.3 | 20.9 |
| Qwen3-VL-8B | 64.7 | 44.7 | 43.1 | 40.3 | 17.5 | 20.2 |
| Rex-Omni-3B | 55.2 | 44.0 | 41.3 | 70.3 | 44.2 | 42.6 |
| LocateAnything-3B | 54.2 | 40.7 | 39.3 | 37.5 | 18.4 | 19.9 |
| LA-FT | 73.6 | 63.5 | 59.7 | 59.0 | 36.2 | 35.2 |
| LA-ISO | 76.3 | 64.3 | 60.5 | 62.7 | 39.4 | 37.8 |
| PID | 80.9 | 68.8 | 65.0 | 67.4 | 45.3 | 42.9 |
| **SFID (ours)** | **85.4** | **73.4** | **69.1** | **75.6** | **55.4** | **50.4** |
| *Open-set detectors* | | | | | | |
| Grounding DINO-T | 27.5 | 18.4 | 18.0 | 17.2 | 8.6 | 9.1 |
| LAE-DINO, annotated categories | 82.2 | 59.0 | 54.8 | 72.7 | 50.5 | 46.9 |
| *Skyline: LAE-DINO, all categories, list as filter* | 89.8 | 82.8 | 76.4 | 82.2 | 66.7 | 58.7 |

The skyline is a detector trained for aerial images and prompted with every category. It is reported as a reference
for what a dedicated aerial detector reaches, not as a grounder. When every image is asked for every category, SFID
still leads every other grounder, by 7.2 points of mF1 on DIOR and 6.3 on DOTAv2.

<img src="assets/figures/fig_cost_sfid.png" width="900" alt="Decoding depth and time per image">

<sub>(a) A list grounder needs one pass per object. SFID needs two on most of the 1,460 test images. On 202 dense
images, more than 256 drafts are boxed in two calls that do not depend on each other, which the plot counts as a third
pass, and three images without a draft need one. (b) Time per image on one RTX PRO 6000 in BF16 with the same weights, split into SFID's four
parts, and its ratio to PID with 95% intervals.</sub>

<div align="center">
<img src="assets/gifs/gallery.gif" width="560" alt="SFID on dense DIOR and DOTAv2 test images">
<br><sub>SFID's boxes (blue) on the annotations (dashed green) for the densest test images with at most 288 objects,
SFID's draft cap. Beyond the cap SFID misses many objects; see <a href="#limitations">Limitations</a>.</sub>
</div>

## Installation

SFID needs Python 3.10, a CUDA GPU with at least 12 GB of memory (11.8 GB at peak in our runs), and a CUDA 12.8 build of PyTorch.

```bash
git clone https://github.com/aj-das-research/SFID.git && cd SFID
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

The frozen grounder is PID's public export of LocateAnything-3B
([`shubhampatle/ParallelInstanceDecoding-LocateAnything-3B`](https://huggingface.co/shubhampatle/ParallelInstanceDecoding-LocateAnything-3B)).
SFID downloads it at the revision pinned in `configs/sfid.json` and checks its identity. It is distributed by its
authors under NVIDIA's licence, which allows research and evaluation use only.

## Quick start

```bash
hf download abhijit2k01/SFID-LocateAnything-3B --local-dir sfid_weights
python scripts/demo.py --weights sfid_weights --image tile.png --categories "small vehicle" ship \
    --protocol annotated --dataset DOTAv2 --out boxes.png --json boxes.json
```

```python
from sfid import SFID

model = SFID.from_pretrained("sfid_weights")
out = model.detect("tile.png", ["small vehicle", "ship"], protocol="annotated", dataset="DOTAv2")
for det in out["detections"]:
    print(det["label"], det["box"], round(det["score"], 3))
```

- `protocol="annotated"` asks only for the categories present in the image, as the benchmarks do. `protocol="all"`
  asks for every category of a vocabulary.
- The pixel refiner knows the 38 categories of DIOR and DOTAv2 (`dataset="DIOR"` or `"DOTAv2"`). For any other
  category, pass `refine=False`, which decodes with the selection the paper reports for SFID without the refiner.
  SFID never drops the refiner silently.

## Reproducing the paper

```bash
# GPU: SFID on every test image of a dataset (sharding with --shard/--shards)
python scripts/evaluate.py run --weights sfid_weights --records DIOR.jsonl --image-dir <DIOR images> \
    --protocol annotated --out preds/DIOR_annotated.jsonl
# CPU: F1@50, F1@75 and mF1 with bootstrap SDs over the test images (B = 2,000, seed 0)
python scripts/evaluate.py score --records DIOR.jsonl --predictions preds/DIOR_annotated*.jsonl --out DIOR.json
```

- **Data.** The test records hold the 586 DIOR images and 874 DOTAv2 tiles of LAE-FOD's evaluation files
  ([`ML4Sustain/LAE-1M`](https://huggingface.co/datasets/ML4Sustain/LAE-1M)), as rebuilt by PID.
- **Format.** `scripts/evaluate.py` documents the record format.
- **Hardware.** Exact reproduction assumes an RTX PRO 6000 with `torch==2.11.0+cu128`.
- **Verified.** On 50 DIOR images and 50 DOTAv2 tiles under each protocol, with and without the refiner (400 runs in
  all), this release reproduces every box of the paper's runs exactly: 6,241 boxes, maximum difference 0.0 pixels,
  in the same order. PID's public export equals the training checkpoint those runs restored, in all 769 parameters
  and 108 buffers.

## Training

The three parts train on frozen states of the grounder, on 14,000 LAE-FOD training images. No training image is
identical to a test image, which is checked by SHA-256 hash. On DOTAv2, as for PID and LAE-DINO, training tiles are cut
from the same scenes as most test tiles.

| Part | Script | Parameters | Images | Updates × batch |
|---|---|---:|---|---|
| Address head | `scripts/train_address_head.py` | 6,979,002 | 6,000 | 2,250 × 8 |
| Set verifier | `scripts/train_verifier.py` | 7,078,190 | 8,000 further | 2,000 × 8; released after 1,500 |
| Pixel refiner | `scripts/train_refiner.py` | 30,604,805 | the 14,000 of both | 10,500 × 8 |

- **Optimizer.** All three use AdamW. The address head and the verifier use weight decay 0.01, clipping at 1.0, a 3%
  warm-up and cosine decay to a tenth of the peak rate of 1e-4. The refiner uses weight decay 0.05, clipping at 10, 300
  warm-up updates and cosine decay to zero from 4e-4.
- **Export.** `scripts/export_weights.py` turns the training states into the released safetensors and checks every
  tensor bit for bit.
- **Reproducing the released verifier.** Train it with `--stop-after-steps 1500` in one uninterrupted job.

## Limitations

- **Dense scenes beyond the draft cap.** At most 288 drafts are boxed per image. On the 18 DOTAv2 tiles with more
  objects than that, SFID misses many; on the densest (1,074 objects), it finds 119.
- **Precise boxes on sparse tiles.** Most of the remaining gap to the skyline lies in false and loose boxes on tiles
  with few objects.
- **One grounder, one domain.** SFID is trained for PID's LocateAnything-3B and evaluated on aerial benchmarks. The
  address head and the verifier condition on the grounder's states, but the refiner's vocabulary is closed.

## License

- **This repository.** The code and the released weights of the address head, the verifier and the refiner are under
  the [Apache License 2.0](LICENSE).
- **The base model.** SFID runs on LocateAnything-3B, which NVIDIA licenses for non-commercial research and evaluation
  use only. Obtain it under those terms.
- **Third-party code.** [`NOTICE`](NOTICE) lists the code we build on: PID (Apache-2.0), the two-way transformer of
  Segment Anything (Apache-2.0) and CenterNet's focal loss (MIT).

## Acknowledgements

SFID builds on PID's packed decoding of LocateAnything-3B, NVIDIA's LocateAnything grounder, Segment Anything's
two-way transformer, CenterNet's focal loss, and the LAE-1M collection of DIOR and DOTAv2.

## Citation

```bibtex
@article{das2026sfid,
  title  = {{VLM} Grounders Should Factorize over Space},
  author = {Das, Abhijit and Razzak, Imran},
  year   = {2026}
}
```
