#!/usr/bin/env python3
# SFID release. check_files and compare_parameters are copied unchanged from mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0),
# huggingface_release/verify_export.py; configure_full and restore from src/refwave/model.py and src/refwave/train.py of
# the same commit. The rest is new code of the release.
"""Check that PID's public export is the grounder the paper's SFID runs used (CPU; about 60 GB of RAM).

The paper's runs restored PID's training checkpoint (pid-s2-2400.pt, the FP32 weights of every parameter) into a
PID-patched copy of LocateAnything-3B and cast the model to BF16; SFID's loader (sfid/grounder.py) reads PID's public BF16
export instead. This script checks, in order:
  1. the export folder holds the expected files and export record, and no training or optimizer file (PID's check);
  2. (--hash-checkpoint) the checkpoint's sha256 is the one the export record names;
  3. the export loads through sfid.grounder.load_grounder with every code, configuration and weight-shard hash checked;
  4. every parameter of the loaded export equals the checkpoint's FP32 value cast to BF16, bit for bit (PID's check);
  5. (--research-base) the model as the paper's runs built it (the PID-patched base folder, all parameters restored from
     the checkpoint, cast to BF16, FP32 rotary cache) equals the loaded export in every parameter and every buffer,
     persistent or not; the two configurations agree on the fields SFID's passes read; and both tokenizers and
     processors turn the same prompts and a synthetic image into the same token ids, pixel values and grids.
Writes a JSON report; exits with status 1 when any check fails.

  python scripts/verify_public_export.py --checkpoint pid-s2-2400.pt --export <PID public export folder> \
      --research-base <LocateAnything-3B-c32291c-pidpatch folder> --hash-checkpoint --out report.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED = dict(
    checkpoint_sha256="a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3",
    method="refwave",
    step=2400,
)
REQUIRED_FILES = ("README.md", "LICENSE", "config.json", "refwave_export.json", "model.safetensors.index.json")


def log(msg):
    print(f'[verify_public_export {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------ PID huggingface_release/verify_export.py
def check_files(export: Path, expected=EXPECTED):
    missing = [name for name in REQUIRED_FILES if not (export / name).is_file()]
    if missing:
        raise SystemExit(f"Missing files in {export}: {', '.join(missing)}")
    stray = [p.name for p in export.rglob("*") if p.suffix in (".pt", ".pth", ".bin") and p.is_file()]
    if stray:
        raise SystemExit(f"Training or optimizer files must not be released: {', '.join(stray)}")
    record = json.loads((export / "refwave_export.json").read_text())
    for key, value in expected.items():
        if record.get(key) != value:
            raise SystemExit(f"refwave_export.json {key}={record.get(key)!r}, expected {value!r}")
    return record


def compare_parameters(model, trained_state, dtype):
    """Return (checked, mismatched names); names must match exactly."""
    import torch

    params = dict(model.named_parameters())
    if set(params) != set(trained_state):
        only_model = sorted(set(params) - set(trained_state))[:5]
        only_ckpt = sorted(set(trained_state) - set(params))[:5]
        raise SystemExit(f"Parameter names differ; export only: {only_model}; checkpoint only: {only_ckpt}")
    bad = []
    with torch.no_grad():
        for name, value in params.items():
            if not torch.equal(value.detach().cpu(), trained_state[name].to(dtype)):
                bad.append(name)
    return len(params), bad


# ------------------------------------------------------------------------------- PID src/refwave (model.py, train.py)
def configure_full(model):
    model.requires_grad_(True)
    model.float()
    return dict(
        scope="Full MoonViT + projector + Qwen + LM head",
        trainable_parameters=sum(p.numel() for p in model.parameters()),
    )


def restore(model, state):
    import torch
    values = {n: p for (n, p) in model.named_parameters() if p.requires_grad}
    if set(values) != set(state):
        raise ValueError("Checkpoint does not contain this model's LoRA AND head weights")
    with torch.no_grad():
        for name, p in values.items():
            if tuple(p.shape) != tuple(state[name].shape):
                raise ValueError(f"Checkpoint tensor shape differs: {name}")
            p.copy_(state[name])


# ---------------------------------------------------------------------------------------------- new checks
def research_model(base: Path, state, vision_attention: str):
    """The grounder as the paper's runs built it: the base folder loaded as PID's worker loads it, every parameter
    restored from the checkpoint in FP32, then BF16, evaluation mode, no gradients, image token limit 6,000 and the FP32
    rotary cache (the research harness, models.Backend for PID)."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
    from sfid.grounder import install_fp32_rope_cache, locateanything_attention_dispatch, verify_locateanything_attention
    common = {"trust_remote_code": True, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(base, **common)
    processor = AutoProcessor.from_pretrained(base, use_fast=False, **common)
    config = AutoConfig.from_pretrained(base, **common)
    config._attn_implementation = "sdpa"
    config._attn_implementation_autoset = False
    config.text_config._attn_implementation = "sdpa"
    config.text_config._attn_implementation_autoset = False
    config.vision_config._attn_implementation = vision_attention
    config.vision_config._attn_implementation_autoset = False
    model = AutoModel.from_pretrained(base, config=config, dtype=torch.bfloat16, trust_remote_code=True,
                                      local_files_only=True, low_cpu_mem_usage=True,
                                      attn_implementation=locateanything_attention_dispatch(vision_attention)).to('cpu')
    verify_locateanything_attention(model, vision_attention)
    model.eval()
    configure_full(model)
    restore(model, state)
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    processor.image_processor.in_token_limit = 6000
    install_fp32_rope_cache(model)
    return model, processor, tokenizer


def compare_tensors(named_a, named_b):
    import torch
    a, b = dict(named_a), dict(named_b)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    bad = []
    for k in sorted(set(a) & set(b)):
        x, y = a[k].detach().cpu(), b[k].detach().cpu()
        if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
            diff = None
            if x.shape == y.shape and x.is_floating_point() and y.is_floating_point():
                diff = float((x.float() - y.float()).abs().max())
            bad.append(dict(name=k, dtypes=[str(x.dtype), str(y.dtype)], shapes=[list(x.shape), list(y.shape)],
                            max_abs_diff=diff))
    return dict(compared=len(set(a) & set(b)), only_research=only_a[:20], only_export=only_b[:20],
                n_only_research=len(only_a), n_only_export=len(only_b), unequal=bad[:20], n_unequal=len(bad))


def compare_preprocessing(proc_a, tok_a, proc_b, tok_b):
    """The same prompts and synthetic images through both processors and tokenizers, as pass 1 builds its rows (one
    image below the 6,000-patch limit, one above it, which the processor downscales)."""
    import numpy as np
    import torch
    from PIL import Image
    rng = np.random.default_rng(0)
    images = [Image.fromarray(rng.integers(0, 256, size=(613, 941, 3), dtype=np.uint8), 'RGB'),
              Image.fromarray(rng.integers(0, 256, size=(1210, 1530, 3), dtype=np.uint8), 'RGB')]
    prompts = ['Point to all instances that match the following categories: storage tank.',
               'Locate the single small vehicle containing point <box><512><377></box> in horizontal box format. '
               'Return None if absent.']
    out = dict(cases=[])
    for image in images:
        for q in prompts:
            msg = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]
            ta = proc_a.py_apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            tb = proc_b.py_apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            ia, ib = tok_a(ta, add_special_tokens=True)['input_ids'], tok_b(tb, add_special_tokens=True)['input_ids']
            im_a, vid_a = proc_a.process_vision_info(msg)
            im_b, vid_b = proc_b.process_vision_info(msg)
            ea = proc_a(text=[ta], images=im_a, videos=vid_a, return_tensors='pt')
            eb = proc_b(text=[tb], images=im_b, videos=vid_b, return_tensors='pt')
            out['cases'].append(dict(image=list(image.size), prompt=q[:40], text_equal=ta == tb, token_ids_equal=ia == ib,
                                     processor_ids_equal=torch.equal(ea['input_ids'], eb['input_ids']),
                                     pixel_values_equal=torch.equal(ea['pixel_values'], eb['pixel_values']),
                                     grids_equal=torch.equal(torch.as_tensor(ea['image_grid_hws']),
                                                             torch.as_tensor(eb['image_grid_hws']))))
    special = ['<ref>', '</ref>', '<box>', '</box>', '<img>', '</img>', '<IMG_CONTEXT>', '</c>', 'None', '<500>']
    out['special_token_ids'] = [tok_a.convert_tokens_to_ids(t) for t in special]
    out['special_token_ids_equal'] = out['special_token_ids'] == [tok_b.convert_tokens_to_ids(t) for t in special]
    out['all_equal'] = out['special_token_ids_equal'] and all(
        all(v for k, v in c.items() if k not in ('image', 'prompt')) for c in out['cases'])
    return out


CONFIG_FIELDS = ('image_token_index', 'box_start_token_id', 'box_end_token_id', 'coord_start_token_id',
                 'coord_end_token_id', 'none_token_id', 'ref_start_token_id', 'ref_end_token_id', 'downsample_ratio')
TEXT_FIELDS = ('block_size', 'causal_attn', 'text_mask_token_id', 'null_token_id', 'switch_token_id', 'hidden_size',
               'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'rope_theta', 'rms_norm_eps',
               'vocab_size', 'tie_word_embeddings', 'use_sliding_window', 'max_position_embeddings')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--research-base', type=Path, default=None)
    ap.add_argument('--hash-checkpoint', action='store_true')
    ap.add_argument('--config', type=Path, default=None)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    import torch
    from sfid.config import load_config
    from sfid.grounder import load_grounder, sha256_file

    t0 = time.time()
    torch.set_grad_enabled(False)
    report = dict(checkpoint=str(a.checkpoint), export=str(a.export), research_base=str(a.research_base))
    record = check_files(a.export)
    report['export_record'] = record
    log(f'1. files and export record: ok {record}')
    if a.hash_checkpoint:
        got = sha256_file(a.checkpoint)
        report['checkpoint_sha256'] = got
        if got != EXPECTED['checkpoint_sha256']:
            raise SystemExit(f'{a.checkpoint}: sha256 {got}, the export names {EXPECTED["checkpoint_sha256"]}')
        log(f'2. checkpoint sha256 {got}: ok')
    cfg = load_config(a.config)
    g = load_grounder(cfg['grounder'], source=a.export, device='cpu', verify_weights=True)
    log('3. export loaded through sfid.grounder with all code, configuration and shard hashes checked')
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if saved['config'].get('tuning') != 'full' or saved['config']['method'] != 'refwave' or saved['step'] != 2400:
        raise SystemExit(f"Expected the fully fine-tuned PID (refwave) checkpoint at step 2400, got tuning "
                         f"{saved['config'].get('tuning')}, method {saved['config']['method']}, step {saved['step']}")
    state = saved['trainable_state']
    checked, bad = compare_parameters(g.model, state, torch.bfloat16)
    report['parameters'] = dict(checked=checked, unequal=len(bad), examples=bad[:10])
    log(f'4. {checked} parameters of the export vs the checkpoint cast to BF16: {len(bad)} differ')
    ok = not bad
    if a.research_base is not None:
        rm, rproc, rtok = research_model(a.research_base, state, cfg['grounder']['vision_attention'])
        del saved, state
        params = compare_tensors(rm.named_parameters(), g.model.named_parameters())
        buffers = compare_tensors(rm.named_buffers(), g.model.named_buffers())
        cfg_a, cfg_b = rm.config, g.model.config
        fields = {f: [getattr(cfg_a, f, None), getattr(cfg_b, f, None)] for f in CONFIG_FIELDS}
        fields.update({f'text_config.{f}': [getattr(cfg_a.text_config, f, None), getattr(cfg_b.text_config, f, None)]
                       for f in TEXT_FIELDS})
        fields['token_ids'] = [rm.token_ids, g.model.token_ids]
        cfg_diff = {k: v for k, v in fields.items() if v[0] != v[1]}
        prep = compare_preprocessing(rproc, rtok, g.processor, g.tokenizer)
        report['research_model'] = dict(parameters=params, buffers=buffers, config_differences=cfg_diff,
                                        preprocessing=prep)
        log(f"5. research model vs export: parameters {params['compared']} compared, {params['n_unequal']} unequal, "
            f"{params['n_only_research']} only research, {params['n_only_export']} only export; buffers "
            f"{buffers['compared']} compared, {buffers['n_unequal']} unequal, {buffers['n_only_research']} / "
            f"{buffers['n_only_export']} on one side only; config differences {cfg_diff}; preprocessing equal "
            f"{prep['all_equal']}")
        ok = ok and params['n_unequal'] == 0 and params['n_only_research'] == 0 and params['n_only_export'] == 0 and \
            buffers['n_unequal'] == 0 and buffers['n_only_research'] == 0 and buffers['n_only_export'] == 0 and \
            not cfg_diff and prep['all_equal']
    report.update(passed=ok, seconds=round(time.time() - t0, 1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, default=str))
    log(f"wrote {a.out}: {'PASSED' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
