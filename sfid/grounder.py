# SFID release. The frozen grounder: PID's public export of LocateAnything-3B, loaded as the paper's runs loaded PID.
# Copied, with the edits listed, from:
#   - mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0), paper_evaluation/Final-Controls-Eval/workspace/Pixel-PIVR/src/pixel_pivr/
#       attention.py  (locateanything_attention_dispatch, verify_locateanything_attention: unchanged)
#       worker.py     (LocateAnythingPixelPIVRWorker.__init__ -> load_grounder; edit: MoonViT attention is the configured
#                      'sdpa', not chosen by whether flash_attn is importable, because the paper's runs had no flash_attn
#                      and an implicit choice would silently change the vision encoder's numerics)
#       lora.py       (base_causal_lm: unchanged)
#   - the SFID research repository, eval/la_rex_dev/models.py @ 14e9112 (Backend.__init__ for PID: BF16, eval mode, no
#     gradients, image token limit 6,000, then the FP32 rotary cache) and eval/la_rex_dev/stable_rope.py @ 043c354
#     (fp32_set_cos_sin_cache, install_fp32_rope_cache: unchanged).
# The paper's runs restored PID's training checkpoint into a PID-patched copy of LocateAnything-3B's code; this loader
# reads PID's public BF16 export instead, which ships NVIDIA's unpatched model code. PID's code patches change
# generate(), the 2x2 projector-width arithmetic (equal for 2x2) and an extra image-dictionary input of the processor,
# none of which SFID calls. The export's files also differ: config.json (attention 'magi' -> 'sdpa', text sliding_window
# 32768 -> null with use_sliding_window false, use_cache, explicit tie_word_embeddings, added downsample_ratio and PID
# keys), tokenizer_config.json (no chat_template key), special_tokens_map.json ('</c>' written as a plain string),
# preprocessor_config.json (in_token_limit 6000 instead of 25600), processor_config.json (no patch_size), an added
# chat_template.jinja, and no separate lm_head tensor (tied at load). None reaches SFID's computation: attention is
# set to SDPA here, use_cache is passed explicitly, sliding windows are off, the token limit is set to 6,000 below,
# prompts go through the processor's py_apply_chat_template, which reads no chat template, and the weights are checked
# separately. scripts/verify_public_export.py and scripts/verify_against_research.py check the equivalence.
# LocateAnything-3B and its fine-tuned weights carry NVIDIA's non-commercial license (see NOTICE); this file ships none
# of them.
"""Load the frozen grounder of SFID (PID's public export of LocateAnything-3B) exactly as the paper's runs used it."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import torch
from torch import nn


def _log(msg: str) -> None:
    print(f'[sfid.grounder {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ------------------------------------------------------------------------------------- PID attention.py (unchanged)
def locateanything_attention_dispatch(vision_attention: str) -> dict[str, str]:
    """Keep Qwen on SDPA while selecting MoonViT's tested implementation.

    Transformers recursively applies a scalar ``attn_implementation`` to every
    sub-config. LocateAnything needs a dictionary here; otherwise a final
    ``"sdpa"`` argument silently overrides the earlier MoonViT setting.
    """
    if vision_attention not in {"sdpa", "flash_attention_2"}:
        raise ValueError(f"Unsupported MoonViT attention: {vision_attention!r}")
    return {
        "": "sdpa",
        "text_config": "sdpa",
        "vision_config": vision_attention,
    }


def verify_locateanything_attention(model: object, vision_attention: str) -> None:
    """Fail if Transformers did not apply the requested nested dispatch."""
    text_config = getattr(getattr(model, "language_model", None), "config", None)
    vision_config = getattr(getattr(model, "vision_model", None), "config", None)
    actual_text = getattr(text_config, "_attn_implementation", None)
    actual_vision = getattr(vision_config, "_attn_implementation", None)
    if actual_text != "sdpa" or actual_vision != vision_attention:
        raise RuntimeError(
            "LocateAnything attention dispatch mismatch: "
            f"text={actual_text!r}, vision={actual_vision!r}, "
            f"expected text='sdpa', vision={vision_attention!r}"
        )


# ------------------------------------------------------------------------------------------ PID lora.py (unchanged)
def base_causal_lm(language_model: nn.Module) -> nn.Module:
    base = (
        language_model.get_base_model()
        if hasattr(language_model, "get_base_model")
        else language_model
    )
    if not hasattr(base, "model") or not hasattr(base, "lm_head"):
        raise RuntimeError("Cannot resolve Qwen decoder and LM head")
    return base


# ------------------------------------------------------------------------------ research stable_rope.py (unchanged)
def fp32_set_cos_sin_cache(self, seq_len, device, dtype):
    # Upcasting an already-rounded inverse-frequency buffer is not sufficient.
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        exponent = torch.arange(0, self.dim, 2, device=device, dtype=torch.float32) / self.dim
        frequencies = 1.0 / (self.base ** exponent)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)
        embedding = torch.cat((angles, angles), dim=-1)
        cosine, sine = embedding.cos().to(dtype), embedding.sin().to(dtype)
    self.register_buffer('cos_cached', cosine, persistent=False)
    self.register_buffer('sin_cached', sine, persistent=False)
    self.max_seq_len_cached = seq_len


def install_fp32_rope_cache(model):
    """Install after dtype conversion, before prefill. No trained weights change."""
    modules = [m for m in model.modules() if type(m).__name__ == 'Qwen2RotaryEmbedding']
    if not modules:
        raise ValueError('No supported legacy Qwen2RotaryEmbedding modules found')
    for module in modules:
        if not all(hasattr(module, n) for n in ('base', 'dim', 'cos_cached', 'sin_cached', 'max_seq_len_cached')):
            raise ValueError('Unsupported Qwen rotary implementation')
    for module in modules:
        module._set_cos_sin_cache = MethodType(fp32_set_cos_sin_cache, module)
        module._set_cos_sin_cache(module.max_seq_len_cached, module.cos_cached.device, module.cos_cached.dtype)
    return len(modules)


# ------------------------------------------------------------------------------------------------- the grounder
@dataclass
class Grounder:
    """The loaded frozen grounder: LocateAnything's model, processor and tokenizer on one device."""
    model: Any
    processor: Any
    tokenizer: Any
    device: str
    dtype: torch.dtype
    source: str
    identity: dict


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve_export(cfg: dict, source: str | Path | None) -> Path:
    """The local folder of PID's public export: `source` when it is a folder, else a Hugging Face download of the
    configured repository at the configured revision."""
    if source is not None:
        folder = Path(source).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f'grounder folder {folder} does not exist')
        return folder
    from huggingface_hub import snapshot_download
    _log(f"downloading {cfg['repo_id']} at revision {cfg['revision']} (Hugging Face cache)")
    return Path(snapshot_download(cfg['repo_id'], revision=cfg['revision']))


def check_export(cfg: dict, folder: Path, verify_weights: bool) -> dict:
    """The export's identity file and the sha256 of its code and configuration files (and, with verify_weights, of
    its weight shards) must equal the configured values; any difference raises."""
    ident_path = folder / 'refwave_export.json'
    if not ident_path.is_file():
        raise FileNotFoundError(f'{folder} has no refwave_export.json: not PID\'s public export')
    ident = json.loads(ident_path.read_text())
    for key, want in cfg['export_identity'].items():
        if ident.get(key) != want:
            raise ValueError(f'{ident_path}: {key} is {ident.get(key)!r}, expected {want!r}')
    files = dict(cfg['files_sha256'])
    if verify_weights:
        files.update(cfg['weights_sha256'])
    for name, want in sorted(files.items()):
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f'grounder file {path} is missing')
        got = sha256_file(path)
        if got != want:
            raise ValueError(f'grounder file {path}: sha256 {got}, expected {want}')
    _log(f'export {folder}: identity {ident} and {len(files)} file hashes checked'
         + ('' if verify_weights else ' (weight shards not hashed; pass verify_weights=True to hash them)'))
    return ident


def load_grounder(cfg: dict, source: str | Path | None = None, device: str = 'cuda',
                  verify_weights: bool = False) -> Grounder:
    """PID's public export as the paper's runs used PID: BF16, evaluation mode, no gradients, SDPA attention in both
    towers, an image token limit of 6,000 and the FP32 rotary cache. cfg is the 'grounder' block of configs/sfid.json."""
    from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer

    t0 = time.perf_counter()
    folder = resolve_export(cfg, source)
    ident = check_export(cfg, folder, verify_weights)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    if cfg['dtype'] != 'bfloat16':
        raise ValueError(f"the paper's runs used bfloat16, config asks for {cfg['dtype']}")
    dtype = getattr(torch, cfg['dtype'])
    # ---- LocateAnythingPixelPIVRWorker.__init__ (copy; edit: vision attention from the config)
    common = {
        "trust_remote_code": True,
        "local_files_only": True,
    }
    tokenizer = AutoTokenizer.from_pretrained(folder, **common)
    processor = AutoProcessor.from_pretrained(
        folder, use_fast=False, **common
    )
    config = AutoConfig.from_pretrained(folder, **common)
    config._attn_implementation = "sdpa"
    config._attn_implementation_autoset = False
    config.text_config._attn_implementation = "sdpa"
    config.text_config._attn_implementation_autoset = False
    vision_attention = cfg['vision_attention']   # release edit: was choose_vision_attention()
    config.vision_config._attn_implementation = vision_attention
    config.vision_config._attn_implementation_autoset = False
    attention_dispatch = locateanything_attention_dispatch(vision_attention)
    model = AutoModel.from_pretrained(
        folder,
        config=config,
        dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation=attention_dispatch,
    ).to(device)
    verify_locateanything_attention(model, vision_attention)
    model.eval()
    # ---- Backend.__init__ for PID (research models.py), after the weights are in place
    model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
    processor.image_processor.in_token_limit = int(cfg['image_token_limit'])
    if cfg['fp32_rope_cache']:
        n = install_fp32_rope_cache(model)
        _log(f'FP32 rotary cache installed in {n} modules before any prefill')
    else:
        raise ValueError("the paper's runs installed the FP32 rotary cache; config sets fp32_rope_cache false")
    n_params = sum(p.numel() for p in model.parameters())
    _log(f'grounder ready on {device} in {time.perf_counter() - t0:.1f} s: {n_params:,} parameters, {dtype}, '
         f'vision attention {vision_attention}, image token limit {processor.image_processor.in_token_limit}')
    return Grounder(model=model, processor=processor, tokenizer=tokenizer, device=device, dtype=dtype,
                    source=str(folder), identity=ident)
