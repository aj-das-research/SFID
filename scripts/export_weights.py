#!/usr/bin/env python3
"""Export SFID's three trained parts from their training states to the release format (CPU only).

Reads the training states written by the trainers (scripts/train_address_head.py, train_verifier.py, train_refiner.py,
or the research trainers they were copied from, which write the same layout), keeps the inference weights only (no
optimizer state, no other heads, no paths), and writes
  address_head.safetensors, verifier.safetensors, refiner.safetensors   (float32 tensors, as trained)
  sfid_heads.json                                                       (architecture, values the runtime checks, hashes)
  export_report.json                                                    (sizes, sha256, tensor equality with the states)
Every exported tensor is reloaded from its file and compared bit for bit with the training state's tensor. Checks:
each state is finished, or the verifier's step is declared with --verifier-step; the verifier was trained on drafts of
this address-head state (the hash its state records); every state loads strictly into the release module; parameter
counts and refiner constants match. Any failure raises.

  python scripts/export_weights.py --address-head-state <state.pt> --verifier-state <state.pt> --verifier-step 1500 \
      --refiner-state <state.pt> --out <folder>
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def log(msg):
    print(f'[export_weights {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--address-head-state', type=Path, required=True)
    ap.add_argument('--address-head-key', default='L2a', help='which head of the state (SFID: L2a, depth 2)')
    ap.add_argument('--verifier-state', type=Path, required=True)
    ap.add_argument('--verifier-step', type=int, default=None,
                    help='declare the step of a verifier state taken before the end of its schedule (the paper: 1500)')
    ap.add_argument('--refiner-state', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file
    from sfid import refiner as P
    from sfid import weights as Wt
    from sfid.first_pass import LAYERS
    from sfid.training import HEADS

    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f'{a.out} exists and is not empty; choose a new folder')
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {'format': Wt.FORMAT, 'license': 'Apache-2.0',
            'note': 'SFID\'s trained parts only. The frozen grounder (PID\'s export of LocateAnything-3B) is not included '
                    'and carries NVIDIA\'s non-commercial license.'}
    report = {'parts': {}}

    # ------------------------------------------------------------------------------------------ address head
    t0 = time.time()
    st = torch.load(a.address_head_state, map_location='cpu', weights_only=False)
    if st['epoch'] != st['fixed']['epochs']:
        raise RuntimeError(f'{a.address_head_state} is unfinished (epoch {st["epoch"]} of {st["fixed"]["epochs"]})')
    if list(st['layers']) != list(LAYERS):
        raise ValueError(f"address-head state layers {st['layers']} differ from pass 1's {list(LAYERS)}")
    depth = HEADS[a.address_head_key][0]
    if depth != 2:
        raise ValueError(f'SFID uses a depth-2 head; {a.address_head_key} has depth {depth}')
    src_ah = st['heads'][a.address_head_key]
    other = sorted(k for k in st['heads'] if k != a.address_head_key)
    ah_meta = dict(file=Wt.FILES['address_head'], kwargs=dict(depth=depth), layers=list(LAYERS),
                   training=dict(head=a.address_head_key, epochs=st['fixed']['epochs'], step=st['step'],
                                 total_steps=st['total_steps'], batch_images=st['fixed']['batch_images'],
                                 lr=st['fixed']['lr'], seed=st['fixed']['seed'], train_images=st['n_train']),
                   source_sha256=sha256_file(a.address_head_state))
    log(f'address head {a.address_head_key} from {a.address_head_state} (epoch {st["epoch"]}, step {st["step"]}); '
        f'left out: heads {other}, optimizer states {sorted(st.get("opts", {}))}')
    del st

    # ------------------------------------------------------------------------------------------------ verifier
    sv = torch.load(a.verifier_state, map_location='cpu', weights_only=False)
    finished = sv['epoch'] == sv['fixed']['epochs']
    if a.verifier_step is None and not finished:
        raise RuntimeError(f'{a.verifier_state} is unfinished (epoch {sv["epoch"]} of {sv["fixed"]["epochs"]}, step '
                           f'{sv["step"]}); declare its step with --verifier-step')
    if a.verifier_step is not None and int(a.verifier_step) != int(sv['step']):
        raise ValueError(f'--verifier-step {a.verifier_step}, but {a.verifier_state} holds step {sv["step"]}')
    if 'ola_state_sha256' in sv['fixed']:                     # research layout: the drafter's training state
        if sv['fixed']['ola_state_sha256'] != ah_meta['source_sha256'] or sv['fixed']['ola_head'] != a.address_head_key:
            raise ValueError(f"the verifier was trained on drafter {sv['fixed']['ola_state_sha256'][:12]} head "
                             f"{sv['fixed']['ola_head']}, not {ah_meta['source_sha256'][:12]} head {a.address_head_key}")
        drafter_check = 'research drafter state'
    elif 'drafter_sha256' not in sv['fixed']:
        raise KeyError(f'{a.verifier_state} records no drafter hash')
    else:
        drafter_check = 'released address_head.safetensors'
    src_v = sv['model']
    v_meta = dict(file=Wt.FILES['verifier'], kwargs={}, tau_choices=list(sv['fixed']['tau_choices']),
                  max_marks=int(sv['fixed']['max_marks']),
                  training=dict(step=sv['step'], total_steps=sv['total_steps'], epoch=sv['epoch'],
                                epochs=sv['fixed']['epochs'], batch_images=sv['fixed']['batch_images'],
                                lr=sv['fixed']['lr'], seed=sv['fixed']['seed'], train_images=sv['n_train']),
                  source_sha256=sha256_file(a.verifier_state))
    log(f'verifier from {a.verifier_state} (step {sv["step"]} of {sv["total_steps"]}, epoch {sv["epoch"]}); '
        f'drafter checked against the {drafter_check}; left out: optimizer state')
    verifier_drafter = sv['fixed'].get('drafter_sha256')
    del sv

    # ------------------------------------------------------------------------------------------------- refiner
    sr = torch.load(a.refiner_state, map_location='cpu', weights_only=False)
    if sr['epoch'] != sr['config']['epochs']:
        raise RuntimeError(f'{a.refiner_state} is unfinished (epoch {sr["epoch"]} of {sr["config"]["epochs"]})')
    pairs = sorted(((tuple(k), int(i)) for k, i in sr['vocab']), key=lambda kv: kv[1])
    if [i for _, i in pairs] != list(range(len(pairs))):
        raise ValueError('refiner vocabulary indices are not 0..n-1')
    constants = {k: sr['config'][k] for k in ('CTX', 'S_MIN', 'R', 'BINS')}
    r_meta = dict(file=Wt.FILES['refiner'], kwargs=dict(depth=int(sr['config']['depth'])),
                  vocabulary=[list(k) for k, _ in pairs], constants=constants,
                  training=dict(epochs=sr['config']['epochs'], step=sr['step'], batch_images=sr['config']['batch_images'],
                                lr=sr['config']['lr'], weight_decay=sr['config']['weight_decay'], seed=sr['config']['seed'],
                                n_per_image=sr['config']['N_PER_IMAGE'], pos_iou=sr['config']['POS_IOU'],
                                neg_iou=sr['config']['NEG_IOU']),
                  source_sha256=sha256_file(a.refiner_state))
    Wt.check_constants(r_meta)
    src_r = sr['model']
    log(f'refiner from {a.refiner_state} (epoch {sr["epoch"]}, step {sr["step"]}, {len(pairs)} categories); '
        f'left out: the training configuration (it holds machine paths) and held-out logs')
    del sr

    # --------------------------------------------------------------------- strict load, save, reload, compare
    sources = {'address_head': src_ah, 'verifier': src_v, 'refiner': src_r}
    metas = {'address_head': ah_meta, 'verifier': v_meta, 'refiner': r_meta}
    for part, src in sources.items():
        module = Wt.build(part, metas[part])
        module.load_state_dict(src, strict=True)
        path = a.out / Wt.FILES[part]
        Wt.save_state_dict(module, path)
        back = load_file(str(path))
        if set(back) != set(src):
            raise RuntimeError(f'{part}: exported keys differ from the state: {sorted(set(back) ^ set(src))[:5]}')
        unequal = [k for k in src if back[k].dtype != src[k].dtype or back[k].shape != src[k].shape
                   or not torch.equal(back[k], src[k])]
        if unequal:
            raise RuntimeError(f'{part}: {len(unequal)} exported tensors differ from the state, e.g. {unequal[:5]}')
        n_params = sum(p.numel() for p in module.parameters())
        n_values = sum(v.numel() for v in back.values())
        metas[part].update(sha256=sha256_file(path), bytes=path.stat().st_size, parameters=n_params,
                           tensors=len(back), values=n_values, dtypes=sorted({str(v.dtype) for v in back.values()}))
        report['parts'][part] = dict(file=path.name, bytes=path.stat().st_size, sha256=metas[part]['sha256'],
                                     tensors=len(back), parameters=n_params, values=n_values,
                                     dtypes=metas[part]['dtypes'], equal_tensors=len(src), unequal_tensors=0,
                                     source_sha256=metas[part]['source_sha256'])
        log(f'{part}: {path.name} {path.stat().st_size:,} bytes, sha256 {metas[part]["sha256"]}, {len(back)} tensors '
            f'({n_params:,} parameters, {n_values:,} values), all equal to the state bit for bit')
    v_meta['drafter_sha256'] = ah_meta['sha256']
    if verifier_drafter is not None and verifier_drafter != ah_meta['sha256']:
        raise ValueError(f'the verifier was trained on drafts of address head {verifier_drafter[:12]}, not of the exported '
                         f'{ah_meta["sha256"][:12]}')
    meta.update(address_head=ah_meta, verifier=v_meta, refiner=r_meta)
    (a.out / Wt.META).write_text(json.dumps(meta, indent=1) + '\n')
    # the folder must load as the runtime loads it
    heads = Wt.load_heads(a.out, 'cpu')
    report.update(meta_sha256=sha256_file(a.out / Wt.META), refiner_categories=len(heads.vocabulary),
                  seconds=round(time.time() - t0, 1))
    (a.out / 'export_report.json').write_text(json.dumps(report, indent=1) + '\n')
    log(f'wrote {a.out}: {json.dumps(report)}')


if __name__ == '__main__':
    main()
