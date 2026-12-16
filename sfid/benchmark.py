# SFID release. The benchmarks' request rule. query_only is copied from the SFID research repository,
# eval/la_rex_dev/common.py @ 73ea0dd (itself adapted from mbzuai-oryx/PID @ 81dd3e89bd8f, Apache-2.0,
# paper_evaluation/LA-Rex-Protocol-Eval-v3/common.py); edit: the docstring replaces the comments. read_jsonl is new.
"""The categories each test image's request names, for the two protocols of the paper."""
import json
from pathlib import Path

VOCABULARY = {'annotated': 'present', 'all': 'full'}   # protocol -> the research harness's vocabulary setting


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def query_only(row, vocabulary='present'):
    """'present' names the categories present in the image, in vocabulary order (category presence is the only
    annotation-derived information allowed in the request); 'full' names every category of the vocabulary, so no
    annotation-derived information enters the request at all."""
    present = {g['label'] for g in row['gt']}
    specs = [s for s in row['class_specs'] if s['canonical'] in present]
    if not specs or {s['canonical'] for s in specs} != present:
        raise ValueError('Unknown category or empty GT; frozen benchmarks must be nonempty.')
    if vocabulary == 'full':
        specs = list(row['class_specs'])
    elif vocabulary != 'present':
        raise ValueError('vocabulary must be present or full, not ' + str(vocabulary))
    return dict(uid=row['uid'], suite=row['suite'], class_specs=specs)
