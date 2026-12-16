# SFID release. Copied unchanged (code) from the SFID research repository, eval/ola/queries.py @ 1265214, which copies the
# training-query rule of mbzuai-oryx/PID @ 81dd3e89bd8f (Apache-2.0), data_preparation/prepare_detection.py
# (QUERY_SIZES and ordered(): lines 21-26; the size / present / absent selection: lines 64-70), wrapped as a function of
# (dataset, file name, present names, vocabulary) instead of the script's loop.
"""PID's training query for one image: 1, 2, 4, 8 or 12 category names chosen by a hash of the file name; the image's
present categories first (in a hashed order), filled up with absent ones; about one query in ten names only absent
categories. SFID's address head and set verifier were trained on the rows of these queries."""
import hashlib

QUERY_SIZES = (1, 2, 4, 8, 12)


def ordered(values, seed):
    return sorted(values, key=lambda v: hashlib.sha256(f"{seed}|{v}".encode()).digest())


def training_query(dataset, name, present_names, vocabulary):
    """dataset and name as in the authors' builder (the dataset label and the image file name); present_names: the raw
    category names present in the image; vocabulary: every raw category name of the dataset."""
    by_class = set(present_names)
    seed = hashlib.sha256(f"{dataset}|{name}".encode()).digest()
    size = QUERY_SIZES[seed[4] % len(QUERY_SIZES)]
    present = [] if seed[5] % 10 == 0 else ordered(by_class, name)[:size]
    absent = ordered([c for c in vocabulary if c not in by_class], name)[:size - len(present)]
    return ordered(present + absent, name + "|order")
