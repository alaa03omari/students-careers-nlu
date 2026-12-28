"""Read-only inputs, including the original, sealed experimental artifacts."""
import hashlib
import json
from pathlib import Path

from experiments.marbert_weak.candidates import (HERE as ORIGINAL, ROOT, BASE, MARK, SOURCES,
                                                 load, vocabulary, encode)

HERE = Path(__file__).resolve().parent
REFERENCE = ORIGINAL/"runs/experimental_weakly_supervised_not_approved_20261227T231122Z"
REVISION = "016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60"
ARABERT = Path.home()/".cache/huggingface/hub/models--aubmindlab--bert-base-arabertv02/snapshots"/REVISION
ARTIFACT = "experimental_weakly_supervised_not_approved.safetensors"
PREFIX = "experimental_weakly_supervised_not_approved_"


def read(path):
    return json.loads(path.read_text("utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify():
    pinned = read(HERE/"inputs.json")
    reference = read(REFERENCE/"manifest.json")
    for root,files in [(ROOT,pinned["files"]), (ARABERT,pinned["arabert"]), (BASE,reference["base_files"])]:
        for key, expected in files.items():
            require(digest(root/key) == expected, f"Fingerprint mismatch for {key}")
    require(reference["designation"] == MARK and reference["production_eligible"] is False
            and reference["source_files"] == SOURCES, "Unexpected scope")
    return reference


def inputs():
    reference = verify()
    rows, stats = load()
    labels = vocabulary(rows["train"])
    require(labels == reference["labels"], "Taxonomy changed")
    for split in SOURCES:
        for key,val in stats[split].items():
            require(val == reference["stats"][split][key], "Projection mismatch: "+key)
    return rows,labels,reference


def tokenize(base, rows, labels):
    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(base, local_files_only=True)
    require(tok.pad_token_id == 0 and tok.is_fast, "Incompatible tokenizer")
    return tok,{s:[encode(r,tok,labels) for r in rows[s]] for s in SOURCES}
