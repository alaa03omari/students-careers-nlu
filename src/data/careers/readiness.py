"""Local preflight only. No training, predictions, test inputs or data writes."""
from collections import Counter
import json
from transformers import AutoTokenizer
from .build import ROOT, validate
from .review import candidates, history, check
from src.data.v2_normalization import normalize_with_offsets, original_span_to_normalized


def analyze(split, tokenizer):
    if split not in {"train", "validation"}:
        raise ValueError("Development only")
    stats=Counter()
    for row in candidates(split):
        r=validate(row)
        mapping=normalize_with_offsets(r.text)
        encoded=tokenizer(r.normalized_text,return_offsets_mapping=True,truncation=False)
        offsets=[(a,b) for a,b in encoded["offset_mapping"] if a<b]
        stats["max_tokens"]=max(stats["max_tokens"],len(encoded["input_ids"]))
        stats["above_128"]+=int(len(encoded["input_ids"])>128)
        stats["messages"]+=1
        stats[check(row,history(split,row)[1])]+=1
        stats["slots"]+=len(r.slots)
        for span in r.slots:
            start,end=original_span_to_normalized(mapping,span.start,span.end).normalized_span
            inside=[(a,b) for a,b in offsets if a<end and b>start]
            ok=bool(inside) and inside[0][0]==start and inside[-1][1]==end
            stats["boundary_unaligned"]+=int(not ok)
    return stats


if __name__=="__main__":
    local=ROOT/"models/arabert/experimental_weak/weak-full-seed42-cuda-01/slot/epoch-002"
    tokenizer=AutoTokenizer.from_pretrained(local,use_fast=True,local_files_only=True)
    print(json.dumps({s:analyze(s,tokenizer) for s in ("train","validation")}))
