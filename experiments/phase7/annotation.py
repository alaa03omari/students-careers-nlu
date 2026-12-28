"""Blind forms and lossless validation. No edits to the V2 taxonomy."""
from src.data.v2_normalization import NORMALIZATION_VERSION,normalize_with_offsets
from src.data.v2_schemas import DatasetRecordV2
from .common import *

FIELDS=("language","dialect","script_style","orthography","emotion","segments","slots","comparisons")
OWNERS=("assigned","ambiguous","unowned")


def blank():
    return {k:[] if k in ("emotion","segments","slots","comparisons") else None for k in FIELDS}


def validate(source,annotation):
    check(type(annotation) is dict and set(annotation)==set(FIELDS),"Unexpected or missing dimensions")
    obj=json.loads(packed(annotation))
    text=source["text"]
    segments=obj["segments"]
    slots=obj["slots"]
    check(type(segments) is list and segments and type(slots) is list,"Incomplete annotation")
    cursor=0
    for s in segments:
        a,b=s["start"],s["end"]
        check(type(a) is int and type(b) is int and cursor<=a<b<=len(text),"Invalid segment offsets")
        check(not text[cursor:a].strip(),"Missing source tokens")
        check(text[a:b]==s.pop("text") and text[a:b].strip()==text[a:b],"Incorrect segment substring")
        cursor=b
    check(not text[cursor:].strip(),"Missing final tokens")
    for s in slots:
        status=s.pop("ownership")
        check(status in OWNERS and (status=="assigned")==bool(s["segment_id"] is not None),"Owner/status mismatch")
        check(s["value"].strip()==s["value"] and s["value"].strip(),"Empty or padded entity")
    # A transient V2 validation envelope only. Pool assignment is external and immutable.
    # Never serialize this temporary split or copy any forms into a V2 production store.
    DatasetRecordV2.model_validate(dict(schema_version="2.0",text=text,id=source["id"],
        normalized_text=normalize_with_offsets(text).normalized_text,normalization_version=NORMALIZATION_VERSION,
        split="train" if source["pool"]=="training" else "validation",**obj))
    return annotation


def dimensions(a):
    # Reviewer-chosen IDs do not count as disagreement.
    seg={r["segment_id"]:(r["start"],r["end"]) for r in a["segments"]}
    slots={r["slot_id"]:(r["start"],r["end"],r["name"]) for r in a["slots"]}
    d={k:a[k] for k in FIELDS[:4]}
    d["emotion"]=sorted(a["emotion"])
    d["boundaries"]=sorted(seg.values())
    for k in ("intent","dialogue_act"):
        d[k]=[(seg[r["segment_id"]],r[k]) for r in a["segments"]]
    d["slots"]=sorted(slots.values())
    d["ownership"]=sorted((slots[t["slot_id"]],seg.get(t["segment_id"]),t["ownership"]) for t in a["slots"])
    d["comparisons"]=sorted((seg[c["segment_id"]],c["operation"],
        [(p["entity_type"],slots[p["slot_id"]]) for p in c["participants"]]) for c in a["comparisons"])
    return d


def differences(a,b):
    x,y=dimensions(a),dimensions(b)
    return sorted(k for k in x if x[k]!=y[k])


def codepoints(text):
    return [[i,c] for i,c in enumerate(text)]
