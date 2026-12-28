"""Post-freeze entity checks using token offsets and validation errors only."""
import sys
from collections import Counter
import json
from transformers import BertTokenizerFast
from .data import read, save, directory, partition, digest, require, ARMS, BASE


def analyze(run):
    path = run/"message_diagnostics.jsonl"
    require(digest(path)==read(run/"decision.json")["evidence"][path.name],"Evidence mismatch")
    rows = {r["id"]:r for r in partition("validation")}
    tok = BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    offsets = {n:tok(r["text"],return_offsets_mapping=True)["offset_mapping"] for n,r in rows.items()}
    report = {k:Counter() for k in ARMS}
    for line in path.read_text("utf8").splitlines():
        r = json.loads(line)
        c = report[r["arm"]]
        row = rows[r["id"]]
        text = row["text"]
        spans = {(s["name"],s["start"],s["end"]) for s in row["slots"]}
        missed = set(map(tuple,r["missing"]))
        extras = set(map(tuple,r["extra"]))
        edges = offsets[r["id"]]
        starts,ends = ({p[i] for p in edges if p[0]<p[1]} for i in [0,1])
        for s in spans:
            n,a,b = s
            if a not in starts or b not in ends:
                c["subword_split"] += 1
                c["subword_split_hit"] += int(s not in missed)
            if s in missed:
                overlaps = [(k,x,y) for k,x,y in extras if a<y and x<b]
                if not overlaps:
                    c["absent"] += 1
                elif any(x==a and y==b for k,x,y in overlaps):
                    c["type_only"] += 1
                elif any(k==n for k,x,y in overlaps):
                    c["same_type_offset"] += 1
                else:
                    c["type_and_offset"] += 1
        for seg in row["segments"]:
            a,b = seg["start"],seg["end"]
            if not any(a<=x<y<=b for n,x,y in spans):
                c["empty_segments"] += 1
                c["empty_segments_with_fp"] += int(any(a<=x<y<=b for n,x,y in extras))
        c["partial_latin"] += sum(any(0<i<len(text) and text[i-1:i+1].isascii() and
                                     text[i-1:i+1].isalnum() for i in (a,b)) for n,a,b in extras)
        c["part_of_arabic_word"] += sum(any(0<i<len(text) and not text[i-1:i+1].isascii() and
                                     text[i-1:i+1].isalpha() and any("\u0621"<=ch<="\u064a" for ch in text[i-1:i+1])
                                     for i in (a,b)) for n,a,b in extras)
    save(run/"boundaries.json",counts=report,decision_sha256=digest(run/"decision.json"))
    for k,v in report.items():
        print(k,v)


if __name__=="__main__":
    analyze(directory(sys.argv[1]))
