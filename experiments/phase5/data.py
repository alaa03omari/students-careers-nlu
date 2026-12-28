"""Experimental / Weakly Supervised / Not Approved. Original validation, isolated train projection."""
from pathlib import Path
from collections import defaultdict,Counter
import re
import json
import random

from experiments.phase4.common import (partition, read, require, digest, ROOT, SLOTS, MARK, BASE,
    ARTIFACT, save, PREFIX, sha, canonical, templates, vocabulary, encode, verify as earlier)
from experiments.phase4.augment import dialect_rows
from experiments.phase3.dataset import describe

HERE = Path(__file__).resolve().parent
ARMS = {"A":(False,False),"B":(True,False),"C":(False,True),"D":(True,True)}


def directory(name):
    require(re.fullmatch(PREFIX+r"\d{8}T\d{6}Z",name),"Invalid run name")
    p = HERE/"runs"/name
    require(p.resolve().parent==(HERE/"runs").resolve(),"Invalid location")
    return p


def verify():
    for f,h in read(HERE/"prior.json")["files"].items():
        require(digest(ROOT/f)==h,"Prior file changed: "+f)
    earlier()


def bank():
    pools = defaultdict(list)
    for line in (HERE/"training.values").read_text("utf8").splitlines():
        if line in SLOTS:
            kind = line
        else:
            require(len(line.split("|"))==3,"Malformed training surface")
            pools[kind].append(line.split("|"))
    return pools


def clean(text):
    return re.sub(r"\blaw\b","iza",re.sub(r"\bstatistics\b","econometrics",text,flags=re.I),flags=re.I)


def rewrite(row,pools,rng):
    text,slots,segments,cursor = "",[],[],0
    assigned,used = {},set()
    for seg in row["segments"]:
        text += clean(row["text"][cursor:seg["start"]])
        cursor = seg["start"]
        start = len(text)
        for s in sorted(row["slots"],key=lambda s:s["start"]):
            if not seg["start"]<=s["start"]<seg["end"]:
                continue
            text += clean(row["text"][cursor:s["start"]])
            key = (s["name"],s["value"])
            if key not in assigned:
                language = 0 if re.search("[\u0621-\u064a]",s["value"]) else (2 if row["orthography"]=="arabizi" else 1)
                choices = [p[language] for p in pools[s["name"]] if p[language] not in used]
                assigned[key] = rng.choice(choices)
                used.add(assigned[key])
            value = assigned[key]
            slots.append(dict(s,value=value,start=len(text),end=len(text)+len(value)))
            text += value
            cursor = s["end"]
        text += clean(row["text"][cursor:seg["end"]])
        cursor = seg["end"]
        segments.append(dict(seg,start=start,end=len(text)))
    text += clean(row["text"][cursor:])
    projected = dict(row,slots=slots,text=text,segments=segments,id="weak5-"+sha(text.encode())[:20],
                     source="internal_disjoint_projection",designation=MARK)
    require(len(slots)==len(row["slots"]) and all(text[s["start"]:s["end"]]==s["value"] for s in slots),"Offsets")
    return projected


def project():
    rows = partition("train")
    rng = random.Random(505)
    pools = bank()
    seen = set()
    result = []
    for row in rows:
        for _ in range(100):
            new = rewrite(row,pools,rng)
            key = canonical(new["text"])
            if key not in seen:
                break
        require(key not in seen,"Nonunique projection")
        seen.add(key)
        result.append(new)
    return result


def views(rows,epoch):
    from experiments.phase4.context import modified
    for r in modified(rows,epoch):
        # Exclude held-out substrings from dynamic compounds without shifting offsets.
        def filter_words(text):
            return text.replace("statistics","biometrics").replace("mathematics","informatics")
        if filter_words(r["text"])!=r["text"]:
            r = dict(r,text=filter_words(r["text"]),
                     slots=[dict(s,value=filter_words(s["value"])) for s in r["slots"]])
            r["id"] = "weak5-"+sha(r["text"].encode())[:20]
        require(all(r["text"][s["start"]:s["end"]]==s["value"] for s in r["slots"]),"View offsets")
        yield r


def signatures(rows):
    return sha(json.dumps(rows,sort_keys=True).encode())


def audit(rows,val):
    aux = dialect_rows(rows)
    held = {canonical(s["value"]) for r in val for s in r["slots"]}
    val_forms = {t for r in val for t in templates(r)}
    val_raw = {canonical(r["text"]) for r in val}
    probe = re.compile(r"(?<!\w)(?:"+"|".join(re.escape(t) for t in sorted(held))+r")(?!\w)")
    require(not any(probe.search(canonical(t)) for t in aux),"Auxiliary overlap")
    report = {}
    for epoch in range(6):
        current = list(views(rows,epoch)) if epoch else rows
        raw = {canonical(r["text"]) for r in current}
        forms = {t for r in current for t in templates(r)}
        values = {canonical(s["value"]) for r in current for s in r["slots"]}
        residual = {m.group() for x in raw for m in probe.finditer(x)}
        require(not residual and not held&values,"Value overlap: "+repr(residual|held&values))
        require(not val_raw&raw and not val_forms&forms,"Message/template overlap")
        report[str(epoch)] = dict(sha256=signatures(current),unique_values=len(values),unique_texts=len(raw),
                                 value_overlap=0,context_overlap=0,template_overlap=0,message_overlap=0)
    return report
