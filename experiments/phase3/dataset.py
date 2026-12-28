"""Experimental / Weakly Supervised / Not Approved. Pin existing inputs and generate offline."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.backbone_audit.common import (ROOT, BASE, REFERENCE, ARTIFACT, ARABERT, MARK,
                                               read, digest, require, inputs)
from experiments.marbert_weak.candidates import INTENTS, canonical, templates, sha

HERE = Path(__file__).resolve().parent
PREV = ROOT/"experiments/backbone_audit/runs/experimental_weakly_supervised_not_approved_20261227T232716Z"
CODES = dict(zip("xapufsrclmozn", INTENTS, strict=True))
NAMES = dict(M="major",U="university",J="job_title",C="city",I="industry",P="country",D="degree_level",Y="admission_year")
SPELLING = [("sh","ch"),("oo","ou"),("ee","i"),("3","aa"),("5","kh"),("7","h"),("6","t"),
            ("2","'"),("9","s"),("ay","ei"),("el ","il "),("w ","ou ")]
AR = re.compile("[\u0621-\u064a]")
LAT = re.compile("[a-zA-Z]")


def verify():
    lock = read(HERE/"lock.json")
    for rel,value in lock["files"].items():
        require(digest(ROOT/rel)==value,"Prior file changed: "+rel)


def script(text):
    return "mixed" if AR.search(text) and LAT.search(text) else "arabic" if AR.search(text) else "latin"


def banks(split,observed=None):
    require(split in ("train","challenge"),"Unexpected bank")
    pool = defaultdict(list)
    if split == "train":
        for line in (ROOT/"src/data/careers/lexicon.txt").read_text("utf8").splitlines():
            arabic,english,latin = line[2:].split("|")
            key = line[0]
            pool[key].extend(v for v in (latin,latin,latin,english)
                             if observed is None or (NAMES[key],v) in observed)
        if observed is not None:
            for line in (HERE/"train.values").read_text("utf8").splitlines():
                pool[line[0]].extend(line[2:].split("|"))
    else:
        for line in (HERE/"challenge.values").read_text("utf8").splitlines():
            pool[line[0]].extend(line[2:].split("|"))
    bank = defaultdict(list)
    for line in (HERE/(split+".bank")).read_text("utf8").splitlines():
        if line in CODES:
            code = line
        else:
            bank[code].append(line)
    return pool,bank


def render(parts,pool,rng,split):
    text,segments,slots = "",[],[]
    for index,(code,phrase) in enumerate(parts):
        sid = f"s{index+1}"
        if text:
            text += " "
        a = len(text)
        if split == "train" and rng.random()<0.65:
            choices = [(k,v) for k,v in SPELLING if k in phrase]
            if choices:
                old,new = rng.choice(choices)
                phrase = phrase.replace(old,new,1)
        used = set()
        for part,piece in enumerate(re.split(r"(?<![a-zA-Z])(~?[MNUJHCIKPDY])(?![a-zA-Z])",phrase)):
            if part % 2 == 0:
                text += piece
                continue
            incidental = piece.startswith("~")
            piece = piece.lstrip("~")
            key = {"N":"M","H":"J","K":"I"}.get(piece,piece)
            value = rng.choice([v for v in pool[key] if v not in used])
            used.add(value)
            pos = len(text)
            text += value
            slots.append(dict(start=pos,end=len(text),name=NAMES[key],value=value,
                              segment_id=None if code=="n" or incidental else sid,slot_id=f"e{len(slots)+1}"))
        act = "statement" if code=="n" else "question" if text.endswith(("?","؟")) else "request"
        segments.append(dict(segment_id=sid,start=a,end=len(text),intent=CODES[code],dialogue_act=act))
    mixed = script(text)=="mixed"
    return dict(id="experimental-"+sha(text.encode())[:20],text=text,dialect="unknown",
                language="mixed" if mixed else "arabic",orthography="mixed" if mixed else "arabizi",
                segments=segments,slots=slots,designation=MARK,source="internal_authored_"+split)


def generate(split,observed=None):
    pool,bank = banks(split,observed)
    rng = random.Random(731 if split=="train" else 873)
    codes = list(CODES)[:-1]
    # Schedule each primary construction equally. Context may appear before or between requests.
    seen = set()
    for code in codes:
        for phrase in bank[code]:
            for variant in range(5 if split=="train" else 3):
                for _ in range(100):
                    parts = [(code,phrase)]
                    if variant in (1,2,4):
                        others = rng.sample([k for k in codes if k!=code],2 if variant==2 else 1)
                        parts.extend((k,rng.choice(bank[k])) for k in others)
                    if variant in (2,3) or (variant==1 and rng.random()<0.4):
                        parts.insert(rng.randrange(len(parts)+1),("n",rng.choice(bank["n"])))
                    row = render(parts,pool,rng,split)
                    key = canonical(row["text"])
                    if key not in seen:
                        seen.add(key)
                        yield row
                        break
                else:
                    raise ValueError("No unique rendering")


def describe(rows):
    pats = set()
    stats = Counter()
    for r in rows:
        stats["messages"] += 1
        stats["segments"] += len(r["segments"])
        stats["slots"] += len(r["slots"])
        stats["null_slots"] += sum(s["segment_id"] is None for s in r["slots"])
        stats["long"] += len(r["text"])>=120
        stats["multi_intent"] += len({s["intent"] for s in r["segments"]}-{"no_task"})>=2
        stats["script_"+script(r["text"])] += 1
        stats["style_"+r["orthography"]] += 1
        pats.update(t for s,t in zip(r["segments"],templates(r)) if s["intent"]!="no_task")
    return dict(stats,task_forms=len(pats),projection=sha(json.dumps(rows,sort_keys=True).encode()))


def validate(data):
    seen = set()
    groups = {}
    for split,rows in data.items():
        forms = set()
        for r in rows:
            text = r["text"]
            key = canonical(text)
            require(key not in seen,"Repeated message")
            seen.add(key)
            forms.update(templates(r))
            for slot in r["slots"]:
                a,b = slot["start"],slot["end"]
                inside = [s for s in r["segments"] if s["start"]<=a<b<=s["end"]]
                require(text[a:b]==slot["value"] and len(inside)==1,"Span mismatch")
                require(slot["segment_id"] in (None,inside[0]["segment_id"]),"Owner mismatch")
        groups[split] = forms
    for split in ("validation","challenge"):
        require(not groups["train"] & groups[split],"Shared masked template")
    require(not groups["validation"] & groups["challenge"],"Challenge overlap")
    known = {canonical(s["value"]) for k in ("train","validation") for r in data[k] for s in r["slots"]}
    require(not any(canonical(s["value"]) in known for r in data["challenge"] for s in r["slots"]),
            "Challenge entity already observed")


def build(diagnostic=False):
    verify()
    original,_,_ = inputs()
    def values(rows):
        return {(s["name"],s["value"]) for r in rows for s in r["slots"]}
    observed = values(original["train"])
    new = list(generate("train",None if diagnostic else observed))
    if not diagnostic:
        known = {(k,canonical(v)) for k,v in observed}
        added = {(k,canonical(v)) for k,v in values(new)}
        hold = {(k,canonical(v)) for k,v in values(original["validation"])}
        require(not (added-known)&hold,"New validation value exposure")
    data = dict(train=original["train"]+new, validation=original["validation"], challenge=list(generate("challenge")))
    validate(data)
    stats = {k:describe(rows) for k,rows in data.items()}
    stats["added"] = describe(new)
    stats["diagnostic"] = diagnostic
    return data,stats


if __name__=="__main__":
    print(MARK,build()[1])
