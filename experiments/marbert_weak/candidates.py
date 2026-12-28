"""Read-only, pinned inputs for Experimental / Weakly Supervised / Not Approved."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from src.data.taxonomy import IntentTypeV2, SlotTypeV2, DialogueActType, DialectType
from src.data.v2_schemas import DatasetRecordV2

MARK = "Experimental / Weakly Supervised / Not Approved"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "models/stack/marbert"
DEV = ROOT / "data/careers_candidates"
SOURCES = {
    "train": "ce59ab0bac4bd7e91e1d915e7a78ea61cc673b92026621149949a69ca6500c65",
    "validation": "0f29846f706552eb39f681f1a8be6084e922538d1a343081d9bfd2e1d1e181da",
}
WEIGHTS = "801862ace5fc9e6b135b19476dbda5c7de1e8673b5b9d55db08d79e2c30b9dca"
INTENTS = [x.value for x in IntentTypeV2]
SLOTS = [x.value for x in SlotTypeV2]
BIO = ["O"] + [prefix + name for name in SLOTS for prefix in ("B-", "I-")]
SKIP_DIALECT = {"unknown", "not_applicable"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_internal(row, split, families):
    group = row["group"]
    expected = dict(source="internal", method="authored composition", family=group)
    r = row["record"]
    if (split not in SOURCES or r["split"] != split or group not in families
            or row["status"] != "generated_candidate" or row["provenance"] != expected
            or r["id"] != "sc-" + sha(r["text"].encode())[:20]):
        raise ValueError("Unverified candidate or partition")
    DatasetRecordV2.model_validate(r)
    # No emotion, evidence, review fields or human decisions in the projected data.
    return {k: r[k] for k in ("id", "text", "segments", "slots", "dialect", "language", "orthography")}


def canonical(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("ـ", ""))
    return " ".join(re.findall(r"\w+", "".join(c for c in decomposed if not unicodedata.combining(c))))


def templates(r):
    for seg in r["segments"]:
        a, b = seg["start"], seg["end"]
        body = r["text"][a:b]
        for s in sorted(r["slots"], key=lambda s: -s["start"]):
            if a <= s["start"] < b:
                body = body[:s["start"]-a] + " SLOT " + body[s["end"]-a:]
        yield canonical(body)


def load():
    data, stats = {}, {}
    seen, groups, patterns = set(), set(), set()
    for split, digest in SOURCES.items():
        path = DEV / (split + ".jsonl")
        raw = path.read_bytes()
        if sha(raw) != digest:
            raise ValueError("Candidate snapshot changed. Stop and audit provenance.")
        blocks = (ROOT / "src/data/careers" / (split + ".txt")).read_text("utf8").strip().split("\n\n")
        families = {sha(block.encode())[:16] for block in blocks}
        rows, active, masks = [], set(), set()
        excluded = 0
        for line in raw.splitlines():
            if line.endswith(b'"status": "imported_candidate"}'):
                excluded += 1
                continue
            row = json.loads(line)
            r = check_internal(row, split, families)
            key = canonical(r["text"])
            if key in seen or row["group"] in groups:
                raise ValueError("Duplicate message or shared family")
            seen.add(key)
            active.add(row["group"])
            masks.update(templates(r))
            rows.append(r)
        if masks & patterns:
            raise ValueError("Shared segment template")
        groups.update(active)
        patterns.update(masks)
        data[split] = rows
        segments = [s for r in rows for s in r["segments"]]
        slots = [s for r in rows for s in r["slots"]]
        stats[split] = dict(
            messages=len(rows), excluded_imports=excluded, families=len(active), templates=len(masks),
            segments=len(segments), slots=len(slots),
            intents=Counter(s["intent"] for s in segments), acts=Counter(s["dialogue_act"] for s in segments),
            slot_types=Counter(s["name"] for s in slots), dialects=Counter(r["dialect"] for r in rows),
            dialect_eligible=sum(r["dialect"] not in SKIP_DIALECT for r in rows),
            language=Counter(r["language"] for r in rows), orthography=Counter(r["orthography"] for r in rows),
            projection_sha256=sha(json.dumps(rows, sort_keys=True).encode()))
    return data, stats


def vocabulary(train):
    acts = {s["dialogue_act"] for r in train for s in r["segments"]}
    dialects = {r["dialect"] for r in train} - SKIP_DIALECT
    return dict(intent=INTENTS, act=[x.value for x in DialogueActType if x.value in acts],
                dialect=[x.value for x in DialectType if x.value in dialects], bio=BIO,
                boundary=["continue", "start"], chars=sorted(set("".join(r["text"] for r in train))))


def decode(tags):
    spans = []
    for i, label in enumerate(tags):
        tag = BIO[label]
        if tag == "O":
            continue
        name = tag[2:]
        if tag.startswith("I-") and spans and spans[-1][0:2] == (name, i):
            spans[-1] = (name, i + 1, spans[-1][2])
        else:  # An orphan I starts a new entity, without changing its type.
            spans.append((name, i + 1, i))
    return {(name, start, end) for name, end, start in spans}


def encode(r, tok, labels):
    text = r["text"]
    result = tok(text, return_offsets_mapping=True, truncation=False)
    offsets = result["offset_mapping"]
    if len(offsets) > 512:
        raise ValueError("Truncation forbidden")
    pos, distance, boundary = [], [], []
    starts = {s["start"] for s in r["segments"]}
    for i, (a, b) in enumerate(offsets):
        boundary.append(int(a in starts) if a < b else -100)
        if a < b:
            pos.extend([max(i-1, 0)] * (a - len(pos)) + [i] * (b-a))
            distance.extend([0] * (a - len(distance)) + [min(j+1, 15) for j in range(b-a)])
    pos.extend([len(offsets)-2] * (len(text)-len(pos)))
    distance.extend([0] * (len(text)-len(distance)))
    ranges, intent, act = [], [], []
    for s in r["segments"]:
        indices = [i for i,(a,b) in enumerate(offsets) if a < b and a < s["end"] and b > s["start"]]
        if not indices or offsets[indices[0]][0] != s["start"] or offsets[indices[-1]][1] != s["end"]:
            raise ValueError("Segment alignment failed")
        ranges.append((indices[0], indices[-1]+1))
        intent.append(labels["intent"].index(s["intent"]))
        act.append(labels["act"].index(s["dialogue_act"]))
    bio = [0] * len(text)
    unaligned = 0
    for s in r["slots"]:
        a,b,name = s["start"],s["end"],s["name"]
        unaligned += int(not any(x == a and x < y for x,y in offsets)
                         or not any(y == b and x < y for x,y in offsets))
        bio[a:b] = [BIO.index("B-"+name)] + [BIO.index("I-"+name)] * (b-a-1)
    if decode(bio) != {(s["name"], s["start"], s["end"]) for s in r["slots"]}:
        raise ValueError("BIO round trip failed")
    char_ids = {ch:i+2 for i,ch in enumerate(labels["chars"])}
    return dict(ids=result["input_ids"], chars=[char_ids.get(c,1) for c in text],
                pos=pos, distance=distance, boundary=boundary, bio=bio, ranges=ranges,
                intent=intent, act=act, unaligned=unaligned,
                dialect=-100 if r["dialect"] in SKIP_DIALECT else labels["dialect"].index(r["dialect"]))
