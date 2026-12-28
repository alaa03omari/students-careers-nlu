"""Independent checks on original Unicode code-point offsets. No training or mutations."""
from collections import Counter
from experiments.marbert_weak.candidates import BIO, decode
from .common import require


def containing(segments, left, right):
    return [(a,b) for a,b in segments if a <= left < right <= b]


def owner_keys(r):
    by_id = {s["segment_id"]:(s["start"],s["end"]) for s in r["segments"]}
    result = set()
    for slot in r["slots"]:
        left,right = slot["start"],slot["end"]
        owner = by_id.get(slot["segment_id"])
        require(slot["segment_id"] is None or owner in containing(by_id.values(), left, right), "Invalid owner")
        result.add((slot["name"],left,right,owner))
    return result


def check(rows, enc, tok):
    c = Counter()
    for r,e in zip(rows,enc,strict=True):
        text = r["text"]
        c["messages"] += 1
        c["characters"] += len(text)
        c["segments"] += len(r["segments"])
        c["multi_segment"] += int(len(r["segments"]) > 1)
        c["multi_owner"] += int(len({s["segment_id"] for s in r["slots"]}) > 1)
        c["slots"] += len(r["slots"])
        c["unaligned_subword_slots"] += e["unaligned"]
        c["max_tokens"] = max(c["max_tokens"],len(e["ids"]))
        c["unknown_chars"] += e["chars"].count(1)
        offsets = tok(text, return_offsets_mapping=True, truncation=False)["offset_mapping"]
        require(all(len(e[k]) == len(text) for k in ("pos","chars","bio","distance")), "Code point widths")
        require(len(offsets) == len(e["ids"]) and 0 not in e["ids"], "Invalid token shape")
        end = 0
        for i,(a,b) in enumerate(offsets[1:-1],1):
            require(end <= a < b <= len(text), "Nonmonotonic token span")
            for j in range(a,b):
                require(e["pos"][j] == i and e["distance"][j] == min(j-a+1,15), "Token mapping")
            end = b
        for j,i in enumerate(e["pos"]):
            a,b = offsets[i]
            if not a <= j < b:
                require(e["distance"][j] == 0, "Gap misclassified")
                c["space_gap" if text[j].isspace() else "nonspace_gap"] += 1
                c["gaps_inside_slot"] += int(e["bio"][j] != 0)
        spans = [(offsets[i][0],offsets[j-1][1]) for i,j in e["ranges"]]
        require(spans == [(s["start"],s["end"]) for s in r["segments"]], "Segment boundaries")
        require([i for i,b in enumerate(e["boundary"]) if b == 1] == [i for i,_ in e["ranges"]], "Starts")
        require([i for a,b in e["ranges"] for i in range(a,b)] == list(range(1,len(offsets)-1)), "Token partition")
        expected = ["O"]*len(text)
        for s in r["slots"]:
            a,b = s["start"],s["end"]
            require(0 <= a < b <= len(text) and text[a:b] == s["value"], "Original slice mismatch")
            require(not any(t != "O" for t in expected[a:b]), "Overlapping slot")
            for i in range(a,b):
                expected[i] = ("B-" if i == a else "I-")+s["name"]
            c["spaces_inside_slot"] += sum(ch.isspace() for ch in text[a:b])
            c["null_owner"] += int(s["segment_id"] is None)
        require([BIO[t] for t in e["bio"]] == expected, "BIO target mismatch")
        linked = owner_keys(r)
        require(decode(e["bio"]) == {(n,a,b) for n,a,b,_ in linked}, "BIO span mismatch")
        for _,a,b,owner in linked:
            c["unique_owner_match"] += int(containing(spans,a,b) == [owner])
    return dict(c)


def predicted_links(r,e,item,tags,offsets):
    c = Counter()
    for i,t in enumerate(tags):
        if BIO[t].startswith("I-") and (i == 0 or BIO[tags[i-1]][2:] != BIO[t][2:]):
            c["orphan_I"] += 1
    spans = [(offsets[a][0],offsets[b-1][1]) for _,a,b in item["segments"][1]]
    projected = set()
    for n,a,b in item["slots"][1]:
        c["edge_whitespace"] += int(r["text"][a:b] != r["text"][a:b].strip())
        owners = containing(spans,a,b)
        if len(owners) == 1:
            projected.add((n,a,b,owners[0]))
        else:
            c["unresolved"] += 1
    for a,b in e["ranges"]:
        require(offsets[a][0] < offsets[b-1][1], "Bad reference segment")
    reference = owner_keys(r)
    c.update(reference=len(reference), proposed=len(item["slots"][1]), matched=len(reference & projected),
             unique_containment=len(projected))
    return c
