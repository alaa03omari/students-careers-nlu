"""Aggregate-only diagnostics. Probes never contribute to baseline metrics."""
from collections import Counter, defaultdict
import re

from experiments.marbert_weak.candidates import templates
from experiments.marbert_weak.evaluate import inputs
from experiments.marbert_weak.train import BATCH
from experiments.marbert_weak.metrics import classify


def cues(r,seg):
    body = list(r["text"][seg["start"]:seg["end"]])
    for s in r["slots"]:
        if seg["start"] <= s["start"] < seg["end"]:
            for j in range(s["start"],s["end"]):
                body[j-seg["start"]] = " "
    return re.findall(r"\w+", "".join(body).casefold())


def coverage(data, encoded, tok):
    result = {}
    for style in sorted({r["orthography"] for r in data["validation"]}):
        seen = set()
        result[style] = {}
        for split in ("train","validation"):
            counts = Counter()
            patterns = defaultdict(set)
            for r,e in zip(data[split],encoded[split],strict=True):
                if r["orthography"] != style:
                    continue
                counts["messages"] += 1
                counts["pieces"] += len(e["ids"])-2
                counts["unknown_pieces"] += e["ids"].count(tok.unk_token_id)
                counts["whitespace_words"] += len(r["text"].split())
                for s,form in zip(r["segments"],templates(r),strict=True):
                    label = s["intent"]
                    patterns[label].add(form)
                    counts["segments"] += 1
                    if label != "no_task":
                        words = cues(r,s)
                        counts["tasks"] += 1
                        counts["cue_tokens"] += len(words)
                        if split == "train":
                            seen.update(words)
                        else:
                            counts["unseen_cues"] += sum(w not in seen for w in words)
            result[style][split] = dict(counts,templates={k:len(v) for k,v in patterns.items()})
    return result


def arabizi(net,data,encoded,tok,items,labels):
    names = labels["intent"]
    records, altered = [], []
    for r,e,item in zip(data["validation"],encoded["validation"],items,strict=True):
        if r["orthography"] != "arabizi":
            continue
        offsets = tok(r["text"],return_offsets_mapping=True)["offset_mapping"]
        for s,(a,b),(gold,pred) in zip(r["segments"],e["ranges"],item["intent"],strict=True):
            rec = dict(gold=gold,pred=pred,task=names[gold]!="no_task",multi=len(r["segments"])>1,
                       words=len(r["text"][s["start"]:s["end"]].split()),pieces=b-a,
                       unk=e["ids"][a:b].count(tok.unk_token_id))
            records.append(rec)
            if not rec["task"]:
                continue
            # Restrict attention by cutting to the exact same segment token IDs, preserving CLS/SEP.
            ids = e["ids"][:1]+e["ids"][a:b]+e["ids"][-1:]
            isolated = dict(e,ids=ids,pos=[0],chars=[1],distance=[0])
            altered.append((rec,"isolated",isolated,1,len(ids)-1))
            # Replace only WordPieces overlapping a proposed slot in this segment.
            ids = e["ids"].copy()
            for j in range(a,b):
                x,y = offsets[j]
                if any(x < slot["end"] and y > slot["start"] for slot in r["slots"]):
                    ids[j] = tok.mask_token_id
            rec["masked_any"] = ids != e["ids"]
            altered.append((rec,"masked",dict(e,ids=ids),a,b))
    for i in range(0,len(altered),BATCH):
        group = altered[i:i+BATCH]
        out = net(inputs([x[2] for x in group]))["intent"].float().cpu()
        for j,(rec,key,_,a,b) in enumerate(group):
            rec[key] = int(out[j,a:b].mean(0).argmax())
    def stats(pool):
        return dict(n=len(pool),matches=sum(x["gold"]==x["pred"] for x in pool),
                    unknown=sum(x["unk"] for x in pool), words=sum(x["words"] for x in pool),
                    pieces=sum(x["pieces"] for x in pool))
    task = [r for r in records if r["task"]]
    result = dict(all=stats(records),task=stats(task),no_task=stats([r for r in records if not r["task"]]),
                  task_single=stats([r for r in task if not r["multi"]]),
                  task_multi=stats([r for r in task if r["multi"]]),
                  task_matches=stats([r for r in task if r["gold"]==r["pred"]]),
                  task_misses=stats([r for r in task if r["gold"]!=r["pred"]]),
                  confusion=classify([(r["gold"],r["pred"]) for r in records],names))
    for key in ("isolated","masked"):
        subset = [r for r in task if r["multi" if key=="isolated" else "masked_any"]]
        result[key] = dict(n=len(subset), before=sum(r["gold"]==r["pred"] for r in subset),
                           after=sum(r["gold"]==r[key] for r in subset),
                           changed=sum(r[key]!=r["pred"] for r in subset),
                           gained=sum(r[key]==r["gold"]!=r["pred"] for r in subset),
                           lost=sum(r["pred"]==r["gold"]!=r[key] for r in subset))
    return result
