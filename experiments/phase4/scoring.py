from collections import Counter,defaultdict
from experiments.backbone_audit.alignment import owner_keys
from experiments.phase3.evaluate import attach,segment_coords,groups
from experiments.marbert_weak.metrics import classify,score,aggregate
from experiments.marbert_weak.evaluate import compare
from experiments.phase3.decode import viterbi,raw_spans
from .decoding import decode_all
from .common import SLOTS,require,canonical


def one(r,e,p,offsets,labels):
    item = compare(e,p,labels)
    segments = segment_coords(item["segments"][1],offsets)
    text = r["text"]
    emissions = p["bio"][:len(text)].numpy()
    constrained,invalid = raw_spans(viterbi(emissions,text))
    require(not invalid,"Illegal constrained prediction")
    modes,bad = decode_all(emissions,text,segments,constrained,p["presence"].numpy() if "presence" in p else None)
    ref = owner_keys(r)
    oracle = attach(item["slots"][0],segment_coords(item["segments"][0],offsets),e,p.get("link"))
    pred = {k:attach(spans,segments,e,p.get("link")) for k,spans in modes.items()}
    require(modes["repaired"]==item["slots"][1],"Decoder mismatch")
    item.update(owners=ref,oracle=oracle,decoded=pred,invalid=bad)
    return item


def count(c,key,truth,pred):
    c[key+"_ref"] += len(truth)
    c[key+"_pred"] += len(pred)
    c[key+"_tp"] += len(truth&pred)


def details(item,mode,known):
    gold = item["owners"]
    linked = item["decoded"][mode]
    pred = {s[:3] for s in linked}
    truth = item["slots"][0]
    correct = pred & truth
    full = item["intent_joint"][0]==item["intent_joint"][1] and gold==linked
    c = Counter(messages=1,full=int(full),all_tasks=int(full and item["act_joint"][0]==item["act_joint"][1]
                   and all(g==p for g,p in item["dialect"])),links_exact=int(gold==linked),
                wrong_owner=len(correct)-len(gold&linked),crossing=sum(s[3]=="unresolved" for s in linked),
                false_positive=len(pred-truth),false_positive_messages=int(bool(pred-truth)),
                no_slot_messages=int(not truth),spurious_on_empty=int(not truth and bool(pred)))
    count(c,"slot",truth,pred)
    count(c,"owned",gold,linked)
    count(c,"null",{s for s in gold if s[3] is None},{s for s in linked if s[3] is None})
    for n,a,b in pred-truth:
        if any(a==x and b==y for _,x,y in truth):
            c["wrong_type"] += 1
        elif any(a<y and b>x for _,x,y in truth):
            c["overlap_error"] += 1
        else:
            c["disjoint"] += 1
    for s in truth:
        if s not in known:
            c["novel_ref"] += 1
            c["novel_found"] += int(s in correct)
    return c


def summary(c):
    out = dict(counts=dict(c))
    for key in ("slot","owned","null"):
        out[key] = score(c[key+"_tp"],c[key+"_pred"],c[key+"_ref"])
    out["fp_share"] = c["false_positive"]/c["slot_pred"] if c["slot_pred"] else None
    out["fp_message_rate"] = c["false_positive_messages"]/c["messages"]
    out["complete"] = c["full"]/c["messages"]
    return out


def examples(r,item,names):
    text = r["text"]
    for seg,(g,p) in zip(r["segments"],item["intent"]):
        if g!=p:
            yield "intent",dict(text=text[seg["start"]:seg["end"]],reference=names[g],predicted=names[p])
    if item["segments"][0]!=item["segments"][1]:
        yield "segmentation",dict(text=text,reference=len(item["segments"][0]),predicted=len(item["segments"][1]))
    gold = item["owners"]
    for s in sorted(item["decoded"]["segment"]-gold,key=str):
        n,a,b,o = s
        overlapping = [(k,text[x:y]) for k,x,y,_ in sorted(gold,key=str) if a<y and b>x]
        kind = "ownership" if (n,a,b) in item["slots"][0] else "span" if overlapping else "extra"
        yield kind,dict(text=text,predicted=[n,text[a:b],a,b,o],overlapping=overlapping)
    if item["dialect"] and item["dialect"][0][0]!=item["dialect"][0][1]:
        yield "dialect",dict(text=text,pair=item["dialect"][0])


def summarize(rows,items,labels,seen):
    group = defaultdict(Counter)
    mode_counts = defaultdict(lambda:defaultdict(Counter))
    slot_types = defaultdict(lambda:defaultdict(Counter))
    exemplars = defaultdict(list)
    for r,item in zip(rows,items,strict=True):
        text = r["text"]
        known = {(s["name"],s["start"],s["end"]) for s in r["slots"] if (s["name"],canonical(s["value"])) in seen}
        keys = list(groups(r))
        for kind,obj in examples(r,item,labels["intent"]):
            if len(exemplars[kind])<3:
                exemplars[kind].append(obj)
        for k in keys:
            c = group[k]
            c["messages"] += 1
            c["raw_invalid"] += item["invalid"]
            for task in ("intent","act","dialect"):
                c[task+"_n"] += len(item[task])
                c[task+"_tp"] += sum(g==p for g,p in item[task])
            for g,p in item["intent"]:
                if labels["intent"][g]!="no_task":
                    c["task_n"] += 1
                    c["task_tp"] += int(g==p)
            for task in ("segments","intent_joint","act_joint"):
                count(c,task,*item[task])
                c[task+"_exact"] += int(item[task][0]==item[task][1])
            c["excess"] += max(0,len(item["segments"][1])-len(item["segments"][0]))
            c["deficit"] += max(0,len(item["segments"][0])-len(item["segments"][1]))
            count(c,"oracle",item["owners"],item["oracle"])
            count(c,"oracle_null",{s for s in item["owners"] if s[-1] is None},{s for s in item["oracle"] if s[-1] is None})
        for mode,links in item["decoded"].items():
            counts = details(item,mode,known)
            for k in keys:
                mode_counts[k][mode].update(counts)
            for n in SLOTS:
                truth = {s for s in item["slots"][0] if s[0]==n}
                pred = {s[:3] for s in links if s[0]==n}
                t = slot_types[mode][n]
                count(t,"slot",truth,pred)
                t["unseen"] += len(truth-known)
                t["unseen_tp"] += len((truth-known)&pred)
    slices = {}
    for k,c in group.items():
        props = {t:c[t+"_tp"]/c[t+"_n"] if c[t+"_n"] else None for t in ("intent","dialect","task","act")}
        slices[k] = dict(counts=c,**props,decoders={mode:summary(counts) for mode,counts in mode_counts[k].items()})
    classes = {k:{n:dict(**score(t["slot_tp"],t["slot_pred"],t["slot_ref"]),unseen=t["unseen"],
                       unseen_tp=t["unseen_tp"]) for n,t in types.items()} for k,types in slot_types.items()}
    arabizi = classify([p for r,it in zip(rows,items) if r["orthography"]=="arabizi" for p in it["intent"]],labels["intent"])
    return dict(metrics=aggregate(items,labels),arabizi=arabizi,slices=slices,slot_types=classes,examples=exemplars)
