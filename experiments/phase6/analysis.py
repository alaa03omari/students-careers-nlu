"""Scoring uses the original validation records and exact, unnormalized offsets."""
import re
from collections import Counter,defaultdict
from experiments.marbert_weak.metrics import score,classify
from experiments.backbone_audit.alignment import owner_keys
from .common import *

FLAGS=("missing_intent","incorrect_intent","duplicate_intent","boundary","displaced_intent","swap",
       "missing_entity","wrong_type","span","hallucination","wrong_owner","nullable_reference",
       "false_null","cross_segment","truncated","long_failure","context_loss","long_context_loss",
       "single_sentence","unresolved","entity_only","intent_only","intent_and_entity","complete")


def same_sentence(row):
    seg=[s for s in row["segments"] if s["intent"]!="no_task"]
    return any(not re.search("[.!?؟]",row["text"][s["start"]:t["start"]]) for s,t in zip(seg,seg[1:]))


def unpack(seq):
    return {(n,a,b,tuple(o) if isinstance(o,list) else o) for n,a,b,o in seq}


def keys(row):
    n=len({s["intent"] for s in row["segments"]}-{"no_task"})
    yield "all"
    yield ("none","single","multi")[min(n,2)]
    yield f"tasks{n}"
    yield "dialect/"+row["dialect"]
    yield "style/"+row["orthography"]
    yield "length/"+("short" if len(row["text"])<60 else "medium" if len(row["text"])<120 else "long")
    if n>=2:
        yield "multi/"+("short" if len(row["text"])<60 else "medium" if len(row["text"])<120 else "long")
        yield "multi/"+row["orthography"]
        yield "multi/slots"+str(len(row["slots"]))


def context_errors(r,item,probes):
    """Reference boundaries on both sides to isolate the input window."""
    counts=Counter()
    for p in probes:
        j=p["index"]
        seg=r["segments"][j]
        truth={(s["name"],s["start"],s["end"]) for s in r["slots"]
               if seg["start"]<=s["start"]<s["end"]<=seg["end"]}
        counts["segments"]+=1
        counts["same_tokens"]+=p["same_tokens"]
        local=p["isolated_intent"]==seg["intent"]
        full=item["given"][j]==seg["intent"]
        ls=set(map(tuple,p["isolated_spans"]))==truth
        fs=set(map(tuple,p["full_spans"]))==truth
        for name,left,right in (("intent",local,full),("slots",ls,fs),("joint",local and ls,full and fs)):
            for key,ok in [("isolated",left),("full",right),("loss",left and not right),("gain",right and not left)]:
                counts[name+"_"+key]+=int(ok)
    return counts


def inspect(r,item,mode,probes):
    require(r["id"]==item["id"],"Invalid pairing")
    ref={(s["start"],s["end"],s["intent"]) for s in r["segments"]}
    pred=set(map(tuple,item["pred"]))
    target={s[:2] for s in ref}
    found={s[:2] for s in pred}
    expected=Counter(n for _,_,n in ref if n!="no_task")
    got=Counter(n for _,_,n in pred if n!="no_task")
    given=[(s["intent"],p) for s,p in zip(r["segments"],item["given"],strict=True)]
    owners=owner_keys(r)
    linked=unpack(item["bio"][mode])
    true={s[:3] for s in owners}
    guess={s[:3] for s in linked}
    miss=true-guess
    extra=guess-true
    wrong=[s for s in linked-owners if s[:3] in true]
    spans={s[1:] for s in true}
    out={s[1:] for s in guess}
    effects=context_errors(r,item,probes)
    reason=set()
    if target!=found:
        reason.add("boundary")
    if expected-got:
        reason.add("missing_intent")
    if any(g!=p and p!="no_task" for g,p in given):
        reason.add("incorrect_intent")
    if any(c>max(1,expected[n]) for n,c in got.items()):
        reason.add("duplicate_intent")
    if any(n!="no_task" and n in expected and (a,b,n) not in ref and (a,b) in target
           and not any(k==n and (x,y,k) in pred for x,y,k in ref) for a,b,n in pred):
        reason.add("displaced_intent")
    if target==found and expected==got and pred!=ref:
        reason.add("swap")
    if any(not any(a<y and b>x for _,x,y in guess) for _,a,b in miss):
        reason.add("missing_entity")
    if any((a,b) in spans for _,a,b in extra):
        reason.add("wrong_type")
    if any((a,b) not in spans and any(a<y and b>x for _,x,y in true) for _,a,b in extra):
        reason.add("span")
    if any(not any(a<y and b>x for _,x,y in true) for _,a,b in extra):
        reason.add("hallucination")
    if wrong:
        reason.add("wrong_owner")
    if any(s[3] is None for s in owners):
        reason.add("nullable_reference")
    if any(s[3] is None for s in wrong):
        reason.add("false_null")
    if any(isinstance(o,tuple) and not o[0]<=a<b<=o[1] for _,a,b,o in linked):
        reason.add("cross_segment")
    if any(s[3]=="unresolved" for s in linked):
        reason.add("unresolved")
    full=ref==pred and linked==owners
    if full:
        reason.add("complete")
    elif len(r["text"])>=120:
        reason.add("long_failure")
    if effects["joint_loss"]:
        reason.add("context_loss")
        if len(r["text"])>=120:
            reason.add("long_context_loss")
    if same_sentence(r):
        reason.add("single_sentence")
    if target==found and not wrong and not full:
        reason.add("entity_only" if ref==pred else "intent_only" if true==guess else "intent_and_entity")
    counts=Counter(messages=1,complete=int(full),boundary_exact=int(target==found),count_exact=int(len(target)==len(found)),
                   task_set=int(set(expected)==set(got)),intent_exact=int(ref==pred),link_exact=int(owners==linked),
                   spans_exact=int(spans==out),entity_exact=int(true==guess),oracle_hits=len(owners&unpack(item["oracle"])),
                   ownership_errors=len(wrong),null_predictions=sum(s[3] is None for s in linked),
                   excess=max(len(found)-len(target),0),deficit=max(len(target)-len(found),0),
                   intent_hits=sum(x==y for x,y in given),dialect_hits=int(item["dialect"]==[r["dialect"]]),
                   dialect_n=len(item["dialect"]),missing=len(miss),extra=len(extra))
    def pr(name,truth,prediction):
        counts[name+"_ref"]=len(truth)
        counts[name+"_pred"]=len(prediction)
        counts[name+"_hit"]=len(truth&prediction)
    pr("boundary",target,found)
    pr("joint",ref,pred)
    pr("span",spans,out)
    pr("slot",true,guess)
    pr("owned",owners,linked)
    for k,n in zip(("hit","pred","ref"),item["boundary_counts"]):
        counts["start_"+k]=n
    for t in SLOTS:
        actual={s for s in true if s[0]==t}
        proposed={s for s in guess if s[0]==t}
        pr(t,actual,proposed)
        counts[t+"_boundary"]=sum((a,b) in out for _,a,b in actual)
        counts[t+"_linked"]=sum(s[0]==t for s in owners&linked)
    return counts,reason,given,effects


def fraction(a,b):
    return a/b if b else None


def aggregate(rows,predictions,mode,context,labels):
    collectors=defaultdict(Counter)
    pairs=defaultdict(list)
    taxonomy=Counter({k:0 for k in FLAGS})
    contexts=Counter()
    cases=[]
    indexed=defaultdict(list)
    for x in context:
        indexed[x["id"]].append(x)
    for r,p in zip(rows,predictions,strict=True):
        groups=list(keys(r))
        c,flags,given,ctx=inspect(r,p,mode,indexed[r["id"]])
        for g in groups:
            collectors[g].update(c)
            pairs[g].extend(given)
        if "multi" in groups:
            require(ctx["segments"]==len(r["segments"]),"Missing probe")
            taxonomy.update(sorted(flags))
            contexts.update(ctx)
            cases.append(dict(id=r["id"],events=sorted(flags),counts={n:c[n] for n in
                         ("missing","extra","ownership_errors","boundary_ref","boundary_pred","intent_hits")},
                         paired_context=ctx))
    result={}
    for g,c in collectors.items():
        def metric(n):
            return score(c[n+"_hit"],c[n+"_pred"],c[n+"_ref"])
        slot={}
        for n in SLOTS:
            m=metric(n)
            slot[n]=dict(**m,boundary_hits=c[n+"_boundary"],boundary_recall=fraction(c[n+"_boundary"],m["support"]),
                         fp_share=fraction(m["predicted"]-m["tp"],m["predicted"]),
                         owner_given_hit=fraction(c[n+"_linked"],m["tp"]),owned_tp=c[n+"_linked"],
                         owned_f1=fraction(2*c[n+"_linked"],m["support"]+m["predicted"]))
        intent=classify([(labels.index(x),labels.index(y)) for x,y in pairs[g]],labels)
        result[g]=dict(counts=c,slots=slot,slot_macro=sum(t["f1"] for t in slot.values() if t["support"])/
                       max(1,sum(bool(t["support"]) for t in slot.values())),intent=intent,
                       scores={n:metric(n) for n in ["start","boundary","joint","slot","span","owned"]},
                       exact=c["complete"]/c["messages"],fp=fraction(c["extra"],c["slot_pred"]),
                       dialect=fraction(c["dialect_hits"],c["dialect_n"]))
    return dict(groups=result,taxonomy=taxonomy,context=contexts,cases=cases)


def cell(seed,key):
    return HERE/"cache"/str(seed)/key


def base():
    rows=partition("validation")
    for seed in SEEDS:
        for arm in ARMS:
            p=cell(seed,arm)
            res=read(p/"result.json")
            labels=res["config"]["labels"]["intent"]
            data=aggregate(rows,res["rows"],"segment",res["context"],labels)
            for group,orig in [("all","all"),("multi","multi_intent")]:
                g=data["groups"][group]
                old=res["score"]["slices"][orig]
                d=old["decoders"]["segment"]
                require(g["exact"]==d["complete"] and g["scores"]["slot"]==d["slot"] and
                        g["scores"]["owned"]==d["owned"] and g["intent"]["accuracy"]==old["intent"],"Score drift")
            require(data["groups"]["all"]["intent"]==res["score"]["metrics"]["intent"],"Class drift")
            require(data["groups"]["all"]["scores"]["joint"]==res["score"]["metrics"]["intent_joint"]["micro"],"Joint drift")
            save(p/"analysis.json",seed=seed,arm=arm,source=digest(p/"result.json"),**data)
            print(seed,arm,data["taxonomy"]["complete"],data["taxonomy"]["hallucination"])


if __name__=="__main__":
    base()
