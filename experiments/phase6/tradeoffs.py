"""Post-intervention checks. Do not retune using these results."""
from .tables import *


def main():
    d,sources=read_all(dict(P="C",F="C"))
    pairs=read(HERE/"intervention_lock.json")["train_pairs"]
    refs=partition("validation")
    events=defaultdict(Counter)
    per_seed={}
    sample={}
    stability=Counter()
    by_type=defaultdict(Counter)
    unsupported=Counter()
    removed=Counter()
    failures=[]
    for i,r in enumerate(refs):
        for t in r["slots"]:
            s=next(x for x in r["segments"] if x["segment_id"]==t["segment_id"])
            if not pairs[s["intent"]].get(t["name"]):
                unsupported[(s["intent"],t["name"])]+=1
    for seed in SEEDS:
        c=Counter()
        base=sources[seed,"C"]["rows"]
        variant=d["F"][seed]["links"]
        for i,(r,b,f) in enumerate(zip(refs,base,variant,strict=True)):
            actual=owner_keys(r)
            before=unpack(b["bio"]["segment"])
            after=unpack(f)
            require(after<=before,"Unexpected new entity")
            joint={(s["start"],s["end"],s["intent"]) for s in r["segments"]}==set(map(tuple,b["pred"]))
            win=joint and actual==after and actual!=before
            loss=joint and actual==before and actual!=after
            multi="multi" in keys(r)
            if multi:
                stability[i]+=int(actual==after and joint)
                c["multi_gains"]+=win
                c["multi_losses"]+=loss
                if win:
                    events[i]["gained"]+=1
                if loss:
                    events[i]["lost"]+=1
            c["gains"]+=win
            c["losses"]+=loss
            for hit in sorted(before-after,key=str):
                n,a,z,o=hit
                right=hit in actual
                event="hit_dropped" if right else "fp_dropped"
                by_type[n][event]+=1
                c[event]+=1
                task=next(k for u,v,k in b["pred"] if u<=a<z<=v)
                gold=next((x["intent"] for x in r["segments"] if x["start"]<=a<z<=x["end"]),None)
                c[event+"_correct_intent"]+=int(task==gold)
                if multi:
                    c["multi_"+event]+=1
                if right:
                    removed[gold,task,n]+=1
                sample.setdefault(event,dict(seed=seed,index=i+1,reference_intent=gold,
                                             predicted_intent=task,slot=n,offsets=[a,z]))
        per_seed[seed]=c
    ev={}
    for k in d:
        ev[k]={}
        for g in ["all","multi"]:
            v=[r["groups"][g] for r in d[k].values()]
            ev[k][g]={n:describe_values(x["scores"]["slot"][n] for x in v)
                      for n in ("recall","precision","tp","predicted")}
            ev[k][g]["owner_errors"]=[x["counts"]["ownership_errors"] for x in v]
    pooled=sum(per_seed.values(),Counter())
    print(pooled,Counter(stability.values()),len(events),unsupported,by_type,sample)
    for k in ev:
        print(k,[(n,round(v["mean"],4)) for n,v in ev[k]["all"].items() if n!="owner_errors"],
              ev[k]["all"]["owner_errors"])
    print(removed.most_common(6))
    save(HERE/"tradeoffs.json",five_seed_event_counts=pooled,per_seed=per_seed,by_type=by_type,
         masked_examples=sample,changes={f"V{i+1:03}":v for i,v in events.items()},
         f_exact_across_seeds=Counter(stability.values()),references_without_training_pair=unsupported.most_common(),
         lost_correct_by_reference_intent_prediction_type=removed.most_common(),extraction=ev)


if __name__=="__main__":
    main()
