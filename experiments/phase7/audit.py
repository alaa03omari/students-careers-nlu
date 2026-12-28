"""Offline development-only audit. No model inference."""
from .common import *
from experiments.phase6.common import (REF,SEEDS,ARTIFACT,weights,partition,project,views,signatures,
    safe_bank,dialect_rows)
from experiments.backbone_audit.alignment import owner_keys


def reconstruct(rows):
    table=defaultdict(Counter)
    for r in rows:
        for seg in r["segments"]:
            table[seg["intent"]].update(x["name"] for x in r["slots"]
                                      if seg["start"]<=x["start"]<x["end"]<=seg["end"])
    return table


def links(seq):
    return {(n,a,b,tuple(o) if isinstance(o,list) else o) for n,a,b,o in seq}


def investigate(val,table):
    counter=defaultdict(Counter)
    flags=defaultdict(Counter)
    all_events=[]
    for seed in SEEDS:
        base=read(P6/f"cache/{seed}/C/result.json")["rows"]
        filtered=read(P6/f"metrics/F-{seed}.json")["links"]
        for i,(r,c,f) in enumerate(zip(val,base,filtered,strict=True)):
            check(r["id"]==c["id"],"Validation order drift")
            before=links(c["bio"]["segment"])
            after=links(f)
            expected={s for s in before if any(u<=s[1]<s[2]<=v and table.get(k,{}).get(s[0],0)
                                                for u,v,k in c["pred"])}
            check(expected==after,"Filter reproduction failed")
            gold=owner_keys(r)
            spans={(a,b) for a,b,n in c["pred"]}
            ref_spans={(s["start"],s["end"]) for s in r["segments"]}
            if spans==ref_spans and any(p!=s["intent"] for p,s in zip(c["given"],r["segments"],strict=True)):
                flags[i]["boundaries_right_intent_diff"]+=1
            def update(a,b,**changes):
                seg=next((s for s in r["segments"] if s["start"]<=a<b<=s["end"]),None)
                name=seg["intent"] if seg else "unresolved"
                for g in ("all","intent/"+name,"dialect/"+r["dialect"],"style/"+r["orthography"]):
                    counter[g].update(changes)
            for n,a,b,o in gold:
                update(a,b,reference=1)
            for t in before:
                n,a,b,o=t
                hit=t in gold
                removed=t not in after
                k=next((k for u,v,k in c["pred"] if u<=a<b<=v),None)
                task=next((s["intent"] for s in r["segments"] if s["start"]<=a<b<=s["end"]),None)
                update(a,b,c_hits=int(hit),dropped_hit=int(hit and removed),dropped_fp=int(not hit and removed),
                       retained_fp=int(not hit and not removed),lost_on_wrong_intent=int(hit and removed and k!=task))
                if hit and k!=task:
                    flags[i]["correct_span_wrong_intent"]+=1
                if hit and removed:
                    flags[i]["rejected_match"]+=1
                    all_events.append(dict(seed=seed,index=i+1,reference=task,prediction=k,slot=n,span=[a,b]))
                if not hit and not removed:
                    flags[i]["accepted_extra"]+=1
    check(counter["all"]["dropped_hit"]==46 and counter["all"]["dropped_fp"]==150,"Unexpected counts")
    check(all(table[s["intent"]].get(x["name"]) for r in val for x in r["slots"] for s in r["segments"]
              if s["segment_id"]==x["segment_id"]),"Unsupported validation pair")
    # Retrospective pointers only. No historical message becomes a new pool record.
    seen=set()
    pointers=[]
    for i,c in sorted(flags.items(),key=lambda z:(-len(z[1]),-sum(z[1].values()),z[0])):
        key=tuple(templates(val[i]))
        if key in seen:
            continue
        seen.add(key)
        pointers.append(dict(index=i+1,id=val[i]["id"],signals=c,scope="historical weak diagnostic only"))
    write(HERE/"filter_audit.json",weak=True,counts=counter,lost_hits=all_events,
          unique_lost_messages=len(set(x["index"] for x in all_events)),
          supported_validation_mentions=462,unseen_pair_validation_mentions=0,
          support_pairs=sum(map(len,table.values())),possible_task_pairs=12*8,
          supported_task_pairs=sum(len(table[n]) for n in INTENTS if n!="no_task"))
    write(HERE/"diagnostic_queue.json",eligible_for_pools=False,ranking="distinct signals then events, unique masked templates",
          signals_are_weak=True,records=pointers)
    return counter


def baseline():
    check(digest(P6/"fingerprints.json")==INDEX,"Historical index mismatch")
    lock=read(P6/"intervention_lock.json")
    static=project()
    replay=read(P6/"overlap.json")["replay"]
    check(signatures(static)==replay["0"]["sha256"],"Static projection mismatch")
    pairs=reconstruct(static)
    check(pairs==lock["train_pairs"],"Non-training compatibility data")
    val=partition("validation")
    cells={}
    for s in SEEDS:
        for arm in "ABC":
            p=weights(s,arm)/ARTIFACT
            expected=read(P6/"manifest.json")["cells"][f"{arm}-{s}"]["checkpoint"]
            check(digest(p)==expected,"Weight drift")
            cells[f"{arm}-{s}"]=dict(path=p.relative_to(ROOT).as_posix(),sha256=expected)
    write(HERE/"references.json",frozen_at=now(),phase6_index=INDEX,phase5_index=digest(REF/"fingerprints.json"),
          seeds=SEEDS,checkpoints=cells,primary="F",control="C",historical=["A","B","P"],
          recipes=dict(F="C + observed training pairs",P="C + start cost 3",C="segment, start 1.5, inside 0.15"),
          train_pairs=pairs,train_projection=signatures(static),validation_used_for_support=False,
          source_hashes={n:digest(P6/n) for n in ("train.py","evaluate.py","intervene.py","intervention_lock.json","analysis.py")})
    investigate(val,pairs)
    safe_bank()
    history=set()
    train_values=set()
    for group in (partition("train"),val,static):
        history.update(canonical(r["text"]) for r in group)
    for i in range(6):
        group=list(views(static,i)) if i else static
        check(signatures(group)==replay[str(i)]["sha256"],"View drift")
        history.update(canonical(r["text"]) for r in group)
        train_values.update(sha(canonical(s["value"])) for r in group for s in r["slots"])
    history.update(map(canonical,dialect_rows(static)))
    return history,train_values


def pilot(history,values):
    queue=[]
    for i,line in enumerate((HERE/"pilot.tsv").read_text("utf8").splitlines(),1):
        style,tags,text=line.split("\t")
        tags=tags.split(",")
        priority=sum({"multi":4,"three":4,"shared":3,"unseen_pair":3,"repeated":2}.get(t,0) for t in tags)
        priority+=dict(arabizi=5,syrian=4,jordanian=4,mixed=3).get(style,0)+2*(len(text)>=120)
        queue.append(dict(id="p7-"+sha(text)[:20],text=text,pool="development",status="pending_review",
            priority=priority,triage_only=[style,*tags]+(["long"] if len(text)>=120 else []),
            provenance=dict(source="internal_generated_pilot",file="pilot.tsv",line=i,sha256=sha(text)),
            annotation=None,human_decisions=[]))
    check(len(set(canonical(r["text"]) for r in queue))==len(queue),"Pilot duplicate")
    grams7=[grams(r["text"]) for r in queue]
    pair=max(ratio(x,y) for i,x in enumerate(grams7) for y in grams7[:i])
    historical=max(ratio(x,y) for t in history for y in [grams(t)] for x in grams7)
    check(pair<.7 and historical<.7 and not history.intersection(canonical(r["text"]) for r in queue),"Overlap detected")
    queue.sort(key=lambda r:(-r["priority"],r["id"]))
    write(HERE/"candidate_queue.json",purpose="development annotation exercise only",records=queue)
    write(HERE/"exclusions.json",known_texts=sorted(map(sha,history)),fine_tuning_values=sorted(values))
    write(HERE/"overlap.json",canonical_duplicates=0,assigned_to_multiple_pools=0,known_historical_texts=len(history),
          held_out_original="never accessed",old_challenge="no record comparison, excluded by source policy",
          pilot_count=len(queue),max_within_pilot_jaccard=pair,max_historical_jaccard=historical,
          threshold=.70,unit="canonical character trigrams",eligible_evaluation=0,eligible_training=0,
          evaluation_entity_overlap=None,limitation="No annotated Phase 7 evaluation values. No disjointness claim for uninspected data.")
    (HERE/"pools").mkdir()
    for pool in POOLS:
        write(HERE/"pools"/(pool+".json"),pool=pool,approved_ids=[],reviewed_ids=[],adjudicated_ids=[],
              pending_ids=[r["id"] for r in queue if r["pool"]==pool],frozen=False)
    write(HERE/"taxonomy.json",**vocabulary())


if __name__=="__main__":
    pilot(*baseline())
