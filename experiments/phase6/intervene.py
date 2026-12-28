"""Two separate post-freeze decoder contrasts, using only C outputs."""
from datetime import datetime,timezone
import time
import numpy as np
import torch
from transformers import BertTokenizerFast
from experiments.phase5.data import encode
from experiments.phase3.evaluate import attach
from experiments.phase4.decoding import segmented,STARTS
from .tables import *

VARIANTS={"P":"C","F":"C"}


def support(rows):
    counts=defaultdict(Counter)
    for r in rows:
        for seg in r["segments"]:
            counts[seg["intent"]].update(s["name"] for s in r["slots"]
                if seg["start"]<=s["start"]<s["end"]<=seg["end"])
    return counts


def filter_pairs(links,pred,pairs):
    return {s for s in links if any(a<=s[1]<s[2]<=b and pairs.get(n,{}).get(s[0],0)
                                  for a,b,n in pred)}


def decode(mode,text,e,offsets,pred,emission,link,pairs):
    require(mode in ("C","P","F"),"No combined treatment")
    begin={a:i for i,(a,b) in enumerate(offsets) if a<b}
    end={b:i+1 for i,(a,b) in enumerate(offsets) if a<b}
    segments=[(a,b,begin[a],end[b]) for a,b,n in pred]
    if mode=="P":
        emission=emission.astype(np.float64)
        emission[:,STARTS]-=1.5
    spans=segmented(emission,text,segments)
    linked=attach(spans,segments,e,link)
    return filter_pairs(linked,pred,pairs) if mode=="F" else linked


def main():
    study=read(HERE/"diagnosis.json")
    require(digest(HERE/"ERRORS.md")==study["errors"],"Diagnosis drift")
    for a in ARMS:
        for s in SEEDS:
            require(digest(cell(s,a)/"analysis.json")==study["sources"][f"{a}-{s}"],"Changed baseline")
    train=project()
    require(signatures(train)==read(HERE/"overlap.json")["replay"]["0"]["sha256"],"Changed training")
    pairs=support(train)
    save(HERE/"intervention_lock.json",created=datetime.now(timezone.utc).isoformat(),
         prescription=digest(HERE/"interventions.md"),baseline=digest(HERE/"diagnosis.json"),
         script=digest(Path(__file__)),train_pairs=pairs,parents=VARIANTS)
    tok=BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    labels=read(REF/"manifest.json")["conditions"]["labels"]
    rows=partition("validation")
    enc=[encode(r,tok,labels) for r in rows]
    offsets=[tok(r["text"],return_offsets_mapping=True)["offset_mapping"] for r in rows]
    timings={}
    for seed in SEEDS:
        path=cell(seed,"C")
        result=read(path/"result.json")
        require(digest(path/"emissions.npz")==result["emissions"],"Logits changed")
        times=defaultdict(list)
        with np.load(path/"emissions.npz",allow_pickle=False) as cache:
            for i,(r,p) in enumerate(zip(rows,result["rows"],strict=True)):
                logits=cache[f"bio{i}"]
                link=torch.from_numpy(cache[f"link{i}"])
                modes="CPF"
                j=i%3
                for mode in modes[j:]+modes[:j]:
                    start=time.perf_counter()
                    out=decode(mode,r["text"],enc[i],offsets[i],p["pred"],logits,link,pairs)
                    times[mode].append((time.perf_counter()-start)*1000)
                    if mode=="C":
                        require(out==unpack(p["bio"]["segment"]),"Replay mismatch")
                    else:
                        p["bio"][mode]=sorted(out,key=str)
        timings[str(seed)]={k:median(v) for k,v in times.items()}
        for mode in VARIANTS:
            stats=aggregate(rows,result["rows"],mode,result["context"],labels["intent"])
            save(path/(mode+".json"),arm=mode,parent="C",seed=seed,source=digest(path/"result.json"),
                 links=[p["bio"][mode] for p in result["rows"]],**stats)
            print(seed,mode,stats["taxonomy"]["complete"],flush=True)
    save(HERE/"decode_timings.json",median_cpu_ms=timings,messages=len(rows))
    desc,tests=render(VARIANTS)
    print({k:t["checks"] for k,t in tests.items()})


if __name__=="__main__":
    main()
