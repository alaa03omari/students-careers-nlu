"""Blind to all earlier challenge files. One fixed decoder-only comparison on validation."""
import gc
import sys
import time
import json
import statistics
import math
from safetensors.torch import load_model
from safetensors import safe_open
from transformers import BertConfig,BertModel
from experiments.marbert_weak.evaluate import inputs as tensors
from experiments.backbone_audit.alignment import check
from experiments.phase4.scoring import one,summarize
from experiments.phase4.decoding import segmented
from experiments.phase3.evaluate import attach
from experiments.phase5.data import encode
from experiments.phase5.train import torch,BertTokenizerFast,OwnedNetwork,ContextNetwork,BATCH
from experiments.phase5.decompose import classify_errors,summary
from experiments.phase5.evaluate import infer_one
from .common import *
import numpy as np


def fragments(rows,tok,labels):
    """Paired context diagnostic only. Original character coordinates retained through base."""
    parts=[]
    for i,r in enumerate(rows):
        if len(set(s["intent"] for s in r["segments"])-{"no_task"})<2:
            continue
        for j,s in enumerate(r["segments"]):
            a,b=s["start"],s["end"]
            slots=[dict(t,start=t["start"]-a,end=t["end"]-a) for t in r["slots"]
                   if a<=t["start"]<t["end"]<=b]
            sub=dict(r,text=r["text"][a:b],segments=[dict(s,start=0,end=b-a)],slots=slots)
            parts.append((i,j,a,sub["text"],encode(sub,tok,labels)))
    return parts


@torch.inference_mode()
def context_probe(model,parts,rows,encoded,cache,labels):
    pairs=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for start in range(0,len(parts),BATCH):
            chunk=parts[start:start+BATCH]
            outputs=model(tensors([p[4] for p in chunk]))
            intents=outputs["intent"].float().cpu()
            emissions=outputs["bio"].float().cpu().numpy()
            for z,(i,j,base,text,e) in enumerate(chunk):
                u,v=e["ranges"][0]
                x,y=encoded[i]["ranges"][j]
                label=labels["intent"][int(intents[z,u:v].mean(0).argmax())]
                def spans(values):
                    decoded=segmented(values,text,[(0,len(text),u,v)])
                    return sorted((n,a+base,b+base) for n,a,b in decoded)
                pairs.append(dict(id=rows[i]["id"],index=j,isolated_intent=label,
                                  isolated_spans=spans(emissions[z,:len(text)]),
                                  full_spans=spans(cache[f"bio{i}"][base:base+len(text)]),
                                  same_tokens=encoded[i]["ids"][x:y]==e["ids"][u:v]))
    return pairs


def verify_cell(seed,key):
    folder = weights(seed,key)
    cfg = read(folder/"manifest.json")
    trace = logs(seed,key)
    require(len(trace)==5 and all(r["steps"]==122 for r in trace),"Incomplete arm")
    expected = read(REF/key/"manifest.json")
    if seed!=42:
        expected.update(seed=seed,common_init_sha256=read(weights(seed,"A")/"manifest.json")["common_init_sha256"],
                        train_script_sha256=digest(HERE/"train.py"))
    require(cfg==expected,"Configuration drift")
    require([r["permutation"] for r in trace]==[r["permutation"] for r in logs(seed,"A")],"Permutation mismatch")
    h = digest(folder/ARTIFACT)
    require(h==read(folder/"fingerprint.json")["sha256"],"Unsealed checkpoint")
    with safe_open(folder/ARTIFACT,framework="pt") as f:
        meta=f.metadata()
        require((meta["arm"],meta["designation"],meta["production_eligible"])==(key,MARK,"false"),"Scope")
    return cfg,trace,h


def snapshot(row,item,offsets,labels):
    def convert(spans):
        return sorted((offsets[a][0],offsets[b-1][1],name) for name,a,b in spans)
    return dict(id=row["id"],pred=convert(item["intent_joint"][1]),
                given=[labels["intent"][b] for a,b in item["intent"]],
                dialect=[labels["dialect"][b] for a,b in item["dialect"]],
                bio={mode:sorted(values,key=str) for mode,values in item["decoded"].items()},
                oracle=sorted(item["oracle"],key=str),
                boundary_counts=[sum(a==b==1 for a,b in item["boundary"]),
                                 sum(b==1 for a,b in item["boundary"]),sum(a==1 for a,b in item["boundary"])],
                invalid=item["invalid"])


@torch.inference_mode()
def evaluate(run,key,output,rows,encoded,offsets,labels,parts):
    cfg = BertConfig.from_pretrained(BASE,local_files_only=True)
    cls = ContextNetwork if key=="C" else OwnedNetwork
    model = cls(BertModel(cfg,add_pooling_layer=False),labels)
    load_model(model,run/key/ARTIFACT,strict=True)
    model.cuda().eval()
    cache = {}
    snapshots = []
    items,failures,ms,total_ms = [],[],[],[]
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(5):
            model(tensors(encoded[:BATCH]))
        for i in range(0,len(rows),BATCH):
            part = encoded[i:i+BATCH]
            result = {k:v.float().cpu() for k,v in model(tensors(part)).items() if k!="presence"}
            for j,e in enumerate(part):
                idx = i+j
                logits = {k:v[j] for k,v in result.items()}
                item = one(rows[idx],e,logits,offsets[idx],labels)
                # Omit the optional gate entirely, including in the auxiliary-head arms.
                item["decoded"].pop("gated")
                snapshots.append(snapshot(rows[idx],item,offsets[idx],labels))
                cache[f"bio{idx}"] = logits["bio"][:len(rows[idx]["text"])].numpy()
                cache[f"link{idx}"] = logits["link"][:len(e["ids"])].numpy()
                items.append(item)
                failures.append(classify_errors(rows[idx],item,offsets[idx],labels["intent"]))
        for e in encoded[:8]:
            model(tensors([e]))
        for i in range(64):
            j = i*len(rows)//64
            x = tensors([encoded[j]])
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = model(x)
            torch.cuda.synchronize()
            ms.append(1000*(time.perf_counter()-t))
            logits = {k:v[0].float().cpu() for k,v in result.items() if k!="presence"}
            infer_one(logits,rows[j]["text"],encoded[j],offsets[j])
            total_ms.append(1000*(time.perf_counter()-t))
    runtime = dict(batch=BATCH,n=len(ms),forward_ms=ms,median_ms=statistics.median(ms),mean_ms=statistics.mean(ms),
                   p95_ms=sorted(ms)[math.ceil(.95*len(ms))-1],median_with_decoding_ms=statistics.median(total_ms),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    out = summarize(rows,items,labels,set())
    out.update(failure=summary(failures),runtime=runtime)
    for group,d in out["failure"].items():
        require(d["first_failure"].get("pass",0)==out["slices"][group]["decoders"]["segment"]["counts"]["full"],
                "Message accounting drift")
    np.savez_compressed(output/"emissions.npz",designation=MARK,**cache)
    return out,snapshots,context_probe(model,parts,rows,encoded,cache,labels)



def main():
    reference = read(REF/"validation.json")
    labels=reference["conditions"]["labels"]
    rows=partition("validation")
    require(describe(rows)==reference["projection"],"Wrong evaluation set")
    tok=BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    encoded=[encode(r,tok,labels) for r in rows]
    offsets=[tok(r["text"],return_offsets_mapping=True)["offset_mapping"] for r in rows]
    require(check(rows,encoded,tok)==reference["alignment"],"Alignment drift")
    parts=fragments(rows,tok,labels)
    init=set()
    for i,seed in enumerate(SEEDS):
        for key in ARMS[i%3:]+ARMS[:i%3]:
            cfg,trace,h=verify_cell(seed,key)
            init.add(cfg["common_init_sha256"])
            output=HERE/"cache"/str(seed)/key
            if (output/"result.json").exists():
                prior=read(output/"result.json")
                require(prior["sha256"]==h and prior["script"]==digest(Path(__file__)) and
                        prior["emissions"]==digest(output/"emissions.npz"),"Incompatible existing cache")
                continue
            output.mkdir(exist_ok=True,parents=True)
            metrics,snap,context=evaluate(weights(seed,key).parent,key,output,rows,encoded,offsets,labels,parts)
            if seed==42:
                for name in ("slices","metrics","slot_types","failure","arabizi"):
                    require(metrics[name]==reference["arms"][key][name],"Phase 5 mismatch "+name)
            metrics.pop("examples")
            save(output/"result.json",sha256=h,seed=seed,arm=key,training=trace,config=cfg,
                 score=metrics,rows=snap,context=context,emissions=digest(output/"emissions.npz"),script=digest(Path(__file__)))
            print(MARK,seed,key,metrics["failure"]["multi_intent"]["first_failure"],flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    require(len(init)==len(SEEDS),"Unexpected repeated initialization")


if __name__=="__main__":
    main()
