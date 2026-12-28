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
from .data import (MARK,HERE,ARMS,BASE,ARTIFACT,read,save,require,digest,partition,encode,
                   directory,describe,verify,canonical)
from .train import torch,BertTokenizerFast,OwnedNetwork,ContextNetwork,BATCH
from .decompose import classify_errors,summary


def validate_arms(run):
    initial = None
    views = {}
    hashes = {}
    design = read(run/"design.json")
    for key,(aug,sup) in ARMS.items():
        folder = run/key
        cfg = read(folder/"manifest.json")
        logs = [json.loads(s) for s in (folder/"training.jsonl").read_text("utf8").splitlines()]
        require(len(logs)==5 and all(t["steps"]==122 for t in logs),"Incomplete run")
        conditions = {k:v for k,v in cfg.items() if k not in
                      ("arm","augmentation","presence","presence_weight","view_hashes")}
        conditions["permutations"] = [t["permutation"] for t in logs]
        if initial is None:
            initial = conditions
        require(initial==conditions,"A controlled variable changed")
        require(cfg["arm"]==key and (cfg["augmentation"],cfg["presence"])==(aug,sup),"Factor mismatch")
        require(cfg["presence_weight"]==(.4 if sup else 0.),"Wrong loss coefficient")
        require(cfg["view_hashes"]==[design["checks"][str(i if aug else 0)]["sha256"] for i in range(1,6)],
                "Unexpected training views")
        views[key] = cfg["view_hashes"]
        hashes[key] = digest(folder/ARTIFACT)
        require(hashes[key]==read(folder/"fingerprint.json")["sha256"],"Weights changed")
        with safe_open(folder/ARTIFACT,framework="pt") as f:
            meta = f.metadata()
        require(meta["arm"]==key and meta["designation"]==MARK and meta["production_eligible"]=="false",
                "Invalid checkpoint scope")
    require(views["A"]==views["C"]!=views["B"]==views["D"],"View pairing")
    return hashes,initial


def infer_one(out,text,e,offsets):
    # Postprocessing timing for the production-independent, fixed segment rule.
    n = len(e["ids"])-1
    starts = [1]+[i for i in range(2,n) if out["boundary"][i].argmax().item()==1]
    segments = [(offsets[i][0],offsets[j-1][1],i,j) for i,j in zip(starts,starts[1:]+[n])]
    spans = segmented(out["bio"][:len(text)].numpy(),text,segments)
    owned = attach(spans,segments,e,out["link"])
    classes = [(int(out["intent"][a:b].mean(0).argmax()),int(out["act"][a:b].mean(0).argmax()))
               for _,_,a,b in segments]
    return owned,classes,int(out["dialect"].argmax())


@torch.inference_mode()
def evaluate(run,key,rows,encoded,offsets,labels):
    cfg = BertConfig.from_pretrained(BASE,local_files_only=True)
    cls = ContextNetwork if ARMS[key][1] else OwnedNetwork
    model = cls(BertModel(cfg,add_pooling_layer=False),labels)
    load_model(model,run/key/ARTIFACT,strict=True)
    model.cuda().eval()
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
    return out,failures


def main(run):
    hashes,conditions = validate_arms(run)
    rows = partition("validation")
    require(describe(rows)==read(run/"design.json")["validation"],"Validation drift")
    labels = conditions["labels"]
    tok = BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    encoded = [encode(r,tok,labels) for r in rows]
    offsets = [tok(r["text"],return_offsets_mapping=True)["offset_mapping"] for r in rows]
    alignment = check(rows,encoded,tok)
    arms = {}
    evidence = {}
    for key in ARMS:
        arms[key],evidence[key] = evaluate(run,key,rows,encoded,offsets,labels)
        all_rows = arms[key]["slices"]["all"]
        print(MARK,key,all_rows["intent"],all_rows["decoders"]["segment"]["complete"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    save(run/"validation.json",arms=arms,weights=hashes,conditions=conditions,alignment=alignment,
         projection=describe(rows),primary="segment",selection_scope="validation only")
    with (run/"message_diagnostics.jsonl").open("x",encoding="utf8") as f:
        for key in ARMS:
            for message in evidence[key]:
                print(json.dumps(dict(arm=key,**message),ensure_ascii=False),file=f)


if __name__=="__main__":
    main(directory(sys.argv[1]))
