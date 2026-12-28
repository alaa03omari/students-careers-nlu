"""Fixed-epoch, paired weak-label agreement. Same evaluation code for each arm."""
import argparse
from collections import Counter,defaultdict
import gc
import re

from experiments.marbert_weak.evaluate import compare,inputs as tensors,aggregate
from experiments.marbert_weak.metrics import score
from experiments.backbone_audit.alignment import owner_keys,check
from experiments.backbone_audit.common import require, read
from transformers import BertConfig
from safetensors import safe_open
from safetensors.torch import load_model

from .train import OwnedNetwork, Network, link_score, BATCH, torch, BertModel, prepare, write
from .dataset import (HERE, MARK, PREV, REFERENCE, BASE, ARABERT, ARTIFACT, digest, verify, build, script)
from .decode import variants


def attach(spans,segments,e,evidence):
    linked = set()
    for name,a,b in spans:
        owners = [(x,y,i,j) for x,y,i,j in segments if x<=a<b<=y]
        owner = "unresolved"
        if len(owners)==1:
            x,y,i,j = owners[0]
            owner = (x,y)
            if evidence is not None:
                lo,hi = e["pos"][a], e["pos"][b-1]+1
                if float(link_score(evidence,lo,hi,i,j))<=0:
                    owner = None
        linked.add((name,a,b,owner))
    return linked


def segment_coords(spans,offsets):
    return [(offsets[i][0],offsets[j-1][1],i,j) for _,i,j in spans]


def tally(result,key,pair):
    truth,guess = pair
    result[key+"_ref"] += len(truth)
    result[key+"_pred"] += len(guess)
    result[key+"_tp"] += len(truth & guess)


def record(r,e,p,item,offsets,labels):
    c = Counter(messages=1,segments=len(e["ranges"]),characters=len(r["text"]))
    for key in ("intent","act","dialect"):
        c[key+"_ref"] += len(item[key])
        c[key+"_tp"] += sum(a==b for a,b in item[key])
    for a,b in item["intent"]:
        if labels["intent"][a]!="no_task":
            c["task_ref"] += 1
            c["task_tp"] += int(a==b)
    for key in ("intent_joint","act_joint","segments"):
        tally(c,key,item[key])
        c[key+"_exact"] += int(item[key][0]==item[key][1])
    c["split_excess"] = max(0,len(item["segments"][1])-len(item["segments"][0]))
    c["split_deficit"] = max(0,len(item["segments"][0])-len(item["segments"][1]))
    predictions,bad,invalid = variants(p["bio"][:len(r["text"])].numpy(),r["text"])
    c.update(raw_invalid=bad,constrained_invalid=invalid)
    require(predictions["repaired"]==item["slots"][1],"Repair mismatch")
    segments = segment_coords(item["segments"][1],offsets)
    true_segments = segment_coords(item["segments"][0],offsets)
    gold = owner_keys(r)
    oracle = attach(item["slots"][0],true_segments,e,p.get("link"))
    tally(c,"oracle_owner",(gold,oracle))
    tally(c,"oracle_null",({s for s in gold if s[-1] is None},{s for s in oracle if s[-1] is None}))
    for name,spans in predictions.items():
        tally(c,name,(item["slots"][0],spans))
        linked = attach(spans,segments,e,p.get("link"))
        tally(c,name+"_owner",(gold,linked))
        c[name+"_edge_space"] += sum(r["text"][a:b].strip()!=r["text"][a:b] for _,a,b in spans)
        if name=="constrained":
            tally(c,"containment",(gold,attach(spans,segments,e,None)))
            tally(c,"null",({s for s in gold if s[-1] is None},{s for s in linked if s[-1] is None}))
            c["unresolved"] += sum(s[-1]=="unresolved" for s in linked)
            c["wrong_owner_given_exact"] += len(spans & item["slots"][0])-len(linked & gold)
            c["all_links_exact"] += int(linked==gold)
            c["message_exact"] += int(linked==gold and item["intent_joint"][0]==item["intent_joint"][1])
            c["other_type"] += sum(any(a==x and b==y and n!=m for m,x,y in item["slots"][0]) for n,a,b in spans)
            c["boundary_overlap"] += sum(any(n==m and x<b and a<y and (a,b)!=(x,y)
                                            for m,x,y in item["slots"][0]) and (n,a,b) not in item["slots"][0]
                                          for n,a,b in spans)
    return c


def groups(r):
    yield "all"
    yield "dialect/"+r["dialect"]
    yield "style/"+r["orthography"]
    yield "script/"+script(r["text"])
    if len(r["text"])>=120:
        yield "long"
    if len(r["segments"])>1:
        yield "multi_segment"
    tasks = [s["intent"] for s in r["segments"] if s["intent"]!="no_task"]
    if len(set(tasks))>1:
        yield "multi_intent"
    if len(tasks)>len(set(tasks)):
        yield "repeated_intent"
    if any(s["segment_id"] is None for s in r["slots"]):
        yield "nullable"


def summarize(c):
    result = {}
    for key in ("intent","act","dialect","task"):
        result[key] = c[key+"_tp"]/c[key+"_ref"] if c[key+"_ref"] else None
    for key in ("segments","intent_joint","act_joint","raw","repaired","constrained","raw_owner",
                "repaired_owner","constrained_owner","containment","null","oracle_owner","oracle_null"):
        result[key] = score(c[key+"_tp"],c[key+"_pred"],c[key+"_ref"])
    return dict(counts=c,metrics=result)


@torch.inference_mode()
def measure(data,base,folder,phase3):
    manifest = read(folder/"manifest.json")
    labels = manifest["labels"]
    tok,encoded = prepare(base,data,labels)
    checkpoint = folder/ARTIFACT
    with safe_open(checkpoint,framework="pt") as stream:
        meta = stream.metadata()
    require(meta["designation"]==MARK and meta["production_eligible"]=="false" and meta["epoch"]=="5",
            "Unexpected model")
    config = BertConfig.from_pretrained(base,local_files_only=True)
    net = (OwnedNetwork if phase3 else Network)(BertModel(config,add_pooling_layer=False),labels)
    load_model(net,checkpoint,strict=True)
    net.cuda().eval()
    result = dict(checkpoint_sha256=digest(checkpoint))
    for split in ("validation","challenge"):
        rows = data[split]
        enc = encoded[split]
        alignment = check(rows,enc,tok)
        total = defaultdict(Counter)
        items = []
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for _ in range(5):
                net(tensors(enc[:BATCH]))
            for i in range(0,len(rows),BATCH):
                chunk = enc[i:i+BATCH]
                outputs = {k:v.float().cpu() for k,v in net(tensors(chunk)).items()}
                for j,e in enumerate(chunk):
                    r = rows[i+j]
                    logits = {k:v[j] for k,v in outputs.items()}
                    item = compare(e,logits,labels)
                    items.append(item)
                    offsets = tok(r["text"],return_offsets_mapping=True)["offset_mapping"]
                    c = record(r,e,logits,item,offsets,labels)
                    for group in groups(r):
                        total[group].update(c)
        result[split] = dict(alignment=alignment,original_metrics=aggregate(items,labels),
                             slices={k:summarize(v) for k,v in total.items()})
        print(MARK,folder.name,split,total["all"],flush=True)
    return result


def main(name):
    require(re.fullmatch(r"experimental_weakly_supervised_not_approved_\d{8}T\d{6}Z",name),"Bad run name")
    run = HERE/"runs"/name
    require(run.resolve().parent==(HERE/"runs").resolve(),"Bad output path")
    manifest = read(run/"manifest.json")
    data,stats = build(manifest["stats"]["diagnostic"])
    require(manifest["stats"]==stats and all(digest(HERE/n)==h for n,h in manifest["sources"].items()),
            "Training inputs changed")
    previous = read(PREV/"audit.json")
    arms = {}
    for key,base,folder in (("marbert",BASE,REFERENCE),("arabert",ARABERT,PREV),("phase3",BASE,run)):
        arms[key] = measure(data,base,folder,key=="phase3")
        if key in previous:
            require(previous[key]["metrics"]==arms[key]["validation"]["original_metrics"],"Replay mismatch")
        gc.collect()
        torch.cuda.empty_cache()
    verify()
    write(run/"agreement.json",scope="Generated proposals only. No human accuracy estimate.",
          baseline_replay_exact=True,original_inputs_unchanged=True,arms=arms,
          code={p.name:digest(p) for p in HERE.glob("*.py")})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("name")
    main(parser.parse_args().name)
