"""Frozen MARBERT probes. Never mix partitions or persist changed examples."""
import argparse
from collections import Counter, defaultdict
import re
import unicodedata

from experiments.marbert_weak.train import torch, Network, BertModel, BATCH, write
from experiments.marbert_weak.evaluate import inputs as tensors
from experiments.marbert_weak.candidates import encode
from transformers import BertConfig
from safetensors.torch import load_model
from .common import BASE, REFERENCE, ARTIFACT, MARK, PREFIX, HERE, require, inputs, tokenize, verify, read


def task_slots(r,s):
    return sorted([x for x in r["slots"] if s["start"]<=x["start"]<s["end"]],key=lambda x:x["start"])


def signature(r,s):
    return tuple(x["name"] for x in task_slots(r,s))


def substitution(r,s,pool):
    # Change only values inside the target segment using a validation-only, same-type cyclic list.
    # Keep punctuation, intent cues and adjacent context. Re-encode before measuring.
    text = r["text"]
    delta = 0
    for slot in reversed(task_slots(r,s)):
        values = pool[slot["name"]]
        value = values[(values.index(slot["value"])+1)%len(values)]
        delta += len(value) - len(slot["value"])
        text = text[:slot["start"]]+value+text[slot["end"]:]
    if text == r["text"]:
        return None
    segments = []
    for seg in r["segments"]:
        shift = delta if seg["start"] >= s["end"] else 0
        segments.append(dict(seg,start=seg["start"]+shift,end=seg["end"]+(delta if seg is s else shift)))
    return dict(r,text=text,slots=[],segments=segments)


def predict(net, examples):
    result = []
    for i in range(0,len(examples),BATCH):
        part = examples[i:i+BATCH]
        logits = net(tensors(part))["intent"].float().cpu()
        result.extend([[int(logits[j,a:b].mean(0).argmax()) for a,b in e["ranges"]] for j,e in enumerate(part)])
    return result


@torch.inference_mode()
def main(name):
    require(re.fullmatch(PREFIX+r"\d{8}T\d{6}Z",name), "Invalid name")
    run = HERE/"runs"/name
    audit = read(run/"audit.json")
    data,labels,_ = inputs()
    tok,encoded = tokenize(BASE,data,labels)
    config = BertConfig.from_pretrained(BASE,local_files_only=True)
    net = Network(BertModel(config,add_pooling_layer=False),labels)
    load_model(net,REFERENCE/ARTIFACT,strict=True)
    net.cuda().eval()
    pool = defaultdict(set)
    for r in data["validation"]:
        if r["orthography"]=="arabizi":
            for s in r["slots"]:
                pool[s["name"]].add(s["value"])
    pool = {k:sorted(v) for k,v in pool.items()}
    result,known,changes,targets = {},set(),[],[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for split in ("train","validation"):
            counts,gaps = Counter(),Counter()
            predictions = predict(net,encoded[split])
            for r,e,preds in zip(data[split],encoded[split],predictions,strict=True):
                gaps.update(unicodedata.category(ch) for ch,d in zip(r["text"],e["distance"],strict=True)
                            if d == 0 and not ch.isspace())
                if r["orthography"] != "arabizi":
                    continue
                for j,(s,pred,ref) in enumerate(zip(r["segments"],preds,e["intent"],strict=True)):
                    if s["intent"]=="no_task":
                        continue
                    counts["tasks"] += 1
                    counts["matches"] += int(pred==ref)
                    key = (s["intent"],signature(r,s))
                    if split=="train":
                        known.add(key)
                    else:
                        group = "seen" if key in known else "unseen"
                        counts[group] += 1
                        counts[group+"_matches"] += int(pred==ref)
                        new = substitution(r,s,pool)
                        if new:
                            changes.append(encode(new,tok,labels))
                            targets.append((j,pred,ref))
            result[split] = dict(counts,nonspace_gap_categories=gaps)
        require(result["validation"]["matches"]==audit["marbert"]["arabizi"]["task"]["matches"],"Replay discrepancy")
        counts = Counter()
        for (j,pred,ref),p in zip(targets,predict(net,changes),strict=True):
            counts["total"] += 1
            counts["changed"] += int(p[j]!=pred)
            counts["before"] += int(pred==ref)
            counts["after"] += int(p[j]==ref)
            counts["gained"] += int(p[j]==ref!=pred)
            counts["lost"] += int(pred==ref!=p[j])
    verify()
    write(run/"probe.json",scope="Exploratory, validation-only substitution; no selection.", **result,
          same_type_substitution=counts)
    print(MARK,result,counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("name")
    main(parser.parse_args().name)
