"""Replay both final checkpoints sequentially. Save only aggregate weak agreement."""
import argparse
import gc
import re
import time
from collections import Counter

from experiments.marbert_weak.train import torch, Network, write, BATCH
from experiments.marbert_weak.evaluate import compare, slices, inputs as tensors
from experiments.marbert_weak.metrics import aggregate, score
from safetensors import safe_open
from safetensors.torch import load_model
from transformers import BertModel, BertConfig

from .common import (MARK, HERE, PREFIX, REFERENCE, ARABERT, BASE, ARTIFACT, digest, require, verify,
                     inputs, read, tokenize)
from .alignment import check, predicted_links
from .diagnostics import arabizi, coverage


@torch.inference_mode()
def evaluate(base, run, data, labels, tok, encoded):
    checkpt = run/ARTIFACT
    with safe_open(checkpt,framework="pt") as f:
        meta = f.metadata()
    require(meta["designation"] == MARK and meta["production_eligible"]=="false" and
            meta["source"] == read(run/"manifest.json")["model"] and meta["epoch"]=="5", "Checkpoint mismatch")
    config = BertConfig.from_pretrained(base, local_files_only=True)
    net = Network(BertModel(config,add_pooling_layer=False),labels)
    load_model(net,checkpt,strict=True)
    net.cuda().eval()
    rows = data["validation"]
    valid = encoded["validation"]
    items,raw = [],[]
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(5):
            net(tensors(valid[:BATCH]))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0,len(valid),BATCH):
            part = valid[i:i+BATCH]
            outputs = {k:v.float().cpu() for k,v in net(tensors(part)).items()}
            for j,row in enumerate(part):
                items.append(compare(row,{k:v[j] for k,v in outputs.items()},labels))
                raw.append(outputs["bio"][j,:len(row["bio"])].argmax(-1).tolist())
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated()/2**20
        probe = arabizi(net,data,encoded,tok,items,labels)
    counts = Counter()
    for r,e,item,tags in zip(rows,valid,items,raw,strict=True):
        offsets = tok(r["text"],return_offsets_mapping=True)["offset_mapping"]
        counts.update(predicted_links(r,e,item,tags,offsets))
    links = dict(counts, **score(counts["matched"],counts["proposed"],counts["reference"]))
    result = dict(metrics=aggregate(items,labels),by_dialect=slices(rows,items,labels,"dialect"),
                  by_orthography=slices(rows,items,labels,"orthography"),arabizi=probe, derived_links=links,
                  checkpoint_sha256=digest(checkpt), batch_audit_s=elapsed, peak_allocated_mib=peak)
    if base == BASE:
        original = read(REFERENCE/"validation.json")
        for k in ("metrics","by_orthography","by_dialect","checkpoint_sha256"):
            require(result[k] == original[k], "Failed frozen MARBERT replay: "+k)
    return result,items


def paired(rows,mar,ara,labels):
    counters = {k:Counter() for k in ("all","tasks","arabizi","arabizi_tasks")}
    for r,m,a in zip(rows,mar,ara,strict=True):
        for (g,p),(h,q) in zip(m["intent"],a["intent"],strict=True):
            require(g == h, "Intent references disagree")
            name = "both" if p==q==g else "marbert_only" if p==g else "arabert_only" if q==g else "neither"
            counters["all"][name] += 1
            task = labels["intent"][g] != "no_task"
            if task:
                counters["tasks"][name] += 1
            if r["orthography"] == "arabizi":
                counters["arabizi"][name] += 1
                if task:
                    counters["arabizi_tasks"][name] += 1
    return counters


def main(name):
    require(re.fullmatch(PREFIX+r"\d{8}T\d{6}Z",name), "Expected an isolated run name")
    run = HERE/"runs"/name
    require(run.resolve().parent == (HERE/"runs").resolve(), "Unexpected path")
    data,labels,ref = inputs()
    other = read(run/"manifest.json")
    require(other["input_lock_sha256"] == digest(HERE/"inputs.json") and other["labels"] == labels and
            other["projection_sha256"] == {k:v["projection_sha256"] for k,v in ref["stats"].items()},
            "Inputs differ")
    results,items = {},{}
    for key,base,folder in [("marbert",BASE,REFERENCE),("arabert",ARABERT,run)]:
        tok,encoded = tokenize(base,data,labels)
        alignment = {s:check(data[s],encoded[s],tok) for s in data}
        print(MARK,key,alignment,flush=True)
        if key == "marbert":
            previous = encoded
        else:
            for s in data:
                for e,f in zip(previous[s],encoded[s],strict=True):
                    require(all(e[k] == f[k] for k in ("intent","act","dialect","bio","chars")),
                            "Reference targets differ")
        result,items[key] = evaluate(base,folder,data,labels,tok,encoded)
        result.update(alignment=alignment, coverage=coverage(data,encoded,tok))
        results[key] = result
        print(MARK,key,result["derived_links"],result["arabizi"]["task"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    verify()
    write(run/"audit.json",scope="Weak-label agreement only. No human accuracy or deployment inference.",
          marbert_replay_exact=True, original_inputs_unchanged=True,
          paired_intent=paired(data["validation"],items["marbert"],items["arabert"],labels),
          code_sha256={p.name:digest(p) for p in HERE.glob("*.py")}, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("name")
    main(parser.parse_args().name)
