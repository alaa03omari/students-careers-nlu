"""Reload final experimental weights in a separate process. No checkpoint selection."""
import argparse
import json
import math
import re
import statistics
import time

from .train import Network, prepare, batch, write, BATCH, CHECKPOINT, torch
from .candidates import BASE, HERE, MARK, decode, sha
from .metrics import aggregate
from safetensors import safe_open
from safetensors.torch import load_model
from transformers import BertConfig, BertModel


def compare(row, logits, labels):
    n = len(row["ids"])-1
    boundary = logits["boundary"].argmax(-1).tolist()
    # CLS and SEP are excluded. Always start the first segment at the first content token.
    starts = [1] + [i for i in range(2,n) if boundary[i] == 1]
    predicted = list(zip(starts, starts[1:]+[n]))
    target = row["ranges"]
    result = dict(segments=({("segment",*p) for p in target}, {("segment",*p) for p in predicted}),
                  boundary=list(zip(row["boundary"][1:n], boundary[1:n])))
    for task in ("intent","act"):
        names = labels[task]

        def classify(a,b):
            return int(logits[task][a:b].mean(0).argmax())

        result[task] = list(zip(row[task], [classify(a,b) for a,b in target]))
        result[task+"_joint"] = ({(names[t], *p) for t,p in zip(row[task], target)},
                                 {(names[classify(a,b)], a,b) for a,b in predicted})
    result["dialect"] = [] if row["dialect"] == -100 else [(row["dialect"], int(logits["dialect"].argmax()))]
    pred = logits["bio"][:len(row["bio"])].argmax(-1).tolist()
    result["bio"] = list(zip(row["bio"], pred))
    result["slots"] = (decode(row["bio"]), decode(pred))
    return result


def slices(rows, items, labels, field):
    out = {}
    for key in sorted({r[field] for r in rows}):
        group = [item for r,item in zip(rows,items) if r[field] == key]
        metrics = aggregate(group, labels)
        out[key] = dict(messages=len(group), segments=metrics["intent"]["micro"]["support"],
                        intent_accuracy=metrics["intent"]["accuracy"], act_accuracy=metrics["act"]["accuracy"],
                        dialect_accuracy=metrics["dialect"]["accuracy"], slots=metrics["slots"]["micro"],
                        intent_joint=metrics["intent_joint"]["micro"], act_joint=metrics["act_joint"]["micro"])
    return out


def inputs(rows):
    full = batch(rows)
    return {key:full[key] for key in ("ids","pos","distance","chars")}


@torch.inference_mode()
def evaluate(name):
    if not re.fullmatch(r"experimental_weakly_supervised_not_approved_\d{8}T\d{6}Z", name):
        raise ValueError("Specify the experiment directory name only")
    run = HERE / "runs" / name
    manifest = json.loads((run/"manifest.json").read_text("utf8"))
    checkpoint = run/CHECKPOINT
    data, stats, labels, encoded = prepare()
    with safe_open(checkpoint, framework="pt") as f:
        meta = f.metadata()
    if (meta["designation"] != MARK or meta["production_eligible"] != "false"
            or manifest["designation"] != MARK or manifest["production_eligible"] is not False
            or manifest["stats"] != stats or labels != manifest["labels"] or json.loads(meta["labels"]) != labels
            or any(sha((BASE/k).read_bytes()) != v for k,v in manifest["base_files"].items())):
        raise ValueError("Experiment artifacts or inputs changed")
    config = BertConfig.from_pretrained(BASE, local_files_only=True)
    net = Network(BertModel(config, add_pooling_layer=False), labels)
    load_model(net, checkpoint, strict=True)
    net.cuda().eval()
    valid = encoded["validation"]
    items = []
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(5):
            net(inputs(valid[:BATCH]))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0,len(valid),BATCH):
            rows = valid[i:i+BATCH]
            outputs = {k:v.float().cpu() for k,v in net(inputs(rows)).items()}
            for j,row in enumerate(rows):
                items.append(compare(row, {k:v[j] for k,v in outputs.items()}, labels))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        for r in valid[:10]:
            net(inputs([r]))
        times = []
        for r in valid:
            x = inputs([r])
            torch.cuda.synchronize()
            t = time.perf_counter()
            net(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-t)*1000)
    runtime = dict(batch=BATCH, validation_with_decoding_s=elapsed, single_forward_measurements=len(times),
                   single_forward_median_ms=statistics.median(times), single_forward_mean_ms=statistics.mean(times),
                   single_forward_p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    result = aggregate(items, labels)
    write(run/"validation.json", scope="Weak label agreement only. No quality claim.", checkpoint_sha256=sha(checkpoint.read_bytes()),
          metrics=result, runtime=runtime, by_dialect=slices(data["validation"],items,labels,"dialect"),
          by_orthography=slices(data["validation"],items,labels,"orthography"))
    print(MARK, runtime)
    for key,m in result.items():
        print(key, m["micro"], m["macro_supported"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("run")
    evaluate(parser.parse_args().run)
