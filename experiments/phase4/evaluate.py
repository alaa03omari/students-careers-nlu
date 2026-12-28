"""Validation pass first. Only evaluate challenge with the same locked models and rules."""
import argparse
import time
import statistics
import math
import json
from experiments.marbert_weak.evaluate import inputs as tensors
from experiments.backbone_audit.alignment import check
from experiments.phase3.dataset import describe
from .common import (HERE,P3,MARK,partition,verify,directory,read,save,require,digest,canonical,encode)
from .train import torch,BATCH
from .models import ARMS,network,cleanup,identities
from .scoring import one,summarize


def locks(run):
    paths = ["common.py","train.py","models.py","augment.py","jordanian.txt","specialist.py","context.py",
             "protocol.md","decoding.py","scoring.py","evaluate.py","probes.py","prior.json"]
    return dict(weights=identities(run),code={name:digest(HERE/name) for name in paths})


def challenge(run):
    saved = read(run/"validation.json")
    require(saved["lock"]==locks(run),"Model or scoring rules changed")
    rows = [json.loads(s) for s in (P3/"challenge.jsonl").read_text("utf8").splitlines()]
    require(all(r["source"]=="internal_authored_challenge" and r["designation"]==MARK for r in rows)
            and describe(rows)==read(P3/"manifest.json")["stats"]["challenge"],"Unexpected challenge")
    return rows


@torch.inference_mode()
def measure(run,key,rows,seen,latency):
    net,labels,tok = network(run,"C" if key=="D" else key)
    specialist = network(run,"D")[0] if key=="D" else None
    enc = [encode(r,tok,labels) for r in rows]
    alignment = check(rows,enc,tok)
    offsets = [tok(r["text"],return_offsets_mapping=True)["offset_mapping"] for r in rows]

    def predict(x):
        out = net(x)
        if specialist is not None:
            out["dialect"] = specialist(x["ids"])
        return out

    items,times = [],[]
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for _ in range(5):
            predict(tensors(enc[:BATCH]))
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(0,len(rows),BATCH):
            part = enc[i:i+BATCH]
            out = {k:v.float().cpu() for k,v in predict(tensors(part)).items()}
            for j,e in enumerate(part):
                p = {k:v[j] for k,v in out.items()}
                items.append(one(rows[i+j],e,p,offsets[i+j],labels))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        if latency:
            for r in enc[:8]:
                predict(tensors([r]))
            for n in range(64):
                x = tensors([enc[n*len(enc)//64]])
                torch.cuda.synchronize()
                t = time.perf_counter()
                predict(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
    runtime = dict(batch=BATCH,all_decoders_elapsed_s=elapsed,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if times:
        runtime.update(single_median_ms=statistics.median(times),single_mean_ms=statistics.mean(times),
                       single_p95_ms=sorted(times)[math.ceil(.95*len(times))-1],observations=len(times))
    results = summarize(rows,items,labels,seen)
    results.update(runtime=runtime,alignment=alignment)
    return results


def main(run,split):
    verify()
    lock = locks(run)
    train = partition("train")
    seen = {(s["name"],canonical(s["value"])) for r in train for s in r["slots"]}
    rows = partition("validation") if split=="validation" else challenge(run)
    results = {}
    for k in ARMS:
        output = measure(run,k,rows,seen,split=="validation")
        if k in ("P1","P2","P3"):
            # Compare only the same partition's aggregate output to its previous replay.
            ref = read(P3/"agreement.json")["arms"][{"P1":"marbert","P2":"arabert","P3":"phase3"}[k]][split]
            require(ref["original_metrics"]==output["metrics"],"Previous reference did not replay")
            base = ref["slices"]["all"]["counts"]
            actual = output["slices"]["all"]["decoders"]["constrained"]["counts"]
            require((actual["slot_tp"],actual["owned_tp"],actual["full"])==
                    (base["constrained_tp"],base["constrained_owner_tp"],base["message_exact"]),"Scoring mismatch")
        results[k] = output
        print(MARK,split,k,output["slices"]["all"]["intent"],output["slices"].get("dialect/jordanian",{}).get("dialect"),
              output["slices"]["all"]["decoders"]["segment"]["complete"],flush=True)
        cleanup()
    verify()
    save(run/(split+".json"),lock=lock,scope="Weak agreement only",split=split,arms=results,
         exact_reference_replay=True,projection=describe(rows))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("split",choices=("validation","challenge"))
    args = p.parse_args()
    main(directory(args.name),args.split)
