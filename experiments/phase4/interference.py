"""Training-only gradient cosines. No optimizer, dropout, validation examples or parameter updates."""
import random
import statistics
import sys
from .common import partition,directory,save
from .models import network,cleanup
from .train import torch,F,batch,features,class_weights,losses


def analyze(net,labels,tok,data):
    net.requires_grad_(False)
    block = net.bert.encoder.layer[-1]
    block.requires_grad_(True)
    params = list(block.parameters())
    rows = [features(r,tok,labels) for r in data]
    weights = class_weights(rows,labels)
    def grad(batchrows,dialect):
        x = batch(batchrows)
        out = net(x)
        if dialect:
            loss = F.cross_entropy(out["dialect"],x["dialect"])
        else:
            loss = sum(v for k,v in losses(out,x,batchrows,weights).items() if k!="dialect")
        return torch.cat([p.flatten() for p in torch.autograd.grad(loss,params)])
    jo = [e for e,r in zip(rows,data) if r["dialect"]=="jordanian"]
    groups = {}
    for key,subset in (("original",slice(None,1404)),("added",slice(1404,None))):
        groups[key] = [e for e,r in zip(rows[subset],data[subset]) if r["orthography"]=="arabizi"]
    rng = random.Random(4242)
    vals = {k:[] for k in groups}
    for _ in range(12):
        ref = grad(rng.sample(jo,8),True)
        for key,examples in groups.items():
            candidate = grad(rng.sample(examples,8),False)
            vals[key].append(float(F.cosine_similarity(ref,candidate,dim=0,eps=1e-15)))
    return {k:dict(values=x,median=statistics.median(x),negative=sum(y<0 for y in x)) for k,x in vals.items()}


def main(run):
    data = partition("train")
    results = {}
    for key in ("P1","P3","A","B","C"):
        net,labels,tok = network(run,key)
        results[key] = analyze(net,labels,tok,data)
        print(key,{k:(row["negative"],row["median"]) for k,row in results[key].items()},flush=True)
        del net
        cleanup()
    save(run/"interference.json",arms=results,method="Last transformer block, FP32, fixed paired draws, train only")


if __name__=="__main__":
    main(directory(sys.argv[1]))
