"""Frozen linear readouts. Never substitute probe outputs into evaluation."""
import sys
from experiments.marbert_weak.metrics import classify
from .models import ARMS,network,cleanup
from .common import partition,directory,save,require
from .train import torch,F,BATCH


@torch.inference_mode()
def test(net,tok,labels,train,valid):
    names = labels["dialect"]
    train = [r for r in train if r["dialect"] in names]
    valid = [r for r in valid if r["dialect"] in names]
    require((len(train),len(valid))==(597,78),"Probe support changed")
    rows = train+valid
    y = torch.tensor([names.index(r["dialect"]) for r in rows])
    layers = {6:[],12:[]}
    trained = []
    for i in range(0,len(rows),BATCH):
        ids = tok([r["text"] for r in rows[i:i+BATCH]],padding=True,return_tensors="pt")["input_ids"].cuda()
        mask = ids.ne(0)
        states = net.bert(input_ids=ids,attention_mask=mask,output_hidden_states=True).hidden_states
        for k in layers:
            h = (states[k]*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
            layers[k].append(h.cpu().double())
        head = net.heads["dialect"] if hasattr(net,"heads") else net.head
        trained.append(head(h).float().cpu())
    n = len(train)
    def results(scores):
        p = scores.argmax(-1)
        return dict(train=classify(list(zip(y[:n].tolist(),p[:n].tolist())),names),
                    validation=classify(list(zip(y[n:].tolist(),p[n:].tolist())),names))
    out = dict(native_fp32=results(torch.cat(trained)))
    for k,mats in layers.items():
        h = torch.cat(mats)
        z = F.normalize(h-h[:n].mean(0))
        x = z[:n]
        target = F.one_hot(y[:n],len(names)).double()
        # Fixed dual ridge, centered with training means. No intercept tuning or validation calibration.
        alpha = torch.linalg.solve(x@x.T+.1*torch.eye(n,dtype=x.dtype),target)
        out[str(k)] = results((z@x.T)@alpha)
    return out


def main(run):
    train = partition("train")
    valid = partition("validation")
    results = {}
    for key in ARMS:
        net,labels,tok = network(run,key)
        results[key] = test(net,tok,labels,train,valid)
        print(key,[(k,v["validation"]["per_class"]["jordanian"]["tp"]) for k,v in results[key].items()],flush=True)
        del net
        cleanup()
    save(run/"probes.json",method="Frozen mean states, centered L2 normalization, ridge 0.1",arms=results)


if __name__=="__main__":
    main(directory(sys.argv[1]))
