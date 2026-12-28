"""Experimental / Weakly Supervised / Not Approved. Separate MARBERT run."""
import json
import random
import time
from datetime import datetime, timezone

from experiments.marbert_weak.train import (
    torch, nn, F, Network, SEED, BATCH, EPOCHS, LR, HEAD_LR, BertModel, class_weights,
    losses, batch, save_file, write,
)
from experiments.marbert_weak.candidates import vocabulary, encode
from experiments.backbone_audit.alignment import check
from experiments.backbone_audit.common import tokenize, require
from .dataset import HERE, MARK, ARTIFACT, BASE, digest, build, verify


class OwnedNetwork(Network):
    """Given containment, compare attachment to that segment versus an explicit null."""
    def __init__(self,bert,labels):
        super().__init__(bert,labels)
        self.link = nn.Linear(bert.config.hidden_size,2)

    def forward(self,x):
        mask = x["ids"].ne(0)
        h = self.dropout(self.bert(input_ids=x["ids"],attention_mask=mask).last_hidden_state)
        out = {k:self.heads[k](h) for k in ("intent","act","boundary")}
        pooled = (h*mask.unsqueeze(-1)).sum(1) / mask.sum(1,keepdim=True)
        out["dialect"] = self.heads["dialect"](pooled)
        ctx = self.context(h).gather(1,x["pos"].unsqueeze(-1).expand(-1,-1,128))
        features = torch.cat([ctx,self.char(x["chars"]),self.distance(x["distance"])],dim=-1)
        features = features*x["chars"].ne(0).unsqueeze(-1)
        out["bio"] = self.bio(features.transpose(1,2)).transpose(1,2)
        out["link"] = self.link(h)
        return out


def link_score(evidence,a,b,i,j):
    # Pool slot-local and whole-segment evidence separately. Half-open token ranges.
    return evidence[a:b,0].mean() + evidence[i:j,1].mean()


def supervision(row,e):
    targets = []
    for slot in row["slots"]:
        left,right = slot["start"],slot["end"]
        matches = [(seg,span) for seg,span in zip(row["segments"],e["ranges"],strict=True)
                   if seg["start"]<=left<right<=seg["end"]]
        require(len(matches)==1,"No unique containing segment")
        segment,(i,j) = matches[0]
        require(slot["segment_id"] in (None,segment["segment_id"]),"Foreign segment")
        a,b = e["pos"][left],e["pos"][right-1]+1
        require(i<=a<b<=j,"Slot token range")
        targets.append((a,b,i,j,float(slot["segment_id"] is not None)))
    return targets


def attachment_loss(evidence,rows):
    entries = [(k,*s) for k,r in enumerate(rows) for s in r["links"]]
    if not entries:
        return evidence.sum()*0
    logits = torch.stack([link_score(evidence[k],a,b,i,j) for k,a,b,i,j,_ in entries])
    target = logits.new_tensor([s[-1] for s in entries])
    return F.binary_cross_entropy_with_logits(logits,target,weight=1+2*(1-target))


def prepare(base,data,labels):
    tok,encoded = tokenize(base,data,labels)
    encoded["challenge"] = [encode(row,tok,labels) for row in data["challenge"]]
    return tok,encoded


def train(diagnostic=False):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(SEED)
    require(torch.cuda.is_bf16_supported(),"Requires CUDA BF16")
    data,stats = build(diagnostic)
    labels = vocabulary(data["train"])
    tok,encoded = prepare(BASE,data,labels)
    alignment = {k:check(data[k],encoded[k],tok) for k in data}
    rows = encoded["train"]
    for r,e in zip(data["train"],rows,strict=True):
        e["links"] = supervision(r,e)
    print(MARK,stats,alignment,flush=True)
    bert,info = BertModel.from_pretrained(BASE,local_files_only=True,add_pooling_layer=False,
                                          output_loading_info=True,weights_only=True)
    require(not any(info[k] for k in ("missing_keys","mismatched_keys","error_msgs")),"Partial encoder")
    net = OwnedNetwork(bert,labels).cuda()
    head = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optim = torch.optim.AdamW([{"params":bert.parameters(),"lr":LR},{"params":head,"lr":HEAD_LR}],
                              weight_decay=.01,foreach=False)
    weights = class_weights(rows,labels)
    run = HERE/"runs"/datetime.now(timezone.utc).strftime("experimental_weakly_supervised_not_approved_%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True,exist_ok=False)
    print(MARK,run.name,flush=True)
    write(run/"manifest.json",model="UBC-NLP/MARBERT",stats=stats,labels=labels,alignment=alignment,
          seed=SEED,batch=BATCH,epochs=EPOCHS,encoder_lr=LR,head_lr=HEAD_LR,attachment_loss_weight=.5,
          null_weight=3,production_eligible=False,emotion_calibration="blocked",gpu=torch.cuda.get_device_name(),
          torch=torch.__version__,cuda=torch.version.cuda,precision="bf16 autocast",
          class_weights={k:v.tolist() for k,v in weights.items()},
          sources={n:digest(HERE/n) for n in ("train.bank","train.values","challenge.bank","challenge.values","lock.json","dataset.py","train.py")})
    for name,rows_new in (("train_additions",data["train"][-stats["added"]["messages"]:]),("challenge",data["challenge"])):
        with (run/(name+".jsonl")).open("x",encoding="utf8") as stream:
            for row in rows_new:
                print(json.dumps(row,ensure_ascii=False),file=stream)
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(rows)
        total,steps = torch.zeros(6,device="cuda"),0
        for i in range(0,len(rows),BATCH):
            part = rows[i:i+BATCH]
            x = batch(part)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out = net(x)
            loss = losses(out,x,part,weights)
            loss["attachment"] = attachment_loss(out["link"].float(),part)
            (sum(loss.values())-.5*loss["attachment"]).backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
            optim.step()
            total += torch.stack(list(loss.values())).detach()
            steps += 1
        torch.cuda.synchronize()
        row = dict(designation=MARK,epoch=epoch,steps=steps,mean_batch_loss=dict(zip(loss,(total/steps).tolist())),
                   elapsed_s=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(row,flush=True)
        with (run/"training.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(row,allow_nan=False),file=f)
    save_file(net.state_dict(),run/ARTIFACT,metadata=dict(designation=MARK,production_eligible="false",
              source="UBC-NLP/MARBERT",epoch=str(EPOCHS),labels=json.dumps(labels)))
    verify()
    print(MARK,"Saved",run.name,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=MARK)
    parser.add_argument("--diagnostic",action="store_true",help="Reproduce initial full-lexicon diagnostic only")
    train(parser.parse_args().diagnostic)
