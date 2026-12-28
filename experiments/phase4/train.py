"""Matched shared runs. Train only. No validation inputs, no early stopping."""
import argparse
import gc
import random
import json
import time
from datetime import datetime, timezone

from experiments.phase3.train import (torch,nn,F,OwnedNetwork,attachment_loss,supervision,losses,
    class_weights,batch,SEED,BATCH,EPOCHS,LR,HEAD_LR,save_file,BertModel)
from transformers import BertTokenizerFast
from .common import (HERE,PREFIX,BASE,MARK,ARTIFACT,directory,partition,require,read,save,digest,
                     vocabulary,encode,SLOTS)


def model_init():
    bert,info = BertModel.from_pretrained(BASE,local_files_only=True,add_pooling_layer=False,
                                          output_loading_info=True,weights_only=True)
    require(not any(info[k] for k in ("missing_keys","mismatched_keys","error_msgs")),"Partial encoder")
    return bert


def features(r,tok,labels):
    e = encode(r,tok,labels)
    e["links"] = supervision(r,e)
    e["presence"] = [[float(any(s["name"]==n and seg["start"]<=s["start"]<seg["end"] for s in r["slots"]))
                      for n in SLOTS] for seg in r["segments"]]
    return e


def dialect_step(net,ids):
    mask = ids.ne(0)
    h = net.dropout(net.bert(input_ids=ids,attention_mask=mask).last_hidden_state)
    return net.heads["dialect"]((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))


def train(arm,run):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.is_bf16_supported(),"CUDA with BF16 required")
    data = partition("train")
    tok = BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    labels = vocabulary(data)
    rows = [features(r,tok,labels) for r in data]
    if arm=="A":
        net = OwnedNetwork(model_init(),labels).cuda()
        extra = []
    else:
        from .augment import dialect_rows
        extra = dialect_rows(data)
        if arm=="C":
            from .context import ContextNetwork, change, presence_loss
            net = ContextNetwork(model_init(),labels).cuda()
        else:
            net = OwnedNetwork(model_init(),labels).cuda()
    params = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optim = torch.optim.AdamW([dict(params=net.bert.parameters(),lr=LR),dict(params=params,lr=HEAD_LR)],
                              weight_decay=.01,foreach=False)
    weights = class_weights(rows,labels)
    folder = run/arm
    folder.mkdir(exist_ok=False)
    save(folder/"manifest.json",model="UBC-NLP/MARBERT",arm=arm,seed=SEED,labels=labels,
         rows=len(data),additional_dialect=len(extra),epochs=EPOCHS,batch=BATCH,
         encoder_lr=LR,head_lr=HEAD_LR,dialect_weight=2.,link_weight=.5,
         gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
         production_eligible=False,emotion_calibration="blocked",train_script_sha256=digest(HERE/"train.py"))
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    order = list(range(len(rows)))
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(order)
        current = rows
        if arm=="C":
            current = change(data,rows,epoch,tok,labels,features,folder)
        sums = torch.zeros(8,device="cuda")
        steps = 0
        for i in range(0,len(rows),BATCH):
            idx = order[i:i+BATCH]
            part = [current[j] for j in idx]
            x = batch(part)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out = net(x)
            loss = losses(out,x,part,weights)
            loss["attachment"] = attachment_loss(out["link"].float(),part)
            loss["presence"] = presence_loss(out,part) if arm=="C" else sums.new_zeros(())
            loss["extra"] = sums.new_zeros(())
            if extra and steps%20==0 and steps//20<len(extra)//8:
                block = extra[(steps//20)*8:(steps//20+1)*8]
                ids = tok(block,padding=True,return_tensors="pt")["input_ids"].cuda()
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    pred = dialect_step(net,ids)
                target = torch.full((len(block),),labels["dialect"].index("jordanian"),device="cuda")
                loss["extra"] = F.cross_entropy(pred.float(),target)
            total = (sum(loss.values()) + loss["dialect"] - .5*loss["attachment"]
                     - .6*loss["presence"] - .5*loss["extra"])
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            sums += torch.stack(list(loss.values())).detach()
            steps += 1
        torch.cuda.synchronize()
        log = dict(designation=MARK,epoch=epoch,steps=steps,mean_loss=dict(zip(loss,(sums/steps).tolist())),
                   elapsed_s=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(arm,log,flush=True)
        with (folder/"training.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(log,allow_nan=False),file=f)
    save_file(net.state_dict(),folder/ARTIFACT,metadata=dict(designation=MARK,production_eligible="false",
              source="UBC-NLP/MARBERT",arm=arm,epoch=str(EPOCHS),labels=json.dumps(labels)))
    save(folder/"fingerprint.json",sha256=digest(folder/ARTIFACT))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm",choices=("A","B","C"))
    p.add_argument("run",nargs="?")
    args = p.parse_args()
    if args.arm=="A":
        run = directory(PREFIX+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
        run.mkdir(parents=True,exist_ok=False)
    else:
        run = directory(args.run)
        require((run/"A/manifest.json").exists(),"Need existing Phase 4 directory")
    print(MARK,run.name,flush=True)
    train(args.arm,run)
