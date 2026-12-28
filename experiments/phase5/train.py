"""Experimental / Weakly Supervised / Not Approved. Validation is never loaded by this trainer."""
import gc
import hashlib
import random
import sys
import json
import time
from experiments.phase4.train import (torch,nn,F,OwnedNetwork,attachment_loss,losses,
    class_weights,batch,SEED,BATCH,EPOCHS,LR,HEAD_LR,save_file,model_init,BertTokenizerFast,
    features,dialect_step)
from experiments.phase4.context import ContextNetwork,presence_loss
from .data import (HERE,BASE,MARK,ARTIFACT,directory,require,read,save,digest,vocabulary,
                   dialect_rows,project,views,signatures,ARMS,sha)


def common_init(net):
    h = hashlib.sha256()
    for name,tensor in net.state_dict().items():
        if not name.startswith("presence."):
            h.update(name.encode())
            h.update(tensor.detach().contiguous().numpy())
    return h.hexdigest()


def train(arm,run,rows,labels,extra,tok,epochs,design):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    augment,supervise = ARMS[arm]
    net = (ContextNetwork if supervise else OwnedNetwork)(model_init(),labels)
    initial = common_init(net)
    if arm!="A":
        require(initial==read(run/"A/manifest.json")["common_init_sha256"],"Initialization mismatch")
    net = net.cuda()
    params = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optim = torch.optim.AdamW([dict(params=net.bert.parameters(),lr=LR),dict(params=params,lr=HEAD_LR)],
                              weight_decay=.01,foreach=False)
    weights = class_weights(rows,labels)
    folder = run/arm
    folder.mkdir(exist_ok=False)
    save(folder/"manifest.json",model="UBC-NLP/MARBERT",arm=arm,seed=SEED,labels=labels,
         rows=len(rows),additional_dialect=len(extra),epochs=EPOCHS,batch=BATCH,
         encoder_lr=LR,head_lr=HEAD_LR,dialect_weight=2.,link_weight=.5,
         gpu=torch.cuda.get_device_name(),common_init_sha256=initial,augmentation=augment,presence=supervise,
         class_weights={k:v.tolist() for k,v in weights.items()},presence_weight=.4 if supervise else 0,
         view_hashes=[design["checks"][str(i if augment else 0)]["sha256"] for i in range(1,6)],torch=torch.__version__,cuda=torch.version.cuda,
         production_eligible=False,emotion_calibration="blocked",train_script_sha256=digest(HERE/"train.py"))
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    order = list(range(len(rows)))
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(order)
        current = rows
        if augment:
            current = epochs[epoch]
        order_hash = sha(json.dumps(order).encode())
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
            loss["presence"] = presence_loss(out,part) if supervise else sums.new_zeros(())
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
        log = dict(designation=MARK,epoch=epoch,permutation=order_hash,steps=steps,mean_loss=dict(zip(loss,(sums/steps).tolist())),
                   elapsed_s=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        print(arm,log,flush=True)
        with (folder/"training.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(log,allow_nan=False),file=f)
    save_file(net.state_dict(),folder/ARTIFACT,metadata=dict(designation=MARK,production_eligible="false",
              source="UBC-NLP/MARBERT",arm=arm,epoch=str(EPOCHS),labels=json.dumps(labels)))
    save(folder/"fingerprint.json",sha256=digest(folder/ARTIFACT))




def main(run):
    torch.use_deterministic_algorithms(True)
    require(torch.cuda.is_bf16_supported(),"CUDA with BF16 required")
    design = read(run/"design.json")
    require(all(digest(HERE/n)==h for n,h in design["sources"].items()),"Repeat preflight")
    data = project()
    require(signatures(data)==design["checks"]["0"]["sha256"],"Projection changed")
    tok = BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    labels = vocabulary(data)
    rows = [features(r,tok,labels) for r in data]
    extra = dialect_rows(data)
    epochs = {}
    for arm,(aug,_) in ARMS.items():
        if (run/arm/"fingerprint.json").exists():
            require(read(run/arm/"fingerprint.json")["sha256"]==digest(run/arm/ARTIFACT)
                    and read(run/arm/"manifest.json")["train_script_sha256"]==digest(HERE/"train.py"),
                    "Incomplete or incompatible prior arm")
            continue
        if aug and not epochs:
            for i in range(1,EPOCHS+1):
                view = list(views(data,i))
                require(signatures(view)==design["checks"][str(i)]["sha256"],"Replacement drift")
                epochs[i] = [features(r,tok,labels) if r["text"]!=data[j]["text"] else rows[j]
                             for j,r in enumerate(view)]
        print(MARK,run.name,arm,flush=True)
        train(arm,run,rows,labels,extra,tok,epochs,design)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main(directory(sys.argv[1]))
