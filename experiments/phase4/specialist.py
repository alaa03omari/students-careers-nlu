"""D combines C's unchanged non-dialect outputs with a dedicated dialect model."""
import random
import sys
import time

from .common import directory, MARK, BASE, ARTIFACT, partition, vocabulary, save, digest, require
from .train import model_init, BertTokenizerFast, SEED, torch, nn, F, BATCH, EPOCHS, LR, HEAD_LR, save_file
from .augment import dialect_rows


class Specialist(nn.Module):
    def __init__(self,bert,n):
        super().__init__()
        self.bert = bert
        self.head = nn.Sequential(nn.Dropout(.1),nn.Linear(bert.config.hidden_size,n))

    def forward(self,ids):
        mask = ids.ne(0)
        h = self.bert(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.head((h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True))


def main(run):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(SEED)
    data = partition("train")
    labels = vocabulary(data)
    names = labels["dialect"]
    pairs = [(r["text"],names.index(r["dialect"])) for r in data if r["dialect"] in names]
    pairs.extend((t,names.index("jordanian")) for t in dialect_rows(data))
    require(len(pairs)==645,"Label projection changed")
    tok = BertTokenizerFast.from_pretrained(BASE,local_files_only=True)
    net = Specialist(model_init(),len(names)).cuda()
    counts = torch.bincount(torch.tensor([i for _,i in pairs]))
    w = (counts.max()/counts).sqrt().cuda()
    optim = torch.optim.AdamW([dict(params=net.bert.parameters(),lr=LR),dict(params=net.head.parameters(),lr=HEAD_LR)],
                              weight_decay=.01,foreach=False)
    folder = run/"D"
    folder.mkdir(exist_ok=False)
    save(folder/"manifest.json",labels=labels,seed=SEED,dialect_examples=len(pairs),counts=counts.tolist(),
         production_eligible=False,emotion_calibration="blocked",other_heads_sha256=digest(run/"C"/ARTIFACT))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(pairs)
        total = 0.
        steps = 0
        for i in range(0,len(pairs),BATCH):
            items = pairs[i:i+BATCH]
            ids = tok([t for t,_ in items],padding=True,return_tensors="pt")["input_ids"].cuda()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                pred = net(ids)
            loss = F.cross_entropy(pred.float(),torch.tensor([j for _,j in items],device="cuda"),weight=w)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            total += loss.detach()
            steps += 1
        torch.cuda.synchronize()
        row = dict(epoch=epoch,steps=steps,mean_loss=float(total)/steps,elapsed_s=time.perf_counter()-start,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save(folder/f"epoch-{epoch}.json",**row)
        print(MARK,"D",row,flush=True)
    save_file(net.state_dict(),folder/ARTIFACT,metadata=dict(designation=MARK,production_eligible="false",arm="D",
              source="UBC-NLP/MARBERT",epoch=str(EPOCHS)))
    save(folder/"fingerprint.json",sha256=digest(folder/ARTIFACT))


if __name__=="__main__":
    main(directory(sys.argv[1]))
