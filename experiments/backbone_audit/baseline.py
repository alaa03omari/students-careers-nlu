"""New matched AraBERT arm. No legacy training inputs, checkpoint or pipeline."""
from datetime import datetime, timezone
import json
import random
import time
import platform
from importlib.metadata import version

from experiments.marbert_weak.train import (
    torch, nn, Network, class_weights, losses, batch, write, SEED, BATCH, EPOCHS, TASKS, LR,
    HEAD_LR, BertModel, save_file,
)
from .common import (inputs, tokenize, verify, digest, require, ARABERT, REVISION,
                     PREFIX, HERE, MARK, ARTIFACT)


def main():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.use_deterministic_algorithms(True)
    data, labels, ref = inputs()
    require(torch.cuda.is_bf16_supported(), "Requires BF16 CUDA")
    config = dict(seed=SEED, batch=BATCH, epochs=EPOCHS, encoder_lr=LR, head_lr=HEAD_LR,
                  weight_decay=0.01, precision="bf16 autocast", gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                  packages={p:version(p) for p in ref["packages"]})
    require(all(ref[k] == v for k,v in config.items()), "Training recipe or environment changed")
    _, encoded = tokenize(ARABERT, data, labels)
    rows = encoded["train"]
    bert, info = BertModel.from_pretrained(ARABERT, local_files_only=True, add_pooling_layer=False,
                                          output_loading_info=True, weights_only=True)
    require(not any(info[key] for key in ("missing_keys","mismatched_keys","error_msgs")), "Partial encoder")
    net = Network(bert, labels).cuda()
    head = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optimizer = torch.optim.AdamW([{"params":bert.parameters(), "lr":LR}, {"params":head, "lr":HEAD_LR}],
                                  weight_decay=0.01, foreach=False)
    weights = class_weights(rows, labels)
    require(all(v.tolist() == ref["class_weights"][k] for k,v in weights.items() if k != "boundary"),
            "Unexpected class weights")
    run = HERE/"runs"/(PREFIX+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    run.mkdir(parents=True,exist_ok=False)
    print(MARK,run.name,flush=True)
    source = "aubmindlab/bert-base-arabertv02"
    write(run/"manifest.json", model=source, revision=REVISION, labels=labels,
          projection_sha256={k:v["projection_sha256"] for k,v in ref["stats"].items()},
          input_lock_sha256=digest(HERE/"inputs.json"), parameters=sum(p.numel() for p in net.parameters()),
          production_eligible=False, emotion_calibration="blocked", class_weights={k:v.tolist() for k,v in weights.items()},
          **config)
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        rng.shuffle(rows)
        totals = torch.zeros(len(TASKS), device="cuda")
        steps = 0
        for i in range(0,len(rows),BATCH):
            part = rows[i:i+BATCH]
            x = batch(part)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = losses(out,x,part,weights)
            total = sum(loss.values())
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack(list(loss.values())).detach()
            steps += 1
        torch.cuda.synchronize()
        row = dict(designation=MARK, epoch=epoch, steps=steps,
                   mean_batch_loss=dict(zip(TASKS,(totals/steps).tolist())),
                   elapsed_s=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(row,flush=True)
        with (run/"training.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(row,allow_nan=False),file=f)
    save_file(net.state_dict(), run/ARTIFACT, metadata=dict(designation=MARK, production_eligible="false",
              labels=json.dumps(labels),source=source,epoch=str(EPOCHS)))
    verify()
    print(MARK,"Saved",run.name,flush=True)


if __name__ == "__main__":
    main()
