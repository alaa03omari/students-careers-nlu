"""Experimental / Weakly Supervised / Not Approved. Offline, fixed five epochs."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import json
import platform
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import BertModel, BertTokenizerFast

from .candidates import BASE, HERE, MARK, SOURCES, WEIGHTS, load, vocabulary, encode, sha

BATCH = 16
EPOCHS = 5
SEED = 42
TASKS = ("intent", "act", "dialect", "bio", "boundary")
LR = 2e-5
HEAD_LR = 8e-4
CHECKPOINT = "experimental_weakly_supervised_not_approved.safetensors"


def write(path, **content):
    with path.open("x", encoding="utf8") as f:
        json.dump(dict(designation=MARK, **content), f, indent=2, ensure_ascii=False, allow_nan=False)


def prepare():
    data, stats = load()
    labels = vocabulary(data["train"])
    tokenizer = BertTokenizerFast.from_pretrained(BASE, local_files_only=True)
    encoded = {}
    for split, rows in data.items():
        encoded[split] = [encode(r, tokenizer, labels) for r in rows]
        stats[split]["max_tokens"] = max(len(e["ids"]) for e in encoded[split])
        stats[split]["subword_misaligned_slots"] = sum(e["unaligned"] for e in encoded[split])
    return data, stats, labels, encoded


def batch(rows, device="cuda"):
    x = {}
    for key in ("ids", "chars", "pos", "distance", "boundary", "bio", "intent", "act"):
        size = max(len(e[key]) for e in rows)
        pad = -100 if key in TASKS else 0
        x[key] = torch.tensor([e[key]+[pad]*(size-len(e[key])) for e in rows], device=device)
    x["dialect"] = torch.tensor([e["dialect"] for e in rows], device=device)
    return x


class Network(nn.Module):
    def __init__(self, bert, labels):
        super().__init__()
        self.bert = bert
        d = bert.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({k: nn.Linear(d, len(labels[k])) for k in TASKS if k != "bio"})
        self.context = nn.Linear(d, 128)
        self.char = nn.Embedding(len(labels["chars"])+2, 32, padding_idx=0)
        self.distance = nn.Embedding(16, 16, padding_idx=0)
        self.bio = nn.Sequential(nn.Conv1d(176, 128, 3, padding=1), nn.GELU(),
                                 nn.Dropout(0.1), nn.Conv1d(128, len(labels["bio"]), 1))

    def forward(self, x):
        mask = x["ids"].ne(0)
        h = self.dropout(self.bert(input_ids=x["ids"], attention_mask=mask).last_hidden_state)
        out = {k: self.heads[k](h) for k in ("intent", "act", "boundary")}
        pooled = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        out["dialect"] = self.heads["dialect"](pooled)
        ctx = self.context(h).gather(1, x["pos"].unsqueeze(-1).expand(-1, -1, 128))
        features = torch.cat([ctx, self.char(x["chars"]), self.distance(x["distance"])], dim=-1)
        features = features * x["chars"].ne(0).unsqueeze(-1)
        out["bio"] = self.bio(features.transpose(1, 2)).transpose(1, 2)
        return out


def losses(out, x, rows, weights):
    result = {}
    for task in TASKS:
        logits, target = out[task].float(), x[task]
        if task in ("intent", "act"):
            logits = torch.stack([logits[i,a:b].mean(0) for i,r in enumerate(rows) for a,b in r["ranges"]])
            target = target[target != -100]
        flat = target.flatten()
        # Sum with an explicit denominator handles batches without dialect supervision.
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), flat, weight=weights[task], reduction="sum")
        result[task] = loss / weights[task][flat[flat != -100]].sum().clamp_min(1e-6)
    return result


def class_weights(rows, labels):
    weights = {}
    for task in TASKS:
        values = [r[task] for r in rows] if task == "dialect" else [i for r in rows for i in r[task]]
        counts = torch.bincount(torch.tensor([v for v in values if v >= 0]), minlength=len(labels[task]))
        weights[task] = (counts.max() / counts.clamp_min(1)).sqrt().clamp_max(10).cuda()
    return weights


def train():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Reproduction requires CUDA and BF16")
    data, stats, labels, encoded = prepare()
    hashes = {p.name: sha(p.read_bytes()) for p in BASE.iterdir() if p.is_file()}
    if hashes["pytorch_model.bin"] != WEIGHTS:
        raise ValueError("Unexpected base model")
    rows = encoded["train"]
    bert, info = BertModel.from_pretrained(BASE, local_files_only=True, add_pooling_layer=False,
                                          output_loading_info=True, weights_only=True)
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("Incomplete encoder")
    net = Network(bert, labels).cuda()
    head = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optimizer = torch.optim.AdamW([{"params":bert.parameters(), "lr":LR}, {"params":head, "lr":HEAD_LR}],
                                  weight_decay=0.01, foreach=False)
    weights = class_weights(rows, labels)
    run = HERE / "runs" / datetime.now(timezone.utc).strftime("experimental_weakly_supervised_not_approved_%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True, exist_ok=False)
    print(MARK, run.name, flush=True)
    write(run/"manifest.json", model="UBC-NLP/MARBERT", base_files=hashes, source_files=SOURCES,
          stats=stats, labels=labels, seed=SEED, epochs=EPOCHS, batch=BATCH, encoder_lr=LR,
          head_lr=HEAD_LR, weight_decay=0.01, precision="bf16 autocast", gpu=torch.cuda.get_device_name(),
          python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
          packages={k:version(k) for k in ("transformers","tokenizers","safetensors","pydantic")},
          parameters=sum(p.numel() for p in net.parameters()), emotion_calibration="blocked",
          class_weights={k:v.tolist() for k,v in weights.items()}, production_eligible=False)
    net.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for epoch in range(1, EPOCHS+1):
        rng.shuffle(rows)
        totals = torch.zeros(len(TASKS), device="cuda")
        steps = 0
        for i in range(0,len(rows),BATCH):
            part = rows[i:i+BATCH]
            x = batch(part)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = losses(out, x, part, weights)
            total = sum(loss.values())
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack(list(loss.values())).detach()
            steps += 1
        torch.cuda.synchronize()
        row = dict(epoch=epoch, steps=steps, mean_batch_loss=dict(zip(TASKS, (totals/steps).tolist())),
                   elapsed_s=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print(MARK, row, flush=True)
        with (run/"training.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(dict(designation=MARK, **row), allow_nan=False), file=f)
    save_file(net.state_dict(), run/CHECKPOINT, metadata=dict(designation=MARK, production_eligible="false",
              labels=json.dumps(labels), source="UBC-NLP/MARBERT", epoch=str(EPOCHS)))
    print(MARK, "saved", flush=True)


if __name__ == "__main__":
    train()
