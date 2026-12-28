import gc
from safetensors import safe_open
from safetensors.torch import load_model
from transformers import BertConfig
from .common import (BASE, ARABERT, PREV, REFERENCE, P3, MARK, ARTIFACT, read, require, digest)
from .train import torch,BertTokenizerFast,OwnedNetwork,BertModel
from experiments.marbert_weak.train import Network
from .context import ContextNetwork
from .specialist import Specialist

ARMS = ("P1","P2","P3","A","B","C","D")


def folder(run,key):
    return {"P1":REFERENCE,"P2":PREV,"P3":P3}.get(key,run/key)


def network(run,key):
    root = folder(run,key)
    labels = read(root/"manifest.json")["labels"]
    base = ARABERT if key=="P2" else BASE
    config = BertConfig.from_pretrained(base,local_files_only=True)
    bert = BertModel(config,add_pooling_layer=False)
    if key=="D":
        model = Specialist(bert,len(labels["dialect"]))
    else:
        model = (Network if key in ("P1","P2") else ContextNetwork if key=="C" else OwnedNetwork)(bert,labels)
    with safe_open(root/ARTIFACT,framework="pt") as stream:
        meta = stream.metadata()
    require(meta["designation"]==MARK and meta["production_eligible"]=="false" and meta["epoch"]=="5","Bad checkpoint")
    load_model(model,root/ARTIFACT,strict=True)
    return model.cuda().eval(),labels,BertTokenizerFast.from_pretrained(base,local_files_only=True)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def identities(run):
    ids = {key:digest(folder(run,key)/ARTIFACT) for key in ARMS}
    for key in ("A","B","C","D"):
        require(read(run/key/"fingerprint.json")["sha256"]==ids[key],"Fingerprint mismatch")
    require(read(run/"D/manifest.json")["other_heads_sha256"]==ids["C"],"D pairing changed")
    return ids
