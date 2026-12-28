"""Context sensitivity via train-only typed replacements and segment slot presence."""
import random
from collections import defaultdict,Counter

from .train import OwnedNetwork,torch,nn,F
from .common import MARK,require,save,SLOTS,sha,canonical,templates


class ContextNetwork(OwnedNetwork):
    def __init__(self,bert,labels):
        super().__init__(bert,labels)
        self.presence = nn.Linear(bert.config.hidden_size,len(SLOTS))

    def forward(self,x):
        # Tap the same dropped hidden states consumed by all existing heads.
        captured = []
        hook = self.heads["intent"].register_forward_pre_hook(lambda module,args: captured.append(args[0]))
        try:
            out = super().forward(x)
            out["presence"] = self.presence(captured[0])
            return out
        finally:
            hook.remove()


def presence_loss(out,rows):
    logits = torch.stack([out["presence"][k,i:j].float().mean(0)
                          for k,r in enumerate(rows) for i,j in r["ranges"]])
    labels = logits.new_tensor([x for r in rows for x in r["presence"]])
    return F.binary_cross_entropy_with_logits(logits,labels,pos_weight=logits.new_full((len(SLOTS),),3.))


# Combinations are independently authored weak examples. No evaluation-file lookup.
LEX = {
    "major": ("handaset|3elm|edaret|te2niyat|tasmeem|diraasat|osool",
              "el bi2a|el entaj|el sodod|el mawani|el toro2|el tarbiyeh|el mobani|el etisal"),
    "university": ("jam3et|kolliyet|ma3had|akademiyet","el noor|el worood|el sadaf|al manara|el 7ikmeh|es safa|el balqa el jadeedeh|el shoro2"),
    "job_title": ("mowathaf|fanni|mora2eb|modir|mostashar|mosa3ed|mas2ool|mona99e2",
                  "jawdeh|ta6weer|siyaneh|ma5azen|tasweeq|ta5teet|moshtaRayat|5adamat|mabee3at"),
    "industry": ("sina3et|tijaret|ta9nee3|tawzee3|tasdeer|tawreed","el athath|el malabes|el ma3aden|el warak|el ajheze|el ma7a9eel|el 3o6oor"),
    "city": ("Wadi|Ain|Deir|Tall|Kafr|Bayt|Jabal","Zein|Safra|Rumman|Qays|Musa|Sahl|Ramzi")
}
EN = {
    "university": ("Stonebrook|Glenhaven|Forest Point|Brighton Park|Silverton|Willow Lake","College|Institute of Design|School of Commerce|University|Technical Institute"),
    "major": ("applied|computational|industrial|experimental|environmental","mathematics|chemistry|economics|statistics|design|biotechnology"),
    "job_title": ("production|purchasing|planning|field|maintenance|inventory","coordinator|supervisor|specialist|assistant|technician|manager"),
    "industry": ("automotive|industrial|medical|textile|commercial","manufacturing|distribution|equipment supply|services|trade")
}


def novel(kind,rng):
    left,right = (EN if kind in EN and rng.random()<.35 else LEX)[kind]
    return rng.choice(left.split("|"))+" "+rng.choice(right.split("|"))


def replace(r,rng):
    # Reconstruct all offsets from preserved source substrings, never normalize or edit in place.
    values,segments,slots = set(),[],[]
    text = ""
    pos = 0
    for seg in r["segments"]:
        text += r["text"][pos:seg["start"]]
        pos = seg["start"]
        a = len(text)
        for s in sorted(r["slots"],key=lambda s:s["start"]):
            if not seg["start"]<=s["start"]<seg["end"]:
                continue
            text += r["text"][pos:s["start"]]
            v = s["value"]
            if s["name"] in LEX and rng.random()<.65:
                for _ in range(10):
                    candidate = novel(s["name"],rng)
                    if candidate not in values:
                        v = candidate
                        break
            values.add(v)
            slots.append(dict(s,value=v,start=len(text),end=len(text)+len(v)))
            text += v
            pos = s["end"]
        text += r["text"][pos:seg["end"]]
        pos = seg["end"]
        segments.append(dict(seg,start=a,end=len(text)))
    text += r["text"][pos:]
    row = dict(r,text=text,segments=segments,slots=slots,id="weak-"+sha(text.encode())[:20],
               designation=MARK,source="internal_train_regeneration")
    require(list(templates(r))==list(templates(row)) and
            all(text[s["start"]:s["end"]]==s["value"] for s in slots),"Reconstruction mismatch")
    return row


def modified(data,epoch):
    rng = random.Random(4200+epoch)
    for r in data:
        yield replace(r,rng) if r["orthography"] in ("standard_english","arabizi","mixed") else r


def change(data,rows,epoch,tok,labels,features,folder):
    result,changes,keys = [],Counter(),[]
    for r,old,new in zip(data,rows,modified(data,epoch),strict=True):
        keys.append(new["id"])
        if new["text"]==r["text"]:
            result.append(old)
            continue
        changes.update(s["name"] for s,t in zip(new["slots"],sorted(r["slots"],key=lambda s:s["start"]),strict=True)
                       if s["value"]!=t["value"])
        result.append(features(new,tok,labels))
    save(folder/f"epoch-{epoch}-views.json",changed_mentions=changes,id_sequence_sha256=sha("|".join(keys).encode()))
    return result
