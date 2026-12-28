"""Dormant, local MARBERT fine-tuning recipe. No CLI, automatic export, approval or deployment."""
import json
import random
import sqlite3
from contextlib import closing

# A future reviewed change must pin each authorized training ID to its final signoff digest.
# Never discover records by scanning a queue. No runtime switch or caller-supplied data.
TRAINING_RELEASE = ()
WEIGHT_RIGHTS_CONFIRMED = False


def checked_annotation(record, history, expected_digest):
    from experiments.phase7 import workflow as w

    source = record["provenance"]
    w.check(record["pool"] == "training" and source["origin"] == "new_internal_human"
            and all(source[k] is True for k in ("consent","privacy_checked","fresh","independent")),
            "Ineligible training source")
    w.check(history[-1]["digest"] == expected_digest and w.state(history) == "approved"
            and [e["action"] for e in history[:2]] == ["intake","queue"]
            and [e["action"] for e in history[-2:]] == ["adjudicate","approve"],
            "Missing pinned signoff")
    for i, event in enumerate(history[2:],2):
        w.authorize(history[:i],event["action"],event["actor"])
        w.check(event["role"] == w.ACTIONS[event["action"]] and event["human_attested"] is True
                and event["reason"].strip(),"Invalid human attestation")
    a = history[-1]["annotation"]
    w.check(w.packed(a) == w.packed(history[-2]["annotation"]), "Changed after adjudication")
    w.validate(record,a)
    return dict(text=record["text"], **{k:a[k] for k in ("segments","slots","dialect")})


def approved_rows():
    if not TRAINING_RELEASE or not WEIGHT_RIGHTS_CONFIRMED:
        raise PermissionError("No authorized training release or confirmed weight rights")
    from experiments.phase7 import workflow as w

    rows = []
    w.check(len(dict(TRAINING_RELEASE)) == len(TRAINING_RELEASE), "Duplicate training IDs")
    path = w.ROOT7 / "training/records.db"
    with closing(sqlite3.connect(":memory:",uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS local",(path.as_uri()+"?mode=ro",))
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for ident, digest in sorted(TRAINING_RELEASE):
            record, events = w.history(db,ident)
            w.check(record["id"] == ident == "p7-"+w.sha(record["text"])[:20],"Record identity mismatch")
            rows.append(checked_annotation(record, events, digest))
    return rows


def train_in_memory():
    """Future authorized run only. No storage path or integration into application inference."""
    records = approved_rows()
    from . import local_stack as stack
    from experiments.phase4 import train as t
    from experiments.phase4.context import presence_loss

    torch = stack.torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Recipe requires CUDA BF16")
    torch.manual_seed(stack.SEED)
    rng = random.Random(stack.SEED)
    torch.use_deterministic_algorithms(True)
    path,_ = stack.reference()
    folder = stack.assets("marbert")
    tok = stack.tokenizer(folder)
    with stack.safe_open(path,framework="pt") as f:
        labels = json.loads(f.metadata()["labels"])
    rows = [t.features(r,tok,labels) for r in records]
    if not any(r["dialect"] >= 0 for r in rows):
        raise ValueError("No supported dialect supervision")
    net = stack.reference_model(folder,path,labels,"cuda").train()
    heads = [p for n,p in net.named_parameters() if not n.startswith("bert.")]
    optim = torch.optim.AdamW([dict(params=net.bert.parameters(),lr=t.LR),
                               dict(params=heads,lr=t.HEAD_LR)],weight_decay=.01,foreach=False)
    weights = t.class_weights(rows,labels)
    for _ in range(t.EPOCHS):
        rng.shuffle(rows)
        for i in range(0,len(rows),t.BATCH):
            part = rows[i:i+t.BATCH]
            x = t.batch(part)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out = net(x)
            loss = t.losses(out,x,part,weights)
            total = sum(loss.values()) + loss["dialect"] + .5*t.attachment_loss(out["link"].float(),part)
            total = total + .4*presence_loss(out,part)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
    return net.eval(), labels
