"""Custodian-launched, loopback-only Phase 7 draft editor. No model, submission or approval route."""
import argparse
import csv
import json
import os
import re
import secrets
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from experiments.phase7 import workflow as w

PILOT = w.ROOT / "reports/submission/CUSTODIAN_QUEUE.csv"
WEB = w.ROOT / "frontend/dist/phase7"
ACTIONS = ("first", "second", "adjudicate")
QUEUE_FIELDS = ("id", "pool", "revision", "next_action")
CHECKS = ("provenance_verified", "training_clear", "prompt_clear", "family_clear")
EVIDENCE = "\n[emotion_evidence] "


@contextmanager
def reader(root, pool):
    """Attach one fixed pool read-only. Never create, register or lock any reviewer record."""
    w.check(pool in w.POOLS and (root / "ready").is_file(), "Unknown pool or missing work store")
    with closing(sqlite3.connect((root / "registry.db").as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS local", ((root / pool / "records.db").as_uri() + "?mode=ro",))
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        w.unlocked(db)
        yield db


def record(db, pool, ident):
    r, h = w.history(db, ident)
    w.check(r["id"] == ident == "p7-" + w.sha(r["text"])[:20] and r["pool"] == pool, "Identity drift")
    info = r["provenance"]
    expected = (w.sha(w.canonical(r["text"])), pool, *(w.sha(info[k]) for k in ("source","speaker","family")))
    w.check(db.execute("SELECT canon,pool,source,speaker,family FROM registry WHERE id=?", (ident,)).fetchone()
            == expected, "Registry mismatch")
    w.check([(e["action"],e["status"]) for e in h[:2]] == [("intake","candidate"),("queue","pending_review")],
            "Invalid intake")
    for i,e in enumerate(h[2:],2):
        w.authorize(h[:i],e["action"],e["actor"])
        w.check(e.get("human_attested") is True and e["role"] == w.ACTIONS[e["action"]]
                and e["reason"].strip(), "Missing human attestation")
        status = {"adjudicate":"adjudicated", "return":"pending_review", "reject":"rejected",
                  "approve":"approved"}.get(e["action"],"reviewed")
        w.check(e["status"] == status, "Stage mismatch")
        if e["action"] == "approve":
            w.check(e["annotation"] == h[i-1]["annotation"], "Edited signoff")
    return r,h


def records(db,pool):
    ids = {i for i, in db.execute("SELECT id FROM registry WHERE pool=?", (pool,))}
    w.check(ids == {i for i, in db.execute("SELECT id FROM local.records")} ==
            {i for i, in db.execute("SELECT DISTINCT id FROM local.events")}, "Unregistered history")
    for ident in sorted(ids):
        yield record(db,pool,ident)


def audit(root=w.ROOT7):
    stats = {}
    for pool in w.POOLS:
        counts = Counter({k:0 for k in (*w.STATES,"total","missing_labels","invalid_labels","paired")})
        with reader(root,pool) as db:
            for r,h in records(db,pool):
                counts["total"] += 1
                counts[w.state(h)] += 1
                reviews = w.current(h)
                counts["paired"] += len(reviews) == 2
                if not reviews:
                    counts["missing_labels"] += 1
                    continue
                try:
                    for e in reviews + [x for x in h if x["action"] in ("adjudicate","approve")]:
                        w.validate(r,e["annotation"])
                except (ValueError,KeyError,TypeError,IndexError,AttributeError):
                    counts["invalid_labels"] += 1
        stats[pool] = dict(counts)
    return stats


def exclusions():
    """Add the legacy train and recorded prompt sources to the frozen historical exclusions."""
    prior = set(w.read(w.HERE/"exclusions.json")["known_texts"])
    folder = w.ROOT/"data/processed/weak-label-candidate-20261219T133806Z-d5bb0b83"
    file = folder/"train.jsonl"
    report = w.ROOT/"reports/unified_evaluation/unified-weak-val-20261219T154315Z/report.json"
    w.check(file.resolve()==file and report.resolve()==report and
            w.digest(file)=="b050959413fe5644d4fd3bfddf34ebebba1dd49969b1c7b91ba3c6ac3d71e4f9" and
            w.digest(report)=="d04cd1ea23adbf1286c3717e6a4dd6e035b5bfb10f6cc37ffb21e467efa652b1",
            "Missing or changed historical exclusion source")
    for row in map(json.loads,file.read_bytes().splitlines()):
        w.check(row["split"]=="train","Unexpected source")
        prior.update(w.sha(w.canonical(row[k])) for k in ("text","normalized_text"))
    for demo in w.read(report)["prompt_configuration"]["qwen_few_shot"]["demonstrations"]:
        prior.add(w.sha(w.canonical(demo["normalized_text"])))
    return prior


def evaluation_queue(root=w.ROOT7, clearance=None):
    """IDs only, never suggestions. Require separate custodian screening for semantic reuse."""
    with reader(root,"evaluation") as db:
        rows = list(records(db,"evaluation"))
        if not rows:
            return []
        w.check(clearance is not None, "Custodian screening required")
        allow = w.read(clearance)
        blocked = exclusions()
        seen = list(db.execute("SELECT id,pool,speaker,family,grams FROM registry"))
        out = []
        for r,h in rows:
            if w.state(h) in ("approved","rejected","adjudicated"):
                continue
            ident,info = r["id"],r["provenance"]
            proof = allow.get(ident,{})
            if not (proof.get("source_sha256")==r["sha256"] and all(proof.get(k) is True for k in CHECKS)):
                continue
            w.token(proof["custodian"])
            w.check(info["origin"]=="new_internal_human" and h[0]["role"]=="custodian" and
                    all(info[k] is True for k in ("consent","fresh","privacy_checked","independent")),
                    "Ineligible provenance")
            w.check(w.sha(w.canonical(r["text"])) not in blocked, "Historical reuse")
            grams = w.grams(r["text"])
            for key,pool,speaker,family,other in seen:
                if key == ident:
                    continue
                w.check(w.ratio(grams,set(json.loads(other))) < .7, "Near duplicate")
                w.check(pool=="evaluation" or (w.sha(info["speaker"])!=speaker and w.sha(info["family"])!=family),
                        "Cross-pool association")
            for e in w.current(h):
                w.validate(r,e["annotation"])
            out.append((ident,"evaluation",len(h),ACTIONS[len(w.current(h))]))
        return out[:300]


def pilot_batch(batch):
    with PILOT.open(encoding="utf8",newline="") as f:
        rows = list(csv.DictReader(f))
    w.check([r["id"] for r in rows] == [r["id"] for r in w.read(w.HERE/"candidate_queue.json")["records"]]
            and all(r["pool"]=="development" and int(r["batch"])==i//5+1 for i,r in enumerate(rows)),
            "Pilot assignment drift")
    return [r["id"] for r in rows if int(r["batch"])==batch]


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    version: int = Field(ge=0)
    annotation: dict
    reason: str = Field(max_length=8000)
    concern: str = Field(max_length=4000)
    evidence: list[dict]


def native_form(r,h,actor,action,draft):
    """Preserve the Phase 7 schema. Evidence lives in the signed decision reason."""
    w.check(action in ACTIONS, "Unsupported action")
    reviews = w.authorize(h,action,actor)
    w.check(not draft.concern.strip(), "Open concern: request a custodian review first")
    w.check(draft.reason.strip() and EVIDENCE.strip() not in draft.reason, "Give an independent reason")
    a = draft.annotation
    w.validate(r,a)
    required = set(a["emotion"]) - {"unknown","neutral"}
    labels = set()
    for e in draft.evidence:
        i,j = e["start"],e["end"]
        w.check(set(e)=={"label","quote","start","end"} and e["label"] in required and
                type(i) is int and type(j) is int and 0<=i<j<=len(r["text"]) and
                r["text"][i:j]==e["quote"] and e["quote"].strip(), "Invalid emotion evidence")
        labels.add(e["label"])
    w.check(labels==required, "Provide exact evidence for each non-neutral feeling")
    form = dict(id=r["id"],designation=w.MARK,source_sha256=r["sha256"],text=r["text"],
                codepoints=w.codepoints(r["text"]),actor=actor,revision=len(h),action=action,
                annotation=a,reason=draft.reason.strip()+EVIDENCE+w.packed(draft.evidence))
    if action=="adjudicate":
        form["reviews"] = [e["annotation"] for e in reviews]
        form["disagreements"] = w.differences(*form["reviews"])
    return form


def private_path(path):
    path = path.resolve()
    w.check(not path.is_relative_to(w.ROOT) and not any(s.lower().startswith("onedrive") for s in path.parts),
            "Use a private, unsynchronized directory outside the repository")
    return path


class Desk:
    """One custodian assignment, one actor, one stage. All workflow databases stay read-only."""
    def __init__(self, root, private, pool, actor, action, ids, clearance=None):
        w.check(pool in ("development","evaluation") and action in ACTIONS, "Unsupported assignment")
        w.check(ids and len(ids)==len(set(ids)) and all(re.fullmatch("p7-[0-9a-f]{20}",i) for i in ids),
                "Use distinct assigned IDs")
        if pool=="evaluation":
            allowed = {k for k,_,_,step in evaluation_queue(root,clearance) if step==action}
            w.check(set(ids)<=allowed, "Assignment outside screened queue")
        self.root,self.pool,self.actor,self.action = root,pool,w.token(actor),action
        self.bound = {}
        with reader(root,pool) as db:
            for ident in ids:
                r,h = record(db,pool,ident)
                w.authorize(h,action,actor)
                self.bound[ident] = h[-1]["digest"]
        self.directory = private_path(private)/pool/actor/action
        self.directory.mkdir(parents=True,exist_ok=True)
        self.file = self.directory/"drafts.sqlite3"
        with closing(sqlite3.connect(self.file)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS edits(id TEXT,head TEXT,version INTEGER,body TEXT,"
                       "PRIMARY KEY(id,head,version))")

    def current(self,ident):
        w.check(ident in self.bound,"Outside assignment")
        with reader(self.root,self.pool) as db:
            r,h = record(db,self.pool,ident)
            w.check(self.bound[ident]==h[-1]["digest"],"Stale assignment. Contact the custodian")
            w.authorize(h,self.action,self.actor)
            return r,h

    def load(self,ident):
        r,h = self.current(ident)
        with closing(sqlite3.connect(self.file)) as db:
            row = db.execute("SELECT body FROM edits WHERE id=? AND head=? ORDER BY version DESC LIMIT 1",
                             (ident,self.bound[ident])).fetchone()
        draft = json.loads(row[0]) if row else dict(annotation=w.blank(),reason="",concern="",version=0,evidence=[])
        data = dict(id=ident,text=r["text"],revision=len(h),draft=draft)
        if self.action=="adjudicate":
            pair = w.current(h)
            data.update(reviews=[dict(annotation=e["annotation"],reason=e["reason"]) for e in pair],
                        disagreements=w.differences(*(e["annotation"] for e in pair)))
        return data

    def save(self,ident,draft,mode):
        r,h = self.current(ident)
        w.check(mode in ("save","prepare","flag"),"Unknown operation")
        w.check(set(draft.annotation)==set(w.FIELDS),"Invalid draft shape")
        payload = None
        if mode=="prepare":
            payload=native_form(r,h,self.actor,self.action,draft)
        if mode=="flag":
            w.check(draft.concern.strip(),"Describe the uncertainty")
            payload=dict(id=ident,pool=self.pool,revision=len(h),action=self.action,
                         concern=draft.concern,request="custodian_review_only")
        version=draft.version+1
        with closing(sqlite3.connect(self.file)) as db,db:
            db.execute("BEGIN IMMEDIATE")
            key = (ident,self.bound[ident])
            latest = db.execute("SELECT COALESCE(MAX(version),0) FROM edits WHERE id=? AND head=?",key).fetchone()[0]
            w.check(latest==draft.version,"Draft changed in another tab. Reload before editing")
            db.execute("INSERT INTO edits VALUES(?,?,?,?)",(*key,version,w.packed(dict(draft.model_dump(),version=version))))
            if payload is not None:
                folder = self.directory/f"{mode}-{ident}-r{len(h)}-v{version}"
                folder.mkdir(exist_ok=False)
                name = f"{ident}-{self.actor}-{len(h)}.json" if mode=="prepare" else "concern.json"
                with (folder/name).open("x",encoding="utf8") as f:
                    json.dump(payload,f,ensure_ascii=False,indent=2)
                    f.flush()
                    os.fsync(f.fileno())
        return dict(version=version,folder=folder.name if payload is not None else None)


def application(desk,key,port):
    app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
    host = f"127.0.0.1:{port}"

    @app.middleware("http")
    async def local(request: Request,call_next):
        from fastapi.responses import Response
        if (request.headers.get("host")!=host or request.headers.get("origin","http://"+host)!="http://"+host
            or (request.url.path.startswith("/desk/") and
                not secrets.compare_digest(request.headers.get("x-assignment","").encode(),key.encode()))):
            return Response(status_code=403)
        response=await call_next(request)
        response.headers.update({"Cache-Control":"no-store","Referrer-Policy":"no-referrer",
            "Content-Security-Policy":"default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'"})
        return response

    @app.get("/desk/assignment")
    def assignment():
        return dict(pool=desk.pool,actor=desk.actor,action=desk.action,ids=list(desk.bound),
                    taxonomy=w.read(w.HERE/"taxonomy.json"))

    @app.get("/desk/record/{ident}")
    def get(ident:str):
        try:
            return desk.load(ident)
        except ValueError as e:
            raise HTTPException(409,str(e)) from None

    @app.post("/desk/record/{ident}/{mode}")
    def save(ident:str,mode:str,draft:Draft):
        try:
            return desk.save(ident,draft,mode)
        except ValidationError as e:
            raise HTTPException(422,e.errors()[0]["msg"]) from None
        except (ValueError,KeyError,IndexError,AttributeError,TypeError) as e:
            raise HTTPException(409,str(e)) from None

    @app.get("/")
    def home():
        return FileResponse(WEB/"phase7.html")
    app.mount("/assets",StaticFiles(directory=WEB/"assets",check_dir=False))
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("audit")
    q=sub.add_parser("queue")
    q.add_argument("--clearance",type=Path)
    q.add_argument("--out",type=Path,required=True)
    s=sub.add_parser("serve")
    s.add_argument("--private",required=True,type=Path)
    s.add_argument("--actor",required=True)
    s.add_argument("--action",required=True,choices=ACTIONS)
    s.add_argument("--pool",required=True,choices=("development","evaluation"))
    choice=s.add_mutually_exclusive_group(required=True)
    choice.add_argument("--ids",nargs="+")
    choice.add_argument("--batch",type=int,choices=range(1,5))
    s.add_argument("--clearance",type=Path)
    s.add_argument("--port",type=int,default=8765)
    args=p.parse_args()
    if args.cmd=="audit":
        print(json.dumps(audit(),indent=2))
        return
    if args.cmd=="queue":
        rows=evaluation_queue(clearance=args.clearance)
        with private_path(args.out).open("x",encoding="utf8",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(QUEUE_FIELDS)
            writer.writerows(rows)
        print(len(rows),"screened assignments, no approvals")
        return
    import uvicorn
    w.check((WEB/"phase7.html").is_file(),"Build the Phase 7 frontend first")
    w.check(args.pool=="development" or not args.batch,"Pilot batches are development only")
    desk=Desk(w.ROOT7,args.private,args.pool,args.actor,args.action,
              args.ids or pilot_batch(args.batch),args.clearance)
    key=secrets.token_urlsafe(32)
    print(f"Open privately http://127.0.0.1:{args.port}/#{key}",flush=True)
    uvicorn.run(application(desk,key,args.port),host="127.0.0.1",port=args.port,access_log=False)


if __name__=="__main__":
    main()
