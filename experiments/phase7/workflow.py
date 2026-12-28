"""Custodian-operated local review. Stores only Phase 7 events in work/."""
import argparse,sqlite3,sys
from contextlib import contextmanager,closing
from .annotation import *

ROOT7=HERE/"work"
ACTIONS={"first":"annotator","second":"annotator","adjudicate":"adjudicator",
         "approve":"approver","reject":"reviewer","revise":"annotator","return":"adjudicator"}
TOKEN=r"[a-z0-9][a-z0-9_-]{2,47}"


def token(s):
    check(isinstance(s,str) and re.fullmatch(TOKEN,s) and s not in {"unknown","none","ai","bot","system","pending","anonymous","auto","test","model"},
          "Use a registered pseudonymous code in lower case")
    return s


def initialize(root=ROOT7):
    root.mkdir(parents=True,exist_ok=False)
    with closing(sqlite3.connect(root/"registry.db")) as db:
        db.executescript("""
        CREATE TABLE registry(id TEXT PRIMARY KEY,canon TEXT UNIQUE,pool TEXT,source TEXT UNIQUE,
                              speaker TEXT,family TEXT,grams TEXT);
        CREATE TABLE masks(id TEXT,pool TEXT,hash TEXT);
        CREATE TABLE locks(name TEXT PRIMARY KEY,body TEXT);
        """)
    for pool in POOLS:
        (root/pool).mkdir()
        with closing(sqlite3.connect(root/pool/"records.db")) as db:
            db.executescript("""
            CREATE TABLE records(id TEXT PRIMARY KEY,body TEXT);
            CREATE TABLE events(id TEXT,rev INTEGER,body TEXT,PRIMARY KEY(id,rev));
            """)
    for r in read(HERE/"candidate_queue.json")["records"]:
        ident=r["id"]
        register("development",r["text"],dict(origin="pilot",source=ident,speaker="pilot",family=ident),
                 None,root,pilot=True)
    (root/"ready").write_text(MARK,encoding="utf8")


@contextmanager
def connection(pool,root=ROOT7,initial=False):
    check(pool in POOLS,"Unknown pool")
    check(initial or (root/"ready").is_file(),"Initialize once before intake")
    db=sqlite3.connect((root/"registry.db").as_uri()+"?mode=rw",uri=True,timeout=10)
    try:
        db.execute("ATTACH DATABASE ? AS local",((root/pool/"records.db").as_uri()+"?mode=rw",))
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    finally:
        db.close()


def unlocked(db):
    check(not db.execute("SELECT 1 FROM locks").fetchone(),"Study already sealed")


def append(db,r,events,action,status,actor,role,**extra):
    obj=dict(id=r["id"],designation=MARK,role=role,actor=actor,utc=now(),action=action,status=status,
             revision=len(events)+1,previous=events[-1]["digest"] if events else sha(packed(r)),**extra)
    obj["digest"]=sha(packed(obj))
    db.execute("INSERT INTO local.events VALUES(?,?,?)",(r["id"],obj["revision"],packed(obj)))
    events.append(obj)
    return status


def register(pool,text,info,actor,root=ROOT7,pilot=False):
    check(isinstance(text,str) and text.strip() and canonical(text),"Empty text")
    ident="p7-"+sha(text)[:20]
    if pilot:
        check(pool=="development" and actor is None and info["origin"]=="pilot" and
              any(x["text"]==text and x["id"]==ident for x in read(HERE/"candidate_queue.json")["records"]),"Pilot restriction")
    else:
        token(actor)
        check(set(info)=={"origin","source","speaker","family","consent","privacy_checked","fresh","independent"}
              and info["origin"]=="new_internal_human" and
              all(info[k] is True for k in ("consent","privacy_checked","fresh","independent")),"Ineligible source")
    h=sha(canonical(text))
    check(h not in read(HERE/"exclusions.json")["known_texts"],"Historical reuse. Halt intake.")
    source,speaker,family=[sha(token(info[k])) for k in ("source","speaker","family")]
    g=grams(text)
    with connection(pool,root,pilot) as db:
        unlocked(db)
        for key,can,other,src,who,group,old in db.execute("SELECT * FROM registry"):
            check(key!=ident and can!=h and src!=source and ratio(g,set(json.loads(old)))<.70,"Duplicate or near duplicate. Halt intake.")
            check(other==pool or (speaker!=who and family!=group),"Speaker or family overlap. Halt intake.")
        db.execute("INSERT INTO registry VALUES(?,?,?,?,?,?,?)",(ident,h,pool,source,speaker,family,packed(sorted(g))))
        r=dict(id=ident,text=text,pool=pool,sha256=sha(text),provenance=info,designation=MARK)
        db.execute("INSERT INTO local.records VALUES(?,?)",(ident,packed(r)))
        events=[]
        role="queue_loader" if pilot else "custodian"
        append(db,r,events,"intake","candidate",actor,role)
        append(db,r,events,"queue","pending_review",actor,role)
    return ident


def history(db,ident):
    row=db.execute("SELECT body FROM local.records WHERE id=?",(ident,)).fetchone()
    check(row,"No such record here")
    r=json.loads(row[0])
    events=[]
    last=sha(packed(r))
    for body, in db.execute("SELECT body FROM local.events WHERE id=? ORDER BY rev",(ident,)):
        e=json.loads(body)
        h=e.pop("digest")
        check(e["id"]==ident and e["previous"]==last and h==sha(packed(e)) and e["revision"]==len(events)+1,"History damage")
        e["digest"]=last=h
        events.append(e)
    check(len(events)>=2 and r["sha256"]==sha(r["text"]),"Source or history damage")
    return r,events


def current(events):
    reviews=[]
    for e in events:
        if e["action"]=="return":
            reviews=[]
        elif e["action"] in ("first","second"):
            reviews.append(e)
        elif e["action"]=="revise":
            reviews[-1]=e
    return reviews


def state(events):
    return events[-1]["status"]


def authorize(events,action,actor):
    token(actor)
    check(action in ACTIONS,"Invalid decision")
    status=state(events)
    check(status not in ("approved","rejected"),"Terminal decision")
    reviews=current(events)
    submitters={e["actor"] for e in events if e["role"]=="annotator"}
    adjudicators={e["actor"] for e in events if e["role"]=="adjudicator"}
    check(actor!=events[0]["actor"],"Collector cannot review")
    if action in ("first","second"):
        check((action,status) in [("first","pending_review"),("second","reviewed")],"Unexpected step")
        check(len(reviews)==int(action=="second") and actor not in adjudicators and
              not any(d["actor"]==actor for d in reviews),"Two independent reviewers required")
        check(not any(e["action"]=="return" for e in events) or actor not in submitters,
              "A returned case needs a fresh blind pair")
    elif action=="revise":
        check(status=="reviewed" and len(reviews)==1 and actor==reviews[0]["actor"],"Revision window closed")
    elif action in ("adjudicate","return"):
        check(status=="reviewed" and len(reviews)==2 and actor not in submitters,"Separate adjudicator required")
    elif action=="approve":
        check(status=="adjudicated" and actor not in submitters|adjudicators,"Separate signoff required")
    elif action=="reject":
        check(actor not in submitters|adjudicators,"Independent rejection required")
    return reviews


def packet(pool,ident,action,actor,root=ROOT7):
    with connection(pool,root) as db:
        unlocked(db)
        r,h=history(db,ident)
        reviews=authorize(h,action,actor)
        form=dict(designation=MARK,id=ident,revision=len(h),source_sha256=r["sha256"],text=r["text"],
                  codepoints=codepoints(r["text"]),action=action,actor=actor,reason="",annotation=blank())
        if action in ("adjudicate","return"):
            form["reviews"]=[e["annotation"] for e in reviews]
            form["disagreements"]=differences(*form["reviews"])
        if action in ("reject","return"):
            form["annotation"]=None
        if action in ("approve","revise"):
            form["annotation"]=h[-1]["annotation"]
        return form


def submit(pool,form,actor,root=ROOT7):
    action=form["action"]
    with connection(pool,root) as db:
        unlocked(db)
        r,h=history(db,form["id"])
        reviews=authorize(h,action,actor)
        check(actor==form["actor"] and form["source_sha256"]==r["sha256"] and form["text"]==r["text"]
              and form["revision"]==len(h),"Stale or changed form")
        a=form["annotation"]
        why=form["reason"]
        check(isinstance(why,str) and why.strip(),"Document the decision")
        delta=None
        if action in ("reject","return"):
            check(a is None,"No annotations on rejection")
            status="rejected" if action=="reject" else "pending_review"
        else:
            validate(r,a)
            status="reviewed"
            if action=="second":
                delta=differences(reviews[0]["annotation"],a)
            if action=="adjudicate":
                delta=differences(*(e["annotation"] for e in reviews))
                status="adjudicated"
            if action=="approve":
                check(packed(a)==packed(h[-1]["annotation"]),"Cannot edit at signoff")
                if pool=="evaluation":
                    check(r["provenance"]["origin"]=="new_internal_human","No pilot evaluation")
                # Masked segment templates across pools. Ignore pure placeholders and short fillers.
                forms={sha(x) for x in templates(dict(text=r["text"],**a)) if len(x.split())>=4}
                for key in forms:
                    check(not db.execute("SELECT 1 FROM masks WHERE hash=? AND pool<>?",(key,pool)).fetchone(),
                          "Shared template. Halt review.")
                    db.execute("INSERT INTO masks VALUES(?,?,?)",(r["id"],pool,key))
                status="approved"
        return append(db,r,h,action,status,actor,ACTIONS[action],annotation=a,reason=why,
                      disagreements=delta,human_attested=True)


def summary(db):
    states=Counter({s:0 for s in STATES})
    coverage=defaultdict(Counter)
    pairs=0
    different=0
    one=0
    for ident, in db.execute("SELECT id FROM local.records"):
        _,h=history(db,ident)
        states[state(h)]+=1
        reviews=current(h)
        if len(reviews)==1:
            one+=1
        if len(reviews)==2:
            pairs+=1
            different+=int(bool(reviews[1]["disagreements"]))
        if state(h)=="approved":
            a=h[-1]["annotation"]
            requests={s["intent"] for s in a["segments"] if s["intent"]!="no_task"}
            coverage["task_count"][str(len(requests))]+=1
            for key in ("language","dialect","orthography","script_style"):
                coverage[key][a[key]]+=1
            coverage["intent"].update(s["intent"] for s in a["segments"])
            coverage["slot"].update(s["name"] for s in a["slots"])
            coverage["ownership"].update(s["ownership"] for s in a["slots"])
    return dict(counts=states,single_review=one,paired=pairs,disagreements=different if pairs else None,
                disagreement_rate=different/pairs if pairs else None,approved_coverage=coverage)


def freeze(actor,root=ROOT7):
    token(actor)
    with connection("evaluation",root) as db:
        unlocked(db)
        stats=summary(db)
        check(stats["counts"]["approved"]>=300,"Independent target not met. No seal.")
        check(all(n==0 for k,n in stats["counts"].items() if k not in ("approved","rejected")),"Unresolved cases")
        coverage=stats["approved_coverage"]
        check(all(coverage["slot"][k] for k in SLOTS) and coverage["ownership"]["ambiguous"]
              and coverage["task_count"]["1"] and any(int(n)>=2 for n in coverage["task_count"])
              and coverage["orthography"]["arabizi"] and coverage["language"]["mixed"]
              and all(coverage["dialect"][d] for d in ("jordanian","syrian","msa")),
              "Missing required evaluation strata")
        plan=read(HERE/"references.json")
        check(digest(P6/"fingerprints.json")==plan["phase6_index"]==INDEX and
              read(P6/"intervention_lock.json")["train_pairs"]==plan["train_pairs"],"Filter drift")
        for name,ref in plan["checkpoints"].items():
            check(digest(ROOT/ref["path"])==ref["sha256"],"Reference weight drift")
        observed=set(read(HERE/"exclusions.json")["fine_tuning_values"])
        unseen=0
        rows={}
        for ident, in db.execute("SELECT id FROM local.records ORDER BY id"):
            r,h=history(db,ident)
            if state(h)=="approved":
                check(r["provenance"]["origin"]=="new_internal_human" and len(current(h))==2,"Invalid provenance")
                check(actor not in {e["actor"] for e in h},"Independent custodian required")
                unseen+=sum(sha(canonical(s["value"])) not in observed for s in h[-1]["annotation"]["slots"])
                rows[ident]=h[-1]["digest"]
        check(unseen>0,"No unseen values")
        lock=dict(designation=MARK,utc=now(),actor=actor,rows=rows,summary=stats,unseen=unseen,
                  protocol=digest(HERE/"EVALUATION_PROTOCOL.md"),references=digest(HERE/"references.json"))
        db.execute("INSERT INTO locks VALUES('seal',?)",(packed(lock),))
        return sha(packed(lock))


def cli():
    p=argparse.ArgumentParser(description=MARK)
    p.add_argument("command",choices=["init","intake","status","form","submit","seal"])
    p.add_argument("--pool",choices=POOLS)
    p.add_argument("--actor")
    p.add_argument("--action",choices=ACTIONS)
    p.add_argument("--id")
    a=p.parse_args()
    if a.command=="init":
        initialize()
        return
    check(a.pool in POOLS,"Specify a pool")
    if a.command=="status":
        with connection(a.pool) as db:
            print(packed(summary(db)))
        return
    token(a.actor)
    folder=ROOT7/a.pool
    if a.command=="form":
        form=packet(a.pool,a.id,a.action,a.actor)
        path=folder/f"{form['id']}-{a.actor}-{form['revision']}.json"
        with path.open("x",encoding="utf8") as f:
            json.dump(form,f,ensure_ascii=False,indent=2)
        print(path)
        return
    check(sys.stdin.isatty(),"Interactive human confirmation required")
    if a.command=="intake":
        obj=read(folder/"intake.json")
        check(input("Confirm real internal provenance, consent, privacy and independence. Type INTAKE: ")=="INTAKE","Cancelled")
        print(register(a.pool,obj["text"],obj["provenance"],a.actor))
    elif a.command=="submit":
        check(re.fullmatch("p7-[0-9a-f]{20}",a.id or ""),"Invalid identifier")
        with connection(a.pool) as db:
            _,h=history(db,a.id)
        form=read(folder/f"{a.id}-{a.actor}-{len(h)}.json")
        check(form["id"]==a.id and a.action==form["action"],"Mismatched action")
        check(input(f"Attest your own human decision for {a.id}. Type {a.action}: ")==a.action,"Cancelled")
        print(submit(a.pool,form,a.actor))
    else:
        check(a.pool=="evaluation" and input("Confirm independent coverage and frozen plan. Type SEAL: ")=="SEAL","Cancelled")
        print(freeze(a.actor))


if __name__=="__main__":
    cli()
