"""Offline, authored regression probes only. Never reads a dataset, review pool or evaluation lock."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

from src.api.careers import Input, analyze
from src.data.taxonomy import (IntentTypeV2, DialogueActType, SlotTypeV2, EmotionType,
                               LanguageTypeV2, DialectType, ScriptStyleType, OrthographyType)

AXES = dict(language=LanguageTypeV2, dialect=DialectType, script_style=ScriptStyleType,
            orthography=OrthographyType)
STATUS = "Experimental / Weakly Supervised / Not Approved"


def probe(parts, entities=(), feelings="neutral", language="arabic", dialect="msa",
          script="arabic_script", spelling="standard_arabic"):
    """Each part is an independent request or social act. Entities specify location and owner separately."""
    text = " ".join(p[0] for p in parts)
    segs, slots = [], []
    cursor = 0
    for i, (quote, intent, act) in enumerate(parts, 1):
        end = cursor+len(quote)
        segs.append(dict(start=cursor,end=end,value=quote,segment_id=f"s{i}",intent=intent,dialogue_act=act))
        cursor=end+1
    for location, name, value, owner in entities:
        s = segs[location-1]
        a = s["start"] + s["value"].index(value)
        slots.append(dict(start=a,end=a+len(value),value=value,name=name,segment_id=f"s{owner}" if owner else None))
    return text, dict(segments=segs,slots=slots,emotion=[dict(label=k,evidence=None) for k in feelings.split()],
                      language=language,dialect=dialect,script_style=script,orthography=spelling)


PROBES = {
    "fees": probe([("كم تبلغ رسوم التمريض؟","ask_tuition_fees","question")],[(1,"major","التمريض",1)]),
    "two_tasks": probe([("أين تقع جامعة الندى؟","ask_university_location","question"),
                        ("هل توجد منح؟","ask_scholarship","question")],[(1,"university","جامعة الندى",1)]),
    "repeat": probe([("كم راتب المحاسب؟","ask_salary","question"),("كم راتب المدقق؟","ask_salary","question")],
                    [(1,"job_title","المحاسب",1),(2,"job_title","المدقق",2)]),
    "shared": probe([("ما معدل قبول الصيدلة؟","ask_admission_score","question"),
                     ("وكم رسومها؟","ask_tuition_fees","question")],[(1,"major","الصيدلة",None)]),
    "detail": probe([("هل تتوفر منح لدراسة الفيزياء في إربد؟","ask_scholarship","question")],
                    [(1,"major","الفيزياء",1),(1,"city","إربد",1)]),
    "dialect": probe([("هسّا قديش رسوم الهندسة يا زلمة؟","ask_tuition_fees","question")],
                     [(1,"major","الهندسة",1)],dialect="jordanian",spelling="informal_arabic"),
    "arabizi": probe([("shu mawad handaset el bi2a?","ask_major_courses","question")],
                     [(1,"major","handaset el bi2a",1)],dialect="unknown",script="latin_script",spelling="arabizi"),
    "english": probe([("What skills does a lab technician need?","ask_job_requirements","question")],
                     [(1,"job_title","lab technician",1)],language="english",dialect="not_applicable",
                     script="latin_script",spelling="standard_english"),
    "switch": probe([("هل توجد منح؟","ask_scholarship","question"),
                     ("How much is tuition?","ask_tuition_fees","question")],
                    language="mixed",script="mixed_arabic_latin",spelling="mixed"),
    "short": probe([("شكراً","no_task","thanks")],feelings="gratitude",dialect="unknown",spelling="unknown"),
    "affect": probe([("أنا حزين وغاضب جداً.","no_task","statement")],feelings="sadness anger"),
    "social": probe([("شكراً لمساعدتك!","no_task","thanks"),("ما مواد الرياضيات؟","ask_major_courses","question")],
                    [(2,"major","الرياضيات",2)],feelings="gratitude"),
}


def spans(p):
    return p["segments"] + p["slots"] + [e["evidence"] for e in p["emotion"] or [] if e["evidence"]]


def exact(text,s):
    a,b=s["start"],s["end"]
    return type(a) is int and type(b) is int and 0<=a<b<=len(text) and text[a:b]==s["value"]


def valid(text,p):
    if not p or not p["segments"] or not all(exact(text,s) for s in spans(p)):
        return False
    owners={}
    last=0
    for s in p["segments"]:
        a,b=s["start"],s["end"]
        if a<last or text[last:a].strip() or not s["segment_id"] or s["segment_id"] in owners:
            return False
        IntentTypeV2(s["intent"])
        DialogueActType(s["dialogue_act"])
        owners[s["segment_id"]]=(a,b)
        last=b
    if text[last:].strip():
        return False
    last=0
    for s in sorted(p["slots"],key=lambda s:s["start"]):
        SlotTypeV2(s["name"])
        a,b=s["start"],s["end"]
        inside=[k for k,(x,y) in owners.items() if x<=a<b<=y]
        if a<last or not inside or s["segment_id"] not in [None,*inside]:
            return False
        last=b
    for key,enum in AXES.items():
        enum(p[key])
    feelings=[EmotionType(e["label"]) for e in p["emotion"] or []]
    return len(set(feelings))==len(feelings) and not (len(feelings)>1 and set(feelings)&{"neutral","unknown"})


def keys(p):
    segs=p["segments"]
    owner={s["segment_id"]:(s["start"],s["end"]) for s in segs}
    linked={(s["name"],s["start"],s["end"],owner.get(s["segment_id"])) for s in p["slots"]}
    return dict(segmentation=set(owner.values()),
                intent={(s["start"],s["end"],s["intent"]) for s in segs},
                act={(s["start"],s["end"],s["dialogue_act"]) for s in segs},
                slots={s[:3] for s in linked},owned=linked,nullable={s for s in linked if s[-1] is None},
                emotion={e["label"] for e in p["emotion"] or []})


def summarize(rows):
    totals={}
    hits={k:0 for k in (*AXES,"structure","full","multi_full","emotion_set","fasttext_top1")}
    count=multi=matched=seen=evidence=0
    times=[]
    for row in rows:
        text,ref=PROBES[row["case"]]
        p=row["prediction"]
        times.append(row["latency_ms"])
        count+=1
        is_multi=sum(s["intent"]!="no_task" for s in ref["segments"])>1
        multi+=is_multi
        if p:
            for span in spans(p):
                matched+=exact(text,span)
                seen+=1
            evidence+=sum(bool(e["evidence"]) for e in p["emotion"] or [])
        try:
            ok=valid(text,p)
        except (KeyError,TypeError,ValueError):
            ok=False
        hits["structure"]+=ok
        got=keys(p) if ok else {}
        missed=[]
        for key,want in keys(ref).items():
            pred=got.get(key,set())
            t=totals.setdefault(key,dict(tp=0,predicted=0,expected=0))
            t["tp"]+=len(want&pred)
            t["predicted"]+=len(pred)
            t["expected"]+=len(want)
            if pred!=want:
                missed.append(key)
            elif key=="emotion":
                hits["emotion_set"]+=1
        for key in AXES:
            if ok and p[key]==ref[key]:
                hits[key]+=1
            else:
                missed.append(key)
        if p and p.get("language_candidates"):
            lid=p["language_candidates"][0][0]
            hits["fasttext_top1"]+=({"ar":"arabic","arz":"arabic","en":"english"}.get(lid)==ref["language"])
        if ok and not missed and not p.get("unmapped"):
            hits["full"]+=1
            hits["multi_full"]+=is_multi
        row["missed"]=missed
    if not any((r["prediction"] or {}).get("language_candidates") for r in rows):
        del hits["fasttext_top1"]
    for t in totals.values():
        den=t["predicted"]+t["expected"]
        t["f1"]=round(2*t["tp"]/den,5) if den else None
    return dict(messages=count,multi=multi,hits=hits,micro=totals,exact_source=[matched,seen],
                evidence_spans=evidence,first_ms=times[0],
                subsequent_median_ms=statistics.median(times[1:]) if count>1 else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=["marbert","marbert_control","qwen","marbert_qwen"])
    parser.add_argument("cases",nargs="*")
    args=parser.parse_args()
    cases=args.cases or list(PROBES)
    if any(k not in PROBES for k in cases) or len(set(cases))!=len(cases):
        parser.error("Use distinct names from PROBES")
    runtime=dict(python=platform.python_version(),platform=platform.platform())
    if args.model!="qwen":
        import torch
        from src.models.local_stack import device_for
        import os
        runtime.update(torch=torch.__version__,requested=os.getenv("NLU_DEVICE","cpu"))
        if device_for(runtime["requested"])=="cuda":
            torch.cuda.reset_peak_memory_stats()
            runtime.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda)
    groups={}
    for case in cases:
        text,ref=PROBES[case]
        if not valid(text,ref):
            raise ValueError(case)
        for r in analyze(Input(text=text,model=args.model),None)["results"]:
            groups.setdefault(r["model"],[]).append(dict(case=case,**r))
    if "gpu" in runtime:
        torch.cuda.synchronize()
        runtime.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if "qwen" in groups:
        import requests
        with requests.Session() as session:
            session.trust_env=False
            try:
                ps=session.get("http://127.0.0.1:11434/api/ps",timeout=5,allow_redirects=False).json()
                runtime["ollama"]=[{k:m.get(k) for k in ("name","digest","size","size_vram","context_length")}
                                   for m in ps["models"] if m["name"]=="qwen3.5:4b"]
            except (requests.RequestException,KeyError,ValueError):
                runtime["ollama"]=None
    print(json.dumps(dict(status=STATUS,labels="authored synthetic expectations only",runtime=runtime,
                          script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          metrics={m:summarize(rows) for m,rows in groups.items()},runs=groups),
                     ensure_ascii=True,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
