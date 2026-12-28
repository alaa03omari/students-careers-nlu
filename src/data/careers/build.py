"""Build isolated, unapproved candidate batches. No model, network or legacy test reader."""
import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from src.data.taxonomy import IntentTypeV2
from src.data.v2_schemas import DatasetRecordV2
from src.data.v2_normalization import normalize_with_offsets, original_span_to_normalized, MappingStatus

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = ROOT / "data/careers_candidates"
SEALED = ROOT / "data/protected-test-careers"
TARGET = {"train":1411, "validation":302, "test":303}
INTENTS = dict(zip("xapufsrclmozn", (i.value for i in IntentTypeV2), strict=True))
ACT = dict(g="greeting", t="thanks", b="apology", d="statement", h="complaint", k="acknowledgment",
           q="question", r="request", y="confirmation", w="farewell", j="correction",
           e="disagreement", v="clarification_request")
NAMES = dict(M="major", U="university", J="job_title", C="city", D="degree_level",
             I="industry", P="country", Y="admission_year")
LEX = defaultdict(list)
for line in (HERE / "lexicon.txt").read_text(encoding="utf8").splitlines():
    LEX[line[0]].append(line[2:].split("|"))
# Seven verbatim ar-SA training utterances from AmazonScience/massive.
# © Amazon.com, Inc. or its affiliates. CC BY 4.0, project labels added.
# https://huggingface.co/datasets/AmazonScience/massive
# https://creativecommons.org/licenses/by/4.0/ (see models/README.md)
MASSIVE = {
    "6449": ("وظيفة في منطقتي تناسب مهاراتي", "o", "r", None, "unknown"),
    "7370": ("حدث التقويم حقي بفعالية جامعة أم القرى في شهر مارس", "z", "r", "جامعة أم القرى", "unknown"),
    "8554": ("امسح حفلة التخرج في الجامعة يوم الربوع", "z", "r", None, "unknown"),
    "12208": ("جامعة الملك عبد العزيز", "n", "d", "جامعة الملك عبد العزيز", "unknown"),
    "15394": ("اعترض على مكتب التوظيف عن طول خط الانتظار", "z", "r", None, "unknown"),
    "15770": ("هل أرسلت لي جامعة الملك عبد العزيز اي ايميلات", "z", "q", "جامعة الملك عبد العزيز", "unknown"),
    "16476": ("شوف الإيميلات اللي من جامعة الملك عبد العزيز", "z", "r", "جامعة الملك عبد العزيز", "unknown"),
}
ORIGIN = dict(source="AmazonScience/massive", locale="ar-SA", partition="train",
              revision="ed58ac423a2f4121720918bf5301577edce4ffd3",
              card_revision="ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740",
              license="CC-BY-4.0", transformation="verbatim utterance, independently proposed project labels")
def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()

def canonical(text):
    decomposed = unicodedata.normalize("NFKD", text.casefold().replace("ـ", ""))
    return " ".join(re.findall(r"\w+", "".join(c for c in decomposed if not unicodedata.combining(c))))

def grams(text):
    return {text[i:i+3] for i in range(max(1,len(text)-2))}

class Index:
    """Exact Jaccard threshold search via shared trigrams, including masked forms."""
    def __init__(self):
        self.inv = defaultdict(list)
        self.sizes = []
        self.exact = set()

    def add(self, text):
        self.exact.add(text)
        g = grams(text)
        for term in g:
            self.inv[term].append(len(self.sizes))
        self.sizes.append(len(g))

    def conflict(self, text, threshold):
        if text in self.exact:
            return True
        g = grams(text)
        shared = Counter(j for term in g for j in self.inv[term])
        return any(n >= threshold * (len(g)+self.sizes[j]-n) for j,n in shared.items())

def profiles(style, text):
    if style == "english":
        return "not_applicable", "english", "latin_script", "standard_english"
    if style == "arabizi":
        return "unknown", "arabic", "latin_script", "arabizi"
    if style == "mixed":
        return "unknown", "mixed", "mixed_arabic_latin", "mixed"
    if style == "msa":
        return style, "arabic", "arabic_script", "standard_arabic"
    # Dialect cues are proposals. Neither the country slot nor the locale is a label.
    cues = {"jordanian":"هسا|بطلعلي|التنافس|عالعادي|قديش وقف|بالمرة|بنزلي|تبعت|سكّر",
            "palestinian":"إيش|هلّا|الدار|بعثتلكم|غلّبتكم|بطلّع",
            "syrian":"شلون فيني|كتير|هلق|فيكن|لحتى|معاش|مفاضلة|صايرة",
            "lebanese":"قدّي|قدي |مرسي|عم بعت|فيّي|يلّي|عندن|فيكن|بدن|إمضي",
            "egyptian":"إيه|كام|عايز|أوي|إزاي|اللي فاتت|ينفع|مبقتش|إزيكم|هحوّل|بتاع|المكوجي|هيشتغل",
            "iraqi":"شكد|أكو|اكو|هسه|گ|هواية|شنو|كلش|شلونكم|وياي",
            "saudi":"وش |التّرم|مرة من|موزونة|أبي |الحين|ترم|وجيهكم"}
    dialect = style if style in cues and re.search(cues[style],text) else "unknown"
    return dialect,"arabic","arabic_script","informal_arabic"

def record(parts, style, split, family, source=None):
    text = ""
    segments, slots, comparisons, evidence = [], [], [], []
    for i,(body, intent, act, emotions, spans) in enumerate(parts,1):
        if text:
            text += " "
        a = len(text)
        text += body
        sid = f"s{i}"
        segments.append(dict(segment_id=sid,start=a,end=len(text),intent=INTENTS[intent],dialogue_act=ACT[act]))
        for e in emotions:
            evidence.append(dict(label=e,start=a,end=len(text),quote=body))
        members = []
        for code,val,start in spans:
            slot_id = f"e{len(slots)+1}"
            slots.append(dict(slot_id=slot_id,name=NAMES[code],value=val,start=a+start,end=a+start+len(val),
                              segment_id=None if intent=="n" else sid))
            if intent=="x" and code in "MIJ":
                members.append(dict(participant_id="p"+slot_id,entity_type="job" if code=="J" else NAMES[code],
                                    slot_id=slot_id,entity_value=val))
        if intent=="x":
            comparisons.append(dict(comparison_id="c"+sid,operation="compare",segment_id=sid,participants=members))
    dialect,lang,script,orth = profiles(style,text)
    norm = normalize_with_offsets(text)
    default = "unknown" if source and source["sample_id"] in {"6449","12208","15394"} else "neutral"
    payload = dict(id="sc-"+digest(text)[:20],schema_version="2.0",text=text,
                   normalized_text=norm.normalized_text,normalization_version=norm.normalization_version,
                   language=lang,dialect=dialect,script_style=script,orthography=orth,split=split,
                   emotion=sorted({e["label"] for e in evidence}) or [default],
                   segments=segments,slots=slots,comparisons=comparisons)
    return dict(record=payload,group=family,emotion_evidence=evidence,
                status="imported_candidate" if source else "generated_candidate",
                provenance=source or dict(source="internal",method="authored composition",family=family))

def validate(row):
    r = DatasetRecordV2.model_validate(row["record"])
    result = normalize_with_offsets(r.text)
    for e in row["emotion_evidence"]:
        if r.text[e["start"]:e["end"]]!=e["quote"] or e["label"] not in r.emotion:
            raise ValueError("Bad emotion evidence")
        if original_span_to_normalized(result,e["start"],e["end"]).status != MappingStatus.MAPPED:
            raise ValueError("Unmappable emotion evidence")
    if {e["label"] for e in row["emotion_evidence"]} != set(r.emotion)-{"neutral","unknown"}:
        raise ValueError("Missing emotion evidence")
    return r

def render(line, style, values):
    if line.startswith("."):
        meta,body=line[1:].split(" ",1)
        return body,"n",meta[0],meta[2:].split(",") if "+" in meta else [],[]
    intent,act = line[0], "r" if line[1]=="!" else "q"
    pattern=line[2:]
    if style=="english":
        pattern=re.sub(r"(?<!in )(?<!into )(?<!across )\bI\b","i",pattern)
    pattern=pattern.replace("بـU","بU").replace("بـM","بM").replace("بـK","بK").replace("بـI","بI")
    spans=[]
    body=""
    stop=0
    for match in re.finditer(r"(?<![A-Za-z])[MNUJHCIKPDY](?![A-Za-z])",pattern):
        code=match[0]
        value=values[code]
        body+=pattern[stop:match.start()]
        if style=="english":
            if value[0].lower() in "aeiou":
                body=re.sub(r"\ba $","an ",body)
            if value.startswith("the ") and body.endswith("the "):
                value=value[4:]
        spans.append(({"H":"J","N":"M","K":"I"}.get(code,code),value,len(body)))
        body+=value
        stop=match.end()
    body+=pattern[stop:]
    if style=="english":
        body=re.sub(r"\bi\b","I",body)
    return body,intent,act,[],spans

def sample_values(rng,style):
    lang=1 if style=="english" else 2 if style=="arabizi" else 0
    v={}
    for key,options in LEX.items():
        x,y=rng.sample(options,2)
        v[key]=x[lang]
        if key in "MJI":
            v[dict(M="N",J="H",I="K")[key]]=y[lang]
    return v

def forms(r):
    masked=r["text"]
    for s in reversed(r["slots"]):
        masked=masked[:s["start"]]+" "+s["name"]+" "+masked[s["end"]:]
    return canonical(r["text"]),canonical(masked)

def prior():
    base=ROOT/"data"
    for p in [*sorted((base/"gold_examples/annotations").glob("*.jsonl")),
              *sorted((base/"processed").glob("weak-label-*/train.jsonl")),
              *sorted((base/"processed").glob("weak-label-*/validation.jsonl"))]:
        for line in p.read_text(encoding="utf8").splitlines():
            x=json.loads(line)
            if x.get("split")=="test":
                raise ValueError("Unexpected split")
            yield canonical(x["text"])

def create():
    rng=random.Random(27122026)
    raw,masked=Index(),Index()
    for text in prior():
        raw.add(text)
    rows=[]
    rejected=Counter()
    def offer(row):
        a,b=forms(row["record"])
        if raw.conflict(a,.70):
            rejected["raw"]+=1
            return False
        if masked.conflict(b,.74):
            rejected["masked"]+=1
            return False
        raw.add(a)
        masked.add(b)
        rows.append(row)
        return True

    for key,(text,intent,act,u,style) in MASSIVE.items():
        slots=[("U",u,text.index(u))] if u else []
        item=record([(text,intent,act,[],slots)],style,"train","HF-ar-SA",dict(ORIGIN,sample_id=key))
        if key=="12208":
            item["record"]["orthography"]="standard_arabic"
        if not offer(item):
            raise ValueError("Import needs independent screening")

    for split,total in TARGET.items():
        path=(SEALED if split=="test" else HERE)/(split+".txt")
        blocks=path.read_text(encoding="utf8").strip().split("\n\n")
        per,extra=divmod(total-(len(MASSIVE) if split=="train" else 0),len(blocks))
        for idx,block in enumerate(blocks):
            style,*pool=block.splitlines()
            style=style[2:]
            family=digest(block)[:16]
            context=[s for s in pool if s.startswith(".")]
            tasks=[s for s in pool if s not in context]
            normal=[s for s in tasks if not s.startswith("z")]
            plans=[(c,) for c in context]+[(q,) for q in tasks]
            prefixes=[c for c in context if c[1] not in "wv"]
            pairs=[(c,q) for c in prefixes for q in tasks if q[0]!="z" or c[1] in "gbt"]
            requests=[(a,b) for a,b in combinations(normal,2)
                      if not (a[0]=="x" and b[0]=="x")]
            long=[(c,a,b) for a,b in requests for c in prefixes]
            for bank in (pairs,requests,long):
                rng.shuffle(bank)
            target=per+(idx<extra)
            plans+=pairs[:int(.30*target)]+requests[:int(.26*target)]
            plans+=long
            accepted=0
            counts=Counter()
            for plan in plans:
                if accepted==target:
                    break
                if any(counts[line]>=14 for line in plan):
                    continue
                values=sample_values(rng,style)
                parts=[render(t,style,values) for t in plan]
                # Do not issue two different questions about a different pair by accident.
                if offer(record(parts,style,split,family)):
                    accepted+=1
                    counts.update(plan)
            if accepted!=target:
                raise ValueError((split,idx,accepted,target))
    return rows,rejected

def audit(rows):
    counts=Counter()
    axes=defaultdict(Counter)
    families={}
    segments={}
    by_split=defaultdict(Counter)
    ids=set()
    raw,masked=Index(),Index()
    known=set(prior())
    for t in sorted(known):
        raw.add(t)
    for row in rows:
        r=validate(row)
        split=r.split.value
        if families.setdefault(row["group"],split)!=split or r.id in ids:
            raise ValueError("Split family or ID collision")
        ids.add(r.id)
        a,b=forms(row["record"])
        if raw.conflict(a,.70) or masked.conflict(b,.74):
            raise ValueError("Duplicate or near-duplicate")
        raw.add(a)
        masked.add(b)
        for seg in r.segments:
            body=r.text[seg.start:seg.end]
            for slot in reversed(r.slots):
                if seg.start<=slot.start<seg.end:
                    body=body[:slot.start-seg.start]+" SLOT "+body[slot.end-seg.start:]
            if segments.setdefault(canonical(body),split)!=split:
                raise ValueError("Segment template shared between partitions")
            axes["intent"][seg.intent.value]+=1
            axes["dialogue_act"][seg.dialogue_act.value]+=1
        for key in ("language","dialect","script_style","orthography"):
            axes[key][getattr(r,key).value]+=1
        axes["emotion"].update(e.value for e in r.emotion)
        axes["slot"].update(s.name.value for s in r.slots)
        axes["source"][row["provenance"]["source"]]+=1
        by_split[split].update(messages=1,segments=len(r.segments),slots=len(r.slots))
        tasks=[s.intent for s in r.segments if s.intent!="no_task"]
        counts.update(messages=1,segments=len(r.segments),slots=len(r.slots),
                      comparisons=len(r.comparisons),multi_segment=int(len(r.segments)>1),
                      multi_request=int(len(tasks)>1),repeated_intent=int(len(set(tasks))<len(tasks)),
                      multi_emotion=int(len(r.emotion)>1),long_120=int(len(r.text)>=120),
                      no_request=int(not tasks))
        counts[row["status"]]+=1
    if {s:k["messages"] for s,k in by_split.items()}!=TARGET:
        raise ValueError("Wrong partition totals")
    return dict(counts=counts,distribution=axes,splits=by_split,groups=len(families),
                distinct_prior=len(known),distinct_forms=len(masked.exact),shared_groups=0,
                shared_segment_templates=0,near_duplicates=0,duplicates=0,
                human_reviewed=0,approved=0,release="pending_review")

def path_for(split):
    if split not in TARGET:
        raise ValueError("Unknown partition")
    return (SEALED if split=="test" else DEV)/(split+".jsonl")

def encode(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True)

def build(write=False):
    rows,rejected=create()
    stats=audit(rows)
    stats["excluded_proposals"]=rejected
    files={path_for(split):"".join(encode(row)+"\n" for row in rows if row["record"]["split"]==split)
           for split in TARGET}
    stats["sha256"]={p.stem:digest(t) for p,t in files.items()}
    files[DEV/"summary.json"]=json.dumps(stats,ensure_ascii=False,indent=2)+"\n"
    if write:
        if any(p.exists() for p in files):
            raise FileExistsError("Build outputs already exist")
        for p,contents in files.items():
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open("x",encoding="utf8",newline="\n") as f:
                f.write(contents)
    print(encode(stats))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    build(parser.parse_args().write)
