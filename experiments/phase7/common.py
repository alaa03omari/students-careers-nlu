"""Phase 7 is local and experimental. No production routes or dataset writers."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json,re
from experiments.marbert_weak.candidates import canonical,MARK,INTENTS,SLOTS,ROOT,templates
from src.data.taxonomy import LanguageTypeV2,ScriptStyleType,OrthographyType,EmotionType,DialectType,DialogueActType

HERE=Path(__file__).resolve().parent
POOLS=("training","development","evaluation")
STATES=("candidate","pending_review","reviewed","adjudicated","approved","rejected")
P6=HERE.parent/"phase6"
INDEX="6cb68f99ce8b9c35e387498cb1639bae64d0c96a9474875a7c2e3c88823d4ab6"


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()


def packed(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_text("utf8"))


def write(p,**values):
    with p.open("x",encoding="utf8") as f:
        json.dump(dict(designation=MARK,**values),f,indent=2,ensure_ascii=False,allow_nan=False)


def grams(text):
    s=canonical(text)
    return {sha(s[i:i+3])[:16] for i in range(max(1,len(s)-2))}


def ratio(a,b):
    return len(a&b)/max(1,len(a|b))


def vocabulary():
    return dict(intent=INTENTS,slot=SLOTS,**{n:[v.value for v in values] for n,values in
                [("language",LanguageTypeV2),("script_style",ScriptStyleType),("orthography",OrthographyType),
                 ("dialect",DialectType),("emotion",EmotionType),("dialogue_act",DialogueActType)]})
