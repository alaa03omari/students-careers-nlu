"""Local diagnostic inference only. Reuse sealed heads and decoding without reading a dataset."""
import gc
import hashlib
import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast
from transformers.modeling_utils import no_init_weights

from src.data.taxonomy import EmotionType
from src.data.v2_normalization import MappingStatus, normalize_with_offsets, original_span_to_normalized

ROOT = Path(__file__).resolve().parents[2]
STACK = ROOT / "models/stack"
ASSETS = json.loads(Path(__file__).with_name("local_assets.json").read_text("utf8"))
LOCK = threading.RLock()
SEED = 42  # Original reference seed. No validation-based selection.


class AssetError(RuntimeError):
    pass


class LengthError(ValueError):
    pass


@lru_cache(maxsize=32)
def _verify(path, size, mtime, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise AssetError(f"Fingerprint mismatch in {path.name}")


def verify(path, expected):
    try:
        info = path.stat()
        _verify(path, info.st_size, info.st_mtime_ns, expected)
    except OSError as exc:
        raise AssetError(f"Local asset unavailable: {path.name}") from exc


def assets(name):
    for key, digest in ASSETS["sha256"].items():
        if key.startswith(name + "/") and not key.endswith("pytorch_model.bin"):
            verify(STACK / key, digest)
    return STACK / name


def reference():
    file = ROOT / "experiments/phase7/references.json"
    verify(file, ASSETS["references"])
    ref = json.loads(file.read_text("utf8"))
    ckpt = ref["checkpoints"][f"C-{SEED}"]
    path = ROOT / ckpt["path"]
    verify(path, ckpt["sha256"])
    return path, ref["train_pairs"]


@lru_cache(maxsize=2)
def tokenizer(folder):
    return BertTokenizerFast.from_pretrained(folder, local_files_only=True)


def device_for(requested):
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("Unknown diagnostic device")
    if requested != "cpu" and torch.cuda.is_available():
        try:
            if torch.cuda.mem_get_info()[0] >= 2 * 1024**3:
                return "cuda"
        except RuntimeError:
            pass
    return "cpu"


def sequential(fn, requested, *args):
    """One component at a time. Nothing returned retains a model or CUDA tensor."""
    device = device_for(requested)
    try:
        try:
            return fn(*args, device=device), device
        except torch.cuda.OutOfMemoryError:
            if device != "cuda":
                raise
        gc.collect()
        torch.cuda.empty_cache()
        return fn(*args, device="cpu"), "cpu"
    finally:
        if device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()


def _weights(model, path, device):
    # No Python pickle, network or custom checkpoint code. CPU storage is memory mapped.
    model.load_state_dict(load_file(path), strict=True, assign=True)
    return model.eval().to(device)


def encode_input(text, tok, labels, device):
    """Use the exact character/subword projection, with no gold segments or slot supervision."""
    from experiments.marbert_weak.candidates import encode

    enc = tok(text, return_offsets_mapping=True, truncation=False)
    offsets = enc["offset_mapping"]
    if len(offsets) > 512:
        raise LengthError("MARBERT input exceeds 512 tokens")
    if len(offsets) <= 2 or any(a >= b for a, b in offsets[1:-1]):
        raise ValueError("No usable source offsets")
    if any(a[1] > b[0] for a, b in zip(offsets[1:-2], offsets[2:-1])):
        raise ValueError("Overlapping tokenizer offsets")
    row = encode(dict(text=text, segments=[], slots=[], dialect="unknown"), tok, labels)
    x = {k: torch.tensor([row[k]], device=device) for k in ("ids", "chars", "pos", "distance")}
    return row, offsets, x


def semantic_segments(text, offsets, out, labels):
    """Predict independent request boundaries, including adjacent identical intents."""
    end = len(offsets)-1
    starts = [1] + [i for i in range(2, end) if int(out["boundary"][i].argmax()) == 1]
    mapping = normalize_with_offsets(text)
    segments, coords = [], []
    for i, j in zip(starts, starts[1:] + [end]):
        # Include original combining marks and punctuation omitted by the tokenizer.
        a = offsets[i][0] if i > 1 else len(text)-len(text.lstrip())
        b = offsets[j][0] if j < end else len(text)
        while b > a and text[b-1].isspace():
            b -= 1
        if a >= b or original_span_to_normalized(mapping, a, b).status != MappingStatus.MAPPED:
            raise ValueError("Ambiguous segment")
        coords.append((a,b,i,j))
        def classify(head):
            return labels[head][int(out[head][i:j].mean(0).argmax())]
        segments.append(dict(segment_id=f"s{len(segments)+1}", start=a, end=b, value=text[a:b],
                             intent=classify("intent"), dialogue_act=classify("act")))
    return segments, coords, mapping


def decode(text, row, offsets, out, labels, pairs, filtered=True):
    from experiments.phase3.evaluate import attach
    from experiments.phase4.decoding import segmented
    from experiments.phase6.intervene import filter_pairs

    segments, coords, mapping = semantic_segments(text, offsets, out, labels)
    spans = segmented(out["bio"].numpy(), text, coords)
    linked = attach(spans, coords, row, out["link"])
    predicted = [(s["start"],s["end"],s["intent"]) for s in segments]
    kept = filter_pairs(linked, predicted, pairs) if filtered else linked
    owners = {(s["start"],s["end"]):s["segment_id"] for s in segments}
    slots = []
    unmapped = 0
    for name,a,b,owner in sorted(kept, key=lambda z:z[1]):
        if (owner is not None and owner not in owners) or not 0 <= a < b <= len(text):
            raise ValueError("Unresolvable slot")
        if original_span_to_normalized(mapping,a,b).status != MappingStatus.MAPPED:
            unmapped += 1
            continue
        slots.append(dict(name=name,start=a,end=b,value=text[a:b],segment_id=owners.get(owner)))
    return dict(segments=segments, slots=slots, unmapped=unmapped, filtered_count=len(linked)-len(kept),
                dialect=labels["dialect"][int(out["dialect"].argmax())])


def reference_model(folder, path, labels, device):
    from experiments.phase4.context import ContextNetwork
    config = BertConfig.from_pretrained(folder, local_files_only=True)
    with no_init_weights():
        model = ContextNetwork(BertModel(config,add_pooling_layer=False), labels)
    return _weights(model,path,device)


@torch.inference_mode()
def marbert(text, filtered, *, device):
    path,pairs = reference()
    folder = assets("marbert")
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
    if (meta["source"],meta["arm"],meta["production_eligible"]) != ("UBC-NLP/MARBERT","C","false"):
        raise AssetError("Unexpected reference")
    labels = json.loads(meta["labels"])
    row,offsets,x = encode_input(text, tokenizer(folder), labels, device)
    model = reference_model(folder,path,labels,device)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device=="cuda" and torch.cuda.is_bf16_supported()):
        out = {k:v[0].float().cpu() for k,v in model(x).items() if k!="presence"}
    return decode(text,row,offsets,out,labels,pairs,filtered)


def map_emotions(scores):
    """No semantic aliases, calibration or invented source evidence."""
    exact = {e.value for e in EmotionType} & scores.keys()
    active = [k for k in exact if k!="neutral" and scores[k]>=.5]
    if not active:
        active = ["neutral"] if scores.get("neutral",0)>=.5 and not any(
            v>=.5 for k,v in scores.items() if k!="neutral") else ["unknown"]
    return [dict(label=k, evidence=None) for k in sorted(active,key=lambda k:(-scores.get(k,0),k))]


@torch.inference_mode()
def emotions(text, *, device):
    folder = assets("emotion")
    config = BertConfig.from_pretrained(folder,local_files_only=True)
    expected = json.loads((folder/"emotion_config.json").read_text("utf8"))
    if config.problem_type!="multi_label_classification" or config.num_labels!=28 or any(
        expected[f"label_{i}"]!=n or config.label2id[n]!=i for i,n in config.id2label.items()
    ):
        raise AssetError("Inconsistent label order")
    inputs = tokenizer(folder)(text, truncation=False, return_tensors="pt")
    if inputs["input_ids"].shape[1] > config.max_position_embeddings:
        raise LengthError("Emotion model token limit")
    with no_init_weights():
        model = BertForSequenceClassification(config)
    _weights(model,folder/"model.safetensors",device)
    probs = model(**inputs.to(device)).logits[0].float().sigmoid().cpu().tolist()
    scores = {config.id2label[i]:p for i,p in enumerate(probs)}
    return dict(emotion=map_emotions(scores), native_emotion_scores=scores,
                emotion_evidence="unavailable",emotion_status="uncalibrated")


def language_baseline(text):
    import fasttext

    model = fasttext.load_model(str(assets("fasttext")/"lid.176.bin"))
    if len(model.get_labels())!=176:
        raise AssetError("Unexpected language inventory")
    names,probs = model.predict(" ".join(text.splitlines()),k=3)
    return [(n.removeprefix("__label__"),float(p)) for n,p in zip(names,probs)]


def language_axes(text, script, dialect, lid):
    """Script and spelling are observations. Do not infer a regional label from lid."""
    words = re.findall(r"[a-z0-9]+",text.casefold())
    markers = {"shu","sho","shou","bdi","bedi","biddi","baddi","3ndi","3andi","adde","addeh",
               "wen","wein","wayn","kif","keef","kam","el","fi","iza","ma3","jam3a","jam3et","law"}
    cues = sum(w in markers or bool(re.search(r"(?:[a-z][23789][a-z]|^[23789][a-z]{2,})",w)) for w in words)
    english = bool(set(words)&{"what","how","where","can","which","does","the","i","want","is","are","do","my"})
    top,prob = lid[0] if lid else ("",0)
    lang,style,reason = "unknown","unknown","insufficient_signal"
    if script=="mixed_arabic_latin":
        style="mixed"
        if len(words)>=2 and english:
            lang,reason="mixed","code_switch_cues"
        elif top in ("ar","arz") and prob>=.6:
            lang,reason="arabic","arabic_with_latin_terms"
        else:
            reason="mixed_script_uncertain"
    elif script=="latin_script" and cues>=2:
        lang,style,reason="arabic","arabizi","transliteration_cues"
        if english and len(words)>=5:
            lang,style,reason="mixed","mixed","code_switch_cues"
    elif sum(c.isalpha() for c in text)>=5 and len(text.split())>=2:
        if script=="arabic_script" and top in ("ar","arz"):
            lang,reason="arabic","language_id"
            style="standard_arabic" if dialect=="msa" else "informal_arabic" if dialect!="unknown" else "unknown"
        elif script=="latin_script" and top=="en" and prob>=.5:
            lang,style,reason="english","standard_english","language_id"
        elif top and prob>=.8 and top not in ("ar","arz","en"):
            lang,reason="other","language_id"
    if lang=="english":
        dialect="not_applicable"
    elif lang not in ("arabic","mixed"):
        dialect="unknown"
    return dict(language=lang,dialect=dialect,script_style=script,orthography=style,language_reason=reason)


def analyze(text, script, *, filtered=True, requested=None):
    requested = requested or os.environ.get("NLU_DEVICE","cpu")
    with LOCK:
        result,device=sequential(marbert,requested,text,filtered)
        result.update(reference="F" if filtered else "C", seed=SEED, designation=ASSETS["status"],
                      device=device, requested_device=requested, warnings=[])
        try:
            lid=language_baseline(text)
        except (ImportError,RuntimeError,OSError,ValueError):
            lid=[]
            result["warnings"].append("language_model_unavailable")
        result.update(language_candidates=lid,**language_axes(text,script,result["dialect"],lid))
        try:
            affect,emotion_device=sequential(emotions,requested,text)
            result.update(affect,emotion_device=emotion_device)
        except (RuntimeError,OSError,ValueError) as exc:
            result.update(emotion=None,emotion_evidence="unavailable",emotion_status="unavailable")
            result["warnings"].append("emotion_token_limit" if isinstance(exc,LengthError) else "emotion_model_unavailable")
        return result
