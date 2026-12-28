"""Local behavioral probes, never training data or a source of accuracy labels.

Run one phase explicitly, e.g. python -m tests.qwen_probes validation.
Freeze the prompt before running final. Once examined, retire final for future tuning.
"""
import argparse
import hashlib
import json
import math
import statistics
from time import perf_counter
from unittest.mock import patch

import requests

from src.api.careers import EXTRACTION_PROMPT, SEMANTIC_PROMPT, qwen


DEVELOPMENT = (
    "أنا منزعج من ارتفاع رسوم الجامعة، ومش عارف أرتب ميزانيتي.",
    "How much does a pharmacist earn and what qualifications do I need?",
    "وين مبنى جامعة اليرموك؟ وبعدين شغّل لي موسيقى.",
    "3ayez a3raf masareef kolleya el tebb",
    "بدرس Graphic Design ومبسوط جداً بالمواد.",
    "القبول مقلقني، لكن متحمس أبدأ. What is the minimum admission score for architecture?",
)

VALIDATION = (
    "بالنسبة لموضوع المنح، أنا لسه بجمع أوراقي ومش طالب مساعدة.",
    "هل توجد منح لدراسة الجيولوجيا وما الحد الأدنى للقبول؟",
    "Please compare actuarial science and finance in terms of pay, study load and career prospects.",
    "عفاك فين كاينة جامعة القاضي عياض؟",
    "ana 7ayer w 5ayef min el emte7an",
    "خلصت تدريب في Digital Marketing وبفتّش عن شغل.",
    "أنا محتار بين مسارين. How do I become a pilot?",
    "I finally got accepted and I'm thrilled, but the cost makes me nervous. Which courses are required for marine biology? Also, set a reminder for tomorrow.",
)

FINAL = (
    "أدرس Cyber Security في المساء، ومرتاح لاختياري.",
    "شو مواد تخصص التغذية؟",
    "I don't need advice about scholarships. I'm just sharing the news.",
    "Where is Cairo University? How much is tuition there?",
    "أنا خايف من نتيجة القبول وفرحان إني خلصت المقابلة.",
    "baddi a3ref kam ratib el mo7aseb?",
    "درست سنة في الخارج. Can you compare nursing and physiotherapy?",
    "احجز لي تذكرة قطار لبكرة.",
    "وش المهارات اللي يحتاجها مصمم داخلي وكيف أبدأ في هالمهنة؟",
    "كُنت أتابع البرامج المتاحة مع أهلي طوال الأسابيع الماضية قبل أن يتغير موعد التقديم، وأرغب الآن في معرفة الحد الأدنى لقبول تخصص الكيمياء. هل تتوافر منح دراسية؟ وأين تقع جامعة البحرين؟",
    "أهلاً! Merci pour ton aide.",
    "What is the salary range for a civil engineer? What does a surveyor earn?",
)

PHASES = {"development": DEVELOPMENT, "validation": VALIDATION, "final": FINAL}


def check_spans(text, prediction):
    segments = prediction["segments"]
    by_id = {s["segment_id"]: s for s in segments}
    spans = segments + prediction["slots"] + [
        item["evidence"] for item in prediction["emotion"] if item["evidence"] is not None
    ]
    for span in spans:
        start, end = span["start"], span["end"]
        if not 0 <= start < end <= len(text) or text[start:end] != span["value"]:
            raise ValueError("Original span mismatch")
    for slot in prediction["slots"]:
        if slot["segment_id"] is not None:
            owner = by_id[slot["segment_id"]]
            if not owner["start"] <= slot["start"] < slot["end"] <= owner["end"]:
                raise ValueError("Slot outside owner")
    return len(spans)


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil((pct / 100) * len(ordered)) - 1)
    return ordered[index]


def run(phase):
    times = []
    call1_times = []
    call2_times = []
    valid = 0
    rejections = {}
    instructions = (SEMANTIC_PROMPT + "\0" + EXTRACTION_PROMPT).encode()
    print(phase, hashlib.sha256(instructions).hexdigest(), flush=True)
    real_post = requests.Session.post
    for i, text in enumerate(PHASES[phase], 1):
        call_records = []

        def observed_post(session, url, *args, **kwargs):
            t0 = perf_counter()
            response = real_post(session, url, *args, **kwargs)
            elapsed_ms = round((perf_counter() - t0) * 1000)
            record = {"latency_ms": elapsed_ms, "status_code": response.status_code}
            try:
                body = kwargs.get("json") or {}
                record["keep_alive"] = body.get("keep_alive")
                data = response.json()
                if isinstance(data, dict):
                    record["done_reason"] = data.get("done_reason")
                    if isinstance(data.get("load_duration"), (int, float)):
                        record["load_duration_ms"] = round(data["load_duration"] / 1_000_000, 2)
                    if isinstance(data.get("prompt_eval_duration"), (int, float)):
                        record["prompt_eval_ms"] = round(data["prompt_eval_duration"] / 1_000_000, 2)
                    if isinstance(data.get("eval_duration"), (int, float)):
                        record["eval_ms"] = round(data["eval_duration"] / 1_000_000, 2)
                    record["prompt_eval_count"] = data.get("prompt_eval_count")
                    record["eval_count"] = data.get("eval_count")
            except ValueError:
                pass
            call_records.append(record)
            return response

        start = perf_counter()
        try:
            with patch.object(requests.Session, "post", observed_post):
                p = qwen(text)
            elapsed = perf_counter() - start
            spans = check_spans(text, p)
        except (ValueError, requests.RequestException) as exc:
            elapsed = perf_counter() - start
            reason = str(exc)
            rejections[reason] = rejections.get(reason, 0) + 1
            outcome = {"rejected": reason, "stage": f"call{len(call_records)}" if call_records else "pre_call"}
        else:
            valid += 1
            outcome = dict(
                spans=spans, language=p["language"], dialect=p["dialect"],
                script_style=p["script_style"],
                segments=[(s["intent"], s["dialogue_act"], s["start"], s["end"]) for s in p["segments"]],
                slots=[(s["value"], s["name"], s["segment_id"]) for s in p["slots"]],
                emotions=[(e["label"], (e["evidence"] or {}).get("value")) for e in p["emotion"]],
            )
        total_ms = round(elapsed * 1000)
        times.append(total_ms)
        if len(call_records) >= 1:
            call1_times.append(call_records[0]["latency_ms"])
        if len(call_records) >= 2:
            call2_times.append(call_records[1]["latency_ms"])
        outcome["calls"] = len(call_records)
        outcome["call_metrics"] = call_records
        print(json.dumps([i, total_ms, outcome], ensure_ascii=False), flush=True)
    summary = {
        "structurally_valid": f"{valid}/{len(times)}",
        "total_median_ms": statistics.median(times) if times else None,
        "total_p95_ms": _percentile(times, 95),
        "call1_median_ms": statistics.median(call1_times) if call1_times else None,
        "call1_p95_ms": _percentile(call1_times, 95),
        "call2_median_ms": statistics.median(call2_times) if call2_times else None,
        "call2_p95_ms": _percentile(call2_times, 95),
        "rejections": rejections,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return valid == len(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=PHASES)
    raise SystemExit(0 if run(parser.parse_args().phase) else 1)
