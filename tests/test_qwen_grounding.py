"""Synthetic extraction contracts. These are diagnostic expectations, not human Gold."""
import json
import os
import unittest
from unittest.mock import patch

from src.api import careers
from tests.test_playground_qwen import _ollama_response


# Each tuple is (case, original segments, (type, source quote, expected owner) triples).
CASES = (
    ("two_majors", ("قارن بين الفيزياء والكيمياء من ناحية المواد.",),
     (("major", "الفيزياء", "s1"), ("major", "الكيمياء", "s1"))),
    ("title", ("كم راتب مهندس شبكات في جدة؟",),
     (("job_title", "مهندس شبكات", "s1"), ("city", "جدة", "s1"))),
    ("sector", ("What are the hiring prospects in the renewable energy sector?",),
     (("industry", "renewable energy", "s1"),)),
    ("study_only", ("أنا بدرس الصيدلة وبسأل عن فرص الشغل بعد التخرج.",),
     (("major", "الصيدلة", "s1"),)),
    ("people", ("أختي بتدرس الجيولوجيا.", "أنا بشتغل مصمم جرافيك."),
     (("major", "الجيولوجيا", "s1"), ("job_title", "مصمم جرافيك", "s2"))),
    ("shared", ("بالنسبة لتخصص التمريض، كم تكلفته؟", "وما هي مواده؟"),
     (("major", "التمريض", None),)),
    ("statement", ("بدأت دراسة الفلسفة العام الماضي.",),
     (("major", "الفلسفة", "s1"),)),
    ("arabizi", ("ana badros Economics, shu furas el 3amal?",),
     (("major", "Economics", "s1"),)),
    ("mixed", ("I want to study علم النفس in Canada.",),
     (("major", "علم النفس", "s1"), ("country", "Canada", "s1"))),
    ("no_entity", ("واش كاين شي خدمة من بعد القراية؟",),
     ()),
    ("emotion", ("مبسوطة إني انقبلت في جامعة اليرموك، بس خايفة من الرسوم.",),
     (("university", "جامعة اليرموك", "s1"),)),
    ("contracted", ("نفسي أحوّل للهندسة المدنية.",),
     (("major", "للهندسة المدنية", "s1"),)),
    ("degree_year", ("What are the admission requirements for a PhD in Statistics for 2028?",),
     (("degree_level", "PhD", "s1"), ("major", "Statistics", "s1"), ("admission_year", "2028", "s1"))),
    ("industry_role", ("I work as a Risk Analyst in the banking sector.",),
     (("job_title", "Risk Analyst", "s1"), ("industry", "banking", "s1"))),
)


def signature(prediction):
    return [(slot["name"], slot["value"], slot["segment_id"]) for slot in prediction["slots"]]


def replies(parts, expected):
    text = " ".join(parts)
    semantics = {
        "language": "arabic", "dialect": "unknown",
        "segments": [{"quote": part, "intent": "no_task", "dialogue_act": "statement"} for part in parts],
    }
    cursor = 0
    aligned = []
    for i, part in enumerate(parts, 1):
        start = text.index(part, cursor)
        cursor = start + len(part)
        aligned.append({"segment_id": f"s{i}", "start": start, "end": cursor, "value": part})
    tokens = careers.tokenize_for_extraction(text, aligned)
    slots = []
    for kind, value, owner in expected:
        idx = text.find(value)
        if idx < 0:
            slots.append(dict(name=kind, start_token="t999", end_token="t999", segment_id=owner))
            continue
        end = idx + len(value)
        matching = [t for t in tokens if idx <= t["start"] and t["end"] <= end]
        if not matching or matching[0]["start"] != idx or matching[-1]["end"] != end:
            slots.append(dict(name=kind, start_token="t999", end_token="t999", segment_id=owner))
        else:
            slots.append(dict(
                name=kind, start_token=matching[0]["id"], end_token=matching[-1]["id"], segment_id=owner,
            ))
    extraction = {"slots": slots, "emotion": "neutral"}
    return [_ollama_response(obj) for obj in (semantics, extraction)]


class GroundingTests(unittest.TestCase):
    def test_literal_contract_and_original_coordinates(self):
        for case, parts, expected in CASES:
            with self.subTest(case=case), patch("src.api.careers.requests.Session.post") as post:
                text = " ".join(parts)
                post.side_effect = replies(parts, expected)
                result = careers.qwen(text)
                self.assertEqual(post.call_count, 2)
                self.assertCountEqual(signature(result), expected)
                for call in post.call_args_list:
                    system, user = call.kwargs["json"]["messages"]
                    self.assertNotIn(text, system["content"])
                    self.assertEqual(json.loads(user["content"])["original_text"], text)
                for slot in result["slots"]:
                    self.assertEqual(text[slot["start"]:slot["end"]], slot["value"])
                    self.assertEqual(slot["start"], text.index(slot["value"]))

    def test_one_ungrounded_mention_rejects_entire_prediction_without_retry(self):
        parts = ("أدرس الإحصاء.", "صديقتي تعمل في قطاع التأمين.")
        valid = ("major", "الإحصاء", "s1")
        for bad in (("job_title", "إحصائي", "s1"), ("industry", "التأمين", "s1"),
                    ("industry", "المصارف", None), ("major", "الاحصاء", "s1")):
            with self.subTest(case=bad), patch("src.api.careers.requests.Session.post") as post:
                post.side_effect = replies(parts, [valid, bad])
                data = careers.analyze(careers.Input(text=" ".join(parts), model="qwen"), None)
                self.assertEqual(post.call_count, 2)
                self.assertIsNone(data["results"][0]["prediction"])
                self.assertEqual(data["results"][0]["error"], "invalid_or_unmappable")

    def test_contracted_spelling_is_never_corrected_or_silently_removed(self):
        parts = ("أفكر بالانتقال من التاريخ للآثار.",)
        expected = [("major", "التاريخ", "s1"), ("major", "للآثار", "s1")]
        with patch("src.api.careers.requests.Session.post", side_effect=replies(parts, expected)):
            self.assertCountEqual(signature(careers.qwen(parts[0])), expected)
        expanded = [expected[0], ("major", "الآثار", "s1")]
        with patch("src.api.careers.requests.Session.post", side_effect=replies(parts, expanded)) as post:
            with self.assertRaisesRegex(ValueError, "Unknown token reference"):
                careers.qwen(parts[0])
            self.assertEqual(post.call_count, 2)

    def test_arabic_surface_forms_unicode_and_emoji_tokenization(self):
        surface_cases = (
            ("أريد التقديم للذكاء الاصطناعي.", "للذكاء الاصطناعي", "major"),
            ("مهتم بالطب.", "بالطب", "major"),
            ("العلوم والهندسة.", "والهندسة", "major"),
            ("أدرس في الجامعة الأردنية.", "الجامعة الأردنية", "university"),
            ("العمل في عمّان.", "عمّان", "city"),
            ("🎓 أدرس في جامعة اليرموك", "جامعة اليرموك", "university"),
            ("أدرس الهندســـة.", "الهندســـة", "major"),
        )
        for text, expected_val, slot_type in surface_cases:
            with self.subTest(text=text), patch("src.api.careers.requests.Session.post") as post:
                post.side_effect = replies((text,), ((slot_type, expected_val, "s1"),))
                res = careers.qwen(text)
                self.assertEqual(len(res["slots"]), 1)
                slot = res["slots"][0]
                self.assertEqual(slot["value"], expected_val)
                self.assertEqual(text[slot["start"]:slot["end"]], expected_val)

    @unittest.skipUnless(os.getenv("RUN_QWEN_GROUNDING") == "1", "Opt-in synthetic Ollama checks")
    def test_live_semantic_expectations(self):
        for case, parts, expected in CASES:
            with self.subTest(case=case):
                result = careers.qwen(" ".join(parts))
                self.assertCountEqual(signature(result), expected)
