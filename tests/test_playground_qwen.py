"""Playground regression for the two-call sequential Qwen architecture."""
import json
import os
import unittest
from unittest.mock import Mock, patch

from src.api.careers import (
    EXTRACTION_PROMPT, SEMANTIC_PROMPT, Extraction, Input, Semantics, TokenExtraction,
    align_extraction, align_segments, analyze, qwen, tokenize_for_extraction,
)
from src.data.taxonomy import IntentTypeV2, SlotTypeV2
from src.data.v2_normalization import normalize_with_offsets
from tests.qwen_probes import PHASES, check_spans


TEXT = (
    "أنا قلقان بدي أدرس Software Engineering، بس قلقان من المصاريف. "
    "شكراً، ممكن تقارنلي بينه وبين Computer Science من ناحية المواد والرواتب وفرص العمل؟"
)


def _ollama_response(payload, *, done_reason="stop", status_code=200):
    response = Mock()
    response.status_code = status_code
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "done": True,
        "done_reason": done_reason,
        "message": {"content": json.dumps(payload, ensure_ascii=False)},
    }
    return response


class PlaygroundQwenTest(unittest.TestCase):
    def test_probe_sets_are_disjoint_and_absent_from_prompts(self):
        seen = set()
        normalized_prompts = [
            " ".join(SEMANTIC_PROMPT.casefold().split()),
            " ".join(EXTRACTION_PROMPT.casefold().split()),
        ]
        for cases in PHASES.values():
            self.assertTrue(cases)
            for message in cases:
                self.assertEqual(Input(text=message, model="qwen").text, message)
                key = " ".join(message.casefold().split())
                self.assertNotIn(key, seen)
                for prompt in normalized_prompts:
                    self.assertNotIn(key, prompt)
                self.assertNotEqual(message, TEXT)
                seen.add(key)

    def setUp(self):
        # Valid two-call baseline matching TEXT.
        self.semantic_raw = {
            "language": "arabic",
            "dialect": "unknown",
            "segments": [
                {"quote": TEXT[:62], "intent": "ask_tuition_fees", "dialogue_act": "statement"},
                {"quote": "شكراً،", "intent": "no_task", "dialogue_act": "thanks"},
                {"quote": TEXT[70:], "intent": "compare_paths", "dialogue_act": "request"},
            ],
        }
        tokens = tokenize_for_extraction(TEXT, [
            {"segment_id": "s1", "start": 0, "end": 62},
            {"segment_id": "s2", "start": 63, "end": 69},
            {"segment_id": "s3", "start": 70, "end": len(TEXT)},
        ])

        def span_ids(substr, start_at=0):
            idx = TEXT.index(substr, start_at)
            end = idx + len(substr)
            matched = [t["id"] for t in tokens if idx <= t["start"] and t["end"] <= end]
            return matched[0], matched[-1]

        se_s, se_e = span_ids("Software Engineering")
        cs_s, cs_e = span_ids("Computer Science")
        anx_s, anx_e = span_ids(TEXT[:62])
        gra_s, gra_e = span_ids("شكراً،")
        self.extraction_raw = {
            "slots": [
                {"name": "major", "start_token": se_s, "end_token": se_e, "segment_id": None},
                {"name": "major", "start_token": cs_s, "end_token": cs_e, "segment_id": "s3"},
            ],
            "emotion": [
                {"label": "anxiety", "start_token": anx_s, "end_token": anx_e},
                {"label": "gratitude", "start_token": gra_s, "end_token": gra_e},
            ],
        }

    def test_call1_invalid_stops_after_one_call_without_calling_call2(self):
        bad_semantics = {
            "language": "arabic",
            "dialect": "unknown",
            "segments": [
                {"quote": TEXT[:62], "intent": "ask_tuition_fees", "dialogue_act": "statement"},
                {"quote": TEXT[63:], "intent": "compare_paths", "dialogue_act": "question"},
            ],
        }
        # Missing character/gap? No, gap is only space; drop the last word instead.
        incomplete = {
            "language": "arabic",
            "dialect": "unknown",
            "segments": [bad_semantics["segments"][0]],
        }
        mapping = normalize_with_offsets(TEXT)
        with self.assertRaisesRegex(ValueError, "Incomplete source content"):
            align_segments(mapping, Semantics.model_validate(incomplete))

        with patch("src.api.careers.requests.Session.post") as post:
            post.return_value = _ollama_response(incomplete)
            result = analyze(Input(text=TEXT, model="qwen"), None)["results"][0]
            post.assert_called_once()
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["error"], "invalid_or_unmappable")

    def test_invalid_extraction_predictions_are_rejected_in_full_after_two_calls(self):
        mapping = normalize_with_offsets(TEXT)
        segments = align_segments(mapping, Semantics.model_validate(self.semantic_raw))

        duplicate_emotion = {
            "slots": [],
            "emotion": [
                {"label": "anxiety", "evidence": "أنا قلقان"},
                {"label": "anxiety", "evidence": "قلقان من المصاريف"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Invalid emotion set"):
            align_extraction(mapping, segments, Extraction.model_validate(duplicate_emotion))

        ambiguous_evidence = {
            "slots": [],
            "emotion": [{"label": "anxiety", "evidence": "قلقان"}],
        }
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous source quote"):
            align_extraction(mapping, segments, Extraction.model_validate(ambiguous_evidence))

        unknown_owner = {
            "slots": [{"name": "major", "value": "Software Engineering", "segment_id": "s9"}],
            "emotion": "neutral",
        }
        with self.assertRaisesRegex(ValueError, "Unknown slot owner"):
            align_extraction(mapping, segments, Extraction.model_validate(unknown_owner))

        overlapping_slots = {
            "slots": [
                {"name": "major", "value": "Software Engineering", "segment_id": "s1"},
                {"name": "industry", "value": "Engineering", "segment_id": "s1"},
            ],
            "emotion": "neutral",
        }
        with self.assertRaisesRegex(ValueError, "Overlapping slots"):
            align_extraction(mapping, segments, Extraction.model_validate(overlapping_slots))

        with patch("src.api.careers.requests.Session.post") as post:
            post.side_effect = [
                _ollama_response(self.semantic_raw),
                _ollama_response({"slots": [], "emotion": [{"label": "anxiety", "start_token": "t999", "end_token": "t999"}]}),
            ]
            result = analyze(Input(text=TEXT, model="qwen"), None)["results"][0]
            self.assertEqual(post.call_count, 2)
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["error"], "invalid_or_unmappable")

    def test_duplicate_json_keys_and_neutral_mixing_are_rejected(self):
        duplicate_key_content = '{"language":"arabic","language":"english","dialect":"unknown","segments":[]}'
        response = Mock()
        response.status_code = 200
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "done": True, "done_reason": "stop", "message": {"content": duplicate_key_content},
        }
        with patch("src.api.careers.requests.Session.post", return_value=response) as post:
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                qwen(TEXT)
            post.assert_called_once()

        with self.assertRaises(ValueError):
            Extraction.model_validate({
                "slots": [],
                "emotion": [{"label": "neutral", "evidence": "شكراً"}],
            })

    @patch("src.api.careers.requests.Session.post")
    def test_schema_and_truncation_fail_without_retry(self, post):
        for reason in ("stop", "length"):
            with self.subTest(stage="call1", reason=reason):
                post.reset_mock()
                post.side_effect = [_ollama_response({}, done_reason=reason)]
                with self.assertRaises(ValueError):
                    qwen(TEXT)
                post.assert_called_once()

            with self.subTest(stage="call2", reason=reason):
                post.reset_mock()
                post.side_effect = [
                    _ollama_response(self.semantic_raw, done_reason="stop"),
                    _ollama_response({}, done_reason=reason),
                ]
                with self.assertRaises(ValueError):
                    qwen(TEXT)
                self.assertEqual(post.call_count, 2)

    def test_repeated_intents_owned_duplicate_entities_and_exclusive_emotions(self):
        message = "Where is Cairo University? How much is tuition at Cairo University?"
        semantics = {
            "language": "english",
            "dialect": "not_applicable",
            "segments": [
                {"quote": "Where is Cairo University?", "intent": "ask_university_location", "dialogue_act": "question"},
                {"quote": "How much is tuition at Cairo University?", "intent": "ask_tuition_fees", "dialogue_act": "question"},
            ],
        }
        toks = tokenize_for_extraction(message, [
            {"segment_id": "s1", "start": 0, "end": len("Where is Cairo University?")},
            {"segment_id": "s2", "start": len("Where is Cairo University? "), "end": len(message)},
        ])
        first_idx = message.index("Cairo University")
        second_idx = message.rindex("Cairo University")
        c1 = [t["id"] for t in toks if first_idx <= t["start"] and t["end"] <= first_idx + len("Cairo University")]
        c2 = [t["id"] for t in toks if second_idx <= t["start"] and t["end"] <= second_idx + len("Cairo University")]
        extraction = {
            "slots": [
                {"name": "university", "start_token": c1[0], "end_token": c1[-1], "segment_id": "s1"},
                {"name": "university", "start_token": c2[0], "end_token": c2[-1], "segment_id": "s2"},
            ],
            "emotion": "neutral",
        }
        with patch("src.api.careers.requests.Session.post") as post:
            post.side_effect = [_ollama_response(semantics), _ollama_response(extraction)]
            result = qwen(message)
            self.assertEqual(post.call_count, 2)
        self.assertEqual(check_spans(message, result), 4)
        self.assertEqual([s["segment_id"] for s in result["slots"]], ["s1", "s2"])
        self.assertEqual(result["slots"][0]["start"], message.index("Cairo University"))
        self.assertEqual(result["slots"][1]["start"], message.rindex("Cairo University"))
        self.assertEqual(result["emotion"], [{"label": "neutral", "evidence": None}])
        self.assertEqual(result["script_style"], "latin_script")
        self.assertEqual(result["orthography"], "standard_english")

        # Same value with null owner is ambiguous and must be rejected.
        ambiguous_shared = {
            "slots": [{"name": "university", "value": "Cairo University", "segment_id": None}],
            "emotion": "unknown",
        }
        mapping = normalize_with_offsets(message)
        aligned_segments = align_segments(mapping, Semantics.model_validate(semantics))
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous source quote"):
            align_extraction(mapping, aligned_segments, Extraction.model_validate(ambiguous_shared))

    def assert_original_spans(self, result):
        self.assertEqual(result["unmapped"], 0)
        self.assertEqual([(s["start"], s["end"]) for s in result["segments"]],
                         [(0, 62), (63, 69), (70, 146)])
        self.assertEqual(result["segments"][1]["dialogue_act"], "thanks")
        self.assertEqual(result["segments"][2]["intent"], "compare_paths")
        self.assertEqual([(s["name"], s["start"], s["end"]) for s in result["slots"]],
                         [("major", 19, 39), ("major", 93, 109)])
        evidence = {e["label"]: e["evidence"] for e in result["emotion"]}
        self.assertEqual(set(evidence), {"anxiety", "gratitude"})
        self.assertEqual(evidence["anxiety"]["value"].count("قلقان"), 2)
        self.assertIn("شكراً", evidence["gratitude"]["value"])
        for span in [*result["segments"], *result["slots"], *evidence.values()]:
            self.assertEqual(TEXT[span["start"]:span["end"]], span["value"])

    def test_two_call_prompts_session_and_original_offsets(self):
        sessions = []
        calls = []

        def capturing_post(self_session, url, *args, **kwargs):
            sessions.append(self_session)
            calls.append((url, kwargs))
            return _ollama_response(self.semantic_raw if len(calls) == 1 else self.extraction_raw)

        with patch("src.api.careers.requests.Session.post", new=capturing_post):
            result = qwen(TEXT)

        self.assert_original_spans(result)
        self.assertEqual(check_spans(TEXT, result), 7)
        self.assertEqual([s["segment_id"] for s in result["slots"]], [None, "s3"])
        self.assertEqual(result["script_style"], "mixed_arabic_latin")
        self.assertEqual(len(calls), 2)
        self.assertIs(sessions[0], sessions[1])
        self.assertFalse(sessions[0].trust_env)

        # Verify Call 1 contract.
        url1, kw1 = calls[0]
        self.assertEqual(url1, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(kw1["allow_redirects"])
        body1 = kw1["json"]
        self.assertEqual(body1["keep_alive"], "5m")
        self.assertFalse(body1["think"])
        self.assertEqual(body1["options"]["temperature"], 0)
        self.assertEqual(body1["format"], Semantics.model_json_schema())
        sys1, usr1 = body1["messages"]
        self.assertEqual([sys1["role"], usr1["role"]], ["system", "user"])
        self.assertEqual(json.loads(usr1["content"]), {"original_text": TEXT})
        self.assertNotIn(TEXT, sys1["content"])
        self.assertNotRegex(sys1["content"], r'(?i)example (input|output)|"(quote|text|segments)"\s*:')
        for intent in IntentTypeV2:
            self.assertIn(intent.value, sys1["content"])

        # Verify Call 2 contract.
        url2, kw2 = calls[1]
        self.assertEqual(url2, "http://127.0.0.1:11434/api/chat")
        self.assertFalse(kw2["allow_redirects"])
        body2 = kw2["json"]
        self.assertEqual(body2["keep_alive"], "5m")
        self.assertFalse(body2["think"])
        self.assertEqual(body2["options"]["temperature"], 0)
        self.assertEqual(body2["format"], TokenExtraction.model_json_schema())
        sys2, usr2 = body2["messages"]
        self.assertEqual([sys2["role"], usr2["role"]], ["system", "user"])
        ctx2 = json.loads(usr2["content"])
        self.assertEqual(ctx2["original_text"], TEXT)
        self.assertEqual(ctx2["language"], "arabic")
        self.assertEqual(ctx2["dialect"], "unknown")
        self.assertEqual(ctx2["segments"], [
            {k: (v.value if hasattr(v, "value") else v) for k, v in s.items()}
            for s in result["segments"]
        ])
        self.assertNotIn(TEXT, sys2["content"])
        self.assertNotRegex(sys2["content"], r'(?i)example (input|output)|"(quote|text|segments)"\s*:')
        for slot in SlotTypeV2:
            self.assertIn(slot.value, sys2["content"])

    @unittest.skipUnless(os.getenv("RUN_LOCAL_QWEN") == "1", "Requires local Ollama and qwen3.5:4b")
    def test_live_full_message(self):
        self.assert_original_spans(qwen(TEXT))
