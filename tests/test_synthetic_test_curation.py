import hashlib
import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from src.data.generation.config import COMPARISON_COUNTS, INTENTS, SPLIT_COUNTS
from src.data.generation.manager import classify_comparison_type
from src.data.generation.quality import validate_arabizi, validate_code_switching, validate_english
from src.data.prepare_batch import find_slot_offsets
from src.data.review.automated_review_schema import IndependentSemanticAssessment
from src.data.test_curation.synthetic import (
    GeneratedItem,
    _assessment_result,
    _generation_prompt,
    _generation_schema,
    _repetition_error,
    _to_record,
    generate_records,
    quota_plan,
    review_records,
    save_run,
    main,
    validate_synthetic,
)
from src.data.test_curation.workflow import _distribution_dict, _expected_test_distribution
from src.data.validate_dataset import DatasetRecord, LanguageType


def fixture_records():
    randomizer = random.Random(7)
    records = []
    pairs = {
        "major_major": ("major", "major"),
        "job_job": ("job_title", "job_title"),
        "major_job": ("major", "job_title"),
        "industry_industry": ("industry", "industry"),
        "industry_job": ("industry", "job_title"),
        "industry_major": ("industry", "major"),
    }
    for task in quota_plan():
        for _ in range(task["count"]):
            number = len(records) + 1
            token = "".join(randomizer.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(28))
            names = pairs.get(task["comparison_type"])
            values = [f"EntityA{number}", f"EntityB{number}"] if names else []
            if names:
                beginnings = {
                    "jordanian_arabic": "شو الفرق بين",
                    "formal_arabic": "ما الفرق بين",
                    "code_switching": "شو الفرق بين career opportunities",
                    "arabizi": "shu el fare2 ben",
                    "english": "difference between",
                }
                text = f"{beginnings[task['language']]} {values[0]} and {values[1]} {token}"
            else:
                beginnings = {
                    "jordanian_arabic": "شو",
                    "formal_arabic": "ما",
                    "code_switching": "شو career opportunities",
                    "arabizi": "shu el",
                    "english": "question",
                }
                text = f"{beginnings[task['language']]} {token}"
            offsets = find_slot_offsets(text, values)
            records.append(DatasetRecord.model_validate({
                "id": f"synthetic-test-{number:04d}",
                "text": text,
                "normalized_text": text,
                "intent": task["intent"],
                "language": task["language"],
                "slots": [
                    {"name": name, **offset}
                    for name, offset in zip(names or [], offsets)
                ],
                "split": "test",
            }))
    return records


class SyntheticTestCurationTests(unittest.TestCase):
    def test_exact_quotas_and_batch_plan(self):
        plan = quota_plan()
        self.assertEqual(len(plan), 86)
        self.assertEqual(sum(task["count"] for task in plan), 312)
        self.assertEqual(
            Counter({intent: sum(task["count"] for task in plan if task["intent"] == intent) for intent in INTENTS}),
            Counter({intent: 26 for intent in INTENTS}),
        )
        for intent in INTENTS:
            if intent != "compare_paths":
                for language, counts in SPLIT_COUNTS.items():
                    self.assertEqual(
                        sum(task["count"] for task in plan if task["intent"] == intent and task["language"] == language),
                        counts["test"],
                    )
        for comparison, counts in COMPARISON_COUNTS.items():
            self.assertEqual(
                sum(task["count"] for task in plan if task["comparison_type"] == comparison),
                counts["test"],
            )
        self.assertEqual(_distribution_dict(fixture_records()), _expected_test_distribution())

    def test_conversion_validates_labels_and_normalized_offsets(self):
        task = {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1}
        item = GeneratedItem(text="Salary for a nurse?", intent="ask_salary", language="english", slots=[{"name": "job_title", "value": "nurse"}])
        record = _to_record(item, task, 1)
        slot = record.slots[0]
        self.assertEqual(record.normalized_text[slot.start:slot.end], "nurse")
        with self.assertRaises(ValueError):
            _to_record(item.model_copy(update={"language": "arabizi"}), task, 1)
        with self.assertRaises(ValueError):
            _to_record(item.model_copy(update={"slots": [{"name": "job_title", "value": "doctor"}]}), task, 1)

    def test_comparison_regressions_missing_cue_and_nonliteral_slot(self):
        task = {"intent": "compare_paths", "language": "jordanian_arabic", "comparison_type": "major_major", "count": 1}
        missing_cue = GeneratedItem(
            text="عايز أكمل هندسة أو طب؟", intent="compare_paths", language="jordanian_arabic",
            slots=[{"name": "major", "value": "هندسة"}, {"name": "major", "value": "طب"}],
        )
        with self.assertRaisesRegex(ValueError, "recognizable direct comparison"):
            _to_record(missing_cue, task, 1)
        missing_slot = missing_cue.model_copy(update={
            "text": "شو الفرق بين الهندسة والطب؟",
            "slots": [{"name": "major", "value": "الرياضيات"}, {"name": "major", "value": "الطب"}],
        })
        with self.assertRaisesRegex(ValueError, "does not appear in the original text"):
            _to_record(missing_slot, task, 1)
        normalized_only = missing_slot.model_copy(update={
            "text": "شو الفرق بين الهندسة والطِب؟",
            "slots": [{"name": "major", "value": "الهندسة"}, {"name": "major", "value": "الطب"}],
        })
        with self.assertRaisesRegex(ValueError, "does not appear in the original text"):
            _to_record(normalized_only, task, 1)
        valid = missing_slot.model_copy(update={
            "slots": [{"name": "major", "value": "الهندسة"}, {"name": "major", "value": "الطب"}],
        })
        self.assertEqual(len(_to_record(valid, task, 1).slots), 2)

    def test_resume_rechecks_literal_source_for_normalized_slots(self):
        task = {"intent": "compare_paths", "language": "jordanian_arabic", "comparison_type": "major_major", "count": 1}
        item = GeneratedItem(
            text="شو الفرق بين الهندسة والطِب؟", intent="compare_paths", language="jordanian_arabic",
            slots=[{"name": "major", "value": "الهندسة"}, {"name": "major", "value": "الطِب"}],
        )
        record = _to_record(item, task, 1)
        self.assertEqual(record.slots[1].value, "الطب")
        with patch("src.data.test_curation.synthetic.quota_plan", return_value=[task]), \
             patch("src.data.test_curation.synthetic._ollama_json") as request:
            resumed, failures = generate_records("local-model", 42, [], [record])
        self.assertEqual(resumed, [record])
        self.assertEqual(failures, [])
        request.assert_not_called()

    def test_comparison_prompts_specify_cues_and_entity_types(self):
        for task in quota_plan():
            if task["comparison_type"] is None:
                continue
            with self.subTest(comparison=task["comparison_type"], language=task["language"]):
                prompt = _generation_prompt(task)
                self.assertIn("directly compare two distinct entities", prompt)
                self.assertIn("character-for-character from the original message", prompt)
                for slot_name in task["comparison_type"].split("_"):
                    self.assertIn("job_title" if slot_name == "job" else slot_name, prompt)

    def test_all_intents_reject_arabic_only_code_switching(self):
        for intent in INTENTS:
            task = next(item for item in quota_plan() if item["intent"] == intent and item["language"] == "code_switching")
            comparison = intent == "compare_paths"
            item = GeneratedItem(
                text="شو الفرق بين طبيب وممرض؟" if comparison else "شو بدي أعرف؟",
                intent=intent,
                language="code_switching",
                slots=[
                    {"name": "job_title", "value": "طبيب"},
                    {"name": "job_title", "value": "ممرض"},
                ] if comparison else [],
            )
            with self.subTest(intent=intent):
                with self.assertRaisesRegex(ValueError, "Code-switching must contain English words"):
                    _to_record(item, task, 1)
                prompt = _generation_prompt(task)
                self.assertIn("at least one meaningful English phrase of at least two words", prompt)
                self.assertIn("do not append arbitrary English words", prompt)
                self.assertIn("Arabic-only text", prompt)
                self.assertEqual(
                    _generation_schema(task)["$defs"]["GeneratedItem"]["properties"]["text"]["pattern"],
                    r"[A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+",
                )
                if comparison:
                    self.assertIn("only if it naturally fits", prompt)
        mixed = item.model_copy(update={
            "text": "شو توقعات weather forecast اليوم؟",
            "intent": "out_of_scope",
            "slots": [],
        })
        task = next(item for item in quota_plan() if item["intent"] == "out_of_scope" and item["language"] == "code_switching")
        self.assertEqual(_to_record(mixed, task, 1).language, LanguageType.CODE_SWITCHING)
        with self.assertRaisesRegex(ValueError, "phrase of at least two words"):
            _to_record(mixed.model_copy(update={"text": "شو ال weather اليوم؟"}), task, 1)
        single_word = _to_record(mixed, task, 1).model_copy(update={
            "text": "شو ال weather اليوم؟", "normalized_text": "شو ال weather اليوم؟",
        })
        self.assertTrue(any("phrase of at least two words" in error for error in validate_synthetic([single_word], [])))
        english_task = {**task, "language": "english"}
        self.assertNotIn("pattern", _generation_schema(english_task)["$defs"]["GeneratedItem"]["properties"]["text"])

    def test_comparison_requires_phrase_and_flags_awkward_review(self):
        task = next(item for item in quota_plan() if item["comparison_type"] == "job_job" and item["language"] == "code_switching")
        item = GeneratedItem(
            text="شو الفرق بين طبيب وممرض من ناحية job market؟",
            intent="compare_paths", language="code_switching",
            slots=[{"name": "job_title", "value": "طبيب"}, {"name": "job_title", "value": "ممرض"}],
        )
        record = _to_record(item, task, 1)
        assessment = IndependentSemanticAssessment.model_validate({
            "likely_intent": "compare_paths",
            "likely_language": "code_switching",
            "likely_entities": [{"name": "job_title", "value": "طبيب"}, {"name": "job_title", "value": "ممرض"}],
            "likely_comparison_type": "job_job",
            "linguistic_quality": "awkward",
            "issues": ["English phrase is not naturally integrated."],
            "confidence": 0.9,
        })
        self.assertTrue(_assessment_result(record, assessment)["needs_human_review"])
        single_word = item.model_copy(update={"text": "شو الفرق بين طبيب وممرض من ناحية salary؟"})
        with self.assertRaisesRegex(ValueError, "phrase of at least two words"):
            _to_record(single_word, task, 1)

    def test_language_script_checks_distinguish_code_switching_from_latin_only(self):
        mixed = "شو ال career المناسب؟"
        arabizi = "shu el career el monaseb"
        english = "Which career is suitable?"
        self.assertEqual(validate_code_switching(mixed), [])
        self.assertTrue(validate_code_switching(arabizi))
        self.assertTrue(validate_code_switching(english))
        self.assertEqual(validate_arabizi(arabizi), [])
        self.assertTrue(validate_arabizi(mixed))
        self.assertEqual(validate_english(english), [])
        self.assertTrue(validate_english(mixed))

    def test_validation_detects_quota_leakage_language_and_offsets(self):
        records = fixture_records()
        self.assertEqual(validate_synthetic(records, []), [])
        approved = records[0].model_copy(update={"split": "train"})
        errors = validate_synthetic(records[:-1], [approved])
        self.assertTrue(any("quotas" in error for error in errors))
        self.assertTrue(any("leakage" in error for error in errors))
        english = _to_record(
            GeneratedItem(text="Salary for a nurse?", intent="ask_salary", language="english", slots=[{"name": "job_title", "value": "nurse"}]),
            {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1},
            1,
        )
        invalid_slot = english.slots[0].model_copy(update={"start": 0})
        invalid = english.model_copy(update={"language": LanguageType.FORMAL_ARABIC, "slots": [invalid_slot]})
        errors = validate_synthetic([invalid], [])
        self.assertTrue(any("offsets" in error for error in errors))
        self.assertTrue(any("Arabic script" in error for error in errors))

    def test_repeated_templates_are_rejected(self):
        task = {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1}
        first = _to_record(GeneratedItem(text="Salary for a nurse?", intent="ask_salary", language="english", slots=[{"name": "job_title", "value": "nurse"}]), task, 1)
        second = _to_record(GeneratedItem(text="Salary for a doctor?", intent="ask_salary", language="english", slots=[{"name": "job_title", "value": "doctor"}]), task, 2)
        self.assertEqual(_repetition_error(second, [first]), "Repeated template with substituted entities.")

    def test_seeded_generation_plan_and_retries_are_reproducible(self):
        task = {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1}

        def run():
            seeds = []

            def fake_request(model, messages, schema, seed, temperature):
                seeds.append(seed)
                if len(seeds) == 1:
                    return {"examples": []}
                return {"examples": [{"text": "How much does a nurse earn?", "intent": "ask_salary", "language": "english", "slots": [{"name": "job_title", "value": "nurse"}]}]}

            with patch("src.data.test_curation.synthetic.quota_plan", return_value=[task]):
                with patch("src.data.test_curation.synthetic._ollama_json", side_effect=fake_request):
                    records, failures = generate_records("local-model", 42, [])
            return records, failures, seeds

        first = run()
        second = run()
        self.assertEqual(first, second)
        self.assertEqual(first[2], [42, 43])
        self.assertEqual(len(first[1]), 1)

    def test_interrupted_generation_resumes_without_repeating_accepted_batch(self):
        task = {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1}
        plan = [task, task]
        snapshots = []
        requests = []

        def fake_request(model, messages, schema, seed, temperature):
            requests.append(seed)
            if seed == 42:
                text, value = "How much does a nurse earn?", "nurse"
            elif seed == 10045:
                text, value = "What pay can a software engineer expect?", "software engineer"
            else:
                raise ValueError("simulated failure")
            return {"examples": [{"text": text, "intent": "ask_salary", "language": "english",
                                  "slots": [{"name": "job_title", "value": value}]}]}

        def checkpoint(records, failures):
            snapshots.append((records.copy(), failures.copy()))

        with patch("src.data.test_curation.synthetic.quota_plan", return_value=plan), \
             patch("src.data.test_curation.synthetic._ollama_json", side_effect=fake_request):
            with self.assertRaises(RuntimeError):
                generate_records("local-model", 42, [], checkpoint=checkpoint)
            saved_records, saved_failures = snapshots[-1]
            self.assertEqual((len(saved_records), len(saved_failures)), (1, 3))
            records, failures = generate_records("local-model", 42, [], saved_records, saved_failures, checkpoint)
            self.assertEqual(len(records), 2)
            self.assertEqual(len(failures), 3)
            self.assertEqual(requests, [42, 10042, 10043, 10044, 10045])
            altered = saved_records[0].model_copy(update={"id": "wrong"})
            with self.assertRaises(ValueError):
                generate_records("local-model", 42, [], [altered], saved_failures)

    def test_review_resumes_only_at_completed_batch_boundaries(self):
        records = fixture_records()[:10]
        prior = [{"record_id": record.id, "human_approved": False} for record in records[:5]]
        snapshots = []
        with patch("src.data.test_curation.synthetic._ollama_json", side_effect=ValueError("invalid review")) as request:
            result = review_records(records, "local-model", 42, prior, lambda items: snapshots.append(items.copy()))
        self.assertEqual(request.call_count, 1)
        self.assertEqual(len(result), 10)
        self.assertEqual(snapshots[-1], result)
        with self.assertRaises(ValueError):
            review_records(records, "local-model", 42, prior[:4])
        prior[0]["record_id"] = "wrong"
        with self.assertRaises(ValueError):
            review_records(records, "local-model", 42, prior)

    def test_checkpoint_persists_and_rejects_mismatched_resume(self):
        record = fixture_records()[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "data" / "test" / "synthetic_runs"

            def interrupted(model, seed, approved, existing, failures, checkpoint):
                checkpoint([record], [])
                raise RuntimeError("interrupted")

            with patch("src.data.test_curation.synthetic.PROJECT_ROOT", root), \
                 patch("src.data.test_curation.synthetic.OUTPUT_ROOT", output), \
                 patch("src.data.test_curation.synthetic._model_digest", return_value="model-hash"), \
                 patch("src.data.test_curation.synthetic._approved_records", return_value=([], "data-hash")), \
                 patch("src.data.test_curation.synthetic.generate_records", side_effect=interrupted), \
                 patch.object(sys, "argv", ["synthetic", "--seed", "42"]):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    main()
            run = next(output.iterdir())
            state = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(state["records"][0]["id"], record.id)
            self.assertFalse((run / ".active.lock").exists())
            self.assertFalse((run / "synthetic_test_set.jsonl").exists())
            with patch("src.data.test_curation.synthetic.PROJECT_ROOT", root), \
                 patch("src.data.test_curation.synthetic.OUTPUT_ROOT", output), \
                 patch("src.data.test_curation.synthetic._model_digest", return_value="model-hash"), \
                 patch("src.data.test_curation.synthetic._approved_records", return_value=([], "data-hash")), \
                 patch("src.data.test_curation.synthetic.generate_records") as generate, \
                 patch.object(sys, "argv", ["synthetic", "--seed", "43", "--resume", run.name]):
                with self.assertRaisesRegex(ValueError, "provenance"):
                    main()
                generate.assert_not_called()

    def test_full_mocked_generation_and_review_pipeline(self):
        source = fixture_records()
        by_text = {record.text: record for record in source}
        position = 0

        def fake_request(model, messages, schema, seed, temperature):
            nonlocal position
            if temperature == 0.7:
                task = quota_plan()[position]
                start = sum(item["count"] for item in quota_plan()[:position])
                position += 1
                return {"examples": [{
                    "text": record.text,
                    "intent": record.intent.value,
                    "language": record.language.value,
                    "slots": [{"name": slot.name.value, "value": slot.value} for slot in record.slots],
                } for record in source[start:start + task["count"]]]}
            supplied = json.loads(messages[1]["content"])["texts"]
            return {"assessments": [{
                "index": item["index"],
                "assessment": {
                    "likely_intent": by_text[item["text"]].intent.value,
                    "likely_language": by_text[item["text"]].language.value,
                    "likely_entities": [
                        {"name": slot.name.value, "value": slot.value}
                        for slot in by_text[item["text"]].slots
                    ],
                    "likely_comparison_type": (
                        classify_comparison_type(by_text[item["text"]].model_dump(mode="json"))
                        if by_text[item["text"]].intent.value == "compare_paths"
                        else None
                    ),
                    "linguistic_quality": "natural",
                    "issues": [],
                    "confidence": 0.95,
                },
            } for item in supplied]}

        with patch("src.data.test_curation.synthetic._ollama_json", side_effect=fake_request):
            records, failures = generate_records("local-model", 42, [])
            self.assertEqual(validate_synthetic(records, []), [])
            review = review_records(records, "local-model", 42)
        self.assertEqual(len(records), 312)
        self.assertEqual(len(review), 312)
        self.assertEqual(failures, [])
        self.assertFalse(any(item["needs_human_review"] for item in review))

    def test_blind_review_flags_disagreement_and_failures(self):
        task = {"intent": "ask_salary", "language": "english", "comparison_type": None, "count": 1}
        record = _to_record(GeneratedItem(text="Salary for a nurse?", intent="ask_salary", language="english", slots=[{"name": "job_title", "value": "nurse"}]), task, 1)
        assessment = IndependentSemanticAssessment.model_validate({
            "likely_intent": "ask_scholarship",
            "likely_language": "english",
            "likely_entities": [{"name": "job_title", "value": "nurse"}],
            "likely_comparison_type": None,
            "linguistic_quality": "natural",
            "issues": [],
            "confidence": 0.9,
        })
        result = _assessment_result(record, assessment)
        self.assertTrue(result["flags"]["intent_mismatch"])
        self.assertTrue(result["needs_human_review"])
        self.assertFalse(result["human_approved"])

        def fake_request(model, messages, schema, seed, temperature):
            supplied = json.loads(messages[1]["content"])
            self.assertEqual(set(supplied["texts"][0]), {"index", "text"})
            return {"assessments": [{"index": 0, "assessment": assessment.model_dump(mode="json")}]}

        with patch("src.data.test_curation.synthetic._ollama_json", side_effect=fake_request):
            self.assertTrue(review_records([record], "local-model", 42)[0]["needs_human_review"])
        with patch("src.data.test_curation.synthetic._ollama_json", side_effect=ValueError("invalid review")):
            failed = review_records([record], "local-model", 42)[0]
            self.assertTrue(failed["flags"]["review_failed"])
            self.assertTrue(failed["needs_human_review"])

    def test_outputs_are_separate_and_never_overwrite_existing_files(self):
        records = fixture_records()
        report = [{"record_id": record.id, "needs_human_review": False} for record in records]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "existing.jsonl"
            source.write_bytes(b"untouched")
            fixed_id = type("FixedId", (), {"hex": "fixed"})()
            with patch("src.data.test_curation.synthetic.uuid.uuid4", return_value=fixed_id):
                output = save_run(records, report, {}, {"status": "PASS"}, root / "synthetic_runs")
                with self.assertRaises(FileExistsError):
                    save_run(records, report, {}, {"status": "PASS"}, root / "synthetic_runs")
            self.assertEqual(source.read_bytes(), b"untouched")
            self.assertEqual(len((output / "synthetic_test_set.jsonl").read_text(encoding="utf-8").splitlines()), 312)
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["synthetic_test_sha256"], hashlib.sha256((output / "synthetic_test_set.jsonl").read_bytes()).hexdigest())
            self.assertFalse(metadata["human_approved"])
            with self.assertRaises(ValueError):
                save_run(records[:-1], report, {}, {"status": "PASS"}, root / "other")
            self.assertFalse((root / "other").exists())


if __name__ == "__main__":
    unittest.main()
